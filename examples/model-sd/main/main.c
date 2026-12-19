// Keep model/input outside firmware. Each run owns its output and scratch files.
#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include "driver/sdmmc_host.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_psram.h"
#include "esp_timer.h"
#include "esp_vfs_fat.h"
#include "sdmmc_cmd.h"
#include "nomi.h"

extern int32_t nomi_model_run(const char *name, size_t *peak, nomi_worker_t *worker);
static const char *tag = "nomi";
enum { CACHE_FILE = 8, FILE_COUNT };
static FILE *files[FILE_COUNT];
static uint64_t reads[FILE_COUNT], writes[FILE_COUNT];
enum access_mode { UNPOSITIONED, READING, WRITING };
static struct {
    uint64_t next;
    enum access_mode mode;
#if CONFIG_IDF_TARGET_ESP32S3
    bool bulk;
#endif
} cursor[FILE_COUNT];
#ifdef NOMI_MODEL_IO_PROFILE
static int64_t read_us[FILE_COUNT], write_us[FILE_COUNT];
static uint32_t seeks[FILE_COUNT], calls[FILE_COUNT];
static uint64_t written_extent[FILE_COUNT];
#endif

#ifdef NOMI_MODEL_IO_PROFILE
// Aggregate stage timings on the caller. Printing at phase boundaries would
// include UART latency in the next stage. Extra labels share the overflow slot.
extern size_t nomi_model_phase_peak(void);
typedef struct {
    const char *name;
    uint32_t visits;
    size_t peak;
    int64_t elapsed, reading, writing, model_us;
    uint64_t read_bytes, write_bytes, model_bytes;
} phase_stats_t;
static phase_stats_t phases[16], *current;
static int64_t phase_start, phase_reads, phase_writes, phase_model_us;
static uint64_t phase_read_bytes, phase_write_bytes, phase_model_bytes;

static void end_phase(int64_t now) {
    int64_t read = 0, write = 0;
    uint64_t read_bytes = 0, write_bytes = 0;
    for (size_t i = 0; i < sizeof(files) / sizeof(*files); i++) {
        read += read_us[i];
        write += write_us[i];
        read_bytes += reads[i];
        write_bytes += writes[i];
    }
    if (current) {
        size_t peak = nomi_model_phase_peak();
        if (peak > current->peak) current->peak = peak;
        current->elapsed += now - phase_start;
        current->reading += read - phase_reads;
        current->writing += write - phase_writes;
        current->read_bytes += read_bytes - phase_read_bytes;
        current->write_bytes += write_bytes - phase_write_bytes;
        current->model_bytes += reads[0] - phase_model_bytes;
        current->model_us += read_us[0] - phase_model_us;
    }
    phase_start = now;
    phase_reads = read;
    phase_writes = write;
    phase_read_bytes = read_bytes;
    phase_write_bytes = write_bytes;
    phase_model_bytes = reads[0];
    phase_model_us = read_us[0];
}
#endif

void model_phase(const char *name) {
#ifdef NOMI_MODEL_IO_PROFILE
    end_phase(esp_timer_get_time());
    size_t i = 0, last = sizeof(phases) / sizeof(*phases) - 1;
    while (i < last && phases[i].name && strcmp(phases[i].name, name)) i++;
    current = &phases[i];
    current->name = i == last ? "other" : name;
    current->visits++;
#else
    (void)name;
#endif
}

size_t model_external_ram_bytes(void) {
    size_t available = esp_psram_get_size();
#if NOMI_MODEL_PLAN_MIB > 0
    size_t budget = (size_t)NOMI_MODEL_PLAN_MIB * 1024 * 1024;
    if (budget < available) return budget;
#endif
    return available;
}

size_t model_largest_external_block(void) {
    return heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM);
}

void *model_alloc(size_t align, size_t size) {
    align = align < sizeof(void *) ? sizeof(void *) : align;
    unsigned caps = MALLOC_CAP_8BIT | (size >= 4096 ? MALLOC_CAP_SPIRAM : MALLOC_CAP_INTERNAL);
#ifdef NOMI_MODEL_S3_FP
    // Align working tiles for four-float loads. Full-image activations use
    // their requested alignment to limit fragmentation.
    if (size >= 4096 && size <= 256 * 1024 && align < 16) {
        void *tile = heap_caps_aligned_alloc(16, size, caps);
        if (tile) return tile;
    }
#endif
    void *ptr = heap_caps_aligned_alloc(align, size, caps);
    if (!ptr) ptr = heap_caps_aligned_alloc(align, size, MALLOC_CAP_8BIT);
#ifdef NOMI_MODEL_IO_PROFILE
    if (!ptr) {
        ESP_LOGW(tag, "allocation_failed phase=%s bytes=%zu align=%zu free_psram=%zu largest_psram=%zu",
                 current ? current->name : "startup", size, align,
                 heap_caps_get_free_size(MALLOC_CAP_SPIRAM), heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM));
    }
#endif
    return ptr;
}

static void file_path(unsigned id, char path[32]) {
    if (id < 3) {
        const char *names[] = {"MODEL", "INPUT", "OUTPUT"};
        snprintf(path, 32, "/sd/%s.BIN", names[id]);
    } else if (id == CACHE_FILE) {
        snprintf(path, 32, "/sd/CACHE.BIN");
    } else {
        snprintf(path, 32, "/sd/TMP%u.BIN", id);
    }
}

static FILE *open_file(unsigned id) {
    if (id >= sizeof(files) / sizeof(*files)) return NULL;
    if (!files[id]) {
        char path[32];
        file_path(id, path);
        files[id] = fopen(path, (id < 2 || id == CACHE_FILE) ? "rb" : "w+b");
#if CONFIG_IDF_TARGET_ESP32P4
        // Buffer the weight stream by one SD sector. If newlib declines
        // the allocation, the normal stdio buffering is still usable.
        if (id == 0 && files[id]) setvbuf(files[id], NULL, _IOFBF, 512);
#endif
    }
    return files[id];
}

// Keep the same access method throughout an update stream. Small history
// records benefit from stdio. Whole tensor bands can bypass that copy.
static bool direct_file(unsigned id) {
#if CONFIG_IDF_TARGET_ESP32S3
    return id == 0 || cursor[id].bulk;
#else
    (void)id;
    return false;
#endif
}

// FatFS is synchronous, and only the calling inference task accesses these files.
// A mode change on an update stream requires a positioning operation even at
// the same byte offset. Keep the cursor invalid after a partial transfer.
static FILE *position_file(uint32_t id, uint64_t offset, enum access_mode mode) {
    FILE *f = open_file(id);
    if (!f || offset > LONG_MAX) return NULL;
#ifdef NOMI_MODEL_IO_PROFILE
    calls[id]++;
#endif
    if (cursor[id].mode != mode || cursor[id].next != offset) {
        cursor[id].mode = UNPOSITIONED;
        if (direct_file(id)) {
            if (lseek(fileno(f), (off_t)offset, SEEK_SET) != (off_t)offset) return NULL;
        } else if (fseek(f, (long)offset, SEEK_SET)) return NULL;
#ifdef NOMI_MODEL_IO_PROFILE
        seeks[id]++;
#endif
    }
    cursor[id].mode = UNPOSITIONED;
    return f;
}

int32_t model_len(uint32_t id, uint64_t *size) {
    FILE *f = open_file(id);
    struct stat st;
    if (!f || (cursor[id].mode == WRITING && fflush(f)) || fstat(fileno(f), &st) || st.st_size < 0) return -1;
    *size = (uint64_t)st.st_size;
    return 0;
}

int32_t model_read(uint32_t id, uint64_t offset, uint8_t *dst, size_t size) {
#ifdef NOMI_MODEL_IO_PROFILE
    int64_t start = esp_timer_get_time();
#endif
    FILE *f = position_file(id, offset, READING);
    if (!f) return -1;
    if (direct_file(id)) {
        size_t pos = 0;
        while (pos < size) {
            ssize_t n = read(fileno(f), dst + pos, size - pos);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return -1;
            pos += (size_t)n;
        }
    } else if (fread(dst, 1, size, f) != size) return -1;
    cursor[id].next = offset + size;
    cursor[id].mode = READING;
#ifdef NOMI_MODEL_IO_PROFILE
    read_us[id] += esp_timer_get_time() - start;
#endif
    reads[id] += size;
    return 0;
}

int32_t model_write(uint32_t id, uint64_t offset, const uint8_t *src, size_t size) {
    if (id < 2 || id == CACHE_FILE) return -1;
#ifdef NOMI_MODEL_IO_PROFILE
    int64_t start = esp_timer_get_time();
#endif
#if CONFIG_IDF_TARGET_ESP32S3
    if (id >= 3 && id < CACHE_FILE && !files[id] && size >= 8192) cursor[id].bulk = true;
#endif
    FILE *f = position_file(id, offset, WRITING);
    if (!f) return -1;
    if (direct_file(id)) {
        size_t pos = 0;
        while (pos < size) {
            ssize_t n = write(fileno(f), src + pos, size - pos);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return -1;
            pos += (size_t)n;
        }
    } else if (fwrite(src, 1, size, f) != size) return -1;
    cursor[id].next = offset + size;
    cursor[id].mode = WRITING;
#ifdef NOMI_MODEL_IO_PROFILE
    write_us[id] += esp_timer_get_time() - start;
    // Rewrites add traffic without growing the file. A sparse write can
    // grow a temporary file by much more than the number of bytes sent.
    if (size && cursor[id].next > written_extent[id]) written_extent[id] = cursor[id].next;
#endif
    writes[id] += size;
    return 0;
}

void app_main(void) {
    sdmmc_host_t host = SDMMC_HOST_DEFAULT();
    sdmmc_slot_config_t slot = SDMMC_SLOT_CONFIG_DEFAULT();
    slot.width = 4;
    slot.flags |= SDMMC_SLOT_FLAG_INTERNAL_PULLUP;
    esp_vfs_fat_sdmmc_mount_config_t config = {.max_files = 9};
    sdmmc_card_t *card;
    if (esp_vfs_fat_sdmmc_mount("/sd", &host, &slot, &config, &card) != ESP_OK) {
        ESP_LOGE(tag, "SD mount failed"); return;
    }
    char name[16] = {0};
    FILE *select = fopen("/sd/MODEL.TXT", "r");
    if (select) {
        if (!fgets(name, sizeof(name), select)) name[0] = 0;
        fclose(select);
        name[strcspn(name, "\r\n")] = 0;
    }
    int cores = 1;
    FILE *core_file = fopen("/sd/CORES.TXT", "r");
    if (core_file) {
        int digit = fgetc(core_file);
        int tail;
        do { tail = fgetc(core_file); } while (tail != EOF && isspace(tail));
        cores = tail == EOF && !ferror(core_file) && (digit == '1' || digit == '2') ? digit - '0' : 0;
        fclose(core_file);
    } else if (errno != ENOENT) {
        cores = 0;
    }
    nomi_worker_t *worker = NULL;
#if !CONFIG_FREERTOS_UNICORE
    if (cores == 2) worker = nomi_worker_create();
#endif
    size_t peak = 0;
    ESP_LOGI(tag, "starting model=%s", name);
    int64_t start = esp_timer_get_time();
    int rc = -1;
    if (cores && (cores == 1 || worker) && open_file(2))
        rc = nomi_model_run(name, &peak, worker);
    int64_t end = esp_timer_get_time();
    int64_t elapsed = end - start;
#ifdef NOMI_MODEL_IO_PROFILE
    end_phase(end);
    for (size_t i = 0; i < sizeof(phases) / sizeof(*phases) && phases[i].name; i++) {
        const phase_stats_t *p = &phases[i];
        ESP_LOGI(tag, "phase=%s visits=%" PRIu32 " elapsed_us=%" PRId64
                 " read_us=%" PRId64 " write_us=%" PRId64 " peak_rust_heap=%zu"
                 " read_bytes=%" PRIu64 " write_bytes=%" PRIu64 " model_bytes=%" PRIu64 " model_us=%" PRId64,
                 p->name, p->visits, p->elapsed, p->reading, p->writing, p->peak,
                 p->read_bytes, p->write_bytes, p->model_bytes, p->model_us);
    }
#endif
    uint32_t jobs = 0;
    if (worker) {
        nomi_worker_stats(worker, &jobs, NULL);
        nomi_worker_destroy(worker);
    }
    ESP_LOGI(tag, "cores=%d parallel_jobs=%" PRIu32, cores, jobs);
    for (unsigned i = 0; i < sizeof(files) / sizeof(*files); i++) {
#ifdef NOMI_MODEL_IO_PROFILE
        // A saved predictor can answer without opening the model. Report
        // the zero counters so the verifier can check every summary field.
        if (!files[i] && i >= 3) continue;
        ESP_LOGI(tag, "file=%u read_bytes=%" PRIu64 " write_bytes=%" PRIu64
                 " read_us=%" PRId64 " write_us=%" PRId64 " seeks=%" PRIu32 " calls=%" PRIu32
                 " written_extent=%" PRIu64,
                 i, reads[i], writes[i], read_us[i], write_us[i], seeks[i], calls[i],
                 written_extent[i]);
#endif
        if (!files[i]) continue;
        if (fclose(files[i])) rc = -1;
        if (i >= 3 && i != CACHE_FILE) {
            char path[32]; file_path(i, path);
            if (unlink(path)) rc = -1;
        }
    }
    if (esp_vfs_fat_sdcard_unmount("/sd", card) != ESP_OK) rc = -1;
    ESP_LOGI(tag, "model=%s rc=%d elapsed_us=%" PRId64 " peak_rust_heap=%zu model_read=%" PRIu64
             " input_read=%" PRIu64 " output_written=%" PRIu64, name, rc, elapsed, peak, reads[0], reads[1], writes[2]);
    if (rc) ESP_LOGE(tag, "model failed");
    else ESP_LOGI(tag, "model output ready");
}

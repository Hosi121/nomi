// Keep model/input outside firmware. Each run owns its output and scratch files.
#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include "driver/sdmmc_host.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "esp_vfs_fat.h"
#include "sdmmc_cmd.h"
#include "nomi.h"

extern int32_t nomi_model_run(const char *name, size_t *peak, nomi_worker_t *worker);
static const char *tag = "nomi";
static FILE *files[8];
static uint64_t reads[8], writes[8];
#ifdef NOMI_MODEL_IO_PROFILE
static int64_t read_us[8], write_us[8];
#endif

void *model_alloc(size_t align, size_t size) {
    align = align < sizeof(void *) ? sizeof(void *) : align;
    unsigned caps = MALLOC_CAP_8BIT | (size >= 4096 ? MALLOC_CAP_SPIRAM : MALLOC_CAP_INTERNAL);
    void *ptr = heap_caps_aligned_alloc(align, size, caps);
    return ptr ? ptr : heap_caps_aligned_alloc(align, size, MALLOC_CAP_8BIT);
}

static void file_path(unsigned id, char path[32]) {
    if (id < 3) {
        const char *names[] = {"MODEL", "INPUT", "OUTPUT"};
        snprintf(path, 32, "/sd/%s.BIN", names[id]);
    } else {
        snprintf(path, 32, "/sd/TMP%u.BIN", id);
    }
}

static FILE *open_file(unsigned id) {
    if (id >= sizeof(files) / sizeof(*files)) return NULL;
    if (!files[id]) {
        char path[32];
        file_path(id, path);
        files[id] = fopen(path, id < 2 ? "rb" : "w+b");
    }
    return files[id];
}

int32_t model_len(uint32_t id, uint64_t *size) {
    FILE *f = open_file(id);
    struct stat st;
    if (!f || fflush(f) || fstat(fileno(f), &st) || st.st_size < 0) return -1;
    *size = (uint64_t)st.st_size;
    return 0;
}

int32_t model_read(uint32_t id, uint64_t offset, uint8_t *dst, size_t size) {
#ifdef NOMI_MODEL_IO_PROFILE
    int64_t start = esp_timer_get_time();
#endif
    FILE *f = open_file(id);
    if (!f || offset > LONG_MAX || fseek(f, (long)offset, SEEK_SET) || fread(dst, 1, size, f) != size) return -1;
#ifdef NOMI_MODEL_IO_PROFILE
    read_us[id] += esp_timer_get_time() - start;
#endif
    reads[id] += size;
    return 0;
}

int32_t model_write(uint32_t id, uint64_t offset, const uint8_t *src, size_t size) {
    if (id < 2) return -1;
#ifdef NOMI_MODEL_IO_PROFILE
    int64_t start = esp_timer_get_time();
#endif
    FILE *f = open_file(id);
    if (!f || offset > LONG_MAX || fseek(f, (long)offset, SEEK_SET) || fwrite(src, 1, size, f) != size) return -1;
#ifdef NOMI_MODEL_IO_PROFILE
    write_us[id] += esp_timer_get_time() - start;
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
    int64_t elapsed = esp_timer_get_time() - start;
    uint32_t jobs = 0;
    if (worker) {
        nomi_worker_stats(worker, &jobs, NULL);
        nomi_worker_destroy(worker);
    }
    ESP_LOGI(tag, "cores=%d parallel_jobs=%" PRIu32, cores, jobs);
    for (unsigned i = 0; i < sizeof(files) / sizeof(*files); i++) {
        if (!files[i]) continue;
#ifdef NOMI_MODEL_IO_PROFILE
        ESP_LOGI(tag, "file=%u read_bytes=%" PRIu64 " write_bytes=%" PRIu64
                 " read_us=%" PRId64 " write_us=%" PRId64, i, reads[i], writes[i], read_us[i], write_us[i]);
#endif
        if (fclose(files[i])) rc = -1;
        if (i >= 3) {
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

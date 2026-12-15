#pragma once
#include "digest.h"
#include "esp_chip_info.h"
#include "esp_heap_caps.h"
#include "esp_partition.h"
#include "esp_psram.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include <inttypes.h>
#include <assert.h>
#include <string.h>

// Optional request from tools/verify_profile.py. The original catalog image has
// an empty partition and still runs the fixed-input, single-core digest check.
typedef struct {
    char magic[4];
    uint32_t model_bytes, input_bytes, ops, rounds, cores;
    uint32_t check_ops, chunks; // NPS1: complete ordered inputs, NPR2: reserved zero
} profile_request_t;
static_assert(sizeof(profile_request_t) == 32, "NPR2 request size");

typedef struct {
    profile_request_t req;
    const void *input;
    esp_partition_mmap_handle_t handle;
} profile_t;

static inline bool cooperative(const profile_t *p) {
    return !memcmp(p->req.magic, "NPY1", 4);
}

static inline int open_profile(profile_t *p, bool allow_plan) {
    const esp_partition_t *part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA,
                                                          ESP_PARTITION_SUBTYPE_ANY, "profile");
    profile_request_t *r = &p->req;
    if (!part) return 0;
    if (esp_partition_read(part, 0, r, sizeof(*r)) != ESP_OK) return -1;
    if (!memcmp(r->magic, "\xff\xff\xff\xff", 4) || !memcmp(r->magic, "\0\0\0\0", 4)) return 0;
    // NPP1 requests an explicitly prepared Nomi plan with 1..65535 inputs.
    if (allow_plan && !memcmp(r->magic, "NPP1", 4)) {
        if (!r->chunks || r->chunks > 65535) return -1;
    } else if ((!memcmp(r->magic, "NPR2", 4) || (allow_plan && cooperative(p))) && !r->chunks) r->chunks = 1;
    else if (memcmp(r->magic, "NPS1", 4) || r->chunks < 2 || r->chunks > 65535) return -1;
    if (!r->model_bytes || !r->input_bytes || r->check_ops > 1 ||
        r->input_bytes > (part->size - sizeof(*r)) / r->chunks || !r->ops || r->ops > 65535 ||
        !r->rounds || r->rounds > 100 || !r->cores || r->cores > 3 ||
        esp_partition_mmap(part, sizeof(*r), r->input_bytes * r->chunks, ESP_PARTITION_MMAP_DATA,
                           &p->input, &p->handle) != ESP_OK) return -1;
    return 1;
}

static inline void log_profile(const profile_t *p, const char *engine, const void *model,
                               unsigned arena, const char *input_mode) {
    esp_chip_info_t chip;
    esp_chip_info(&chip);
#if defined(CONFIG_COMPILER_OPTIMIZATION_PERF)
    const char *opt = "perf";
#elif defined(CONFIG_COMPILER_OPTIMIZATION_SIZE)
    const char *opt = "size";
#elif defined(CONFIG_COMPILER_OPTIMIZATION_DEBUG)
    const char *opt = "debug";
#else
    const char *opt = "none";
#endif
#ifdef NOMI_LTDETR_SEPARATE_MUL_ADD
    const char *extra = " ltdetr_fp_contract=off";
#else
    const char *extra = "";
#endif
    ESP_LOGI("nomi", "profile v=2 engine=%s chip=%s rev=%u cpu_mhz=%u psram_mhz=%u psram_bytes=%u "
             "idf=%s flash=%s/%s tick_hz=%u opt=%s%s",
             engine, CONFIG_IDF_TARGET, (unsigned)chip.revision, CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ,
             CONFIG_SPIRAM_SPEED, (unsigned)esp_psram_get_size(), esp_get_idf_version(),
             CONFIG_ESPTOOLPY_FLASHMODE, CONFIG_ESPTOOLPY_FLASHFREQ, CONFIG_FREERTOS_HZ, opt, extra);
    char source[65], input[65];
    hash_bytes(model, p->req.model_bytes, source);
    hash_bytes(p->input, p->req.input_bytes * p->req.chunks, input);
    ESP_LOGI("nomi", "payload model=%s input=%s arena=%u mode=%s", source, input, arena, input_mode);
}

static inline void log_frame(unsigned cores, unsigned trial, const char *kind, int64_t us, int64_t input_us,
                             unsigned jobs, unsigned stack, mbedtls_sha256_context *ctx, size_t bytes) {
    char hex[65];
    finish_digest(ctx, hex);
    ESP_LOGI("nomi", "sample cores=%u trial=%u kind=%s us=%" PRId64 " input_us=%" PRId64
             " jobs=%u stack=%u bytes=%u hash=%s",
             cores, trial, kind, us, input_us, jobs, stack, (unsigned)bytes, hex);
}

// Compare independent and overlapping evaluations on the same RGB888 source.
#include "nomi.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_partition.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include <inttypes.h>
#include <string.h>

enum { frames = 16, pixels = 224 * 224, channels = 3 };
#ifdef NOMI_VIDEO_CACHE_FRAMES
enum { cache_frames = NOMI_VIDEO_CACHE_FRAMES };
#elif defined(CONFIG_IDF_TARGET_ESP32S3)
enum { cache_frames = 4 };
#else
enum { cache_frames = 13 };
#endif
_Static_assert(cache_frames > 0 && cache_frames <= frames - 3, "cache must hold 1 to T-3 frames");

typedef struct {
    uint8_t *ring;
    unsigned start, reads;
} source_t;

#if CONFIG_IDF_TARGET_ESP32S3
// S3 uses software division. Keep the benchmark's exact quotients in flash.
#define RGB4(i) (i) / 250.f, ((i) + 1) / 250.f, ((i) + 2) / 250.f, ((i) + 3) / 250.f
#define RGB16(i) RGB4(i), RGB4((i) + 4), RGB4((i) + 8), RGB4((i) + 12)
#define RGB64(i) RGB16(i), RGB16((i) + 16), RGB16((i) + 32), RGB16((i) + 48)
static const float normalized[256] = { RGB64(0), RGB64(64), RGB64(128), RGB64(192) };
#undef RGB64
#undef RGB16
#undef RGB4
#endif

static void append_frame(source_t *src, unsigned absolute) {
    uint8_t *frame = src->ring + (absolute % frames) * pixels * channels;
    for (unsigned p = 0; p < pixels; ++p)
        for (unsigned c = 0; c < channels; ++c)
            frame[p * channels + c] = (p * 37 + absolute * 53 + (absolute % 7) * (p % 71) + c * 17) % 251;
}

static int32_t read_plane(void *arg, size_t offset, float *dest, size_t length) {
    source_t *src = arg;
    unsigned t = offset / pixels % frames;
    unsigned c = offset / (pixels * frames);
    if (c >= channels || offset % pixels || length != pixels) return -1;
    const uint8_t *frame = src->ring + ((src->start + t) % frames) * pixels * channels;
    for (size_t i = 0; i < length; ++i) {
        uint8_t sample = frame[i * channels + c];
#if CONFIG_IDF_TARGET_ESP32S3
        dest[i] = normalized[sample];
#else
        dest[i] = (float)sample / 250.f;
#endif
    }
    ++src->reads;
    return 0;
}

#if CONFIG_NOMI_PROFILE_OPS
static uint32_t *op_ends;
static unsigned op_count, op_capacity;
#endif
static int64_t last_yield, stem_end;
static void checkpoint(void) {
    if (esp_timer_get_time() - last_yield >= 100000) {
        vTaskDelay(1);
        last_yield = esp_timer_get_time();
    }
}
static void after_op(void) {
    if (!stem_end) stem_end = esp_timer_get_time();
    checkpoint();
#if CONFIG_NOMI_PROFILE_OPS
    if (op_ends && op_count < op_capacity) op_ends[op_count] = (uint32_t)esp_timer_get_time();
    ++op_count;
#endif
}

void app_main(void) {
    const uint32_t caps = MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT;
    const esp_partition_t *part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY, "model");
    const void *model;
    esp_partition_mmap_handle_t mapping;
    if (!part || esp_partition_mmap(part, 0, MODEL_BYTES, ESP_PARTITION_MMAP_DATA, &model, &mapping) != ESP_OK) {
        ESP_LOGE("nomi", "cannot map model"); return;
    }
#ifdef REFERENCE_BYTES
    const void *golden = NULL;
    esp_partition_mmap_handle_t golden_mapping;
#endif
    nomi_model_info_t info;
    size_t state_bytes, cache_floats;
    uint32_t offset, count;
    float *arena = NULL, *cache = NULL, *reference = NULL;
    nomi_video_windows_t *state = NULL;
    nomi_worker_t *worker = NULL;
    source_t src = {0};
    int rc = nomi_model_info(model, MODEL_BYTES, &info);
    if (rc || info.outputs != 1 || info.input_floats) {
        ESP_LOGE("nomi", "model info rc=%d outputs=%u input=%u", rc, rc ? 0 : (unsigned)info.outputs,
                 rc ? 0 : (unsigned)info.input_floats); goto fail;
    }
    rc = nomi_output_span(model, MODEL_BYTES, 0, &offset, &count);
    if (!rc) rc = nomi_video_sizes(model, MODEL_BYTES, cache_frames, &state_bytes, &cache_floats);
    if (rc) { ESP_LOGE("nomi", "model window sizes rc=%d", rc); goto fail; }
#ifdef REFERENCE_BYTES
    part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY, "reference");
    if (!part || REFERENCE_BYTES != 4 * (size_t)count * sizeof(float) ||
        esp_partition_mmap(part, 0, REFERENCE_BYTES, ESP_PARTITION_MMAP_DATA, &golden, &golden_mapping) != ESP_OK)
        goto fail;
#endif
    arena = heap_caps_aligned_calloc(16, info.arena_floats, sizeof(float), caps);
    cache = heap_caps_aligned_calloc(16, cache_floats, sizeof(float), caps);
    reference = heap_caps_malloc(count * sizeof(float), caps);
    src.ring = heap_caps_malloc(frames * pixels * channels, caps);
    state = heap_caps_aligned_calloc(16, 1, state_bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    worker = nomi_worker_create();
    if (!arena || !cache || !reference || !src.ring || !state || !worker) {
        ESP_LOGE("nomi", "allocation failed arena=%p cache=%p ref=%p ring=%p state=%p worker=%p",
                 arena, cache, reference, src.ring, state, worker); goto fail;
    }
    rc = nomi_video_init(state, state_bytes, model, MODEL_BYTES, cache_frames, cache, cache_floats);
    if (rc) { ESP_LOGE("nomi", "window init rc=%d", rc); goto fail; }
    ESP_LOGI("nomi", "arena_bytes=%u cache_frames=%u cache_bytes=%u rgb_bytes=%u state_bytes=%u output_floats=%u",
             (unsigned)info.arena_floats * 4, cache_frames, (unsigned)cache_floats * 4,
             frames * pixels * channels, (unsigned)state_bytes, (unsigned)count);
    for (unsigned t = 0; t < frames - 1; ++t) append_frame(&src, t);
    const nomi_fp32_hooks_t hooks = {&src, read_plane, after_op, checkpoint};
    for (src.start = 0; src.start < 4; ++src.start) {
        append_frame(&src, src.start + frames - 1);
        int64_t elapsed[2], stem[2];
        unsigned reads[2], differences = 0;
        for (unsigned pass = 0; pass < 2; ++pass) {
            unsigned cached = (pass + src.start) % 2;
#if CONFIG_NOMI_PROFILE_OPS
            op_count = 0;
#endif
            src.reads = 0;
            stem_end = 0;
            int64_t begin = last_yield = esp_timer_get_time();
            int rc = cached ? nomi_video_run_dual(worker, state, src.start, arena, info.arena_floats, &hooks)
                            : nomi_fp32_run_dual(worker, model, MODEL_BYTES, arena, info.arena_floats, &hooks);
            elapsed[cached] = esp_timer_get_time() - begin;
            stem[cached] = stem_end - begin;
            reads[cached] = src.reads;
            if (rc) { ESP_LOGE("nomi", "inference rc=%d start=%u cached=%u", rc, src.start, cached); goto fail; }
#ifdef REFERENCE_BYTES
            const float *expected = (const float *)golden + src.start * count;
            if (memcmp(expected, arena + offset, count * sizeof(float))) {
                ESP_LOGE("nomi", "host mismatch start=%u cached=%u", src.start, cached); goto fail;
            }
#endif
            if (pass == 0) memcpy(reference, arena + offset, count * sizeof(float));
            else for (unsigned j = 0; j < count; ++j)
                differences += memcmp(reference + j, arena + offset + j, sizeof(float)) != 0;
        }
        ESP_LOGI("nomi", "start=%u full_us=%" PRId64 " window_us=%" PRId64 " full_stem_us=%" PRId64
                 " window_stem_us=%" PRId64 " full_planes=%u window_planes=%u bit_differences=%u",
                 src.start, elapsed[0], elapsed[1], stem[0], stem[1], reads[0], reads[1], differences);
        if (differences) goto fail;
    }
#if CONFIG_NOMI_PROFILE_OPS
    // Profile an additional warm window. UART stays outside the measurement.
    op_capacity = op_count;
    op_ends = heap_caps_calloc(op_capacity, sizeof(*op_ends), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!op_ends) goto fail;
    append_frame(&src, src.start + frames - 1);
    op_count = 0;
    stem_end = 0;
    last_yield = esp_timer_get_time();
    uint32_t previous = (uint32_t)last_yield;
    rc = nomi_video_run_dual(worker, state, src.start, arena, info.arena_floats, &hooks);
    if (rc || op_count != op_capacity) goto fail;
    for (unsigned i = 0; i < op_count; ++i) {
        ESP_LOGI("nomi", "window_op=%u us=%" PRIu32, i, op_ends[i] - previous);
        previous = op_ends[i];
    }
#endif
    ESP_LOGI("nomi", "WINDOW PASS");
    goto done;
fail:
    ESP_LOGE("nomi", "WINDOW FAIL");
done:
#if CONFIG_NOMI_PROFILE_OPS
    heap_caps_free(op_ends);
#endif
#ifdef REFERENCE_BYTES
    if (golden) esp_partition_munmap(golden_mapping);
#endif
    if (worker) nomi_worker_destroy(worker);
    heap_caps_free(state);
    heap_caps_free(src.ring);
    heap_caps_free(reference);
    heap_caps_free(cache);
    heap_caps_free(arena);
    esp_partition_munmap(mapping);
}

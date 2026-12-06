#include "nomi.h"
#include "check_input.h"
#include "esp_heap_caps.h"
#include "esp_cpu.h"
#include "esp_log.h"
#include "esp_partition.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include <inttypes.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static esp_err_t map_data(const char *name, size_t size, const void **data, esp_partition_mmap_handle_t *map) {
    const esp_partition_t *p = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY, name);
    return p ? esp_partition_mmap(p, 0, size, ESP_PARTITION_MMAP_DATA, data, map) : ESP_ERR_NOT_FOUND;
}

// Take a per-op delta so 32-bit counter wrap is harmless and the deliberate
// RTOS yield is excluded. ESP-IDF runs the main task pinned to core 0 by default.
static uint32_t op_start;
static uint64_t active_cycles;
#if defined(CONFIG_NOMI_PROFILE_OPS) && defined(NOMI_INT8)
static unsigned op_index;
#endif
static void after_op(void) {
    uint32_t delta = esp_cpu_get_cycle_count()-op_start;
    active_cycles += delta;
#if defined(CONFIG_NOMI_PROFILE_OPS) && defined(NOMI_INT8)
    ESP_LOGI("nomi", "op=%u cycles=%" PRIu32, op_index++, delta);
#endif
    vTaskDelay(1);
    op_start = esp_cpu_get_cycle_count();
}

#ifdef NOMI_INT8_STREAM
typedef struct {
    const int8_t *photo;
    uint32_t state;
    size_t next;
} i8_source_t;

static int32_t read_i8_band(void *user, size_t offset, int8_t *dest, size_t count) {
    i8_source_t *source = user;
    if (source->next != offset) return -1;
#if CONFIG_NOMI_INT8_TEST_PATTERN == 4
    memcpy(dest, source->photo + offset, count);
#else
    for (size_t i = 0; i < count; ++i)
        dest[i] = nomi_check_input(offset + i, CONFIG_NOMI_INT8_TEST_PATTERN, &source->state);
#endif
    source->next += count;
    return 0;
}
#endif

#ifndef NOMI_INT8
static int32_t read_input(void *user, size_t offset, float *dest, size_t count) {
    (void)user;
    for (size_t i = 0; i < count; ++i) dest[i] = (float)(((offset+i)*37)%251) / 250.f;
    return 0;
}
static int64_t last_yield_us;
static void checkpoint(void) {
    if (esp_timer_get_time() - last_yield_us >= 100000) {
        after_op();
        last_yield_us = esp_timer_get_time();
    }
}
#endif

void app_main(void) {
    const void *model = NULL, *ref = NULL;
    esp_partition_mmap_handle_t model_map, reference_map;

    if (map_data("model", MODEL_BYTES, &model, &model_map) != ESP_OK) {
        ESP_LOGE("nomi", "cannot map model partition");
        return;
    }
    if (map_data("reference", REFERENCE_BYTES, &ref, &reference_map) != ESP_OK) {
        ESP_LOGE("nomi", "cannot map reference partition");
        esp_partition_munmap(model_map);
        return;
    }

#ifdef NOMI_INT8
    typedef int8_t value_t;
    nomi_i8_info_t info;
    int err = nomi_i8_info(model, MODEL_BYTES, &info);
    uint32_t input_count = err ? 0 : info.input_bytes;
#ifdef NOMI_INT8_STREAM
    if (!err) err = nomi_i8_input_bytes(model, MODEL_BYTES, &input_count);
#endif
    uint32_t capacity = err ? 0 : info.arena_bytes;
#else
    typedef float value_t;
    nomi_model_info_t info;
    int err = nomi_model_info(model, MODEL_BYTES, &info);
    uint32_t input_count = err ? 0 : info.input_floats;
    uint32_t capacity = err ? 0 : info.arena_floats;
#endif
    value_t *arena = NULL;
#if defined(CONFIG_NOMI_DUAL_CORE)
    nomi_worker_t *worker = NULL;
#endif
    if (err || !capacity || info.outputs != 6 || capacity > SIZE_MAX / sizeof(value_t)) {
        ESP_LOGE("nomi", "unexpected model");
        goto done;
    }
    const uint32_t caps = MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT;
    size_t largest = heap_caps_get_largest_free_block(caps);
    arena = heap_caps_aligned_calloc(16, capacity, sizeof(value_t), caps);
    if (!arena) {
        ESP_LOGE("nomi", "cannot allocate %u arena bytes; largest PSRAM block=%u",
                 (unsigned)(capacity*sizeof(value_t)), (unsigned)largest);
        goto done;
    }
    unsigned frames = 1;
#if CONFIG_NOMI_BENCHMARK_FRAMES
    frames = CONFIG_NOMI_BENCHMARK_FRAMES;
#endif
#if defined(CONFIG_NOMI_DUAL_CORE)
    const uint32_t internal = MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT;
    size_t before_worker = heap_caps_get_free_size(internal);
    worker = nomi_worker_create();
    if (!worker) {
        ESP_LOGE("nomi", "cannot create inference worker");
        goto done;
    }
    ESP_LOGI("nomi", "worker_internal_heap_bytes=%u",
             (unsigned)(before_worker - heap_caps_get_free_size(internal)));
    if (CONFIG_NOMI_BENCHMARK_FRAMES) frames *= 2;
#endif
    ESP_LOGI("nomi", "YOLO start model=%u arena=%u", MODEL_BYTES, (unsigned)(capacity*sizeof(value_t)));
    for (unsigned frame = 0; frame < frames; ++frame) {
        active_cycles = 0;
        size_t expected_count = REFERENCE_BYTES / sizeof(value_t);
#ifdef NOMI_INT8_STREAM
        i8_source_t source = {.state=0x6d2b79f5};
        nomi_i8_reader_t reader = {.user=&source, .read=read_i8_band};
#else
        value_t *input = arena + info.input_offset;
#endif
#ifdef NOMI_INT8
#if CONFIG_NOMI_INT8_TEST_PATTERN == 4
        if (expected_count < input_count) {
            ESP_LOGE("nomi", "missing input bytes after reference");
            goto done;
        }
        expected_count -= input_count;
#ifdef NOMI_INT8_STREAM
        source.photo = (const int8_t *)ref + expected_count;
#else
        memcpy(input, (const int8_t *)ref + expected_count, input_count);
#endif
#elif !defined(NOMI_INT8_STREAM)
        uint32_t input_state = 0x6d2b79f5;
        for (size_t i = 0; i < input_count; ++i)
            input[i] = nomi_check_input(i, CONFIG_NOMI_INT8_TEST_PATTERN, &input_state);
#endif
#else
        if (input_count) read_input(NULL, 0, input, input_count);
#endif
        int64_t start = esp_timer_get_time();
        op_start = esp_cpu_get_cycle_count();
#if defined(CONFIG_NOMI_DUAL_CORE)
        const bool dual = !CONFIG_NOMI_BENCHMARK_FRAMES || frame >= CONFIG_NOMI_BENCHMARK_FRAMES;
#endif
#ifdef NOMI_INT8
        void (*completed)(void) = CONFIG_NOMI_BENCHMARK_FRAMES ? NULL : after_op;
#if defined(CONFIG_NOMI_DUAL_CORE)
        if (dual)
#ifdef NOMI_INT8_STREAM
            err = nomi_i8_run_dual_from_reader(worker, model, MODEL_BYTES, arena, capacity, &reader, completed);
#else
            err = nomi_i8_run_dual(worker, model, MODEL_BYTES, arena, capacity, completed);
#endif
        else
#endif
#ifdef NOMI_INT8_STREAM
            err = nomi_i8_run_from_reader(model, MODEL_BYTES, arena, capacity, &reader, completed);
#else
            err = nomi_i8_run(model, MODEL_BYTES, arena, capacity, completed);
#endif
#else
        last_yield_us = start;
#if defined(CONFIG_NOMI_DUAL_CORE)
        const nomi_fp32_hooks_t hooks = {.read = input_count ? NULL : read_input,
                                         .after_op = checkpoint, .checkpoint = checkpoint};
        if (dual)
            err = nomi_fp32_run_dual(worker, model, MODEL_BYTES, arena, capacity, &hooks);
        else
#endif
        err = input_count ? nomi_run_with_callbacks(model, MODEL_BYTES, arena, capacity, checkpoint, checkpoint)
                          : nomi_run_from_reader(model, MODEL_BYTES, arena, capacity, NULL, read_input, checkpoint, checkpoint);
#endif
        active_cycles += (uint32_t)(esp_cpu_get_cycle_count()-op_start);
        int64_t elapsed = esp_timer_get_time() - start;
        if (err) {
            ESP_LOGE("nomi", "execution failed (%d)", err);
            goto done;
        }
#ifdef NOMI_INT8_STREAM
        if (source.next != input_count) {
            ESP_LOGE("nomi", "incomplete streamed input");
            goto done;
        }
#endif
        const value_t *expected = ref;
        size_t pos = 0, failures = 0;
        float worst = 0.f;
#if !defined(NOMI_INT8) && CONFIG_NOMI_BENCHMARK_FRAMES
        size_t bit_differences = 0;
#endif
        for (uint32_t i = 0; i < info.outputs; ++i) {
            uint32_t offset, n;
#ifdef NOMI_INT8
            int32_t exponent;
            err = nomi_i8_output(model, MODEL_BYTES, i, &offset, &n, &exponent);
#else
            err = nomi_output_span(model, MODEL_BYTES, i, &offset, &n);
#endif
            if (err || n > expected_count - pos) {
                ESP_LOGE("nomi", "invalid output span");
                goto done;
            }
            for (uint32_t j = 0; j < n; ++j, ++pos) {
                float diff = fabsf((float)arena[offset+j]-(float)expected[pos]);
                worst = fmaxf(worst, diff);
#ifdef NOMI_INT8
                if (diff != 0.f) ++failures;
#else
                if (!(diff <= 1e-4f + 1e-5f*fabsf(expected[pos]))) ++failures;
#if CONFIG_NOMI_BENCHMARK_FRAMES
                if (memcmp(&arena[offset+j], &expected[pos], sizeof(value_t))) ++bit_differences;
#endif
#endif
            }
        }
        if (pos != expected_count) ++failures;
        ESP_LOGI("nomi", "main_stack_remaining_bytes=%u", (unsigned)uxTaskGetStackHighWaterMark(NULL));
        if (failures) {
            ESP_LOGE("nomi", "YOLO FAIL values=%u failures=%u max_abs=%.7f", (unsigned)pos, (unsigned)failures, worst);
            goto done;
        }
#if CONFIG_NOMI_BENCHMARK_FRAMES
#ifndef NOMI_INT8
        ESP_LOGI("nomi", "fp32_reference_bit_differences=%u", (unsigned)bit_differences);
#endif
        unsigned cores = 1;
        uint32_t jobs = 0, free_stack = 0;
#if defined(CONFIG_NOMI_DUAL_CORE)
        if (dual) {
            cores = 2;
            nomi_worker_stats(worker, &jobs, &free_stack);
        }
#endif
        ESP_LOGI("nomi", "frame=%u cores=%u jobs=%u worker_stack_free=%u elapsed_us=%" PRId64 " cycles=%" PRIu64,
                 frame, cores, (unsigned)jobs, (unsigned)free_stack, elapsed, active_cycles);
#endif
        if (frame + 1 == frames) {
#if defined(CONFIG_NOMI_DUAL_CORE)
            nomi_worker_destroy(worker);
            worker = NULL;
#endif
            ESP_LOGI("nomi", "YOLO PASS values=%u failures=0 max_abs=%.7f elapsed_us=%" PRId64 " active_cycles=%" PRIu64,
                     (unsigned)pos, worst, elapsed, active_cycles);
        } else {
            vTaskDelay(1);
        }
    }
done:
#if defined(CONFIG_NOMI_DUAL_CORE)
    nomi_worker_destroy(worker);
#endif
    free(arena);
    esp_partition_munmap(reference_map);
    esp_partition_munmap(model_map);
}

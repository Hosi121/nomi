#include "nomi.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_partition.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include <inttypes.h>
#include <math.h>
#include <stdlib.h>

static esp_err_t map_data(const char *name, size_t size, const void **data, esp_partition_mmap_handle_t *map) {
    const esp_partition_t *p = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY, name);
    return p ? esp_partition_mmap(p, 0, size, ESP_PARTITION_MMAP_DATA, data, map) : ESP_ERR_NOT_FOUND;
}

static void after_op(void) { vTaskDelay(1); }

void app_main(void) {
    const void *model = NULL, *ref = NULL;
    esp_partition_mmap_handle_t model_map, reference_map;
    nomi_model_info_t info;
    if (map_data("model", MODEL_BYTES, &model, &model_map) != ESP_OK) {
        ESP_LOGE("nomi", "cannot map model partition");
        return;
    }
    if (map_data("reference", REFERENCE_BYTES, &ref, &reference_map) != ESP_OK) {
        ESP_LOGE("nomi", "cannot map reference partition");
        esp_partition_munmap(model_map);
        return;
    }

    float *arena = NULL;
    if (nomi_model_info(model, MODEL_BYTES, &info) || info.input_floats != 3*320*320 ||
        info.outputs != 6 || info.arena_floats > SIZE_MAX / sizeof(float)) {
        ESP_LOGE("nomi", "unexpected model");
        goto done;
    }
    arena = heap_caps_calloc(info.arena_floats, sizeof(float), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!arena) {
        ESP_LOGE("nomi", "cannot allocate %" PRIu32 " FP32 values in PSRAM", info.arena_floats);
        goto done;
    }
    float *input = arena + info.input_offset;
    for (size_t i = 0; i < info.input_floats; ++i) input[i] = (float)((i*37)%251) / 250.f;
    ESP_LOGI("nomi", "YOLO start model=%u arena=%" PRIu32, MODEL_BYTES, info.arena_floats*4);
    int64_t start = esp_timer_get_time();
    int err = nomi_run_with_yield(model, MODEL_BYTES, arena, info.arena_floats, after_op);
    int64_t elapsed = esp_timer_get_time() - start;
    if (err) {
        ESP_LOGE("nomi", "execution failed (%d)", err);
        goto done;
    }
    const float *expected = ref;
    size_t pos = 0, failures = 0;
    float worst = 0.f;
    for (uint32_t i = 0; i < info.outputs; ++i) {
        uint32_t offset, n;
        if (nomi_output_span(model, MODEL_BYTES, i, &offset, &n) ||
            n > REFERENCE_BYTES/sizeof(float) - pos) {
            ESP_LOGE("nomi", "invalid output span");
            goto done;
        }
        for (uint32_t j = 0; j < n; ++j, ++pos) {
            float diff = fabsf(arena[offset+j]-expected[pos]);
            worst = fmaxf(worst, diff);
            if (!(diff <= 1e-4f + 1e-5f*fabsf(expected[pos]))) ++failures;
        }
    }
    if (pos != REFERENCE_BYTES/sizeof(float)) ++failures;
    ESP_LOGI("nomi", "YOLO %s values=%u failures=%u max_abs=%.7f elapsed_us=%" PRId64,
             failures ? "FAIL" : "PASS", (unsigned)pos, (unsigned)failures, worst, elapsed);
done:
    free(arena);
    esp_partition_munmap(reference_map);
    esp_partition_munmap(model_map);
}

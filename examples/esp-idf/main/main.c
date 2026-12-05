#include "nomi.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include <inttypes.h>
#include <stdlib.h>

// Small frozen NOMIFP01 fixture: input [-2, 0, 2] -> sigmoid, in a disjoint span.
// Validated by the Rust graph loader and executed by both firmware builds.
static const _Alignas(4) uint8_t model[] = {
    'N','O','M','I','F','P','0','1',
    6,0,0,0, 0,0,0,0, 3,0,0,0, 1,0,0,0, 5,0,0,0, 0,0,0,0,
    3,0,0,0, 3,0,0,0, 4,0,3,3,3, 0,0,0
};

void app_main(void) {
    nomi_model_info_t info;
    int err = nomi_model_info(model, sizeof(model), &info);
    if (err || info.input_floats != 3 || info.outputs != 1) {
        ESP_LOGE("nomi", "model_info: %" PRId32, (int32_t)err);
        return;
    }
    float *arena = heap_caps_calloc(info.arena_floats, sizeof(float), MALLOC_CAP_8BIT);
    if (!arena) {
        ESP_LOGE("nomi", "cannot allocate %" PRIu32 " floats", info.arena_floats);
        return;
    }
    float *input = arena + info.input_offset;
    input[0] = -2.f; input[1] = 0.f; input[2] = 2.f;
    int64_t begin = esp_timer_get_time();
    err = nomi_run(model, sizeof(model), arena, info.arena_floats);
    int64_t elapsed = esp_timer_get_time() - begin;
    uint32_t offset = 0, count = 0;
    if (!err) err = nomi_output_span(model, sizeof(model), 0, &offset, &count);
    if (!err && count == 3 && arena[offset] > .1191f && arena[offset] < .1193f &&
        arena[offset + 1] == .5f && arena[offset + 2] > .8807f && arena[offset + 2] < .8809f) {
        ESP_LOGI("nomi", "PASS arena=%" PRIu32 " bytes, execution=%" PRId64 " us",
                 info.arena_floats * 4, elapsed);
    } else {
        ESP_LOGE("nomi", "FAIL result=%d", err);
    }
    free(arena);
}

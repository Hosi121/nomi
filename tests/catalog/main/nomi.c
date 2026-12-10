#include "nomi.h"
#include "digest.h"
#include "esp_heap_caps.h"
#include "esp_partition.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include <stdint.h>

// The host verifier writes the pack length followed by the aligned pack.
void app_main(void) {
    const esp_partition_t *part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA,
                                                            ESP_PARTITION_SUBTYPE_ANY, "model");
    uint32_t bytes;
    const void *mapped;
    esp_partition_mmap_handle_t handle;
    if (!part || esp_partition_read(part, 0, &bytes, sizeof(bytes)) != ESP_OK ||
        bytes > part->size - 16 || esp_partition_mmap(part, 16, bytes, ESP_PARTITION_MMAP_DATA,
                                                       &mapped, &handle) != ESP_OK) {
        ESP_LOGE("nomi", "invalid model partition");
        return;
    }
    nomi_i8_info_t info;
    if (nomi_i8_info(mapped, bytes, &info) != 0 || !info.input_bytes) {
        ESP_LOGE("nomi", "invalid resident-input pack");
        esp_partition_munmap(handle);
        return;
    }
    int8_t *arena = heap_caps_aligned_calloc(16, 1, info.arena_bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!arena) {
        ESP_LOGE("nomi", "cannot allocate %u arena bytes", (unsigned)info.arena_bytes);
        esp_partition_munmap(handle);
        return;
    }
    int8_t *input = arena + info.input_offset;
    uint32_t width;
    if (nomi_quant_element_bytes(mapped, bytes, -1, &width)) {
        ESP_LOGE("nomi", "invalid input type");
        goto done;
    }
    for (size_t i = 0; i < info.input_bytes / width; ++i) {
        input[width * i] = (i * 37) % 65;
        // The high byte is zero from calloc for this input pattern.
    }
    // Long single-core kernels share CPU time with the idle task and its watchdog.
    vTaskPrioritySet(NULL, tskIDLE_PRIORITY);
    int err = nomi_i8_run(mapped, bytes, arena, info.arena_bytes, NULL);
    if (err) {
        ESP_LOGE("nomi", "inference failed (%d)", err);
    } else {
        mbedtls_sha256_context ctx;
        mbedtls_sha256_init(&ctx);
        mbedtls_sha256_starts(&ctx, 0);
        size_t total = 0;
        for (uint32_t i = 0; i < info.outputs; ++i) {
            uint32_t offset, count;
            int32_t exponent;
            if (nomi_i8_output(mapped, bytes, i, &offset, &count, &exponent)) {
                ESP_LOGE("nomi", "invalid output %u", (unsigned)i);
                mbedtls_sha256_free(&ctx);
                goto done;
            }
            mbedtls_sha256_update(&ctx, (uint8_t *)arena + offset, count);
            total += count;
        }
        print_digest(&ctx, total);
    }
done:
    heap_caps_free(arena);
    esp_partition_munmap(handle);
}

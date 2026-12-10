// Compare the same byte bank and inputs using the upstream engine.
#include "dl_model_base.hpp"
#include "check_input.h"
#include "esp_cpu.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "esp_partition.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include <algorithm>
#include <cinttypes>
#include <cstring>

extern "C" void app_main(void) {
    const auto *part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY, "reference");
    const void *ptr = nullptr;
    esp_partition_mmap_handle_t map;
    if (!part || esp_partition_mmap(part, 0, REFERENCE_BYTES, ESP_PARTITION_MMAP_DATA, &ptr, &map) != ESP_OK) {
        ESP_LOGE("nomi", "cannot map reference");
        return;
    }

    const auto *bank = static_cast<const int8_t *>(ptr);
    dl::Model model("model", fbs::MODEL_LOCATION_IN_FLASH_PARTITION, 0,
                    dl::MEMORY_MANAGER_GREEDY, nullptr, !FLASH_WEIGHTS);
    if (!model.is_built() || model.get_inputs().size() != 1) {
        ESP_LOGE("nomi", "cannot build single-input model");
        esp_partition_munmap(map);
        return;
    }
    auto *input = model.get_inputs().begin()->second;
    const size_t input_bytes = input->get_size();
    auto names = model.get_fbs_model()->get_graph_outputs();
    const std::vector<std::string> detector = {"box0", "score0", "box1", "score1", "box2", "score2"};
    if (std::is_permutation(names.begin(), names.end(), detector.begin(), detector.end())) names = detector;
    size_t output_bytes = 0;
    for (const auto &name : names) {
        auto *head = model.get_output(name);
        if (!head || head->dtype != dl::DATA_TYPE_INT8 || head->get_size() <= 0 ||
            static_cast<size_t>(head->get_size()) > REFERENCE_BYTES - output_bytes) {
            ESP_LOGE("nomi", "invalid INT8 reference extent for %s", name.c_str());
            esp_partition_munmap(map);
            return;
        }
        output_bytes += head->get_size();
    }
    const bool single = REFERENCE_BYTES == output_bytes;
    const bool photo = REFERENCE_BYTES == 5ULL * output_bytes + input_bytes;
    if (input->dtype != dl::DATA_TYPE_INT8 || !output_bytes ||
        !(single || photo || REFERENCE_BYTES == 4ULL * output_bytes)) {
        ESP_LOGE("nomi", "unexpected reference bank size");
        esp_partition_munmap(map);
        return;
    }
    size_t failures = 0;
    const int frames = single ? 1 : (photo ? (COMPARE_CORES ? 9 : 7) : 6);
    for (int trial = 0; trial < frames * (COMPARE_CORES ? 2 : 1); ++trial) {
        const bool dual = trial >= frames;
        const int run = trial % frames;
        const int pattern = run < 3 ? 0 : (run < 6 ? run - 2 : 4);
        auto *dest = input->get_element_ptr<int8_t>();
        if (pattern == 4) {
            std::memcpy(dest, bank + 5 * output_bytes, input_bytes);
        } else {
            uint32_t state = 0x6d2b79f5;
            for (size_t i = 0; i < input_bytes; ++i) dest[i] = nomi_check_input(i, pattern, &state);
        }
        const int64_t start_us = esp_timer_get_time();
        const uint32_t start = esp_cpu_get_cycle_count();
        model.run(dual ? dl::RUNTIME_MODE_MULTI_CORE : dl::RUNTIME_MODE_SINGLE_CORE);
        const uint32_t cycles = esp_cpu_get_cycle_count() - start;
        const int64_t elapsed_us = esp_timer_get_time() - start_us;
        size_t offset = 0, mismatches = 0;
        for (const auto &name : names) {
            auto *head = model.get_output(name);
            if (!head || static_cast<size_t>(head->get_size()) > output_bytes - offset) {
                ++mismatches;
                break;
            }
            const auto *actual = head->get_element_ptr<int8_t>();
            for (int j = 0; j < head->get_size(); ++j, ++offset) {
                if (actual[j] != bank[pattern * output_bytes + offset]) ++mismatches;
            }
        }
        failures += mismatches + (offset != output_bytes);
        ESP_LOGI("nomi", "official pattern=%d bytes=%u differing=%u cycles=%" PRIu32 " cores=%u elapsed_us=%" PRId64,
                 pattern, (unsigned)offset, (unsigned)mismatches, cycles, dual ? 2u : 1u, elapsed_us);
        vTaskDelay(1);
    }
    esp_partition_munmap(map);
    if (failures) ESP_LOGE("nomi", "official FAIL");
    else ESP_LOGI("nomi", "official PASS");
}

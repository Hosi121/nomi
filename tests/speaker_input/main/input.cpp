#include "speaker_verification.hpp"
#include "esp_partition.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "digest.h"
#include <cstring>

#ifdef NOMI_SPEAKER_PIPELINE
#include "pipeline.hpp"

// Keep private access to the upstream model in this translation unit.
bool reference_window(SpeakerVerification &sv, std::span<const int16_t> pcm,
                      std::span<const int16_t> features, uint8_t *embedding) {
    vTaskDelay(1);
    if (!sv.preprocess(pcm.data(), pcm.size())) return false;
    const auto *input = sv.model->get_inputs().begin()->second;
    if (std::memcmp(input->data, features.data(), features.size_bytes())) return false;
    sv.model->run(dl::RUNTIME_MODE_MULTI_CORE);
    const auto *output = sv.model->get_outputs().begin()->second;
    std::memcpy(embedding, output->data, 512);
    return true;
}
#endif

// Dump the exact tensor consumed by the ESP-DL example. Neither conversion
// nor serial transfer belongs to the timed inference in tests/catalog.
extern "C" void app_main() {
    const auto *part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY, "profile");
    struct {
        char tag[4];
        uint32_t seconds, wav_bytes, model_bytes;
    } req;
    if (!part || esp_partition_read(part, 0, &req, sizeof(req)) != ESP_OK ||
        (memcmp(req.tag, "WAV1", 4) && memcmp(req.tag, "WAV2", 4) && memcmp(req.tag, "WAV3", 4)) ||
        (req.seconds != 3 && req.seconds != 6) ||
        req.wav_bytes < 44 || req.wav_bytes > part->size - sizeof(req)) {
        ESP_LOGE("nomi", "invalid audio request");
        return;
    }
#ifndef NOMI_SPEAKER_PIPELINE
    if (req.tag[3] != '1') {
        ESP_LOGE("nomi", "invalid audio request, build with NOMI_SPEAKER_PIPELINE=ON");
        return;
    }
#endif
    const auto *model = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY,
                                                  req.seconds == 3 ? "sv_model_3s" : "sv_model_6s");
    if (!model || !req.model_bytes || req.model_bytes > model->size) return;
    const void *data;
    esp_partition_mmap_handle_t handle;
    ESP_ERROR_CHECK(esp_partition_mmap(model, 0, req.model_bytes, ESP_PARTITION_MMAP_DATA, &data, &handle));
    char hash[65];
    hash_bytes(data, req.model_bytes, hash);
    esp_partition_munmap(handle);
    printf("model %s\n", hash);
    ESP_ERROR_CHECK(esp_partition_mmap(part, sizeof(req), req.wav_bytes, ESP_PARTITION_MMAP_DATA, &data, &handle));
    hash_bytes(data, req.wav_bytes, hash);
    printf("wav %s\n", hash);
    SpeakerVerification sv(req.seconds);
    auto *input = sv.model->get_inputs().begin()->second;
    const size_t size = input->get_size() * dl::dtype_sizeof(input->dtype);
    if (size != 16000 * req.seconds || input->dtype != dl::DATA_TYPE_INT16) return;
    for (unsigned trial = 0; trial < 4; ++trial) {
        vTaskDelay(1);
        int64_t start = esp_timer_get_time();
        if (!sv.preprocess(static_cast<const uint8_t *>(data), req.wav_bytes)) return;
        int64_t duration = esp_timer_get_time() - start;
        hash_bytes(input->data, size, hash);
        printf("prep %u %u %u %s\n", trial, (unsigned)duration, (unsigned)size, hash);
    }
    const auto *bytes = static_cast<const uint8_t *>(input->data);
    constexpr char hex[] = "0123456789abcdef";
    for (size_t offset = 0; offset < size; offset += 128) {
        char line[257];
        unsigned pos = 0;
        for (size_t j = offset; j < offset + 128 && j < size; ++j) {
            line[pos++] = hex[bytes[j] >> 4];
            line[pos++] = hex[bytes[j] & 15];
        }
        line[pos] = '\0';
        printf("raw %u %s\n", (unsigned)offset, line);
    }
    vTaskDelay(1);
    sv.model->run();
    auto *output = sv.model->get_outputs().begin()->second;
    const size_t count = output->get_size() * dl::dtype_sizeof(output->dtype);
    if (count != 512 || output->dtype != dl::DATA_TYPE_INT8) return;
    hash_bytes(output->data, count, hash);
    printf("embedding %s\n", hash);
#ifdef NOMI_SPEAKER_PIPELINE
    if (req.tag[3] != '1') {
        const auto *wav = static_cast<const uint8_t *>(data);
        for (unsigned trial = 0; trial < 4; ++trial) {
            vTaskDelay(1);
            const int64_t start = esp_timer_get_time();
            if (!sv.preprocess(wav, req.wav_bytes)) return;
            const int64_t ready = esp_timer_get_time();
            sv.model->run(dl::RUNTIME_MODE_MULTI_CORE);
            const int64_t end = esp_timer_get_time();
            hash_bytes(output->data, count, hash);
            printf("pipeline espdl %u %u %u %s\n", trial, (unsigned)(ready - start), (unsigned)(end - start), hash);
        }
        const size_t offset = sizeof(req) + ((req.wav_bytes + 15) & ~15u);
        if (!run_pipeline(part, offset, wav, req.wav_bytes, size, input->exponent, output->exponent,
                          req.tag[3] == '3' ? &sv : nullptr)) {
            ESP_LOGE("nomi", "invalid audio request, pack or execution failed");
            return;
        }
    }
#endif
    esp_partition_munmap(handle);
    ESP_LOGI("nomi", "audio done");
}

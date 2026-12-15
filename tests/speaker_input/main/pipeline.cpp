#include "nomi_speaker.hpp"
#include "pipeline.hpp"
#include "dl_audio_wav.hpp"
#include "digest.h"
#include "esp_heap_caps.h"
#include "esp_partition.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include <memory>

static bool measure(const uint8_t *pack, size_t bytes, const uint8_t *wav, uint32_t length,
                    size_t input_bytes, int input_exponent, int output_exponent, SpeakerVerification *reference) {
    nomi_i8_info_t info;
    uint32_t width, offset, count;
    int32_t output_exp;
    if (nomi_i8_info(pack, bytes, &info) || info.outputs != 1 || info.input_bytes != input_bytes ||
        info.input_exponent != input_exponent || info.input_offset % 2 ||
        nomi_quant_element_bytes(pack, bytes, -1, &width) || width != 2 ||
        nomi_quant_element_bytes(pack, bytes, 0, &width) || width != 1 ||
        nomi_i8_output(pack, bytes, 0, &offset, &count, &output_exp) ||
        count != 512 || output_exp != output_exponent) return false;
    std::unique_ptr<nomi_worker_t, decltype(&nomi_worker_destroy)> worker(nomi_worker_create(), nomi_worker_destroy);
    std::unique_ptr<int8_t, decltype(&free)> arena(static_cast<int8_t *>(
        heap_caps_aligned_calloc(16, 1, info.arena_bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT)), free);
    if (!worker || !arena) return false;
    // The feature buffer is dead by the time inference needs its intermediates.
    // Keep it inside the existing arena, separate from the resident INT16 input.
    const size_t elements = input_bytes / sizeof(int16_t);
    const size_t scratch_bytes = elements * sizeof(float);
    const size_t scratch_at = info.input_offset >= scratch_bytes ? 0 : (info.input_offset + input_bytes + 15) & ~15u;
    if (scratch_at > info.arena_bytes || scratch_bytes > info.arena_bytes - scratch_at) return false;
    auto *features = reinterpret_cast<float *>(arena.get() + scratch_at);
    auto *input = reinterpret_cast<int16_t *>(arena.get() + info.input_offset);
    nomi::SpeakerInput frontend;
    auto prepare = [&]() {
        auto *pcm = dl::audio::decode_wav(wav, length);
        if (!pcm) return false;
        bool ok = pcm->sample_rate == 16000 && pcm->bits_per_sample == 16 && pcm->channels == 1 &&
                  frontend.prepare(worker.get(), {pcm->data, pcm->length}, input_exponent,
                                   {features, elements}, {input, elements}) == ESP_OK;
        free(pcm->data);
        free(pcm);
        return ok;
    };
    // Check preprocessing in a separate replay. The pack can overwrite its
    // input and hashing between the two phases would affect total latency.
    if (!prepare()) return false;
    char hash[65];
    hash_bytes(pack, bytes, hash);
    printf("pack %s %u\n", hash, (unsigned)info.arena_bytes);
    hash_bytes(input, input_bytes, hash);
    printf("features %s\n", hash);
    for (unsigned trial = 0; trial < 4; ++trial) {
        std::memset(arena.get(), 0, info.arena_bytes);
        vTaskDelay(1);
        const int64_t start = esp_timer_get_time();
        if (!prepare()) return false;
        const int64_t ready = esp_timer_get_time();
        if (nomi_i8_run_dual(worker.get(), pack, bytes, arena.get(), info.arena_bytes, nullptr)) return false;
        const int64_t end = esp_timer_get_time();
        hash_bytes(arena.get() + offset, count, hash);
        printf("pipeline nomi %u %u %u %s\n", trial, (unsigned)(ready - start), (unsigned)(end - start), hash);
    }
    if (reference && !measure_windows(*reference, frontend, worker.get(), pack, bytes, arena.get(), info,
                                      offset, wav, length, {features, elements})) return false;
    uint32_t jobs, stack;
    nomi_worker_stats(worker.get(), &jobs, &stack);
    printf("worker %u %u\n", (unsigned)jobs, (unsigned)stack);
    return true;
}

bool run_pipeline(const esp_partition_t *part, size_t offset, const uint8_t *wav, uint32_t length,
                  size_t input_bytes, int input_exponent, int output_exponent, SpeakerVerification *reference) {
    uint32_t bytes;
    const void *pack;
    esp_partition_mmap_handle_t handle;
    if (offset > part->size - 16 || esp_partition_read(part, offset, &bytes, sizeof(bytes)) != ESP_OK ||
        !bytes || bytes > part->size - offset - 16 ||
        esp_partition_mmap(part, offset + 16, bytes, ESP_PARTITION_MMAP_DATA, &pack, &handle) != ESP_OK) return false;
    bool ok = measure(static_cast<const uint8_t *>(pack), bytes, wav, length, input_bytes,
                      input_exponent, output_exponent, reference);
    esp_partition_munmap(handle);
    return ok;
}

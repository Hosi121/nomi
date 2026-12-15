#include "nomi_speaker.hpp"
#include "pipeline.hpp"
#include "dl_audio_wav.hpp"
#include "digest.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include <memory>

bool measure_windows(SpeakerVerification &reference, nomi::SpeakerInput &frontend, nomi_worker_t *worker,
                     const uint8_t *pack, size_t bytes, int8_t *arena, const nomi_i8_info_t &info,
                     uint32_t offset, const uint8_t *wav, uint32_t length, std::span<float> scratch) {
    auto *decoded = dl::audio::decode_wav(wav, length);
    if (!decoded) return false;
    std::unique_ptr<int16_t, decltype(&free)> data(decoded->data, free);
    const std::span<const int16_t> pcm(data.get(), decoded->length);
    free(decoded);
    const size_t window = scratch.size() / 80 * 160;
    if (!data || pcm.size() < window + 48000) return false;
    auto allocate = [](size_t size) {
        return std::unique_ptr<void, decltype(&free)>(
            heap_caps_aligned_alloc(16, size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT), free);
    };
    auto cache = allocate(scratch.size_bytes());
    auto expected = allocate(info.input_bytes + 4 * 512);
    if (!cache || !expected) return false;
    auto *embeddings = static_cast<uint8_t *>(expected.get()) + info.input_bytes;
    std::span<int16_t> input(reinterpret_cast<int16_t *>(arena + info.input_offset), scratch.size());
    nomi::SpeakerStream stream(frontend, {static_cast<float *>(cache.get()), scratch.size()});
    const int exponent = info.input_exponent;
    auto full = [&](auto block) {
        return frontend.prepare(worker, block, exponent, scratch, input) == ESP_OK;
    };
    auto push = [&](auto block) { return stream.push(worker, block, exponent, input) == ESP_OK; };

    // A gap invalidates the preceding frames. Exercise a single old frame
    // and both sides of the last complete window boundary using a wrap.
    auto joined = allocate(window * sizeof(int16_t));
    if (!joined) return false;
    std::span<int16_t> ref(static_cast<int16_t *>(joined.get()), window);
    for (size_t kept : {0, 160, 320, 480}) {
        stream.reset();
        if (push(pcm.first(160)) || !push(pcm.first(window)) || push(pcm.first(159)) ||
            push(pcm.first(window + 160))) return false;
        std::memcpy(ref.data(), pcm.data() + window - kept, kept * sizeof(int16_t));
        std::memcpy(ref.data() + kept, pcm.data(), (window - kept) * sizeof(int16_t));
        if (!full(ref)) return false;
        std::memcpy(expected.get(), input.data(), input.size_bytes());
        if (!push(pcm.first(window - kept)) || std::memcmp(expected.get(), input.data(), input.size_bytes())) return false;
    }
    printf("window cache %u %u\n", (unsigned)scratch.size_bytes(), (unsigned)sizeof(stream));
    for (size_t hop : {160, 1600, 16000}) {
        auto chunk = [&](size_t trial) {
            return trial ? pcm.subspan(window + (trial - 1) * hop, hop) : pcm.first(window);
        };
        // Replay the feature comparison separately so checks do not split
        // the timed PCM-to-embedding path. Inference can overwrite its input.
        char hashes[4][65];
        stream.reset();
        for (unsigned n = 0; n < 4; ++n) {
            if (!full(pcm.subspan(n * hop, window))) return false;
            std::memcpy(expected.get(), input.data(), input.size_bytes());
            if (!push(chunk(n)) || std::memcmp(expected.get(), input.data(), input.size_bytes())) return false;
            if (!reference_window(reference, pcm.subspan(n * hop, window), input, embeddings + n * 512)) return false;
            hash_bytes(input.data(), input.size_bytes(), hashes[n]);
        }
        stream.reset();
        for (unsigned n = 0; n < 4; ++n) {
            unsigned prep[2], total[2];
            for (unsigned j = 0; j < 2; ++j) {
                const unsigned mode = j ^ (n & 1);
                std::memset(arena, 0, info.arena_bytes);
                vTaskDelay(1);
                const int64_t start = esp_timer_get_time();
                if (!(mode ? push(chunk(n)) : full(pcm.subspan(n * hop, window)))) return false;
                const int64_t ready = esp_timer_get_time();
                if (nomi_i8_run_dual(worker, pack, bytes, arena, info.arena_bytes, nullptr)) return false;
                const int64_t end = esp_timer_get_time();
                prep[mode] = ready - start;
                total[mode] = end - start;
                if (std::memcmp(embeddings + n * 512, arena + offset, 512)) return false;
            }
            char hash[65], source[65];
            hash_bytes(pcm.data() + n * hop, window * sizeof(int16_t), source);
            hash_bytes(arena + offset, 512, hash);
            printf("window espdl %u %u %u %u %u %u %s %s %s\n", (unsigned)hop, n, prep[0], total[0],
                   prep[1], total[1], source, hashes[n], hash);
        }
    }
    return true;
}

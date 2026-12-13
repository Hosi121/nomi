#pragma once

// Optional ESP-DL audio adapter for the P4 sv_tdnn_tiny packs.
// Include from a component that requires both esp-idf and esp-dl.
#include "nomi.h"
#include "dl_fbank.hpp"
#include "dl_tensor_base.hpp"
#include <cstring>
#include <span>

namespace nomi {

// Keep one instance per concurrent stream. Each filter owns mutable FFT
// scratch, so the two workers never call the same instance at the same time.
class SpeakerInput {
    static constexpr int bins = 80, window = 400, step = 160;

    static dl::audio::SpeechFeatureConfig config() {
        dl::audio::SpeechFeatureConfig cfg;
        cfg.sample_rate = 16000;
        cfg.num_mel_bins = bins;
        cfg.frame_length = 25;
        cfg.frame_shift = 10;
        cfg.window_type = dl::audio::WinType::HAMMING;
        cfg.use_energy = false;
        cfg.use_log_fbank = 1;
        cfg.low_freq = 20.f;
        cfg.high_freq = 0.f;
        return cfg;
    }

    dl::audio::Fbank first{config()}, second{config()};

    struct Frames {
        dl::audio::Fbank &filter;
        std::span<const int16_t> pcm;
        int begin, end;
        float *features;
        esp_err_t status = ESP_OK;
    };

    static void extract(void *context) {
        auto &job = *static_cast<Frames *>(context);
        int16_t padded[window];
        for (int t = job.begin; t < job.end; ++t) {
            size_t offset = t * step;
            const int16_t *frame = padded;
            if (offset + window <= job.pcm.size()) {
                frame = job.pcm.data() + offset;
            } else {
                std::memset(padded, 0, sizeof(padded));
                if (offset < job.pcm.size()) {
                    auto tail = job.pcm.subspan(offset);
                    std::memcpy(padded, tail.data(), tail.size_bytes());
                }
            }
            job.status = job.filter.process_frame(frame, window, job.features + t * bins);
            if (job.status != ESP_OK) return;
        }
    }

    struct Columns {
        const float *features;
        int16_t *output;
        int frames;
        float scale;
    };

    static void normalize(void *context) {
        auto &job = *static_cast<Columns *>(context);
        // Split the bins so each sum retains the original frame order.
        float means[bins / 2] = {};
        for (int t = 0; t < job.frames; ++t) {
            for (int d = 0; d < bins / 2; ++d) means[d] += job.features[t * bins + d];
        }
        for (float &m : means) m /= job.frames;
        for (int t = 0; t < job.frames; ++t) {
            for (int d = 0; d < bins / 2; ++d) {
                const int i = t * bins + d;
                job.output[i] = dl::quantize<int16_t>(job.features[i] - means[d], job.scale);
            }
        }
    }

public:
    SpeakerInput() = default;
    SpeakerInput(const SpeakerInput &) = delete;
    SpeakerInput &operator=(const SpeakerInput &) = delete;

    // Supply mono 16 kHz PCM16, the pack's input exponent, and disjoint
    // buffers. Output is 300 or 600 rows of 80 INT16 features. Scratch
    // needs one float per output element and can be reused by inference.
    esp_err_t prepare(nomi_worker_t *worker, std::span<const int16_t> pcm, int exponent,
                      std::span<float> scratch, std::span<int16_t> output) {
        if (!worker || pcm.empty() || exponent < -30 || exponent > 30 ||
            (output.size() != 300 * bins && output.size() != 600 * bins) ||
            scratch.size() < output.size()) return ESP_ERR_INVALID_ARG;
        int frames = output.size() / bins;
        size_t length = (frames - 1) * step + window;
        if (pcm.size() > length) pcm = pcm.subspan((pcm.size() - length) / 2, length);

        // Process every partly populated frame and at most one wholly
        // zero-padded frame. This filter uses no state across frames.
        int count = (pcm.size() + step - 1) / step + 1;
        if (count > frames) count = frames;
        float *features = scratch.data();
        Frames a{first, pcm, 0, count / 2, features};
        Frames b{second, pcm, count / 2, count, features};
        if (nomi_worker_pair(worker, extract, &a, &b)) return ESP_FAIL;
        if (a.status != ESP_OK) return a.status;
        if (b.status != ESP_OK) return b.status;
        for (int t = count; t < frames; ++t) {
            std::memcpy(features + t * bins, features + (count - 1) * bins, bins * sizeof(float));
        }

        float scale = DL_RESCALE(exponent);
        Columns lo{features, output.data(), frames, scale};
        Columns hi{features + bins / 2, output.data() + bins / 2, frames, scale};
        return nomi_worker_pair(worker, normalize, &lo, &hi) ? ESP_FAIL : ESP_OK;
    }
};

} // namespace nomi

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
    friend class SpeakerStream;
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
        std::span<const int16_t> prefix;
        esp_err_t status = ESP_OK;
    };

    static void extract(void *context) {
        auto &job = *static_cast<Frames *>(context);
        int16_t padded[window];
        for (int t = job.begin; t < job.end; ++t) {
            const size_t offset = t * step;
            const size_t start = offset < job.prefix.size() ? 0 : offset - job.prefix.size();
            const int16_t *frame = padded;
            if (offset >= job.prefix.size() && start + window <= job.pcm.size()) {
                frame = job.pcm.data() + start;
            } else {
                std::memset(padded, 0, sizeof(padded));
                // The prefix is at most two frame shifts (320 samples).
                size_t n = 0;
                if (offset < job.prefix.size()) {
                    auto old = job.prefix.subspan(offset);
                    std::memcpy(padded, old.data(), old.size_bytes());
                    n = old.size();
                }
                if (start < job.pcm.size()) {
                    auto tail = job.pcm.subspan(start);
                    if (tail.size() > window - n) tail = tail.first(window - n);
                    std::memcpy(padded + n, tail.data(), tail.size_bytes());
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

    esp_err_t fill(nomi_worker_t *worker, std::span<const int16_t> pcm, int exponent,
                   float *features, std::span<int16_t> output, int kept,
                   std::span<const int16_t> prefix) {
        int frames = output.size() / bins;
        // Process every partly populated frame and at most one wholly
        // zero-padded frame. This filter uses no state across frames.
        int count = kept + (prefix.size() + pcm.size() + step - 1) / step + 1;
        if (count > frames) count = frames;
        float *start = features + kept * bins;
        int rows = count - kept;
        Frames a{first, pcm, 0, rows / 2, start, prefix};
        Frames b{second, pcm, rows / 2, rows, start, prefix};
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
        return fill(worker, pcm, exponent, scratch.data(), output, 0, {});
    }
};

// Rolling 3 s or 6 s windows of consecutive mono 16 kHz PCM16. Keep the
// frontend and exactly one float per output element alive between calls.
// The feature cache must be exclusive and disjoint from the inference arena.
class SpeakerStream {
    static constexpr size_t step = SpeakerInput::step, bins = SpeakerInput::bins;
    // A 400-sample filter with a 160-sample shift leaves two incomplete
    // frames at the end of a window. Recompute both with the new samples.
    static constexpr size_t tail = (SpeakerInput::window - 1) / step;
    SpeakerInput &frontend;
    std::span<float> cache;
    int16_t last[tail * step];
    bool ready = false;

public:
    SpeakerStream(SpeakerInput &input, std::span<float> features) : frontend(input), cache(features) {}
    SpeakerStream(const SpeakerStream &) = delete;
    SpeakerStream &operator=(const SpeakerStream &) = delete;
    void reset() { ready = false; }

    // Start with 48,000 or 96,000 samples. Then supply only new samples,
    // in multiples of 160, up to a full window. Validation errors leave
    // state untouched. Restart with a full window after a gap or failed job.
    esp_err_t push(nomi_worker_t *worker, std::span<const int16_t> pcm, int exponent,
                   std::span<int16_t> output) {
        if (!worker || pcm.empty() || pcm.size() % step || exponent < -30 || exponent > 30 ||
            (output.size() != 300 * bins && output.size() != 600 * bins) ||
            cache.size() != output.size()) return ESP_ERR_INVALID_ARG;
        const size_t frames = output.size() / bins;
        const size_t advance = pcm.size() / step;
        if (advance > frames) return ESP_ERR_INVALID_SIZE;
        if (!ready && advance < frames) return ESP_ERR_INVALID_STATE;

        ready = false;
        const size_t old = frames - advance;
        const size_t kept = old > tail ? old - tail : 0;
        if (kept) {
            std::memmove(cache.data(), cache.data() + advance * bins, kept * bins * sizeof(float));
        }
        auto prefix = std::span<const int16_t>(last).last((old - kept) * step);
        // Normalization depends on every frame, including both padded
        // frames. Recompute it in frame order for the entire window.
        auto status = frontend.fill(worker, pcm, exponent, cache.data(), output, kept, prefix);
        if (status != ESP_OK) return status;
        if (pcm.size() < tail * step) {
            std::memmove(last, last + pcm.size(), sizeof(last) - pcm.size_bytes());
        } else {
            pcm = pcm.last(tail * step);
        }
        std::memcpy(last + tail * step - pcm.size(), pcm.data(), pcm.size_bytes());
        ready = true;
        return ESP_OK;
    }
};

} // namespace nomi

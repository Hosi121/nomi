#pragma once

#include "nomi.h"
#include "esp_partition.h"
#include <span>

class SpeakerVerification;
namespace nomi { class SpeakerInput; }

bool run_pipeline(const esp_partition_t *part, size_t offset, const uint8_t *wav, uint32_t length,
                  size_t input_bytes, int input_exponent, int output_exponent, SpeakerVerification *reference);
bool measure_windows(SpeakerVerification &reference, nomi::SpeakerInput &frontend, nomi_worker_t *worker,
                     const uint8_t *pack, size_t bytes, int8_t *arena, const nomi_i8_info_t &info,
                     uint32_t offset, const uint8_t *wav, uint32_t length, std::span<float> scratch);
bool reference_window(SpeakerVerification &sv, std::span<const int16_t> pcm,
                      std::span<const int16_t> features, uint8_t *embedding);

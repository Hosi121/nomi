#pragma once
#include <stddef.h>
#include <stdint.h>

// Deterministic INT8 inputs shared by the detector and reference verifiers.
static inline int8_t nomi_check_input(size_t i, int pattern, uint32_t *state) {
    switch (pattern) {
    case 1:
        *state ^= *state << 13;
        *state ^= *state >> 17;
        *state ^= *state << 5;
        return (int8_t)((int)(*state >> 24) - 128);
    case 2:
        return (i / 33) % 2 ? INT8_MAX : INT8_MIN;
    case 3:
        return 0;
    default:
        return (int8_t)((i * 37) % 65);
    }
}

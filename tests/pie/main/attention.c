// Exercise PIE directly, before FP32 rescaling and output quantization
// can hide a carry, saturation or lane permutation error.
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

extern uint32_t nomi_split_weights(const uint32_t *, int16_t *, int16_t *, size_t);
extern void nomi_weighted_sum_s16(int64_t *, const int16_t *, const int16_t *,
                                  size_t, size_t, const int16_t *);

static _Alignas(16) uint32_t weights[64];
static _Alignas(16) int16_t low[64], high[64], values[64 * 64];
static _Alignas(16) int64_t got[8];

static uint32_t next(void) {
    static uint32_t state = 0x2142a593;
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static void check(unsigned rows, unsigned width, unsigned pattern) {
    static const uint32_t boundary[] = {
        0, 1, 32767, 32768, 65535, 65536, (1u << 29) - 1, 1u << 29
    };
    uint32_t used = 0;
    for (unsigned i = 0; i < rows; ++i) {
        weights[i] = pattern == 0 ? 1u << 29 :
                     pattern == 1 ? boundary[i % 8] : next() & 0x3fffffff;
        used |= weights[i];
        for (unsigned c = 0; c < width; ++c) {
            values[i * width + c] = pattern == 0 ? (c % 2 ? INT16_MIN : INT16_MAX) :
                                   pattern == 1 ? (int)c - 3 : (int)(next() & 65535) - 32768;
        }
    }
    if (nomi_split_weights(weights, low, high, rows) != used) {
        printf("weight mask mismatch rows=%u width=%u pattern=%u\n", rows, width, pattern);
        abort();
    }
    nomi_weighted_sum_s16(got, high, values, 2 * width, rows, low);
    for (unsigned c = 0; c < 8; ++c) {
        int64_t want = 0;
        for (unsigned i = 0; i < rows; ++i) {
            want += (int64_t)weights[i] * values[i * width + c];
        }
        if (got[c] != want) {
            printf("rows=%u width=%u pattern=%u lane=%u expected=%" PRId64 " got=%" PRId64 "\n",
                   rows, width, pattern, c, want, got[c]);
            abort();
        }
    }
}

extern void nomi_left_i16(const int16_t *, int16_t *, size_t, unsigned);

static void check_left(void) {
    static _Alignas(16) int16_t input[256], output[256];
    for (int base = INT16_MIN; base <= INT16_MAX; base += 256) {
        for (int i = 0; i < 256; ++i) input[i] = base + i;
        for (int factor = 2; factor < 32768; factor *= 2) {
            nomi_left_i16(input, output, 32, factor);
            for (int i = 0; i < 256; ++i) {
                int x = (base + i) * factor;
                int want = x < INT16_MIN ? INT16_MIN : x > INT16_MAX ? INT16_MAX : x;
                if (output[i] != want) {
                    printf("shift x=%d factor=%d expected=%d got=%d\n",
                           base + i, factor, want, output[i]);
                    abort();
                }
            }
        }
    }
}

void app_main(void) {
    check_left();
    for (unsigned rows = 8; rows <= 64; rows += 4) {
        for (unsigned width = 8; width <= 64; width += 8) {
            for (unsigned pattern = 0; pattern < 3; ++pattern) {
                check(rows, width, pattern);
            }
        }
    }
    puts("nomi: PIE attention PASS");
}

// Exercise PIE directly, before FP32 rescaling and output quantization
// can hide a carry, saturation or lane permutation error.
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern uint32_t nomi_split_weights(const uint32_t *, int16_t *, int16_t *, size_t);
extern void nomi_key_bounds(const int8_t *, int8_t *, size_t);
extern int32_t nomi_key_upper(const int8_t *, const int8_t *);
extern uint32_t nomi_scores_24_s16(const int16_t *, const int16_t *, uint32_t *, size_t,
                                   uint32_t, uint32_t);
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

// K is packed by 16 keys. Verify both endpoints even when only one
// contributes to the bound for a particular signed query.
static void check_bounds(void) {
    static _Alignas(16) int8_t keys[3][4][64][16];
    static _Alignas(16) int8_t boxes[3][128], query[64];
    for (int p = 0; p < 3; ++p) {
        for (int k = 0; k < 64; ++k) {
            for (int d = 0; d < 64; ++d) {
                int8_t x = p == 0 ? INT8_MIN : p == 1 ? INT8_MAX : (int8_t)next();
                keys[p][k / 16][d][k % 16] = x;
            }
        }
    }
    nomi_key_bounds((const int8_t *)keys, (int8_t *)boxes, 3);
    for (int p = 0; p < 3; ++p) {
        for (int d = 0; d < 64; ++d) {
            int high = INT8_MIN, low = INT8_MAX;
            for (int k = 0; k < 64; ++k) {
                int x = keys[p][k / 16][d][k % 16];
                if (x > high) high = x;
                if (x < low) low = x;
            }
            if (boxes[p][d] != high || boxes[p][d + 64] != low) abort();
        }
        for (int i = 0; i < 67; ++i) {
            int32_t want = 0;
            for (int d = 0; d < 64; ++d) {
                int8_t x = i == 0 ? INT8_MIN : i == 1 ? INT8_MAX : i == 2 ? 0 : (int8_t)next();
                query[d] = x;
                want += x * boxes[p][d + (x < 0 ? 64 : 0)];
            }
            int32_t upper = nomi_key_upper(query, boxes[p]);
            if (upper != want) {
                printf("panel=%d query=%d expected=%" PRId32 " upper=%" PRId32 "\n",
                       p, i, want, upper);
                abort();
            }
        }
    }
}

static uint32_t bits(float x) {
    uint32_t result;
    memcpy(&result, &x, sizeof(result));
    return result;
}

// Check the rounded 24-channel dots before softmax can mask a one-ulp
// difference. Exercise both signs of half-even ties and every tail length.
static void check_scores(void) {
    static _Alignas(16) int16_t query[24], keys[64][24];
    uint32_t scores[65];
    for (unsigned pattern = 0; pattern < 3; ++pattern) {
        for (unsigned d = 0; d < 24; ++d) {
            query[d] = pattern == 0 ? (d == 0) : pattern == 1 ? INT16_MIN : (int16_t)next();
            for (int k = 0; k < 64; ++k) {
                keys[k][d] = pattern == 0 ? (k - 32) * 32 + 16 :
                             pattern == 1 ? (k % 2 ? INT16_MIN : INT16_MAX) : (int16_t)next();
            }
        }
        const float scale = pattern == 0 ? 0.125f : 0.000123f;
        for (unsigned n = 1; n <= 64; ++n) {
            float peak = n % 2 ? -INFINITY : 100000.f;
            scores[n] = 0xdeadbeef;
            uint32_t maximum = nomi_scores_24_s16(query, keys[0], scores, n, bits(scale), bits(peak));
            for (unsigned k = 0; k < n; ++k) {
                int64_t dot = 0;
                for (unsigned d = 0; d < 24; ++d) dot += (int64_t)query[d] * keys[k][d];
                // C division truncates toward zero. Step away from zero
                // only beyond half, or exactly halfway with an odd quotient.
                int32_t q = dot / 32;
                int rem = abs((int)(dot % 32));
                if (rem > 16 || (rem == 16 && q % 2)) q += dot < 0 ? -1 : 1;
                float expected = (float)q * scale;
                if (scores[k] != bits(expected)) {
                    printf("pattern=%u rows=%u key=%u dot=%" PRId64 " expected=%" PRIx32 " got=%" PRIx32 "\n",
                           pattern, n, k, dot, bits(expected), scores[k]);
                    abort();
                }
                if (expected > peak) peak = expected;
            }
            if (maximum != bits(peak) || scores[n] != 0xdeadbeef) abort();
        }
    }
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
    check_bounds();
    check_scores();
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

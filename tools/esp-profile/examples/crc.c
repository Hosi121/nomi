// Drop this source into ESP-IDF's hello_world example to profile an ordinary
// compute loop. The checksum also gives the host a deterministic stop marker.
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

static uint8_t bytes[4096];

__attribute__((noinline))
uint32_t crc32_update(uint32_t state, const uint8_t *data, unsigned count) {
    for (unsigned i = 0; i < count; ++i) {
        state ^= data[i];
        for (unsigned bit = 0; bit < 8; ++bit) {
            state = (state >> 1) ^ ((0u - (state & 1u)) & 0xedb88320u);
        }
    }
    return state;
}

void app_main(void) {
    for (unsigned i = 0; i < sizeof(bytes); ++i) bytes[i] = 7*i + 31;
    uint32_t state = ~0u;
    for (unsigned i = 0; i < 192; ++i) state = crc32_update(state, bytes, sizeof(bytes));
    printf("CRC %08" PRIx32 "\n", ~state);
}

#include "esp_timer.h"
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern const uint32_t trial_bank_start[], trial_bank_end[];
extern void trial_run(const uint32_t *record, uint32_t variant, int32_t *output);

void app_main(void) {
    const uint32_t *record = trial_bank_start;
    while (record < trial_bank_end) {
        const size_t k = record[0], ci = record[1], co = record[2], tiles = record[3];
        const size_t cells = tiles * (k == 1 ? 2 : 4) * co;
        const size_t inputs = tiles * (k == 1 ? 2 : 16) * ci;
        const size_t filters = k * k * ci * co;
        const size_t transformed = k == 1 ? 0 : 32 * ci * co;
        const int32_t *expected = (const int32_t *)(record + 8 + (inputs + filters + transformed) / 4);
        int32_t *result = malloc(cells * sizeof(*result));
        if (!result || cells > (size_t)(trial_bank_end - (const uint32_t *)expected)) abort();
        // Warm both paths, then alternate which one runs first.
        for (int frame = 0; frame < 6; frame++) {
            for (unsigned pass = 0; pass < 2; pass++) {
                unsigned mode = pass ^ (frame & 1);
                memset(result, 0x55, cells * sizeof(*result));
                int64_t start = esp_timer_get_time();
                trial_run(record, mode, result);
                int64_t elapsed = esp_timer_get_time() - start;
                for (size_t i = 0; i < cells; i++) {
                    if (result[i] != expected[i]) {
                        printf("nomi: FAIL op=%"PRIu32" mode=%u at=%zu got=%"PRId32" want=%"PRId32"\n",
                               record[4],mode,i,result[i],expected[i]);
                        abort();
                    }
                }
                if (frame) printf("nomi: op=%"PRIu32" input=%"PRIu32" mode=%u us=%"PRId64"\n",
                                  record[4],record[5],mode,elapsed);
            }
        }
        free(result);
        record = (const uint32_t *)(expected + cells);
    }
    puts("nomi: MAC trials PASS");
}

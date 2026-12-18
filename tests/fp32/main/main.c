#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

extern void run_fp32_checks(void);

void fp32_yield(void) {
    vTaskDelay(1);
}

void fp32_checked(const char *name, size_t count) {
    printf("nomi: %s checks=%zu\n", name, count);
}

void fp32_failure(const char *name, size_t test, size_t index, uint32_t expected, uint32_t got) {
    printf("nomi: FAIL %s case=%zu index=%zu expected=%08" PRIx32 " got=%08" PRIx32 "\n",
           name, test, index, expected, got);
    fflush(stdout);
    abort();
}

void app_main(void) {
    run_fp32_checks();
    puts("nomi: FP32 checks PASS");
}

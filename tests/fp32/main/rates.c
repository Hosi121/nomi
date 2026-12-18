#include <inttypes.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#if CONFIG_FREERTOS_UNICORE
#error "NOMI_FP32_RATES requires a two-core build"
#endif

typedef void (*rate_job_t)(bool);
static TaskHandle_t lead;
static rate_job_t run;

static void worker(void *unused) {
    for (;;) {
        uint32_t registers;
        xTaskNotifyWait(0, UINT32_MAX, &registers, portMAX_DELAY);
        run(registers != 0);
        xTaskNotifyGive(lead);
    }
}

// Each worker executes the same amount of work on independent outputs.
// Include dispatch, join and the final result check. Keep logging outside.
void fp32_rates(size_t pairs, rate_job_t job) {
    TaskHandle_t peer;
    lead = xTaskGetCurrentTaskHandle();
    run = job;
    const int core = 1 - xPortGetCoreID();
    if (xTaskCreatePinnedToCore(worker, "fp32", 8192, NULL, 4, &peer, core) != pdPASS) abort();
    for (int round = 1; round <= 3; round++) {
        for (int registers = 1; registers >= 0; registers--) {
            for (int cores = 1; cores <= 2; cores++) {
                int64_t begin = esp_timer_get_time();
                if (cores == 2) xTaskNotify(peer, registers, eSetValueWithOverwrite);
                job(registers != 0);
                if (cores == 2) ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
                int64_t us = esp_timer_get_time() - begin;
                printf("nomi: fp32_rate chip=%s round=%d op=%s cores=%d mac=%zu us=%" PRId64 " mhz=%d\n",
                       CONFIG_IDF_TARGET, round, registers ? "register" : "projection",
                       cores, pairs * cores, us, CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ);
            }
        }
    }
    vTaskDelete(peer);
}

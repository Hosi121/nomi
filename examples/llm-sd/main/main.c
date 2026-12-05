// SmolLM2-135M-Instruct, with original BF16 weights on an SD card.
#include "nomi.h"
#include "driver/sdmmc_host.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_vfs_fat.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "sdmmc_cmd.h"
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>

static const uint32_t prompt[] = {504, 3575, 282, 4649, 314}; // The capital of France is
static const uint32_t expected[] = {7042, 30, 7042, 314, 260}; // Paris. Paris is the
#define COUNT(a) (sizeof(a)/sizeof((a)[0]))

struct sd_reader { FILE *file; uint64_t pos, total, next_yield; };
struct result { size_t step, mismatches, checked; FILE *reference; float max_error; };

static int32_t read_at(void *ctx, uint64_t offset, uint8_t *dest, size_t bytes) {
    struct sd_reader *s = ctx;
    if (offset != s->pos && (offset > LONG_MAX || fseek(s->file, (long)offset, SEEK_SET))) return -1;
    if (fread(dest, 1, bytes, s->file) != bytes) return -1;
    s->pos = offset + bytes;
    s->total += bytes;
    if (s->total >= s->next_yield) {
        vTaskDelay(1);
        s->next_yield = s->total + 1024*1024;
    }
    return 0;
}

static int32_t emit(void *ctx, uint32_t token, const float *values, size_t vocab) {
    struct result *r = ctx;
    ESP_LOGI("nomi", "step=%u token=%" PRIu32, (unsigned)r->step, token);
    uint32_t target = expected[r->step++];
    if (r->reference) {
        float sample[64], best = -INFINITY;
        for (size_t offset=0; offset<vocab;) {
            size_t n = vocab-offset < COUNT(sample) ? vocab-offset : COUNT(sample);
            if (fread(sample, sizeof(float), n, r->reference) != n) { ++r->mismatches; return 1; }
            for (size_t i=0; i<n; ++i) {
                if (sample[i] > best) { best=sample[i]; target=offset+i; }
                float err = fabsf(values[offset+i]-sample[i]);
                if (!(err <= 1e-3f + 5e-5f*fabsf(sample[i]))) ++r->mismatches;
                r->max_error = fmaxf(r->max_error, err);
            }
            offset += n;
            r->checked += n;
        }
    }
    if (token!=target) { ++r->mismatches; return 1; }
    return 0;
}

void app_main(void) {
    sdmmc_host_t host = SDMMC_HOST_DEFAULT();
    sdmmc_slot_config_t slot = SDMMC_SLOT_CONFIG_DEFAULT();
    slot.width = 4;
    slot.flags |= SDMMC_SLOT_FLAG_INTERNAL_PULLUP;
    esp_vfs_fat_sdmmc_mount_config_t mount = { .format_if_mount_failed=false, .max_files=2 };
    sdmmc_card_t *card;
    esp_err_t rc = esp_vfs_fat_sdmmc_mount("/sd", &host, &slot, &mount, &card);
    if (rc != ESP_OK) {
        ESP_LOGE("nomi", "SD mount failed (%s)", esp_err_to_name(rc));
        return;
    }
    struct sd_reader source = { .file=fopen("/sd/MODEL.LM","rb") };
    struct result result = { .reference=fopen("/sd/LOGITS.F32","rb") };
    uint8_t header[64];
    struct stat st;
    nomi_lm_info_t info;
    nomi_lm_buffers_t b = {0};
    nomi_lm_batch_t batch = { .tokens=CONFIG_NOMI_PREFILL_BATCH };
    uint32_t scratch_floats=0;
    const size_t context = COUNT(prompt) + COUNT(expected) - 1;
    if (!source.file || stat("/sd/MODEL.LM",&st) || st.st_size < 0 ||
        read_at(&source,0,header,sizeof(header)) || nomi_lm_info(header,context,&info) ||
        (uint64_t)st.st_size != info.file_bytes || info.vocab != 49152 ||
        info.arena_floats > SIZE_MAX/sizeof(float) || nomi_lm_prefill_space(header,batch.tokens,&scratch_floats) ||
        scratch_floats > SIZE_MAX/sizeof(float)) {
        ESP_LOGE("nomi", "expected the packed SmolLM2-135M checkpoint at /sd/MODEL.LM");
        goto done;
    }
    b.arena_floats = info.arena_floats;
    b.arena = heap_caps_calloc(b.arena_floats,sizeof(float), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    b.io_bytes = 8192;
    b.io = heap_caps_calloc(1,b.io_bytes,MALLOC_CAP_INTERNAL | MALLOC_CAP_DMA);
    batch.scratch_floats=scratch_floats;
    if (scratch_floats) batch.scratch=heap_caps_calloc(scratch_floats,sizeof(float), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!b.arena || !b.io || (scratch_floats && !batch.scratch)) { ESP_LOGE("nomi", "insufficient memory"); goto done; }
    nomi_lm_source_t file = { .file_bytes=info.file_bytes, .user=&source, .read_at=read_at };
    nomi_generation_t request = { .prompt=prompt, .prompt_tokens=COUNT(prompt),
        .new_tokens=COUNT(expected), .user=&result, .emit=emit };
    ESP_LOGI("nomi", "LLM start model=%" PRIu64 " arena=%u io=%u prefill=%u", info.file_bytes,
             (unsigned)(b.arena_floats*sizeof(float)),(unsigned)b.io_bytes,(unsigned)(scratch_floats*sizeof(float)));
    int err = nomi_lm_generate_batched(&file,&b,&request,batch.tokens>1 ? &batch : NULL);
    if (result.reference && fgetc(result.reference)!=EOF) ++result.mismatches;
    ESP_LOGI("nomi", "LLM %s tokens=%u logits=%u mismatches=%u max_abs=%.7f status=%d",
             err || result.step!=COUNT(expected) || result.mismatches ? "FAIL" : "PASS",
             (unsigned)result.step,(unsigned)result.checked,(unsigned)result.mismatches,result.max_error,err);
done:
    free(batch.scratch);
    free(b.arena);
    free(b.io);
    if (result.reference) fclose(result.reference);
    if (source.file) fclose(source.file);
    esp_vfs_fat_sdcard_unmount("/sd",card);
}

// Stream Llama and Qwen2 inference weights from an SD card.
#include "nomi.h"
#include "driver/sdmmc_host.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "esp_vfs_fat.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "sdmmc_cmd.h"
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <errno.h>
#include <stdlib.h>
#include <sys/stat.h>

static const uint32_t default_ids[] = {504, 3575, 282, 4649, 314}; // The capital of France is
static const uint32_t expected[] = {7042, 30, 7042, 314, 260}; // Paris. Paris is the
#define COUNT(a) (sizeof(a)/sizeof((a)[0]))

struct sd_reader { FILE *file; uint64_t pos, total, reads, next_yield; };
struct result {
    struct sd_reader *model;
    uint64_t previous_bytes, previous_reads;
    int64_t step_start;
    size_t step, mismatches, checked, text_bytes;
    FILE *reference;
    bool has_ids;
    uint32_t expected_ids[CONFIG_NOMI_GENERATE_TOKENS];
    const nomi_lm_source_t *tokenizer;
    bool default_prompt;
    float max_error;
    uint8_t text[2048];
};
struct prompt {
    uint8_t text[512];
    uint32_t ids[512];
    size_t count;
    bool custom;
};
static struct prompt prompt;
static struct result result;

static int32_t read_at(void *ctx, uint64_t offset, uint8_t *dest, size_t bytes) {
    struct sd_reader *s = ctx;
    if (offset != s->pos && (offset > LONG_MAX || fseek(s->file, (long)offset, SEEK_SET))) return -1;
    if (fread(dest, 1, bytes, s->file) != bytes) return -1;
    s->pos = offset + bytes;
    s->total += bytes;
    ++s->reads;
    if (s->total >= s->next_yield) {
        vTaskDelay(1);
        s->next_yield = s->total + 1024*1024;
    }
    return 0;
}

// TOKEN.TOK is needed for user-supplied UTF-8. Release its encoding tables
// before reserving the inference arena. Decoding later reads only each piece.
static bool prepare_prompt(struct sd_reader *tok, nomi_lm_source_t *vocab) {
    static const char example[] = "The capital of France is";
    size_t n = sizeof(example)-1;
    memcpy(prompt.text, example, n);
    FILE *raw = fopen("/sd/PROMPT.U32","rb");
    if (raw) {
        struct stat data;
        bool ok=!stat("/sd/PROMPT.U32",&data) && data.st_size>0 && data.st_size%4==0 &&
                data.st_size<=sizeof(prompt.ids) &&
                fread(prompt.ids, 1, data.st_size, raw)==data.st_size;
        fclose(raw);
        if (!ok) return false;
        prompt.count=(size_t)data.st_size/4;
        prompt.custom=true;
        if (!stat("/sd/PROMPT.TXT",&data) || errno!=ENOENT) return false;
        ESP_LOGI("nomi", "prompt from SD: %u tokens", (unsigned)prompt.count);
        return true;
    } else if (errno!=ENOENT) return false;
    FILE *input = fopen("/sd/PROMPT.TXT", "rb");
    if (input) {
        n = fread(prompt.text, 1, sizeof(prompt.text), input);
        bool ok = !ferror(input) && n && fgetc(input)==EOF;
        fclose(input);
        if (!ok) return false;
        prompt.custom = true;
    } else if (errno != ENOENT) return false;
    tok->file = fopen("/sd/TOKEN.TOK", "rb");
    if (!tok->file) {
        if (errno != ENOENT || prompt.custom) return false;
        memcpy(prompt.ids, default_ids, sizeof(default_ids));
        prompt.count = COUNT(default_ids);
        return true;
    }
    struct stat meta;
    if (stat("/sd/TOKEN.TOK", &meta) || meta.st_size <= 0 || (uint64_t)meta.st_size > SIZE_MAX) return false;
    size_t size = (size_t)meta.st_size;
    uint8_t *mapped = heap_caps_malloc(size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!mapped) return false;
    // Canonical decomposition fits at most four Unicode scalars per input scalar.
    size_t work_words = 4 * n + 2;
    uint32_t *work = heap_caps_calloc(work_words, sizeof(*work), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    bool ok = work && !read_at(tok, 0, mapped, size) &&
              !nomi_text_encode(mapped, size, prompt.text, n, prompt.ids, COUNT(prompt.ids), work, work_words, &prompt.count);
    free(work);
    free(mapped);
    if (!ok || !prompt.count) return false;
    if (!prompt.custom && (prompt.count != COUNT(default_ids) || memcmp(default_ids, prompt.ids, sizeof(default_ids)))) return false;
    *vocab = (nomi_lm_source_t){ .file_bytes=size, .user=tok, .read_at=read_at };
    result.tokenizer = vocab;
    ESP_LOGI("nomi", "UTF-8 prompt: %u bytes, %u tokens", (unsigned)n, (unsigned)prompt.count);
    return true;
}

static int32_t emit(void *ctx, uint32_t token, const float *values, size_t vocab) {
    struct result *r = ctx;
    ESP_LOGI("nomi", "step=%u token=%" PRIu32 " model_bytes=%" PRIu64 " reads=%" PRIu64 " elapsed_us=%" PRId64,
             (unsigned)r->step, token, r->model->total-r->previous_bytes, r->model->reads-r->previous_reads,
             esp_timer_get_time()-r->step_start);
    r->previous_bytes = r->model->total;
    r->previous_reads = r->model->reads;
    bool have_default = r->default_prompt && !r->has_ids && r->step<COUNT(expected);
    uint32_t target = have_default ? expected[r->step] : 0;
    ++r->step;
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
    if (r->has_ids && token!=r->expected_ids[r->step-1]) { ++r->mismatches; return 1; }
    if ((r->reference || have_default) && token!=target) { ++r->mismatches; return 1; }
    if (r->tokenizer) {
        size_t n;
        if (nomi_bpe_read_piece(r->tokenizer,token,r->text+r->text_bytes,sizeof(r->text)-r->text_bytes,&n)) {
            ++r->mismatches; return 1;
        }
        r->text_bytes += n;
    }
    r->step_start = esp_timer_get_time();
    return 0;
}

void app_main(void) {
    sdmmc_host_t host = SDMMC_HOST_DEFAULT();
    sdmmc_slot_config_t slot = SDMMC_SLOT_CONFIG_DEFAULT();
    slot.width = 4;
    slot.flags |= SDMMC_SLOT_FLAG_INTERNAL_PULLUP;
    esp_vfs_fat_sdmmc_mount_config_t mount = { .format_if_mount_failed=false, .max_files=4 };
    sdmmc_card_t *card;
    esp_err_t rc = esp_vfs_fat_sdmmc_mount("/sd", &host, &slot, &mount, &card);
    if (rc != ESP_OK) {
        ESP_LOGE("nomi", "SD mount failed (%s)", esp_err_to_name(rc));
        return;
    }
    struct sd_reader source = { .file=fopen("/sd/MODEL.LM","rb") };
    struct sd_reader tok = {0};
    nomi_lm_source_t vocab = {0};
    result.reference = fopen("/sd/LOGITS.F32","rb");
    uint8_t header[64];
    struct stat st;
    nomi_lm_info_t info;
    nomi_lm_buffers_t b = {0};
    nomi_lm_batch_t batch = { .tokens=CONFIG_NOMI_PREFILL_BATCH };
    uint32_t scratch_floats=0;
    FILE *ids_file=fopen("/sd/TOKENS.U32","rb");
    if (ids_file) {
        result.has_ids=fread(result.expected_ids, sizeof(uint32_t), COUNT(result.expected_ids), ids_file)==COUNT(result.expected_ids)
                       && fgetc(ids_file)==EOF && !ferror(ids_file);
        fclose(ids_file);
        if (!result.has_ids) { ESP_LOGE("nomi", "invalid TOKENS.U32"); goto done; }
    } else if (errno!=ENOENT) { ESP_LOGE("nomi", "cannot open TOKENS.U32"); goto done; }
    if (!prepare_prompt(&tok,&vocab)) { ESP_LOGE("nomi", "invalid prompt or tokenizer on SD"); goto done; }
    result.default_prompt = !prompt.custom;
    if (batch.tokens > prompt.count) batch.tokens = prompt.count;
#ifdef CONFIG_NOMI_KV_BF16
    const uint32_t kv = NOMI_KV_BF16;
#else
    const uint32_t kv = NOMI_KV_F32;
#endif
    const size_t context = prompt.count + CONFIG_NOMI_GENERATE_TOKENS - 1;
    if (!source.file || stat("/sd/MODEL.LM",&st) || st.st_size < 0 ||
        read_at(&source,0,header,sizeof(header)) || nomi_lm_info_kv(header,context,&info,kv) ||
        (uint64_t)st.st_size != info.file_bytes || (!prompt.custom && info.vocab != 49152) ||
        info.arena_floats > SIZE_MAX/sizeof(float) || nomi_lm_prefill_space(header,batch.tokens,&scratch_floats) ||
        scratch_floats > SIZE_MAX/sizeof(float)) {
        ESP_LOGE("nomi", "expected a compatible packed Llama checkpoint at /sd/MODEL.LM");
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
    nomi_generation_t request = { .prompt=prompt.ids, .prompt_tokens=prompt.count,
        .new_tokens=CONFIG_NOMI_GENERATE_TOKENS, .user=&result, .emit=emit };
    ESP_LOGI("nomi", "LLM start model=%" PRIu64 " arena=%u io=%u prefill=%u", info.file_bytes,
             (unsigned)(b.arena_floats*sizeof(float)),(unsigned)b.io_bytes,(unsigned)(scratch_floats*sizeof(float)));
    result.model = &source;
    result.previous_bytes = source.total;
    result.previous_reads = source.reads;
    result.step_start = esp_timer_get_time();
    int err = nomi_lm_generate_with_kv(&file,&b,&request,batch.tokens>1 ? &batch : NULL,kv);
    if (result.tokenizer) {
        fputs("Generated: ",stdout);
        fwrite(result.text,1,result.text_bytes,stdout);
        putchar('\n');
    }
    if (result.reference && fgetc(result.reference)!=EOF) ++result.mismatches;
    ESP_LOGI("nomi", "LLM %s tokens=%u logits=%u mismatches=%u max_abs=%.7f status=%d",
             err || result.step!=CONFIG_NOMI_GENERATE_TOKENS || result.mismatches ? "FAIL" : "PASS",
             (unsigned)result.step,(unsigned)result.checked,(unsigned)result.mismatches,result.max_error,err);
done:
    free(batch.scratch);
    free(b.arena);
    free(b.io);
    if (result.reference) fclose(result.reference);
    if (source.file) fclose(source.file);
    if (tok.file) fclose(tok.file);
    esp_vfs_fat_sdcard_unmount("/sd",card);
}

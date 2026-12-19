// Stream Llama and Qwen2 inference weights from an SD card.
#include "nomi.h"
#include "model_file.h"
#include "driver/sdmmc_host.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "esp_vfs_fat.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "sdmmc_cmd.h"
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <errno.h>
#include <stdlib.h>
#include <sys/stat.h>

static const uint32_t default_ids[] = {504, 3575, 282, 4649, 314}; // The capital of France is
static const uint32_t expected[] = {7042, 30, 7042, 314, 260}; // Paris. Paris is the
#define COUNT(a) (sizeof(a)/sizeof((a)[0]))

struct read_stats {
    uint64_t bytes, calls;
    int64_t read_us, yield_us;
};
struct sd_reader {
    struct model_file storage;
    struct read_stats stats;
    uint64_t served, next_yield;
#if CONFIG_NOMI_SD_WEIGHT_CACHE_MIB
    nomi_lm_source_t backing;
    uint8_t *tail;
    size_t tail_bytes;
#endif
};
struct result {
    struct sd_reader *model;
    struct read_stats previous;
    int64_t request_start, step_start;
    size_t step, mismatches, checked, bit_differences, text_bytes;
    FILE *reference;
    bool has_ids;
    uint32_t expected_ids[CONFIG_NOMI_GENERATE_TOKENS];
    const nomi_lm_source_t *tokenizer;
    bool default_prompt;
    bool saw_eos;
    int64_t first_byte_us;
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

static int32_t read_storage(void *ctx, uint64_t offset, uint8_t *dest, size_t bytes) {
    struct sd_reader *s = ctx;
    int64_t start = esp_timer_get_time();
    if (!model_file_read(&s->storage, offset, dest, bytes)) return -1;
    s->stats.read_us += esp_timer_get_time() - start;
    s->stats.bytes += bytes;
    ++s->stats.calls;
    return 0;
}

static void account_weights(void *ctx, size_t bytes) {
    struct sd_reader *s = ctx;
    s->served += bytes;
    if (s->served >= s->next_yield) {
        int64_t start = esp_timer_get_time();
        vTaskDelay(1);
        s->stats.yield_us += esp_timer_get_time() - start;
        // Carry the remainder across large batches of directly consumed rows.
#if CONFIG_NOMI_SD_WEIGHT_CACHE_MIB && CONFIG_NOMI_DUAL_CORE
        if (s->tail_bytes) {
            s->next_yield += 1024*1024;
            return;
        }
#endif
        s->next_yield = s->served + 1024*1024;
    }
}

static int32_t read_at(void *ctx, uint64_t offset, uint8_t *dest, size_t bytes) {
    struct sd_reader *s = ctx;
    int32_t rc;
#if CONFIG_NOMI_SD_WEIGHT_CACHE_MIB
    if (s->tail_bytes) {
        rc = nomi_lm_read_cached_tail(&s->backing, s->tail, s->tail_bytes, offset, dest, bytes);
    } else
#endif
    {
        rc = read_storage(ctx, offset, dest, bytes);
    }
    if (!rc) account_weights(s, bytes);
    return rc;
}

// TOKEN.TOK is needed for user-supplied UTF-8. Release its encoding tables
// before reserving the inference arena. Decoding later reads only each piece.
static bool prepare_prompt(struct sd_reader *tok, nomi_lm_source_t *vocab, bool stream) {
    static const char example[] = "The capital of France is";
    size_t n = sizeof(example)-1;
    memcpy(prompt.text, example, n);
    FILE *raw = fopen("/sd/PROMPT.U32","rb");
    bool raw_prompt = raw != NULL;
    if (raw_prompt) {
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
        if (!stream) return true;
    } else {
        if (errno!=ENOENT) return false;
        FILE *input = fopen("/sd/PROMPT.TXT", "rb");
        if (input) {
            n = fread(prompt.text, 1, sizeof(prompt.text), input);
            bool ok = !ferror(input) && n && fgetc(input)==EOF;
            fclose(input);
            if (!ok) return false;
            prompt.custom = true;
        } else if (errno != ENOENT) return false;
    }
    tok->storage.file = fopen("/sd/TOKEN.TOK", "rb");
    if (!tok->storage.file) {
        if (errno != ENOENT || prompt.custom || stream) return false;
        memcpy(prompt.ids, default_ids, sizeof(default_ids));
        prompt.count = COUNT(default_ids);
        return true;
    }
    struct stat meta;
    if (stat("/sd/TOKEN.TOK", &meta) || meta.st_size <= 0 || (uint64_t)meta.st_size > SIZE_MAX) return false;
    size_t size = (size_t)meta.st_size;
    tok->storage.size = size;
    *vocab = (nomi_lm_source_t){ .file_bytes=size, .user=tok, .read_at=read_at };
    result.tokenizer = vocab;
    if (raw_prompt) return true;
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
    ESP_LOGI("nomi", "UTF-8 prompt: %u bytes, %u tokens", (unsigned)n, (unsigned)prompt.count);
    return true;
}

static int32_t emit(void *ctx, uint32_t token, const float *values, size_t vocab) {
    struct result *r = ctx;
    int64_t now_us = esp_timer_get_time();
    int64_t elapsed = now_us - r->step_start;
    struct read_stats now = r->model->stats;
    int64_t read_us = now.read_us - r->previous.read_us;
    int64_t yield_us = now.yield_us - r->previous.yield_us;
    ESP_LOGI("nomi", "step=%u token=%" PRIu32 " model_bytes=%" PRIu64 " reads=%" PRIu64
             " elapsed_us=%" PRId64 " read_us=%" PRId64 " yield_us=%" PRId64 " other_us=%" PRId64
             " request_us=%" PRId64,
             (unsigned)r->step, token, now.bytes - r->previous.bytes, now.calls - r->previous.calls,
             elapsed, read_us, yield_us, elapsed - read_us - yield_us, now_us - r->request_start);
    r->previous = now;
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
                if (memcmp(&values[offset+i], &sample[i], sizeof(float))) ++r->bit_differences;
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

#ifdef CONFIG_NOMI_STREAM_RESPONSE
static int32_t write_uart(void *ctx, const uint8_t *bytes, size_t count) {
    struct result *r = ctx;
    if (fwrite(bytes, 1, count, stdout) != count || fflush(stdout)) return 1;
    if (!r->first_byte_us) r->first_byte_us = esp_timer_get_time() - r->request_start;
    return 0;
}

static int32_t emit_text(void *ctx, uint32_t token, const float *values, size_t vocab) {
    (void)values;
    (void)vocab;
    struct result *r = ctx;
    if (!r->step && fputs("Generated: ", stdout) == EOF) { ++r->mismatches; return 1; }
    ++r->step;
    int rc = nomi_bpe_stream_piece(r->tokenizer, token, r, write_uart);
    if (rc < 0) ++r->mismatches;
    r->saw_eos = rc == 1;
    return rc != 0;
}
#endif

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
    result.request_start = esp_timer_get_time();
    struct sd_reader source = {0};
    struct sd_reader tok = {0};
    nomi_lm_source_t vocab = {0};
    uint8_t header[64];
    nomi_lm_info_t info;
    nomi_lm_buffers_t b = {0};
    nomi_lm_batch_t batch = { .tokens=CONFIG_NOMI_PREFILL_BATCH };
    nomi_logit_tiles_t tiles = {0};
    uint32_t scratch_floats=0;
    result.reference = fopen("/sd/LOGITS.F32","rb");
    if (!result.reference && errno != ENOENT) { ESP_LOGE("nomi", "cannot open LOGITS.F32"); goto done; }
    FILE *ids_file=fopen("/sd/TOKENS.U32","rb");
    if (ids_file) {
        result.has_ids=fread(result.expected_ids, sizeof(uint32_t), COUNT(result.expected_ids), ids_file)==COUNT(result.expected_ids)
                       && fgetc(ids_file)==EOF && !ferror(ids_file);
        fclose(ids_file);
        if (!result.has_ids) { ESP_LOGE("nomi", "invalid TOKENS.U32"); goto done; }
    } else if (errno!=ENOENT) { ESP_LOGE("nomi", "cannot open TOKENS.U32"); goto done; }
#ifdef CONFIG_NOMI_STREAM_RESPONSE
    const bool stream = !result.reference && !result.has_ids;
#else
    const bool stream = false;
#endif
    if (!prepare_prompt(&tok,&vocab,stream)) { ESP_LOGE("nomi", "invalid prompt or tokenizer on SD"); goto done; }
    result.default_prompt = !prompt.custom;
    if (batch.tokens > prompt.count) batch.tokens = prompt.count;
#ifdef CONFIG_NOMI_KV_BF16
    const uint32_t kv = NOMI_KV_BF16;
#else
    const uint32_t kv = NOMI_KV_F32;
#endif
    const size_t context = prompt.count + CONFIG_NOMI_GENERATE_TOKENS - 1;
    if (!model_file_open(&source.storage, "/sd") ||
        read_at(&source,0,header,sizeof(header)) || nomi_lm_info_tiled(header,context,&info,kv,stream ? 1 : 0) ||
        source.storage.size != info.file_bytes || (!prompt.custom && info.vocab != 49152) ||
        info.arena_floats > SIZE_MAX/sizeof(float) || nomi_lm_prefill_space(header,batch.tokens,&scratch_floats) ||
        scratch_floats > SIZE_MAX/sizeof(float)) {
        ESP_LOGE("nomi", "invalid checkpoint: expected MODEL.LM or MODEL.000 onward");
        goto done;
    }
    if (stream) {
        // Only the winning ID is delivered to UART. Bound the vocabulary workspace.
        tiles.rows = info.vocab < 256 ? info.vocab : 256;
        if (nomi_lm_info_tiled(header,context,&info,kv,tiles.rows) || info.arena_floats > SIZE_MAX/sizeof(float)) {
            ESP_LOGE("nomi", "invalid vocabulary tile");
            goto done;
        }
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
#ifdef CONFIG_NOMI_STREAM_RESPONSE
    if (stream) request.emit = emit_text;
#endif
    ESP_LOGI("nomi", "LLM start model=%" PRIu64 " arena=%u io=%u prefill=%u setup_us=%" PRId64,
             info.file_bytes, (unsigned)(b.arena_floats*sizeof(float)), (unsigned)b.io_bytes,
             (unsigned)(scratch_floats*sizeof(float)), esp_timer_get_time() - result.request_start);
    result.model = &source;
    result.previous = source.stats;
    result.step_start = esp_timer_get_time();
#if CONFIG_NOMI_SD_WEIGHT_CACHE_MIB
    size_t capacity = CONFIG_NOMI_SD_WEIGHT_CACHE_MIB * 1024u * 1024u;
    if (info.file_bytes < capacity) capacity = (size_t)info.file_bytes;
    source.tail = heap_caps_malloc(capacity, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (source.tail) {
        uint64_t start = info.file_bytes - capacity;
        for (size_t at = 0; at < capacity;) {
            size_t n = capacity - at;
            if (n > b.io_bytes) n = b.io_bytes;
            if (read_at(&source, start + at, b.io, n)) {
                ESP_LOGE("nomi", "weight cache read failed");
                goto done;
            }
            memcpy(source.tail + at, b.io, n);
            at += n;
        }
        source.backing = (nomi_lm_source_t){ .file_bytes=info.file_bytes, .user=&source, .read_at=read_storage };
        source.tail_bytes = capacity;
    }
    ESP_LOGI("nomi", "resident weight bytes=%u", (unsigned)source.tail_bytes);
#endif
    const nomi_lm_batch_t *prefill = batch.tokens > 1 ? &batch : NULL;
    const nomi_logit_tiles_t *logits = stream ? &tiles : NULL;
#if CONFIG_NOMI_DUAL_CORE
    nomi_worker_t *worker = nomi_worker_create();
    if (!worker) { ESP_LOGE("nomi", "cannot allocate weight pipeline worker"); goto done; }
#if CONFIG_NOMI_SD_WEIGHT_CACHE_MIB
    const nomi_lm_tail_t tail = { .data=source.tail, .bytes=source.tail_bytes, .progress=account_weights };
    int err = nomi_lm_generate_cached_dual(worker, &file, &b, &request, prefill, kv, logits,
                                           source.tail_bytes ? &tail : NULL);
#else
    int err = nomi_lm_generate_dual(worker, &file, &b, &request, prefill, kv, logits);
#endif
    uint32_t jobs, stack;
    nomi_worker_stats(worker, &jobs, &stack);
    ESP_LOGI("nomi", "weight pipeline jobs=%" PRIu32 " free_stack=%" PRIu32, jobs, stack);
    nomi_worker_destroy(worker);
#else
    int err = nomi_lm_generate_tiled(&file, &b, &request, prefill, kv, logits);
#endif
    if (stream) {
        if (putchar('\n') == EOF || fflush(stdout)) ++result.mismatches;
        ESP_LOGI("nomi", "response first_byte_us=%" PRId64 " end_us=%" PRId64 " eos=%d",
                 result.first_byte_us, esp_timer_get_time() - result.request_start, result.saw_eos);
    } else if (result.tokenizer) {
        fputs("Generated: ",stdout);
        fwrite(result.text,1,result.text_bytes,stdout);
        putchar('\n');
    }
    if (result.reference && fgetc(result.reference)!=EOF) ++result.mismatches;
    ESP_LOGI("nomi", "heap since boot: psram_total=%u psram_min_free=%u internal_total=%u internal_min_free=%u",
             (unsigned)heap_caps_get_total_size(MALLOC_CAP_SPIRAM),
             (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_SPIRAM),
             (unsigned)heap_caps_get_total_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT),
             (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    ESP_LOGI("nomi", "LLM %s tokens=%u logits=%u mismatches=%u max_abs=%.7f status=%d bit_differences=%u",
             err || (result.step!=CONFIG_NOMI_GENERATE_TOKENS && !(stream && result.saw_eos)) || result.mismatches ? "FAIL" : "PASS",
             (unsigned)result.step,(unsigned)result.checked,(unsigned)result.mismatches,result.max_error,
             err,(unsigned)result.bit_differences);
done:
#if CONFIG_NOMI_SD_WEIGHT_CACHE_MIB
    free(source.tail);
#endif
    free(batch.scratch);
    free(b.arena);
    free(b.io);
    if (result.reference) fclose(result.reference);
    if (source.storage.file) fclose(source.storage.file);
    if (tok.storage.file) fclose(tok.storage.file);
    esp_vfs_fat_sdcard_unmount("/sd",card);
}

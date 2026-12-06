// Run the 15M TinyStories model and tokenizer directly from mapped flash.
#include "nomi.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_partition.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct mapping { const uint8_t *data; size_t size; esp_partition_mmap_handle_t handle; };
static bool map(struct mapping *m, const char *name, size_t size) {
    const esp_partition_t *p=esp_partition_find_first(ESP_PARTITION_TYPE_DATA,ESP_PARTITION_SUBTYPE_ANY,name);
    const void *ptr=NULL;
    if (!p || esp_partition_mmap(p,0,size,ESP_PARTITION_MMAP_DATA,&ptr,&m->handle)!=ESP_OK) return false;
    m->data=ptr;
    m->size=size;
    return true;
}
static int32_t read_piece(void *ctx, uint64_t off, uint8_t *dest,size_t n) {
    const struct mapping *m=ctx;
    if (off>m->size || n>m->size-(size_t)off) return -1;
    memcpy(dest,m->data+(size_t)off,n);
    return 0;
}
struct output {
    nomi_lm_source_t tokenizer;
    const float *reference;
    size_t step, mismatches, checked, vocab, best;
    float best_score;
    float max_error;
};
static int32_t check_rows(void *ctx,size_t first,const float *logits,size_t n) {
    struct output *r=ctx;
    if (first>r->vocab || n>r->vocab-first) return -1;
    const float *row=r->reference+r->step*r->vocab+first;
    for (size_t j=0;j<n;++j) {
        if (first+j==0 || row[j]>r->best_score) { r->best=first+j; r->best_score=row[j]; }
        float delta=fabsf(row[j]-logits[j]);
        if (!(delta<=1e-3f+5e-5f*fabsf(row[j]))) ++r->mismatches;
        r->max_error=fmaxf(delta,r->max_error);
    }
    r->checked+=n;
    return 0;
}
static int32_t emit(void *ctx,uint32_t id,const float *logits,size_t vocab) {
    struct output *r=ctx;
    if (logits && check_rows(ctx,0,logits,vocab)) { ++r->mismatches; return 1; }
    if (id!=r->best) ++r->mismatches;
    uint8_t piece[128];
    size_t n=0;
    if (nomi_bpe_read_piece(&r->tokenizer,id,piece,sizeof(piece),&n)) { ++r->mismatches; return 1; }
    fwrite(piece,1,n,stdout);
    ++r->step;
    vTaskDelay(1);
    return 0;
}

void app_main(void) {
    const char prompt[]="Once upon a time";
    struct mapping model={0},tok={0},ref={0};
    nomi_lm_buffers_t b={0};
#if CONFIG_NOMI_DUAL_CORE
    nomi_worker_t *worker=NULL;
#endif
    uint32_t ids[sizeof(prompt)+2]={0};
    uint16_t scratch[sizeof(ids)/sizeof(ids[0])]={0};
    size_t n=0;
    nomi_lm_info_t info;
    if (!map(&model,"model",MODEL_BYTES) || !map(&tok,"tokenizer",TOKENIZER_BYTES) || !map(&ref,"reference",REFERENCE_BYTES) ||
        nomi_bpe_encode(tok.data,tok.size,(const uint8_t *)prompt,sizeof(prompt)-1,ids,scratch,sizeof(ids)/sizeof(ids[0]),&n) ||
        nomi_lm_info(model.data,1,&info) || !n || !info.vocab || info.vocab>SIZE_MAX/sizeof(float) ||
        !REFERENCE_BYTES || REFERENCE_BYTES%(info.vocab*sizeof(float))) {
        ESP_LOGE("nomi","invalid mapped model, vocabulary or reference"); goto done;
    }
    const size_t steps=REFERENCE_BYTES/(info.vocab*sizeof(float));
    nomi_logit_tiles_t tiles={.rows=CONFIG_NOMI_LOGIT_ROWS,.visit=check_rows};
    if (nomi_lm_info_tiled(model.data,n+steps-1,&info,NOMI_KV_F32,tiles.rows) || info.file_bytes!=model.size || info.arena_floats>SIZE_MAX/sizeof(float)) {
        ESP_LOGE("nomi","invalid context"); goto done;
    }
    b.arena_floats=info.arena_floats;
    b.arena=heap_caps_calloc(b.arena_floats,sizeof(float),MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!b.arena) {
        ESP_LOGE("nomi","need %u contiguous internal bytes, largest=%u",(unsigned)(4*b.arena_floats),
            (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
        goto done;
    }
    ESP_LOGI("nomi","FLASH LLM start arena=%u model=%u tokens=%u",(unsigned)(4*b.arena_floats),MODEL_BYTES,(unsigned)steps);
    unsigned runs=CONFIG_NOMI_BENCHMARK_FRAMES ? CONFIG_NOMI_BENCHMARK_FRAMES : 1;
#if CONFIG_NOMI_DUAL_CORE
    worker=nomi_worker_create();
    if (!worker) { ESP_LOGE("nomi","cannot create worker"); goto done; }
    if (CONFIG_NOMI_BENCHMARK_FRAMES) runs*=2;
#endif
    for (unsigned run=0;run<runs;++run) {
        struct output result={.tokenizer={tok.size,&tok,read_piece},.reference=(const float *)ref.data,.vocab=info.vocab};
        nomi_generation_t request={ids,n,steps,&result,emit};
        uint32_t cores=1,jobs=0,free_stack=0;
        int64_t begin=esp_timer_get_time();
        fputs(prompt,stdout);
        int rc;
#if CONFIG_NOMI_DUAL_CORE
        if (!CONFIG_NOMI_BENCHMARK_FRAMES || run>=CONFIG_NOMI_BENCHMARK_FRAMES) {
            cores=2;
            rc=nomi_lm_generate_mapped_dual(worker,model.data,model.size,&b,&request,NULL,NOMI_KV_F32,tiles.rows ? &tiles : NULL);
            nomi_worker_stats(worker,&jobs,&free_stack);
        } else
#endif
            rc=nomi_lm_generate_mapped_tiled(model.data,model.size,&b,&request,NULL,NOMI_KV_F32,tiles.rows ? &tiles : NULL);
        int64_t elapsed=esp_timer_get_time()-begin;
        putchar('\n');
        bool failed=rc || result.mismatches || result.step!=steps || result.checked!=steps*result.vocab;
        ESP_LOGI("nomi","FLASH LLM %s tokens=%u logits=%u mismatches=%u max_abs=%.7f elapsed_us=%" PRId64
                 " cores=%u jobs=%u worker_stack_free=%u",
            failed ? "FAIL" : (run+1==runs ? "PASS" : "verified"),(unsigned)result.step,(unsigned)result.checked,
            (unsigned)result.mismatches,result.max_error,elapsed,(unsigned)cores,(unsigned)jobs,(unsigned)free_stack);
        if (failed) break;
    }
done:
#if CONFIG_NOMI_DUAL_CORE
    nomi_worker_destroy(worker);
#endif
    free(b.arena);
    if (model.data) esp_partition_munmap(model.handle);
    if (tok.data) esp_partition_munmap(tok.handle);
    if (ref.data) esp_partition_munmap(ref.handle);
}

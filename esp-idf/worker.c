// The model and tensor arithmetic live in Rust. This bridge owns the RTOS task
// and the two synchronization edges that bound each borrowed Rust job.
#include "nomi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "esp_heap_caps.h"

typedef struct {
    void (*run)(void *);
    void *arg;
} band_t;

struct nomi_worker {
    QueueHandle_t queue;
    SemaphoreHandle_t done;
    SemaphoreHandle_t lock;
    StaticQueue_t queue_storage;
    StaticSemaphore_t done_storage, lock_storage;
    uint8_t item_storage[sizeof(band_t)];
    TaskHandle_t task;
    uint32_t calls;
};

static void worker_main(void *arg) {
    nomi_worker_t *worker = arg;
    for (;;) {
        band_t band;
        xQueueReceive(worker->queue, &band, portMAX_DELAY);
        if (band.run == NULL) {
            xSemaphoreGive(worker->done);
            vTaskDelete(NULL);
            return;
        }
        band.run(band.arg);
        xSemaphoreGive(worker->done);
    }
}

nomi_worker_t *nomi_worker_create(void) {
    nomi_worker_t *w = heap_caps_calloc(1, sizeof(*w), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!w) return NULL;
    w->queue = xQueueCreateStatic(1, sizeof(band_t), w->item_storage, &w->queue_storage);
    w->done = xSemaphoreCreateBinaryStatic(&w->done_storage);
    w->lock = xSemaphoreCreateMutexStatic(&w->lock_storage);
    const BaseType_t core = xPortGetCoreID() ^ 1;
    if (xTaskCreatePinnedToCore(worker_main, "nomi-rows", 4096, w, uxTaskPriorityGet(NULL),
                                &w->task, core) != pdPASS) {
        vQueueDelete(w->queue);
        vSemaphoreDelete(w->done);
        vSemaphoreDelete(w->lock);
        heap_caps_free(w);
        return NULL;
    }
    return w;
}

// Called only while holding the worker lock. The queue publishes the remote
// descriptor and the semaphore joins its output before the caller returns.
void nomi_fork(nomi_worker_t *w, void (*run)(void *), void *remote) {
    const band_t band = {run, remote};
    xQueueSend(w->queue, &band, portMAX_DELAY);
}

void nomi_join(nomi_worker_t *w) {
    xSemaphoreTake(w->done, portMAX_DELAY);
    ++w->calls;
}

int32_t nomi_worker_pair(nomi_worker_t *w, void (*run)(void *), void *local, void *remote) {
    if (!w || !run) return -1;
    xSemaphoreTake(w->lock, portMAX_DELAY);
    w->calls = 0;
    nomi_fork(w, run, remote);
    run(local);
    nomi_join(w);
    xSemaphoreGive(w->lock);
    return 0;
}

extern int32_t nomi_i8_run_dispatched(nomi_worker_t *, const uint8_t *, size_t, int8_t *,
                                      size_t, void (*)(void), const nomi_i8_reader_t *);

extern int32_t nomi_i8_observe_dispatched(nomi_worker_t *, const uint8_t *, size_t, int8_t *,
                                          size_t, const nomi_i8_reader_t *, void (*)(const int8_t *, size_t));

int32_t nomi_i8_observe(nomi_worker_t *w, const uint8_t *model, size_t bytes,
                        int8_t *arena, size_t arena_bytes, const nomi_i8_reader_t *reader,
                        void (*observe)(const int8_t *, size_t)) {
    if (w) {
        xSemaphoreTake(w->lock, portMAX_DELAY);
        w->calls = 0;
    }
    int32_t result = nomi_i8_observe_dispatched(w, model, bytes, arena, arena_bytes, reader, observe);
    if (w) xSemaphoreGive(w->lock);
    return result;
}

static int32_t i8_locked(nomi_worker_t *w, const uint8_t *model, size_t bytes, int8_t *arena,
                         size_t arena_bytes, void (*after_op)(void), const nomi_i8_reader_t *reader) {
    if (!w) return -1;
    xSemaphoreTake(w->lock, portMAX_DELAY);
    w->calls = 0;
    int32_t result = nomi_i8_run_dispatched(w, model, bytes, arena, arena_bytes, after_op, reader);
    xSemaphoreGive(w->lock);
    return result;
}

int32_t nomi_i8_run_dual(nomi_worker_t *w, const uint8_t *model, size_t bytes, int8_t *arena,
                         size_t arena_bytes, void (*after_op)(void)) {
    return i8_locked(w, model, bytes, arena, arena_bytes, after_op, NULL);
}

int32_t nomi_i8_run_dual_from_reader(nomi_worker_t *w, const uint8_t *model, size_t bytes,
                                    int8_t *arena, size_t arena_bytes, const nomi_i8_reader_t *reader,
                                    void (*after_op)(void)) {
    if (!reader) return -1;
    return i8_locked(w, model, bytes, arena, arena_bytes, after_op, reader);
}

extern int32_t nomi_i8_plan_dispatched(nomi_worker_t *, const nomi_i8_plan_t *, int8_t *, size_t,
                                       const nomi_i8_reader_t *, void (*)(void),
                                       void (*)(const int8_t *, size_t));

static int32_t plan_locked(nomi_worker_t *w, const nomi_i8_plan_t *plan, int8_t *arena,
                           size_t arena_bytes, const nomi_i8_reader_t *reader, void (*after_op)(void),
                           void (*observe)(const int8_t *, size_t)) {
    if (w) {
        xSemaphoreTake(w->lock, portMAX_DELAY);
        w->calls = 0;
    }
    int32_t result = nomi_i8_plan_dispatched(w, plan, arena, arena_bytes, reader, after_op, observe);
    if (w) xSemaphoreGive(w->lock);
    return result;
}

int32_t nomi_i8_run_plan_dual(nomi_worker_t *w, const nomi_i8_plan_t *plan, int8_t *arena,
                             size_t arena_bytes, const nomi_i8_reader_t *reader, void (*after_op)(void)) {
    if (!w) return -1;
    return plan_locked(w, plan, arena, arena_bytes, reader, after_op, NULL);
}

int32_t nomi_i8_observe_plan(nomi_worker_t *w, const nomi_i8_plan_t *plan, int8_t *arena,
                             size_t arena_bytes, const nomi_i8_reader_t *reader,
                             void (*observe)(const int8_t *, size_t)) {
    if (!observe) return -1;
    return plan_locked(w, plan, arena, arena_bytes, reader, NULL, observe);
}

extern int32_t nomi_fp32_run_dispatched(nomi_worker_t *, const uint8_t *, size_t, float *,
                                        size_t, const nomi_fp32_hooks_t *);

int32_t nomi_fp32_run_dual(nomi_worker_t *w, const uint8_t *model, size_t bytes, float *arena,
                           size_t arena_floats, const nomi_fp32_hooks_t *hooks) {
    if (!w) return -1;
    xSemaphoreTake(w->lock, portMAX_DELAY);
    w->calls = 0;
    int32_t result = nomi_fp32_run_dispatched(w, model, bytes, arena, arena_floats, hooks);
    xSemaphoreGive(w->lock);
    return result;
}

#if CONFIG_NOMI_VIDEO
extern int32_t nomi_video_run_dispatched(nomi_worker_t *, nomi_video_windows_t *, uint64_t,
                                         float *, size_t, const nomi_fp32_hooks_t *);
int32_t nomi_video_run_dual(nomi_worker_t *w, nomi_video_windows_t *state, uint64_t start,
                            float *arena, size_t capacity, const nomi_fp32_hooks_t *hooks) {
    if (!w) return -1;
    xSemaphoreTake(w->lock, portMAX_DELAY);
    w->calls = 0;
    int32_t result = nomi_video_run_dispatched(w, state, start, arena, capacity, hooks);
    xSemaphoreGive(w->lock);
    return result;
}
#endif

extern int32_t nomi_lm_generate_dispatched(nomi_worker_t *, const nomi_lm_source_t *,
    const nomi_lm_buffers_t *, const nomi_generation_t *, const nomi_lm_batch_t *,
    uint32_t, const nomi_logit_tiles_t *);

int32_t nomi_lm_generate_dual(nomi_worker_t *w, const nomi_lm_source_t *source,
    const nomi_lm_buffers_t *buffers, const nomi_generation_t *request, const nomi_lm_batch_t *batch,
    uint32_t kv, const nomi_logit_tiles_t *tiles) {
    if (!w) return -1;
    xSemaphoreTake(w->lock, portMAX_DELAY);
    w->calls = 0;
    int32_t result = nomi_lm_generate_dispatched(w, source, buffers, request, batch, kv, tiles);
    xSemaphoreGive(w->lock);
    return result;
}

extern int32_t nomi_lm_generate_cached_dispatched(nomi_worker_t *, const nomi_lm_source_t *,
    const nomi_lm_buffers_t *, const nomi_generation_t *, const nomi_lm_batch_t *,
    uint32_t, const nomi_logit_tiles_t *, const nomi_lm_tail_t *);

int32_t nomi_lm_generate_cached_dual(nomi_worker_t *w, const nomi_lm_source_t *source,
    const nomi_lm_buffers_t *buffers, const nomi_generation_t *request, const nomi_lm_batch_t *batch,
    uint32_t kv, const nomi_logit_tiles_t *tiles, const nomi_lm_tail_t *tail) {
    if (!w) return -1;
    xSemaphoreTake(w->lock, portMAX_DELAY);
    w->calls = 0;
    int32_t result = nomi_lm_generate_cached_dispatched(w, source, buffers, request, batch, kv, tiles, tail);
    xSemaphoreGive(w->lock);
    return result;
}

extern int32_t nomi_lm_generate_mapped_dispatched(nomi_worker_t *, const uint8_t *, size_t,
    const nomi_lm_buffers_t *, const nomi_generation_t *, const nomi_lm_batch_t *,
    uint32_t, const nomi_logit_tiles_t *);

int32_t nomi_lm_generate_mapped_dual(nomi_worker_t *w, const uint8_t *model, size_t bytes,
    const nomi_lm_buffers_t *buffers, const nomi_generation_t *request, const nomi_lm_batch_t *batch,
    uint32_t kv, const nomi_logit_tiles_t *tiles) {
    if (!w) return -1;
    xSemaphoreTake(w->lock, portMAX_DELAY);
    w->calls = 0;
    int32_t result = nomi_lm_generate_mapped_dispatched(w, model, bytes, buffers, request, batch, kv, tiles);
    xSemaphoreGive(w->lock);
    return result;
}

void nomi_worker_stats(nomi_worker_t *w, uint32_t *jobs, uint32_t *free_stack_bytes) {
    if (!w) return;
    xSemaphoreTake(w->lock, portMAX_DELAY);
    if (jobs) *jobs = w->calls;
    if (free_stack_bytes) *free_stack_bytes = uxTaskGetStackHighWaterMark(w->task);
    xSemaphoreGive(w->lock);
}

void nomi_worker_destroy(nomi_worker_t *w) {
    if (!w) return;
    const band_t stop = {0};
    xQueueSend(w->queue, &stop, portMAX_DELAY);
    xSemaphoreTake(w->done, portMAX_DELAY);
    vQueueDelete(w->queue);
    vSemaphoreDelete(w->done);
    vSemaphoreDelete(w->lock);
    heap_caps_free(w);
}

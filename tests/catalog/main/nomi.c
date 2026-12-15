#include "nomi.h"
#include "profile.h"

static int64_t *ends;
static unsigned capacity, recorded;
static nomi_i8_plan_t *plan;

// Explicitly requested only. Yield between operators after both cores finish.
// Charge the delay to the whole frame and keep it out of kernel attribution.
enum { YIELD_US = 500000 };
static int64_t next_yield, delay_us;
static unsigned delays;
static uint32_t *waits;

static void allow_idle(void) {
    const int64_t now = esp_timer_get_time();
    if (now >= next_yield) {
        vTaskDelay(1);
        const int64_t resumed = esp_timer_get_time();
        next_yield = resumed + YIELD_US;
        delay_us += resumed - now;
        ++delays;
    }
}

static void after_op(void) {
    if (recorded < capacity) ends[recorded] = esp_timer_get_time() - delay_us;
    if (next_yield) {
        const int64_t before = delay_us;
        allow_idle();
        if (recorded < capacity) waits[recorded] = (uint32_t)(delay_us - before);
    }
    ++recorded;
}

#ifdef CONFIG_NOMI_DUAL_CORE
static unsigned probe_cores;

static void observe(const int8_t *data, size_t bytes) {
    char hex[65];
    hash_bytes(data, bytes, hex);
    ESP_LOGI("nomi", "probe cores=%u op=%u bytes=%u hash=%s", probe_cores, recorded, (unsigned)bytes, hex);
    ++recorded;
    if (next_yield) allow_idle();
    else if (recorded % 32 == 0) vTaskDelay(1);
}
#endif

static int32_t read_input(void *user, size_t offset, int8_t *dest, size_t count) {
    profile_t *p = user;
    if (offset > p->req.input_bytes || count > p->req.input_bytes - offset) return -1;
    memcpy(dest, (const uint8_t *)p->input + offset, count);
    return 0;
}

static bool sample(const uint8_t *model, size_t bytes, const nomi_i8_info_t *info,
                   int8_t *arena, profile_t *p, nomi_worker_t *worker, unsigned trial, bool trace) {
    const nomi_i8_reader_t reader = {p, read_input};
    recorded = 0;
    const bool yield = p && cooperative(p);
    void (*hook)(void) = trace ? after_op : yield ? allow_idle : NULL;
    delay_us = delays = 0;
    int err;
    const int64_t prepare = esp_timer_get_time();
    if (p && info->input_bytes) {
        memcpy(arena + info->input_offset, p->input, info->input_bytes);
    }
    const int64_t start = esp_timer_get_time();
    next_yield = yield ? start + YIELD_US : 0;
    if (plan) {
        const nomi_i8_reader_t *source = info->input_bytes ? NULL : &reader;
#ifdef CONFIG_NOMI_DUAL_CORE
        if (worker) err = nomi_i8_run_plan_dual(worker, plan, arena, info->arena_bytes, source, hook);
        else
#endif
        err = nomi_i8_run_plan(plan, arena, info->arena_bytes, source, hook);
    } else
#ifdef CONFIG_NOMI_DUAL_CORE
    if (worker) {
        err = info->input_bytes
            ? nomi_i8_run_dual(worker, model, bytes, arena, info->arena_bytes, hook)
            : nomi_i8_run_dual_from_reader(worker, model, bytes, arena, info->arena_bytes, &reader, hook);
    } else
#endif
    {
        err = info->input_bytes
            ? nomi_i8_run(model, bytes, arena, info->arena_bytes, hook)
            : nomi_i8_run_from_reader(model, bytes, arena, info->arena_bytes, &reader, hook);
    }
    const int64_t elapsed = esp_timer_get_time() - start;
    if (err || (trace && recorded != capacity)) {
#ifdef CONFIG_NOMI_DUAL_CORE
        // A clean sample has no op timestamps. On a failed stateless request only,
        // replay the original input and hash each completed destination.
        // Never accept the replay in place of the failed measurement.
        if (!trace && p && p->req.check_ops && p->req.chunks == 1) {
            memset(arena, 0, info->arena_bytes);
            probe_cores = worker ? 2 : 1;
            ESP_LOGI("nomi", "diagnostic replay cores=%u initial_error=%d", probe_cores, err);
            const int retry = plan
                ? nomi_i8_observe_plan(worker, plan, arena, info->arena_bytes, &reader, observe)
                : nomi_i8_observe(worker, model, bytes, arena, info->arena_bytes, &reader, observe);
            ESP_LOGE("nomi", "inference failed (%d), replay=%d completed=%u/%u", err, retry, recorded, capacity);
            return false;
        }
#endif
        if (trace) ESP_LOGE("nomi", "inference failed (%d), recorded %u/%u ops", err, recorded, capacity);
        else ESP_LOGE("nomi", "inference failed (%d), uninstrumented sample", err);
        return false;
    }
    mbedtls_sha256_context ctx;
    mbedtls_sha256_init(&ctx);
    ESP_ERROR_CHECK(mbedtls_sha256_starts(&ctx, 0));
    size_t total = 0;
    for (uint32_t i = 0; i < info->outputs; ++i) {
        uint32_t offset, count;
        int32_t exponent;
        if (nomi_i8_output(model, bytes, i, &offset, &count, &exponent)) {
            ESP_LOGE("nomi", "invalid output %u", (unsigned)i);
            mbedtls_sha256_free(&ctx);
            return false;
        }
        ESP_ERROR_CHECK(mbedtls_sha256_update(&ctx, (uint8_t *)arena + offset, count));
        total += count;
    }
    if (!p) {
        print_digest(&ctx, total);
        return true;
    }
    uint32_t jobs = 0, stack = 0;
#ifdef CONFIG_NOMI_DUAL_CORE
    if (worker) nomi_worker_stats(worker, &jobs, &stack);
#endif
    log_frame(worker ? 2 : 1, trial, trace ? "ops" : trial < p->req.chunks ? "warmup" : "clean",
              elapsed, info->input_bytes ? start - prepare : 0, jobs, stack, &ctx, total);
    if (yield) ESP_LOGI("nomi", "delays count=%u us=%" PRId64, delays, delay_us);
    if (trace) {
        int64_t prev = start;
        for (unsigned i = 0; i < recorded; ++i) {
            if (yield) ESP_LOGI("nomi", "op=%u us=%" PRId64 " delay_us=%u", i, ends[i] - prev, (unsigned)waits[i]);
            else ESP_LOGI("nomi", "op=%u us=%" PRId64, i, ends[i] - prev);
            prev = ends[i];
        }
    }
    return true;
}

static bool profile(const uint8_t *model, size_t bytes, const nomi_i8_info_t *info,
                    int8_t *arena, profile_t *p) {
    uint32_t count;
    const unsigned chunks = p->req.chunks;
    if (bytes != p->req.model_bytes || nomi_i8_input_bytes(model, bytes, &count) ||
        count != p->req.input_bytes || nomi_i8_is_stateful(model, bytes) != (chunks > 1)) {
        ESP_LOGE("nomi", "profile model/input length mismatch");
        return false;
    }
    capacity = p->req.ops;
    ends = heap_caps_malloc(capacity * sizeof(*ends), MALLOC_CAP_8BIT);
    if (cooperative(p)) waits = heap_caps_malloc(capacity * sizeof(*waits), MALLOC_CAP_8BIT);
    if (!ends || (cooperative(p) && !waits)) {
        ESP_LOGE("nomi", "cannot allocate timestamps for %u ops", capacity);
        return false;
    }
    log_profile(p, "nomi", model, info->arena_bytes, info->input_bytes ? "resident" : "stream");
    if (cooperative(p)) ESP_LOGI("nomi", "cooperative interval_us=%d", YIELD_US);
    if (!memcmp(p->req.magic, "NPP1", 4)) {
        size_t plan_bytes;
        const int64_t start = esp_timer_get_time();
        if (nomi_i8_plan_size(model, bytes, &plan_bytes) ||
            !(plan = heap_caps_aligned_alloc(16, plan_bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT)) ||
            nomi_i8_plan_init(model, bytes, plan, plan_bytes)) {
            ESP_LOGE("nomi", "cannot prepare decoded plan");
            return false;
        }
        const int64_t setup_us = esp_timer_get_time() - start;
        ESP_LOGI("nomi", "prepared bytes=%u setup_us=%" PRId64 " memory=psram", (unsigned)plan_bytes, setup_us);
    }
    for (unsigned cores = 1; cores <= 2; ++cores) {
        if (!(p->req.cores & cores)) continue;
        nomi_worker_t *worker = NULL;
        if (cores == 2) {
#ifdef CONFIG_NOMI_DUAL_CORE
            worker = nomi_worker_create();
#endif
            if (!worker) {
                ESP_LOGE("nomi", "cannot create second core worker, check CONFIG_NOMI_DUAL_CORE");
                return false;
            }
        }
        // Keep UART, digests, and instrumented frames out of the clean series.
        bool ok = true;
        profile_t step = *p;
        for (unsigned i = 0; ok && i <= 2 * p->req.rounds; ++i) {
            bool trace = i > p->req.rounds;
            const unsigned trial = trace ? i - p->req.rounds : i;
            if (chunks > 1) ok = nomi_i8_reset_state(model, bytes, arena, info->arena_bytes) == 0;
            for (unsigned j = 0; ok && j < chunks; ++j) {
                vTaskDelay(1);
                step.input = (const uint8_t *)p->input + j * count;
                ok = sample(model, bytes, info, arena, &step, worker, trial * chunks + j, trace);
            }
        }
        if (ok && p->req.check_ops) {
#ifdef CONFIG_NOMI_DUAL_CORE
            // Let the idle tasks run between the last timed sample and the
            // diagnostic replay, just as between two complete samples.
            vTaskDelay(1);
            const nomi_i8_reader_t reader = {&step, read_input};
            memset(arena, 0, info->arena_bytes);
            probe_cores = cores;
            recorded = 0;
            for (unsigned j = 0; ok && j < chunks; ++j) {
                step.input = (const uint8_t *)p->input + j * count;
                int err = plan
                    ? nomi_i8_observe_plan(worker, plan, arena, info->arena_bytes, &reader, observe)
                    : nomi_i8_observe(worker, model, bytes, arena, info->arena_bytes, &reader, observe);
                ok = !err && recorded == capacity * (j + 1);
                if (!ok) ESP_LOGE("nomi", "probe failed (%d), recorded %u/%u ops", err, recorded, capacity * (j + 1));
            }
#else
            ESP_LOGE("nomi", "operator replay requires CONFIG_NOMI_DUAL_CORE");
            ok = false;
#endif
        }
#ifdef CONFIG_NOMI_DUAL_CORE
        if (worker) nomi_worker_destroy(worker);
#endif
        if (!ok) return false;
    }
    return true;
}

// The host writes the pack length followed by the aligned pack.
void app_main(void) {
    const esp_partition_t *part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA,
                                                            ESP_PARTITION_SUBTYPE_ANY, "model");
    uint32_t bytes;
    const void *mapped;
    esp_partition_mmap_handle_t handle;
    if (!part || esp_partition_read(part, 0, &bytes, sizeof(bytes)) != ESP_OK ||
        bytes > part->size - 16 || esp_partition_mmap(part, 16, bytes, ESP_PARTITION_MMAP_DATA,
                                                       &mapped, &handle) != ESP_OK) {
        ESP_LOGE("nomi", "invalid model partition");
        return;
    }
    nomi_i8_info_t info;
    if (nomi_i8_info(mapped, bytes, &info) != 0) {
        ESP_LOGE("nomi", "invalid pack");
        esp_partition_munmap(handle);
        return;
    }
    int8_t *arena = heap_caps_aligned_calloc(16, 1, info.arena_bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!arena) {
        ESP_LOGE("nomi", "cannot allocate %u arena bytes", (unsigned)info.arena_bytes);
        esp_partition_munmap(handle);
        return;
    }
    profile_t p;
    int mode = open_profile(&p, true);
    uint32_t width;
    if (mode < 0) {
        ESP_LOGE("nomi", "invalid profile request");
    } else if (mode) {
        if (profile(mapped, bytes, &info, arena, &p)) ESP_LOGI("nomi", "profile done");
        heap_caps_free(plan);
        free(ends);
        free(waits);
        esp_partition_munmap(p.handle);
    } else if (!info.input_bytes || nomi_quant_element_bytes(mapped, bytes, -1, &width)) {
        ESP_LOGE("nomi", "invalid resident input");
    } else {
        int8_t *input = arena + info.input_offset;
        for (size_t i = 0; i < info.input_bytes / width; ++i) input[width * i] = (i * 37) % 65;
        vTaskPrioritySet(NULL, tskIDLE_PRIORITY);
        sample(mapped, bytes, &info, arena, NULL, NULL, 0, false);
    }
    heap_caps_free(arena);
    esp_partition_munmap(handle);
}

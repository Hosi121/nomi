#pragma once
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t arena_floats, input_offset, input_floats, outputs;
} nomi_model_info_t;

// Model starts at a four-byte boundary and stays readable throughout each call.
// All spans are measured in float elements relative to the start of the arena.
// Return 0 on success, -1 for invalid pointers, -2 for invalid model data,
// -3 for insufficient arena capacity, or -4 for other shape/operation errors.
int32_t nomi_model_info(const uint8_t *model, size_t bytes, nomi_model_info_t *info);
int32_t nomi_output_span(const uint8_t *model, size_t bytes, uint32_t index,
                         uint32_t *offset, uint32_t *count);
// Supply an initialized arena with exclusive access, separate from the model bytes.
int32_t nomi_run(const uint8_t *model, size_t bytes, float *arena, size_t arena_floats);

int32_t nomi_run_with_yield(const uint8_t *model, size_t bytes, float *arena,
                            size_t arena_floats, void (*after_op)(void));
/* Optional checkpoints inside expensive FP32 operators. Both hooks execute on the inference task. */
int32_t nomi_run_with_callbacks(const uint8_t *model, size_t bytes, float *arena, size_t arena_floats,
                                void (*after_op)(void), void (*checkpoint)(void));

// compile-stream plans report input_floats == 0. Fill count FP32 values from
// the flat input element offset. Image plans can reread CHW halo rows. Video
// plans read each CTHW channel plane once, in frame then channel order.
// Return zero on success. A resident plan requests its full input once.
typedef int32_t (*nomi_read_f32_t)(void *user, size_t offset, float *dest, size_t count);
int32_t nomi_run_from_reader(const uint8_t *model, size_t bytes, float *arena, size_t arena_floats,
                             void *user, nomi_read_f32_t read, void (*after_op)(void), void (*checkpoint)(void));

// Quantized spans are measured in bytes. Scales are 2^exponent.
// INT16 elements use two little-endian bytes in the same arena.
typedef struct {
    uint32_t arena_bytes, input_offset, input_bytes;
    int32_t input_exponent;
    uint32_t outputs;
} nomi_i8_info_t;
int32_t nomi_i8_info(const uint8_t *model, size_t bytes, nomi_i8_info_t *info);
// 1 if runs retain history, 0 for independent inputs, negative on error.
// Give each sequence a separate zeroed arena and replace only its input
// between calls. Reset on a gap or run failure before processing new data.
int32_t nomi_i8_is_stateful(const uint8_t *model, size_t bytes);
int32_t nomi_i8_reset_state(const uint8_t *model, size_t bytes, int8_t *arena, size_t arena_bytes);
// Pass -1 for the input or a zero-based output index. Width is 1 (INT8) or 2 (INT16).
int32_t nomi_quant_element_bytes(const uint8_t *model, size_t bytes, int32_t index, uint32_t *width);
int32_t nomi_i8_output(const uint8_t *model, size_t bytes, uint32_t index,
                       uint32_t *offset, uint32_t *count, int32_t *exponent);
int32_t nomi_i8_run(const uint8_t *model, size_t bytes, int8_t *arena,
                    size_t arena_bytes, void (*after_op)(void));

// A streamed input has input_bytes == 0 in nomi_i8_info. Query its logical
// length here. compile-espdl-stream requests NHWC image bytes once, in order.
// compile-espdl-stream-budget may seek backwards and reread rows. Keep the
// same image available to the reader for the entire inference.
int32_t nomi_i8_input_bytes(const uint8_t *model, size_t bytes, uint32_t *count);
typedef struct {
    void *user;
    int32_t (*read)(void *user, size_t offset, int8_t *dest, size_t count);
} nomi_i8_reader_t;
int32_t nomi_i8_run_from_reader(const uint8_t *model, size_t bytes, int8_t *arena,
                                size_t arena_bytes, const nomi_i8_reader_t *reader, void (*after_op)(void));

// Optional reusable decoded plan. Query the size and allocate that many
// 16-byte-aligned bytes (PSRAM is fine). Keep both the mapped model and the
// initialized storage immutable and at the same addresses until the last run
// returns. Only a successful init yields a plan. No destructor is needed.
// Each simultaneous run or independent stream needs its own initialized
// arena. Pass a null reader for resident input already in the arena.
typedef struct nomi_i8_plan nomi_i8_plan_t;
int32_t nomi_i8_plan_size(const uint8_t *model, size_t bytes, size_t *plan_bytes);
int32_t nomi_i8_plan_init(const uint8_t *model, size_t bytes, nomi_i8_plan_t *plan, size_t plan_bytes);
int32_t nomi_i8_run_plan(const nomi_i8_plan_t *plan, int8_t *arena, size_t arena_bytes,
                         const nomi_i8_reader_t *reader, void (*after_op)(void));

// CONFIG_NOMI_DUAL_CORE. Create on the inference task; the persistent worker
// is pinned to the opposite core and reserves a 4096-byte stack. Independent
// callers can share a worker. Inference callbacks run on the caller. Do not
// reenter the same worker. Destroy only after all uses have returned.
typedef struct nomi_worker nomi_worker_t;
nomi_worker_t *nomi_worker_create(void);
// Run two independent jobs, one on the caller and one on the worker. Both
// calls finish before returning. The worker callback shares the 4096-byte
// stack used by inference. No callback may acquire this worker recursively.
// Returns -1 for a missing worker or function, otherwise zero.
int32_t nomi_worker_pair(nomi_worker_t *worker, void (*run)(void *), void *local, void *remote);
// Diagnostic replay with a fresh reader. Pass NULL worker for serial execution.
// observe borrows each operator's output only during the callback. Do not
// modify or retain it. Clear the arena first for repeatable partial writes.
int32_t nomi_i8_observe(nomi_worker_t *worker, const uint8_t *model, size_t bytes,
                        int8_t *arena, size_t arena_bytes, const nomi_i8_reader_t *reader,
                        void (*observe)(const int8_t *, size_t));
int32_t nomi_i8_run_dual(nomi_worker_t *worker, const uint8_t *model, size_t bytes,
                         int8_t *arena, size_t arena_bytes, void (*after_op)(void));
int32_t nomi_i8_run_dual_from_reader(nomi_worker_t *worker, const uint8_t *model, size_t bytes,
                                    int8_t *arena, size_t arena_bytes, const nomi_i8_reader_t *reader,
                                    void (*after_op)(void));
int32_t nomi_i8_run_plan_dual(nomi_worker_t *worker, const nomi_i8_plan_t *plan,
                             int8_t *arena, size_t arena_bytes, const nomi_i8_reader_t *reader,
                             void (*after_op)(void));
// Same replay and callback contract as nomi_i8_observe.
int32_t nomi_i8_observe_plan(nomi_worker_t *worker, const nomi_i8_plan_t *plan,
                             int8_t *arena, size_t arena_bytes, const nomi_i8_reader_t *reader,
                             void (*observe)(const int8_t *, size_t));
// A null reader uses the resident CHW input. All hooks execute on the caller.
typedef struct {
    void *user;
    int32_t (*read)(void *, size_t, float *, size_t);
    void (*after_op)(void);
    void (*checkpoint)(void);
} nomi_fp32_hooks_t;
int32_t nomi_fp32_run_dual(nomi_worker_t *worker, const uint8_t *model, size_t bytes,
                           float *arena, size_t arena_floats, const nomi_fp32_hooks_t *hooks);
void nomi_worker_stats(nomi_worker_t *worker, uint32_t *jobs, uint32_t *free_stack_bytes);
void nomi_worker_destroy(nomi_worker_t *worker);

// CONFIG_NOMI_VIDEO, compile-stream FP32 clip starting with the fused video stem.
// Align state to eight bytes (e.g. heap_caps_aligned_calloc) and initialize cache floats.
// Keep the model read-only and the cache exclusive until the state is discarded.
// Keep one owner of the state and call it exclusively. After a failed init,
// initialize successfully before use. Reset on a new video or preprocessing change.
// Readers receive relative CTHW offsets in frame order and can skip cache hits.
typedef struct nomi_video_windows nomi_video_windows_t;
int32_t nomi_video_sizes(const uint8_t *model, size_t bytes, size_t frames,
                         size_t *state_bytes, size_t *cache_floats);
int32_t nomi_video_init(nomi_video_windows_t *state, size_t state_bytes, const uint8_t *model,
                        size_t bytes, size_t frames, float *cache, size_t cache_floats);
void nomi_video_reset(nomi_video_windows_t *state);
int32_t nomi_video_run(nomi_video_windows_t *state, uint64_t first_frame, float *arena,
                       size_t arena_floats, const nomi_fp32_hooks_t *hooks);
int32_t nomi_video_run_dual(nomi_worker_t *worker, nomi_video_windows_t *state, uint64_t first_frame,
                            float *arena, size_t arena_floats, const nomi_fp32_hooks_t *hooks);

// Greedy generation for external NOMILM01 files and mapped llama2.c v0 models.
typedef struct {
    uint64_t file_bytes;
    uint32_t arena_floats, kv_floats, vocab;
} nomi_lm_info_t;
typedef struct {
    uint64_t file_bytes;
    void *user;
    int32_t (*read_at)(void *user, uint64_t offset, uint8_t *dest, size_t bytes);
} nomi_lm_source_t;
// tail contains the last tail_bytes of this file. dest must not overlap it.
int32_t nomi_lm_read_cached_tail(const nomi_lm_source_t *source, const uint8_t *tail,
                                 size_t tail_bytes, uint64_t offset, uint8_t *dest, size_t bytes);
typedef struct {
    float *arena;
    size_t arena_floats;
    uint8_t *io;
    size_t io_bytes;
} nomi_lm_buffers_t;
typedef struct {
    const uint32_t *prompt;
    size_t prompt_tokens, new_tokens;
    void *user;
    // Logits are borrowed for this call only. Return nonzero to stop generation.
    int32_t (*emit)(void *user, uint32_t token, const float *logits, size_t vocab);
} nomi_generation_t;
int32_t nomi_lm_info(const uint8_t header[64], uint32_t context, nomi_lm_info_t *info);
int32_t nomi_lm_generate(const nomi_lm_source_t *source, const nomi_lm_buffers_t *buffers,
                         const nomi_generation_t *request);
typedef struct {
    size_t tokens;
    float *scratch;
    size_t scratch_floats;
} nomi_lm_batch_t;
enum { NOMI_KV_F32 = 0, NOMI_KV_BF16 = 1 };
// arena_floats and kv_floats report storage in 4-byte words for either cache mode.
int32_t nomi_lm_info_kv(const uint8_t header[64], uint32_t context, nomi_lm_info_t *info, uint32_t kv);
int32_t nomi_lm_generate_with_kv(const nomi_lm_source_t *source, const nomi_lm_buffers_t *buffers,
                                 const nomi_generation_t *request, const nomi_lm_batch_t *batch, uint32_t kv);
// Directly read a mapped NOMILM01 checkpoint; buffers.io can be null.
int32_t nomi_lm_generate_mapped(const uint8_t *model, size_t bytes, const nomi_lm_buffers_t *buffers,
                                const nomi_generation_t *request, const nomi_lm_batch_t *batch, uint32_t kv);
// Tiled generation visits every logit in ID order and delivers the winning ID
// to emit with logits=NULL and vocab=0. A nonzero visit return aborts generation.
typedef struct {
    size_t rows;
    int32_t (*visit)(void *user, size_t first, const float *logits, size_t count);
} nomi_logit_tiles_t;
int32_t nomi_lm_info_tiled(const uint8_t header[64], uint32_t context, nomi_lm_info_t *info,
                           uint32_t kv, size_t rows);
int32_t nomi_lm_generate_tiled(const nomi_lm_source_t *source, const nomi_lm_buffers_t *buffers,
                               const nomi_generation_t *request, const nomi_lm_batch_t *batch,
                               uint32_t kv, const nomi_logit_tiles_t *tiles);
// CONFIG_NOMI_DUAL_CORE. Read the next weight tile while the worker computes
// the previous one. The I/O buffer holds both tiles. All read and output
// callbacks remain on the caller and must not reenter the same worker.
int32_t nomi_lm_generate_dual(nomi_worker_t *worker, const nomi_lm_source_t *source,
                              const nomi_lm_buffers_t *buffers, const nomi_generation_t *request,
                              const nomi_lm_batch_t *batch, uint32_t kv, const nomi_logit_tiles_t *tiles);
// Optional read-only copy of the last bytes of source. Both cores may read it
// until generation returns. It must match read_at and be disjoint from writable
// buffers. The optional progress callback runs on the caller with source->user
// and the number of bytes consumed directly since the last notification.
typedef struct {
    const uint8_t *data;
    size_t bytes;
    void (*progress)(void *user, size_t bytes);
} nomi_lm_tail_t;
int32_t nomi_lm_generate_cached_dual(nomi_worker_t *worker, const nomi_lm_source_t *source,
    const nomi_lm_buffers_t *buffers, const nomi_generation_t *request, const nomi_lm_batch_t *batch,
    uint32_t kv, const nomi_logit_tiles_t *tiles, const nomi_lm_tail_t *tail);
int32_t nomi_lm_generate_mapped_tiled(const uint8_t *model, size_t bytes, const nomi_lm_buffers_t *buffers,
                                      const nomi_generation_t *request, const nomi_lm_batch_t *batch,
                                      uint32_t kv, const nomi_logit_tiles_t *tiles);
// Schedule mapped weight rows on both cores. Token and tile callbacks run on the caller.
int32_t nomi_lm_generate_mapped_dual(nomi_worker_t *worker, const uint8_t *model, size_t bytes,
                                     const nomi_lm_buffers_t *buffers, const nomi_generation_t *request,
                                     const nomi_lm_batch_t *batch, uint32_t kv, const nomi_logit_tiles_t *tiles);
int32_t nomi_lm_prefill_space(const uint8_t header[64], uint32_t tokens, uint32_t *scratch_floats);
int32_t nomi_lm_generate_batched(const nomi_lm_source_t *source, const nomi_lm_buffers_t *buffers,
                                 const nomi_generation_t *request, const nomi_lm_batch_t *batch);
// Both ID and scratch arrays have capacity elements. text_len is a byte count.
int32_t nomi_bpe_encode(const uint8_t *model, size_t model_bytes, const uint8_t *text,
                        size_t text_len, uint32_t *ids, uint16_t *scratch,
                        size_t capacity, size_t *written);
// Unified encoder. Qwen2 uses u32 merge IDs and caller-owned NFC workspace.
// Checked buffer capacities are in u32 elements.
int32_t nomi_text_encode(const uint8_t *mapping, size_t bytes, const uint8_t *text, size_t text_bytes,
                         uint32_t *ids, size_t capacity, uint32_t *work, size_t work_words, size_t *written);
// Decoded pieces are raw bytes. Concatenate them before interpreting as UTF-8.
int32_t nomi_bpe_read_piece(const nomi_lm_source_t *source, uint32_t token,
                            uint8_t *dest, size_t capacity, size_t *written);
// Emit raw bytes in order. Return 0 for a piece, 1 for EOS (no bytes written),
// or a negative error. The writer borrows each slice and returns zero on success.
int32_t nomi_bpe_stream_piece(const nomi_lm_source_t *source, uint32_t token, void *user,
                              int32_t (*write)(void *user, const uint8_t *bytes, size_t count));
int32_t nomi_v0_info(const uint8_t *model, size_t bytes, uint32_t context, nomi_lm_info_t *info);
int32_t nomi_v0_generate(const uint8_t *model, size_t bytes, const nomi_lm_buffers_t *buffers,
                         const nomi_generation_t *request);

#ifdef __cplusplus
}
#endif

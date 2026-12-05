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

#ifdef __cplusplus
}
#endif

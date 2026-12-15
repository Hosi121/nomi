// Host ABI check. Pass any valid nonempty q8 pack with at least one operator.
#include "nomi.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned completed;
static void tick(void) { ++completed; }

static int32_t fill(void *user, size_t offset, int8_t *dest, size_t count) {
    for (size_t i = 0; i < count; ++i)
        dest[i] = (int8_t)(*(unsigned *)user + 13 * (i + offset));
    return 0;
}

int main(int argc, char **argv) {
    assert(argc == 2);
    FILE *file = fopen(argv[1], "rb");
    assert(file && !fseek(file, 0, SEEK_END));
    long len = ftell(file);
    assert(len > 0);
    rewind(file);
    size_t bytes = (size_t)len;
    uint8_t *pack = aligned_alloc(16, (bytes + 15) & ~(size_t)15);
    assert(pack && fread(pack, 1, bytes, file) == bytes);
    fclose(file);

    size_t needed;
    nomi_i8_info_t info;
    assert(!nomi_i8_info(pack, bytes, &info));
    assert(nomi_i8_plan_size(pack, bytes, NULL) == -1);
    assert(!nomi_i8_plan_size(pack, bytes, &needed) && needed);
    uint8_t *storage = aligned_alloc(16, (needed + 16) & ~(size_t)15);
    assert(storage);
    nomi_i8_plan_t *plan = (nomi_i8_plan_t *)storage;
    assert(nomi_i8_plan_init(pack, bytes, (nomi_i8_plan_t *)(storage + 1), needed) == -1);
    assert(nomi_i8_plan_init(pack, bytes, plan, needed - 1) == -3);
    storage[needed] = 42;
    assert(!nomi_i8_plan_init(pack, bytes, plan, needed));
    assert(storage[needed] == 42);

    int8_t *a = calloc(info.arena_bytes, 1), *b = calloc(info.arena_bytes, 1);
    assert(a && b);
    unsigned seed = 0;
    const nomi_i8_reader_t reader = {&seed, fill};
    assert(nomi_i8_run_plan(NULL, b, info.arena_bytes, &reader, NULL) == -1);
    for (seed = 0; seed < 4; ++seed) {
        completed = 0;
        assert(!nomi_i8_run_from_reader(pack, bytes, a, info.arena_bytes, &reader, tick));
        unsigned count = completed;
        completed = 0;
        if (info.input_bytes && seed % 2) {
            fill(&seed, 0, b + info.input_offset, info.input_bytes);
            assert(!nomi_i8_run_plan(plan, b, info.arena_bytes, NULL, tick));
        } else {
            assert(!nomi_i8_run_plan(plan, b, info.arena_bytes, &reader, tick));
        }
        assert(completed && completed == count && !memcmp(a, b, info.arena_bytes));
    }
    free(b);
    free(a);
    free(storage);
    free(pack);
}

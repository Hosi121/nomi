// Host check of the same reader compiled into the SDMMC example.
// Sparse parts exercise the 4-GiB boundary without storing the model bytes.
#define _POSIX_C_SOURCE 200809L
#include "model_file.h"
#include <assert.h>
#include <stdlib.h>
#include <unistd.h>

int main(void) {
    const long part = 1L << 30;
    char dir[] = "/tmp/nomi-sd-test-XXXXXX";
    assert(mkdtemp(dir));
    char path[96];
    for (unsigned i = 0; i < 5; ++i) {
        snprintf(path, sizeof(path), "%s/MODEL.%03u", dir, i);
        FILE *file = fopen(path, "wb");
        assert(file);
        assert(fputc(10 + i, file) != EOF);
        if (i < 4) {
            assert(fseek(file, part - 1, SEEK_SET) == 0);
            assert(fputc(20 + i, file) != EOF);
        }
        assert(fclose(file) == 0);
    }
    struct model_file input;
    assert(model_file_open(&input, dir));
    assert(input.size == (UINT64_C(1) << 32) + 1);
    uint8_t pair[2];
    assert(model_file_read(&input, (UINT64_C(1) << 32) - 1, pair, 2));
    assert(pair[0] == 23 && pair[1] == 14);
    assert(model_file_read(&input, (uint64_t)part - 1, pair, 2));
    assert(pair[0] == 20 && pair[1] == 11);
    assert(!model_file_read(&input, input.size, pair, 1));
    assert(model_file_read(&input, input.size, pair, 0));
    assert(fclose(input.file) == 0);
    for (unsigned i = 0; i < 5; ++i) {
        snprintf(path, sizeof(path), "%s/MODEL.%03u", dir, i);
        assert(unlink(path) == 0);
    }
    assert(rmdir(dir) == 0);
}

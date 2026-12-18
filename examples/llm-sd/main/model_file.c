#include "model_file.h"
#include <errno.h>
#include <limits.h>
#include <sys/stat.h>
#ifdef ESP_PLATFORM
#include "sdkconfig.h"
#endif

static bool make_path(char *path, size_t capacity, const char *directory, int part) {
    int n = part < 0 ? snprintf(path, capacity, "%s/MODEL.LM", directory)
                     : snprintf(path, capacity, "%s/MODEL.%03d", directory, part);
    return n >= 0 && (size_t)n < capacity;
}

static FILE *open_weights(const char *path) {
    FILE *file = fopen(path, "rb");
    // The projection reader uses two 4 KiB tiles. P4 benefits from a
    // full tile in stdio. On S3 multi-sector buffering slows down reads.
#ifdef CONFIG_IDF_TARGET_ESP32P4
    const size_t buffer = 4096;
#else
    const size_t buffer = 512;
#endif
    if (file) (void)setvbuf(file, NULL, _IOFBF, buffer);
    return file;
}

bool model_file_open(struct model_file *s, const char *directory) {
    char path[128];
    struct stat statbuf;
    *s = (struct model_file){ .directory = directory };
    if (!make_path(path, sizeof(path), directory, -1)) return false;
    if (!stat(path, &statbuf)) {
        if (statbuf.st_size <= 0) return false;
        s->size = (uint64_t)statbuf.st_size;
        s->file = open_weights(path);
        return s->file != NULL;
    }
    if (errno != ENOENT) return false;

    for (int i = 0; i < 1000; ++i) {
        if (!make_path(path, sizeof(path), directory, i)) return false;
        if (stat(path, &statbuf)) {
            if (errno != ENOENT || !i) return false;
            break;
        }
        if (statbuf.st_size <= 0 || (uint64_t)statbuf.st_size > (1U << 30)) return false;
        if (!i) s->part_size = (uint32_t)statbuf.st_size;
        if (s->size != (uint64_t)i * s->part_size || (uint64_t)statbuf.st_size > s->part_size) return false;
        s->size += (uint64_t)statbuf.st_size;
    }
    // The first read opens its part. Only one model file descriptor is needed.
    return s->size > 0;
}

bool model_file_read(struct model_file *s, uint64_t offset, uint8_t *dest, size_t bytes) {
    if (offset > s->size || bytes > s->size - offset) return false;
    while (bytes) {
        uint64_t local = offset;
        size_t n = bytes;
        if (s->part_size) {
            unsigned index = (unsigned)(offset / s->part_size);
            local = offset % s->part_size;
            if (!s->file || index != s->current) {
                char path[128];
                if (!make_path(path, sizeof(path), s->directory, (int)index)) return false;
                if (s->file) fclose(s->file);
                s->file = open_weights(path);
                if (!s->file) return false;
                s->current = index;
                s->local_pos = 0;
            }
            uint32_t available = s->part_size - (uint32_t)local;
            if (n > available) n = available;
        }
        if (!s->file || (s->local_pos != local && (local > LONG_MAX || fseek(s->file, (long)local, SEEK_SET)))) return false;
        size_t got = fread(dest, 1, n, s->file);
        s->local_pos = local + got;
        if (got != n) return false;
        bytes -= n;
        offset += n;
        dest += n;
    }
    return true;
}

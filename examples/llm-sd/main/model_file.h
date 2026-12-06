#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

// Paths for segmented models are relative to the mounted SD directory.
struct model_file {
    FILE *file;
    const char *directory;
    uint64_t size, local_pos;
    uint32_t part_size;
    unsigned current;
};

bool model_file_open(struct model_file *s, const char *directory);
bool model_file_read(struct model_file *s, uint64_t offset, uint8_t *dest, size_t bytes);

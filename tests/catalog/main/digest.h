#pragma once
#include "esp_log.h"
#include "mbedtls/sha256.h"
#include <stdio.h>

static inline void print_digest(mbedtls_sha256_context *ctx, size_t bytes) {
    unsigned char digest[32];
    char hex[65];
    mbedtls_sha256_finish(ctx, digest);
    mbedtls_sha256_free(ctx);
    for (size_t i = 0; i < sizeof(digest); ++i) snprintf(hex + 2*i, 3, "%02x", digest[i]);
    ESP_LOGI("nomi", "catalog bytes=%u hash=%s", (unsigned)bytes, hex);
}

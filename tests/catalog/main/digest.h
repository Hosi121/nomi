#pragma once
#include "esp_err.h"
#include "esp_log.h"
#include "mbedtls/sha256.h"
#include <stdio.h>

static inline void finish_digest(mbedtls_sha256_context *ctx, char hex[65]) {
    unsigned char digest[32];
    ESP_ERROR_CHECK(mbedtls_sha256_finish(ctx, digest));
    mbedtls_sha256_free(ctx);
    for (size_t i = 0; i < sizeof(digest); ++i) snprintf(hex + 2*i, 3, "%02x", digest[i]);
}

static inline void hash_bytes(const void *data, size_t bytes, char hex[65]) {
    mbedtls_sha256_context ctx;
    mbedtls_sha256_init(&ctx);
    ESP_ERROR_CHECK(mbedtls_sha256_starts(&ctx, 0));
    ESP_ERROR_CHECK(mbedtls_sha256_update(&ctx, (const uint8_t *)data, bytes));
    finish_digest(&ctx, hex);
}

static inline void print_digest(mbedtls_sha256_context *ctx, size_t bytes) {
    char hex[65];
    finish_digest(ctx, hex);
    ESP_LOGI("nomi", "catalog bytes=%u hash=%s", (unsigned)bytes, hex);
}

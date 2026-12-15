#include "dl_model_base.hpp"
#include "profile.h"
#include <algorithm>
#ifdef CONFIG_IDF_TARGET_ESP32P4
#include "register.hpp"
#endif

static bool profile_source(profile_t *p) {
    const auto *part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY, "model");
    const void *model;
    esp_partition_mmap_handle_t handle;
    if (!part || p->req.model_bytes > part->size ||
        esp_partition_mmap(part, 0, p->req.model_bytes, ESP_PARTITION_MMAP_DATA, &model, &handle) != ESP_OK)
        return false;
    log_profile(p, "espdl", model, 0, "resident");
    esp_partition_munmap(handle);
    return true;
}

// The built-in get_module_info() always dispatches in single-core mode.
// With one stage per module, run(count, i, mode) calls the same forward()
// as the normal plan. Keep profiling, hashing and UART out of clean samples.
static bool probe_modules(dl::Model &model, const std::vector<std::string> &nodes,
                          dl::runtime_mode_t runtime, unsigned cores, unsigned base) {
    auto *graph = model.get_fbs_model();
    graph->load_map();
    for (size_t i = 0; i < nodes.size(); ++i) {
        model.run(nodes.size(), i, runtime);
        std::vector<std::string> inputs, outputs;
        if (graph->get_operation_inputs_and_outputs(nodes[i], inputs, outputs) != ESP_OK || outputs.empty())
            return false;
        mbedtls_sha256_context ctx;
        mbedtls_sha256_init(&ctx);
        ESP_ERROR_CHECK(mbedtls_sha256_starts(&ctx, 0));
        size_t bytes = 0;
        for (const auto &name : outputs) {
            auto *tensor = model.get_intermediate(name);
            if (!tensor) return false;
            size_t count = tensor->get_size() * dl::dtype_sizeof(tensor->dtype);
            ESP_ERROR_CHECK(mbedtls_sha256_update(&ctx, tensor->get_element_ptr<uint8_t>(), count));
            bytes += count;
        }
        char hex[65];
        finish_digest(&ctx, hex);
        ESP_LOGI("nomi", "probe cores=%u op=%u bytes=%u hash=%s", cores, base + (unsigned)i, (unsigned)bytes, hex);
    }
    graph->clear_map();
    return true;
}

extern "C" void app_main() {
#ifdef CONFIG_IDF_TARGET_ESP32P4
    ltdetrv2::register_private_ops();
#endif
    dl::Model model("model", fbs::MODEL_LOCATION_IN_FLASH_PARTITION, 0,
                    dl::MEMORY_MANAGER_GREEDY, nullptr, false);
    if (!model.is_built() || model.get_inputs().size() != 1) {
        ESP_LOGE("nomi", "cannot build single-input model");
        return;
    }
    auto *input = model.get_inputs().begin()->second;
    if (input->dtype != dl::DATA_TYPE_INT8 && input->dtype != dl::DATA_TYPE_INT16) {
        ESP_LOGE("nomi", "unsupported catalog input type");
        return;
    }
    auto names = model.get_fbs_model()->get_graph_outputs();
    const std::vector<std::string> detector = {"box0","score0","box1","score1","box2","score2"};
    if (std::is_permutation(names.begin(), names.end(), detector.begin(), detector.end())) names = detector;

    profile_t p = {};
    const int mode = open_profile(&p, false);
    const size_t size = input->get_size() * dl::dtype_sizeof(input->dtype);
    if (mode < 0 || (mode && (p.req.input_bytes != size || !profile_source(&p)))) {
        ESP_LOGE("nomi", "invalid reference profile request");
        if (mode > 0) esp_partition_munmap(p.handle);
        return;
    }
    if (!mode) {
        p.req.cores = 1;
        p.req.chunks = 1;
        p.req.rounds = 0;
        for (int i = 0; i < input->get_size(); ++i) {
            int value = (size_t(i) * 37) % 65;
            if (input->dtype == dl::DATA_TYPE_INT8) input->get_element_ptr<int8_t>()[i] = value;
            else input->get_element_ptr<int16_t>()[i] = value;
        }
    }
    std::vector<std::string> nodes;
    if (mode && p.req.check_ops) {
        auto *graph = model.get_fbs_model();
        graph->load_map();
        nodes = graph->topological_sort();
        // The stage API multiplies two signed ints when computing its bounds.
        if (nodes.empty() || nodes.size() > 46340) {
            ESP_LOGE("nomi", "invalid module count");
            return;
        }
        for (size_t i = 0; i < nodes.size(); ++i)
            ESP_LOGI("nomi", "module=%u type=%s", (unsigned)i, graph->get_operation_type(nodes[i]).c_str());
        graph->clear_map();
    }
    std::vector<int64_t> times(nodes.size());
    const unsigned chunks = p.req.chunks;
    for (unsigned cores = 1; cores <= 2; ++cores) {
        if (!(p.req.cores & cores)) continue;
        const auto runtime = cores == 2 ? dl::RUNTIME_MODE_MULTI_CORE : dl::RUNTIME_MODE_SINGLE_CORE;
        const unsigned runs = p.req.rounds * (nodes.empty() ? 1 : 2);
        for (unsigned step = 0; step < (runs + 1) * chunks; ++step) {
            const unsigned run = step / chunks;
            const unsigned chunk = step % chunks;
            if (chunks > 1 && chunk == 0) model.reset();
            const bool instrument = run > p.req.rounds;
            const unsigned trial = instrument ? run - p.req.rounds : run;
            if (mode) vTaskDelay(1);
            const int64_t prepare = esp_timer_get_time();
            if (mode) memcpy(input->get_element_ptr<uint8_t>(), (const uint8_t *)p.input + chunk * size, size);
            const int64_t start = esp_timer_get_time();
            if (instrument) {
                int64_t previous = start;
                for (size_t i = 0; i < nodes.size(); ++i) {
                    model.run(nodes.size(), i, runtime);
                    const int64_t now = esp_timer_get_time();
                    times[i] = now - previous;
                    previous = now;
                }
            } else {
                model.run(runtime);
            }
            const int64_t elapsed = esp_timer_get_time() - start;
            mbedtls_sha256_context ctx;
            mbedtls_sha256_init(&ctx);
            ESP_ERROR_CHECK(mbedtls_sha256_starts(&ctx, 0));
            size_t bytes = 0;
            for (const auto &name : names) {
                auto *tensor = model.get_output(name);
                size_t count = tensor->get_size() * dl::dtype_sizeof(tensor->dtype);
                ESP_ERROR_CHECK(mbedtls_sha256_update(&ctx, tensor->get_element_ptr<uint8_t>(), count));
                bytes += count;
            }
            if (mode) log_frame(cores, trial * chunks + chunk, instrument ? "ops" : trial ? "clean" : "warmup", elapsed,
                                start - prepare, 0, 0, &ctx, bytes);
            else print_digest(&ctx, bytes);
            if (instrument) {
                for (size_t i = 0; i < times.size(); ++i)
                    ESP_LOGI("nomi", "op=%u us=%" PRId64, (unsigned)i, times[i]);
            }
        }
        if (!nodes.empty()) {
            if (chunks > 1) model.reset();
            for (unsigned j = 0; j < chunks; ++j) {
                vTaskDelay(1);
                memcpy(input->get_element_ptr<uint8_t>(), (const uint8_t *)p.input + j * size, size);
                if (!probe_modules(model, nodes, runtime, cores, j * nodes.size())) {
                    ESP_LOGE("nomi", "cannot inspect reference module output");
                    return;
                }
            }
        }
    }
    if (mode) {
        esp_partition_munmap(p.handle);
        ESP_LOGI("nomi", "profile done");
    }
}

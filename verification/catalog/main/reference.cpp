#include "dl_model_base.hpp"
#include "digest.h"
#include <algorithm>
#ifdef CONFIG_IDF_TARGET_ESP32P4
#include "register.hpp"
#endif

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
    for (int i = 0; i < input->get_size(); ++i) {
        int value = (size_t(i) * 37) % 65;
        if (input->dtype == dl::DATA_TYPE_INT8) input->get_element_ptr<int8_t>()[i] = value;
        else input->get_element_ptr<int16_t>()[i] = value;
    }
    model.run(dl::RUNTIME_MODE_SINGLE_CORE);
    auto names = model.get_fbs_model()->get_graph_outputs();
    const std::vector<std::string> detector = {"box0","score0","box1","score1","box2","score2"};
    if (std::is_permutation(names.begin(), names.end(), detector.begin(), detector.end())) names = detector;
    mbedtls_sha256_context ctx;
    mbedtls_sha256_init(&ctx);
    mbedtls_sha256_starts(&ctx, 0);
    size_t bytes = 0;
    for (const auto &name : names) {
        auto *tensor = model.get_output(name);
        size_t size = tensor->get_size() * dl::dtype_sizeof(tensor->dtype);
        mbedtls_sha256_update(&ctx, tensor->get_element_ptr<uint8_t>(), size);
        bytes += size;
    }
    print_digest(&ctx, bytes);
}

set(speaker "$ENV{NOMI_SPEAKER_ROOT}")
idf_component_register(SRCS "input.cpp" "${speaker}/speaker_verification.cpp"
    INCLUDE_DIRS "." "${speaker}" "../../catalog/main"
    REQUIRES esp-dl esp_partition esp_psram esp_timer mbedtls)
target_compile_definitions(${COMPONENT_LIB} PRIVATE
    CONFIG_SPEAKER_VERIFICATION_MODEL_LOCATION=1 CONFIG_SPEAKER_VERIFICATION_MODEL_IN_FLASH_PARTITION=1)
# Only the test driver reads the private model input and calls preprocess().
# Build the upstream wrapper with its original access controls and partition names.
set_source_files_properties(input.cpp PROPERTIES COMPILE_OPTIONS "-fno-access-control")

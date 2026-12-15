set(speaker "$ENV{NOMI_SPEAKER_ROOT}")
if("$ENV{NOMI_SPEAKER_PIPELINE}" STREQUAL "ON")
    set(pipeline_src "pipeline.cpp" "stream.cpp")
    set(pipeline_dep esp-idf)
endif()
idf_component_register(SRCS "input.cpp" "${speaker}/speaker_verification.cpp" ${pipeline_src}
    INCLUDE_DIRS "." "${speaker}" "../../catalog/main"
    REQUIRES esp-dl esp_partition esp_psram esp_timer mbedtls ${pipeline_dep})
if(pipeline_src)
    target_compile_definitions(${COMPONENT_LIB} PRIVATE NOMI_SPEAKER_PIPELINE=1)
endif()
target_compile_definitions(${COMPONENT_LIB} PRIVATE
    CONFIG_SPEAKER_VERIFICATION_MODEL_LOCATION=1 CONFIG_SPEAKER_VERIFICATION_MODEL_IN_FLASH_PARTITION=1)
# Only the test driver reads the private model input and calls preprocess().
# Build the upstream wrapper with its original access controls and partition names.
set_source_files_properties(input.cpp PROPERTIES COMPILE_OPTIONS "-fno-access-control")

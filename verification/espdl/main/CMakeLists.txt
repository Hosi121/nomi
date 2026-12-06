idf_component_register(SRCS "parity.cpp"
    INCLUDE_DIRS "." "../../../examples/esp-idf/main" REQUIRES esp-dl esp_partition esp_timer)
foreach(input MODEL_PACK REF_PACK)
    if(NOT EXISTS "${${input}}")
        message(FATAL_ERROR "Missing ${input}")
    endif()
endforeach()
file(SIZE "${REF_PACK}" reference_bytes)
target_compile_definitions(${COMPONENT_LIB} PRIVATE REFERENCE_BYTES=${reference_bytes} COMPARE_CORES=$<BOOL:${NOMI_COMPARE_CORES}>
    FLASH_WEIGHTS=$<BOOL:${NOMI_PARITY_FLASH_WEIGHTS}>)
esptool_py_flash_to_partition(flash model "${MODEL_PACK}")
esptool_py_flash_to_partition(flash reference "${REF_PACK}")

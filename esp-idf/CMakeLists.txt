set(pie_src)
if(CONFIG_NOMI_PIE)
    if(IDF_TARGET STREQUAL "esp32s3")
        set(pie_src "isa/s3.S")
    elseif(IDF_TARGET STREQUAL "esp32p4")
        set(pie_src "isa/p4.S")
    endif()
    set(pie_feature --features esp-pie)
endif()
if(CONFIG_NOMI_ESPDL_TRANSFORMER)
    list(APPEND pie_feature --features espdl-transformer)
endif()
if(CONFIG_NOMI_POINTWISE_FMA)
    list(APPEND pie_feature --features pointwise-fma)
endif()
if(CONFIG_NOMI_P4_FP)
    list(APPEND pie_feature --features esp32p4-fp)
endif()
if(CONFIG_NOMI_VIDEO)
    list(APPEND pie_feature --features video)
endif()
if(CONFIG_NOMI_DUAL_CORE)
    list(APPEND pie_feature --features esp-dual-core)
    idf_component_register(SRCS "worker.c" INCLUDE_DIRS "include" PRIV_REQUIRES freertos)
else()
    idf_component_register(INCLUDE_DIRS "include")
endif()

if(IDF_TARGET STREQUAL "esp32s3")
    set(target_triple xtensa-esp32s3-none-elf)
    set(NOMI_XTENSA_TOOLCHAIN esp CACHE STRING "Espressif rustup toolchain name")
    set(cargo_toolchain "+${NOMI_XTENSA_TOOLCHAIN}")
    set(build_std -Zbuild-std=core)
elseif(IDF_TARGET STREQUAL "esp32p4")
    set(target_triple riscv32imafc-unknown-none-elf)
else()
    message(FATAL_ERROR "nomi supports ESP32-S3 and ESP32-P4")
endif()

get_filename_component(nomi_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(cargo_dir "${CMAKE_BINARY_DIR}/nomi-cargo")
set(archive "${cargo_dir}/${target_triple}/release/libnomi_ffi.a")
file(GLOB_RECURSE rust_sources CONFIGURE_DEPENDS "${nomi_root}/src/*.rs" "${nomi_root}/ffi/src/*.rs"
     "${nomi_root}/kernels/dispatch/src/*.rs" "${nomi_root}/kernels/dispatch/Cargo.toml")
if(CONFIG_NOMI_POINTWISE_FMA OR CONFIG_NOMI_P4_FP OR (CONFIG_NOMI_PIE AND IDF_TARGET STREQUAL "esp32s3"))
    file(GLOB_RECURSE esp_sources CONFIGURE_DEPENDS
         "${nomi_root}/kernels/esp/src/*.rs" "${nomi_root}/kernels/esp/src/*.S"
         "${nomi_root}/kernels/esp/src/*.inc")
    list(APPEND rust_sources "${nomi_root}/kernels/esp/Cargo.toml" ${esp_sources})
endif()
set(cargo_env)
if(CONFIG_NOMI_SIZE_OPT)
    set(cargo_env "${CMAKE_COMMAND}" -E env CARGO_PROFILE_RELEASE_OPT_LEVEL=s)
endif()
add_custom_command(
    OUTPUT "${archive}"
    COMMAND ${cargo_env} cargo ${cargo_toolchain} build --locked --release ${build_std} ${pie_feature}
            --manifest-path "${nomi_root}/ffi/Cargo.toml" --target ${target_triple}
            --target-dir "${cargo_dir}"
    DEPENDS ${rust_sources} "${nomi_root}/Cargo.toml" "${nomi_root}/ffi/Cargo.toml"
            "${nomi_root}/Cargo.lock" "${SDKCONFIG}"
    VERBATIM)
add_custom_target(nomi_rust_build DEPENDS "${archive}")
add_prebuilt_library(nomi_rust "${archive}")
add_dependencies(nomi_rust nomi_rust_build)
# Resolve IDF's integer intrinsics with its ilp32f libgcc before scanning the
# Rust staticlib (which also bundles compiler-builtins archive members).
set(nomi_abi)
if(IDF_TARGET STREQUAL "esp32p4")
    set(nomi_abi -march=rv32imafc -mabi=ilp32f)
    execute_process(
        COMMAND "${CMAKE_C_COMPILER}" ${nomi_abi} -print-libgcc-file-name
        OUTPUT_VARIABLE p4_libgcc OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
    target_link_libraries(${COMPONENT_LIB} INTERFACE "${p4_libgcc}")
endif()
# Resolve C/C++ math calls with the same newlib as an IDF-only app.
# Rust compiler-builtins also exports weak logf, cosf, etc. If its archive
# is scanned first, merely linking Nomi changes ESP-DL audio features.
execute_process(
    COMMAND "${CMAKE_C_COMPILER}" ${nomi_abi} -print-file-name=libm.a
    OUTPUT_VARIABLE nomi_libm OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
target_link_libraries(${COMPONENT_LIB} INTERFACE "${nomi_libm}" nomi_rust)
if(pie_src)
    add_library(nomi_pie STATIC "${CMAKE_CURRENT_LIST_DIR}/${pie_src}")
    target_link_libraries(${COMPONENT_LIB} INTERFACE nomi_pie)
endif()

if(NOT IDF_TARGET STREQUAL "esp32p4")
    message(FATAL_ERROR "The attention PIE tests require esp32p4")
endif()
idf_component_register(SRCS "attention.c" "../../../esp-idf/isa/p4.S")

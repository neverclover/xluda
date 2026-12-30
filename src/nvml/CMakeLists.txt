add_library(nvml SHARED
    nvml.cpp
    nvml.def
)

target_include_directories(nvml PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)

target_link_libraries(nvml PRIVATE
    cuda_a770_core
)

set_target_properties(nvml PROPERTIES
    OUTPUT_NAME "nvml"
    PREFIX ""
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
)

add_library(nvcuda SHARED
    nvcuda.cpp
    nvcuda.def
)

target_include_directories(nvcuda PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)

target_link_libraries(nvcuda PRIVATE
    cuda_a770_core
    cuda_a770_ptx
)

set_target_properties(nvcuda PROPERTIES
    OUTPUT_NAME "nvcuda"
    PREFIX ""
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
)

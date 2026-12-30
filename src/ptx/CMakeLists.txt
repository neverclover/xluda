cmake_minimum_required(VERSION 3.20)
project(cuda_a770_ptx LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(cuda_a770_ptx SHARED
    fatbin_parser.cpp
    ptx_to_ocl.cpp
    ocloc_compiler.cpp
)

target_include_directories(cuda_a770_ptx
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/../../include"
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_compile_definitions(cuda_a770_ptx
    PRIVATE
        A770_PTX_EXPORTS
        NOMINMAX
        _CRT_SECURE_NO_WARNINGS
)

if(MSVC)
    target_compile_options(cuda_a770_ptx PRIVATE
        /std:c++20
        /O2
        /EHsc
        /W3
        /utf-8
    )
endif()

set_target_properties(cuda_a770_ptx PROPERTIES
    OUTPUT_NAME "cuda_a770_ptx"
    PREFIX ""
)

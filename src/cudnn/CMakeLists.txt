# cudnn64_9.dll (+ cudnn64_8.dll shim copy) backed by Intel oneDNN SYCL
cmake_minimum_required(VERSION 3.20)

add_library(cudnn64_9 SHARED
    cudnn.cpp
    cudnn.def
)

set_target_properties(cudnn64_9 PROPERTIES
    OUTPUT_NAME "cudnn64_9"
    PREFIX ""
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
)

target_include_directories(cudnn64_9 PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../../include"
)

# Locate Intel oneDNN (prefer CMake config, fallback to DNNLROOT / default oneAPI layout)
find_package(DNNL CONFIG QUIET)
if(DNNL_FOUND)
    target_link_libraries(cudnn64_9 PRIVATE DNNL::dnnl)
else()
    if(DEFINED ENV{DNNLROOT} AND EXISTS "$ENV{DNNLROOT}/include/oneapi/dnnl/dnnl.hpp")
        set(A770_DNNL_ROOT "$ENV{DNNLROOT}")
    elseif(EXISTS "C:/Program Files (x86)/Intel/oneAPI/dnnl/latest/include/oneapi/dnnl/dnnl.hpp")
        set(A770_DNNL_ROOT "C:/Program Files (x86)/Intel/oneAPI/dnnl/latest")
    endif()
    if(A770_DNNL_ROOT)
        target_include_directories(cudnn64_9 PRIVATE "${A770_DNNL_ROOT}/include")
        target_link_directories(cudnn64_9 PRIVATE "${A770_DNNL_ROOT}/lib")
    endif()
    target_link_libraries(cudnn64_9 PRIVATE dnnl)
endif()

target_link_libraries(cudnn64_9 PRIVATE cuda_a770_core)

if(CMAKE_CXX_COMPILER_ID MATCHES "IntelLLVM" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(cudnn64_9 PRIVATE -fsycl -O2 -std=c++20)
    target_link_options(cudnn64_9 PRIVATE -fsycl)
endif()

if(WIN32)
    target_compile_definitions(cudnn64_9 PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

# Create cudnn64_8.dll shim copy alongside cudnn64_9.dll
add_custom_command(TARGET cudnn64_9 POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "$<TARGET_FILE:cudnn64_9>"
        "$<TARGET_FILE_DIR:cudnn64_9>/cudnn64_8.dll"
    COMMENT "Creating cudnn64_8.dll shim copy from cudnn64_9.dll"
)

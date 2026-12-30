cmake_minimum_required(VERSION 3.20)
project(cuda_a770_fft_rng LANGUAGES CXX)

if(NOT DEFINED MKLROOT)
    if(DEFINED ENV{MKLROOT})
        set(MKLROOT "$ENV{MKLROOT}")
    else()
        set(MKLROOT "C:/Program Files (x86)/Intel/oneAPI/mkl/latest")
    endif()
endif()

set(A770_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../include")
set(MKL_INCLUDE_DIR "${MKLROOT}/include")
set(MKL_LIB_DIR "${MKLROOT}/lib")

# cufft64_11.dll (and copy cufft64_10.dll)
add_library(cufft64_11 SHARED
    cufft.cpp
    cufft.def
)
target_include_directories(cufft64_11 PRIVATE
    "${A770_INCLUDE_DIR}"
    "${MKL_INCLUDE_DIR}"
)
target_compile_options(cufft64_11 PRIVATE
    -fsycl
    -O2
    -std=c++20
)
target_link_options(cufft64_11 PRIVATE
    -fsycl
)
target_link_directories(cufft64_11 PRIVATE "${MKL_LIB_DIR}")
target_link_libraries(cufft64_11 PRIVATE
    cuda_a770_core
    mkl_sycl_dft_dll
    mkl_sycl_rng_dll
    mkl_intel_lp64_dll
    mkl_sequential_dll
    mkl_core_dll
)
set_target_properties(cufft64_11 PROPERTIES
    OUTPUT_NAME "cufft64_11"
    PREFIX ""
    CXX_STANDARD 20
)
add_custom_command(TARGET cufft64_11 POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "$<TARGET_FILE:cufft64_11>"
        "$<TARGET_FILE_DIR:cufft64_11>/cufft64_10.dll"
    COMMENT "Copying cufft64_11.dll -> cufft64_10.dll"
)

# curand64_10.dll
add_library(curand64_10 SHARED
    curand.cpp
    curand.def
)
target_include_directories(curand64_10 PRIVATE
    "${A770_INCLUDE_DIR}"
    "${MKL_INCLUDE_DIR}"
)
target_compile_options(curand64_10 PRIVATE
    -fsycl
    -O2
    -std=c++20
)
target_link_options(curand64_10 PRIVATE
    -fsycl
)
target_link_directories(curand64_10 PRIVATE "${MKL_LIB_DIR}")
target_link_libraries(curand64_10 PRIVATE
    cuda_a770_core
    mkl_sycl_dft_dll
    mkl_sycl_rng_dll
    mkl_intel_lp64_dll
    mkl_sequential_dll
    mkl_core_dll
)
set_target_properties(curand64_10 PROPERTIES
    OUTPUT_NAME "curand64_10"
    PREFIX ""
    CXX_STANDARD 20
)

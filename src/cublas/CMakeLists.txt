cmake_minimum_required(VERSION 3.20)

if(NOT DEFINED A770_MKL_ROOT)
    if(DEFINED ENV{MKLROOT})
        set(A770_MKL_ROOT "$ENV{MKLROOT}")
    else()
        set(A770_MKL_ROOT "C:/Program Files (x86)/Intel/oneAPI/mkl/latest")
    endif()
endif()

if(NOT DEFINED A770_DNNL_ROOT)
    if(DEFINED ENV{DNNLROOT})
        set(A770_DNNL_ROOT "$ENV{DNNLROOT}")
    else()
        set(A770_DNNL_ROOT "C:/Program Files (x86)/Intel/oneAPI/dnnl/latest")
    endif()
endif()

set(A770_CUBLAS_COMMON_INCLUDES
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../include"
    "${A770_MKL_ROOT}/include"
    "${A770_DNNL_ROOT}/include"
)

set(A770_CUBLAS_COMMON_LIBDIRS
    "${A770_MKL_ROOT}/lib"
    "${A770_DNNL_ROOT}/lib"
)

set(A770_CUBLAS_COMMON_LIBS
    cuda_a770_core
    mkl_sycl_blas_dll
    mkl_intel_lp64_dll
    mkl_sequential_dll
    mkl_core_dll
    dnnl
)

set(A770_CUBLAS_SYCL_FLAGS -fsycl -O2 -std=c++20)

# ---------------------------------------------------------------------------
# cublas64_12.dll (+ alias copy cublas64_11.dll)
# ---------------------------------------------------------------------------
add_library(cublas64_12 SHARED
    cublas.cpp
    cublas.def
)
target_include_directories(cublas64_12 PRIVATE ${A770_CUBLAS_COMMON_INCLUDES})
target_link_directories(cublas64_12 PRIVATE ${A770_CUBLAS_COMMON_LIBDIRS})
target_compile_options(cublas64_12 PRIVATE ${A770_CUBLAS_SYCL_FLAGS})
target_link_options(cublas64_12 PRIVATE -fsycl)
target_link_libraries(cublas64_12 PRIVATE ${A770_CUBLAS_COMMON_LIBS})
set_target_properties(cublas64_12 PROPERTIES
    PREFIX ""
    OUTPUT_NAME "cublas64_12"
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
)

add_custom_command(TARGET cublas64_12 POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "$<TARGET_FILE:cublas64_12>"
        "$<TARGET_FILE_DIR:cublas64_12>/cublas64_11.dll"
    COMMENT "Creating cublas64_11.dll alias copy"
)

# ---------------------------------------------------------------------------
# cublasLt64_12.dll (+ alias copy cublasLt64_11.dll)
# ---------------------------------------------------------------------------
add_library(cublasLt64_12 SHARED
    cublasLt.cpp
    cublasLt.def
)
target_include_directories(cublasLt64_12 PRIVATE ${A770_CUBLAS_COMMON_INCLUDES})
target_link_directories(cublasLt64_12 PRIVATE ${A770_CUBLAS_COMMON_LIBDIRS})
target_compile_options(cublasLt64_12 PRIVATE ${A770_CUBLAS_SYCL_FLAGS})
target_link_options(cublasLt64_12 PRIVATE -fsycl)
target_link_libraries(cublasLt64_12 PRIVATE ${A770_CUBLAS_COMMON_LIBS})
set_target_properties(cublasLt64_12 PROPERTIES
    PREFIX ""
    OUTPUT_NAME "cublasLt64_12"
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
)

add_custom_command(TARGET cublasLt64_12 POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "$<TARGET_FILE:cublasLt64_12>"
        "$<TARGET_FILE_DIR:cublasLt64_12>/cublasLt64_11.dll"
    COMMENT "Creating cublasLt64_11.dll alias copy"
)

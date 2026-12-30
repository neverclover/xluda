cmake_minimum_required(VERSION 3.20)
project(cuda_a770_c_suite LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Zero NVIDIA CUDA SDK headers required: all tests dynamically load DLLs
# (nvcuda.dll, cudart64_12.dll, cublas64_12.dll, cublasLt64_12.dll,
#  cudnn64_9.dll, cufft64_11.dll, curand64_10.dll, nvrtc64_120_0.dll, nvml.dll)
# and only include clean-room headers from include/cuda_a770/.

set(CUDA_A770_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../include")

if(MSVC)
    add_compile_options(/W3 /EHsc /O2 /DNOMINMAX /DWIN32_LEAN_AND_MEAN /D_CRT_SECURE_NO_WARNINGS)
endif()

set(TEST_TARGETS
    test_nvml
    test_driver_runtime
    test_ptx_suite
    test_cublas
    test_cudnn
    test_cufft_curand_nvrtc
)

foreach(tgt ${TEST_TARGETS})
    add_executable(${tgt} "${tgt}.cpp")
    target_include_directories(${tgt} PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${CUDA_A770_INCLUDE_DIR}"
    )
    if(WIN32)
        target_link_libraries(${tgt} PRIVATE kernel32)
    endif()
endforeach()

enable_testing()
foreach(tgt ${TEST_TARGETS})
    add_test(NAME ${tgt} COMMAND ${tgt})
endforeach()

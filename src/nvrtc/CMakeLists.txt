cmake_minimum_required(VERSION 3.20)
project(cuda_a770_nvrtc LANGUAGES CXX)

set(A770_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../include")

add_library(nvrtc64_120_0 SHARED
    nvrtc.cpp
    nvrtc.def
)
target_include_directories(nvrtc64_120_0 PRIVATE
    "${A770_INCLUDE_DIR}"
)
if(MSVC)
    target_compile_options(nvrtc64_120_0 PRIVATE /std:c++20 /O2 /EHsc)
    target_link_options(nvrtc64_120_0 PRIVATE /DELAYLOAD:cuda_a770_ptx.dll)
    target_link_libraries(nvrtc64_120_0 PRIVATE cuda_a770_ptx delayimp)
else()
    target_compile_options(nvrtc64_120_0 PRIVATE -std=c++20 -O2)
    target_link_libraries(nvrtc64_120_0 PRIVATE cuda_a770_ptx)
endif()

set_target_properties(nvrtc64_120_0 PROPERTIES
    OUTPUT_NAME "nvrtc64_120_0"
    PREFIX ""
    CXX_STANDARD 20
)

add_custom_command(TARGET nvrtc64_120_0 POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "$<TARGET_FILE:nvrtc64_120_0>"
        "$<TARGET_FILE_DIR:nvrtc64_120_0>/nvrtc64_112_0.dll"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "$<TARGET_FILE:nvrtc64_120_0>"
        "$<TARGET_FILE_DIR:nvrtc64_120_0>/nvrtc64_120.dll"
    COMMENT "Copying nvrtc64_120_0.dll -> nvrtc64_112_0.dll, nvrtc64_120.dll"
)

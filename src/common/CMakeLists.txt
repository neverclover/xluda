cmake_minimum_required(VERSION 3.20)
project(cuda_a770_core LANGUAGES CXX)

set(A770_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")
set(A770_INC "${A770_ROOT}/include")
set(A770_L0_INC "C:/Program Files/LevelZeroSDK/1.33.1/include")
set(A770_L0_LIB "C:/Program Files/LevelZeroSDK/1.33.1/lib/ze_loader.lib")
set(A770_ONEAPI_BAT "${A770_ROOT}/scripts/with_oneapi.bat")

if(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    add_library(cuda_a770_core SHARED
        l0_runtime.cpp
    )
    target_compile_features(cuda_a770_core PUBLIC cxx_std_20)
    target_compile_definitions(cuda_a770_core PRIVATE A770_CORE_EXPORTS)
    target_include_directories(cuda_a770_core
        PUBLIC "${A770_INC}"
        PRIVATE "${A770_L0_INC}"
    )
    target_compile_options(cuda_a770_core PRIVATE -fsycl -O2)
    target_link_options(cuda_a770_core PRIVATE -fsycl)
    target_link_libraries(cuda_a770_core PRIVATE "${A770_L0_LIB}")
else()
    # Standalone build rule so MSVC can configure the rest of cuda-a770
    # while Intel icpx builds the SYCL-enabled cuda_a770_core.dll cleanly.
    set(A770_CORE_OUT_DIR "${CMAKE_BINARY_DIR}/bin")
    set(A770_CORE_DLL "${A770_CORE_OUT_DIR}/cuda_a770_core.dll")
    set(A770_CORE_IMPLIB "${A770_CORE_OUT_DIR}/cuda_a770_core.lib")

    add_custom_command(
        OUTPUT "${A770_CORE_DLL}" "${A770_CORE_IMPLIB}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${A770_CORE_OUT_DIR}"
        COMMAND cmd /c "\"${A770_ONEAPI_BAT}\" icpx -fsycl -O2 -std=c++20 -shared -DA770_CORE_EXPORTS \"-I${A770_INC}\" \"-I${A770_L0_INC}\" \"${CMAKE_CURRENT_SOURCE_DIR}/l0_runtime.cpp\" \"-o\" \"${A770_CORE_DLL}\" -Wl,/IMPLIB:\"${A770_CORE_IMPLIB}\" \"${A770_L0_LIB}\""
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/l0_runtime.cpp"
                "${A770_INC}/cuda_a770/a770_core_abi.h"
                "${A770_INC}/cuda_a770/cuda_types.h"
                "${A770_INC}/cuda_a770/a770_log.h"
        COMMENT "Building cuda_a770_core.dll with Intel icpx -fsycl"
        VERBATIM
    )
    add_custom_target(cuda_a770_core ALL DEPENDS "${A770_CORE_DLL}" "${A770_CORE_IMPLIB}")
    add_library(cuda_a770_core_imported SHARED IMPORTED GLOBAL)
    set_target_properties(cuda_a770_core_imported PROPERTIES
        IMPORTED_LOCATION "${A770_CORE_DLL}"
        IMPORTED_IMPLIB "${A770_CORE_IMPLIB}"
        INTERFACE_INCLUDE_DIRECTORIES "${A770_INC}"
    )
    add_dependencies(cuda_a770_core_imported cuda_a770_core)
endif()

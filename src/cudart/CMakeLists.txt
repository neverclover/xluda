add_library(cudart64_12 SHARED
    cudart.cpp
    cudart.def
)

target_include_directories(cudart64_12 PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)

target_link_libraries(cudart64_12 PRIVATE
    nvcuda
    cuda_a770_core
)

set_target_properties(cudart64_12 PROPERTIES
    OUTPUT_NAME "cudart64_12"
    PREFIX ""
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
)

add_custom_command(TARGET cudart64_12 POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "$<TARGET_FILE:cudart64_12>"
        "$<TARGET_FILE_DIR:cudart64_12>/cudart64_110.dll"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "$<TARGET_FILE:cudart64_12>"
        "$<TARGET_FILE_DIR:cudart64_12>/cudart64_120.dll"
    COMMENT "Creating cudart64_110.dll and cudart64_120.dll aliases"
)

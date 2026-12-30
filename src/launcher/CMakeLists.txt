add_executable(nvidia-smi
    nvidia_smi.cpp
)

set_target_properties(nvidia-smi PROPERTIES
    OUTPUT_NAME "nvidia-smi"
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
)

add_executable(cuda-a770-run
    cuda_a770_run.cpp
)

set_target_properties(cuda-a770-run PROPERTIES
    OUTPUT_NAME "cuda-a770-run"
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
)

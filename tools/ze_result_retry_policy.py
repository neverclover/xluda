"""CPU-only oracle for a single zeModuleCreate retry.

Pass the raw unsigned ze_result_t from a770_module_create_from_binary_ex.
Classify it before mapping to CUDA, since errors with the same CUDA status
can have different retry policies.

All results and recoverable_codes members must be built-in int values in
[0, 0xFFFFFFFF]. Booleans and other int subclasses raise ValueError.
A custom collection replaces the default, even when empty.
For example, recoverable_codes={ZE_RESULT_ERROR_DEVICE_LOST} enables retries
only for device loss. The production policy excludes device loss.

The plan follows tools.cache_fingerprint_retry_model.load_module_with_retry.
Assume compilations succeed and atomically publish their images. A miss
compiles before the first load. On either path a recoverable failure deletes
the entry before recompilation. The second load uses the newly cached image,
which stays cached even if that load fails. A retry brings compile_calls
to one on a hit and two on a miss. Supply retry_ze_result only when a retry
is required. A missing or unexpected result raises ValueError.
Planning performs no compilation, cache I/O or GPU work.

    >>> plan = plan_module_load_attempts(
    ...     cache_hit_initial=False,
    ...     initial_ze_result=ZE_RESULT_ERROR_INVALID_NATIVE_BINARY,
    ...     retry_ze_result=ZE_RESULT_ERROR_DEVICE_LOST,
    ... )
    >>> plan["loader_calls"], plan["compile_calls"], plan["final_cu_result"]
    (2, 2, 719)
    >>> plan["replacement_image_cached_even_if_second_load_fails"]
    True

Run the focused CPU tests from the repository root with

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_ze_result_retry_policy.py" -v
"""


# Level Zero ze_result_t values from oneapi-src/level-zero include/ze_api.h.
ZE_RESULT_SUCCESS = 0x00000000
ZE_RESULT_ERROR_DEVICE_LOST = 0x70000001
ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY = 0x70000002
ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY = 0x70000003
ZE_RESULT_ERROR_MODULE_BUILD_FAILURE = 0x70000004
ZE_RESULT_ERROR_MODULE_LINK_FAILURE = 0x70000005
ZE_RESULT_ERROR_UNSUPPORTED_VERSION = 0x78000002
ZE_RESULT_ERROR_UNSUPPORTED_FEATURE = 0x78000003
ZE_RESULT_ERROR_INVALID_ARGUMENT = 0x78000004
ZE_RESULT_ERROR_INVALID_NATIVE_BINARY = 0x7800000F
ZE_RESULT_ERROR_INVALID_MODULE_UNLINKED = 0x78000018

CUDA_SUCCESS = 0
CUDA_ERROR_INVALID_VALUE = 1
CUDA_ERROR_OUT_OF_MEMORY = 2
CUDA_ERROR_INVALID_IMAGE = 200
CUDA_ERROR_ASSERT = 710
CUDA_ERROR_LAUNCH_FAILED = 719
CUDA_ERROR_NOT_SUPPORTED = 801
CUDA_ERROR_UNKNOWN = 999

PRODUCTION_RECOVERABLE_ZE_RESULTS = frozenset({
    ZE_RESULT_ERROR_INVALID_NATIVE_BINARY,
    ZE_RESULT_ERROR_MODULE_BUILD_FAILURE,
    ZE_RESULT_ERROR_INVALID_MODULE_UNLINKED,
    ZE_RESULT_ERROR_UNSUPPORTED_VERSION,
})

_CUDA_BY_ZE_RESULT = {
    ZE_RESULT_SUCCESS: CUDA_SUCCESS,
    ZE_RESULT_ERROR_INVALID_NATIVE_BINARY: CUDA_ERROR_INVALID_IMAGE,
    ZE_RESULT_ERROR_INVALID_MODULE_UNLINKED: CUDA_ERROR_INVALID_IMAGE,
    ZE_RESULT_ERROR_MODULE_BUILD_FAILURE: CUDA_ERROR_INVALID_IMAGE,
    ZE_RESULT_ERROR_MODULE_LINK_FAILURE: CUDA_ERROR_INVALID_IMAGE,
    ZE_RESULT_ERROR_UNSUPPORTED_VERSION: CUDA_ERROR_NOT_SUPPORTED,
    ZE_RESULT_ERROR_UNSUPPORTED_FEATURE: CUDA_ERROR_NOT_SUPPORTED,
    ZE_RESULT_ERROR_DEVICE_LOST: CUDA_ERROR_LAUNCH_FAILED,
    ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY: CUDA_ERROR_OUT_OF_MEMORY,
    ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY: CUDA_ERROR_OUT_OF_MEMORY,
}


def validate_ze_result(code: int) -> int:
    """Require a built-in int in the uint32 range for results and policy members."""
    if type(code) is not int or not 0 <= code <= 0xFFFFFFFF:
        raise ValueError("ze_result must be a built-in int in [0, 0xFFFFFFFF]")
    return code


def is_recoverable_module_load_failure(ze_result: int, recoverable_codes=None) -> bool:
    """Match exact raw codes, excluding success even under a custom policy."""
    validate_ze_result(ze_result)
    if recoverable_codes is None:
        codes = PRODUCTION_RECOVERABLE_ZE_RESULTS
    else:
        # Validate every member, including values that compare equal to integers.
        codes = frozenset(validate_ze_result(code) for code in recoverable_codes)
    return ze_result != ZE_RESULT_SUCCESS and ze_result in codes


def map_ze_module_error(ze_result: int) -> int:
    """Translate a raw module load result to the corresponding CUDA status."""
    return _CUDA_BY_ZE_RESULT.get(validate_ze_result(ze_result), CUDA_ERROR_UNKNOWN)


def plan_module_load_attempts(
    *,
    cache_hit_initial: bool,
    initial_ze_result: int,
    retry_ze_result: int | None = None,
    recoverable_codes=None,
) -> dict:
    """Return call counts, cache transitions and the last loader's status."""
    if not isinstance(cache_hit_initial, bool):
        raise ValueError("cache_hit_initial must be a bool")

    compile_calls = 0 if cache_hit_initial else 1
    retry = is_recoverable_module_load_failure(initial_ze_result, recoverable_codes)
    if retry:
        if retry_ze_result is None:
            raise ValueError("retry_ze_result is required after a recoverable failure")
        compile_calls += 1
        final_ze_result = retry_ze_result
    else:
        if retry_ze_result is not None:
            raise ValueError("retry_ze_result supplied without a retry")
        final_ze_result = initial_ze_result

    final_cu_result = map_ze_module_error(final_ze_result)
    return {
        "loader_calls": 2 if retry else 1,
        "compile_calls": compile_calls,
        "invalidate_cache_before_retry": retry,
        "cache_key_deleted_before_recompile": retry,
        "final_success": final_ze_result == ZE_RESULT_SUCCESS,
        "final_ze_result": final_ze_result,
        "final_cu_result": final_cu_result,
        "retry_attempted": retry,
        "replacement_image_cached_even_if_second_load_fails": retry,
    }

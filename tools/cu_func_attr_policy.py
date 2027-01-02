"""CPU oracle for cuFuncGetAttribute and cuFuncSetAttribute.

Use compute_get_value and compute_set_value to evaluate attributes in isolation.
The check_func_*_entry wrappers also model validation order and whether a call
writes the output or applies a setting. No call changes the supplied properties.
Pass actual bool values for handle_valid and pi_is_none. A True pi_is_none
means the output pointer is NULL. On failure out_written is always False.

Supply the kernel's real metadata, including the selected PTX .target or device
binary architecture for binary_version and the current or initial dynamic SLM
limit for max_dynamic_smem_bytes. Missing or out-of-range metadata for a query
returns CUDA_ERROR_NOT_SUPPORTED (801). In particular, num_regs=None means
unknown and must never produce a fabricated register count. Only constant size,
spill size, cache mode and preferred carveout default to zero.

Unknown attributes and writes to read-only attributes return INVALID_VALUE.
Malformed Python inputs, such as a string in a numeric field, raise ValueError.

>>> check_func_entry(True, False, ATTR_PTX_VERSION, {"ptx_major": 8, "ptx_minor": 5})
{'return_code': 0, 'out_written': True, 'value': 85}

To model a dynamic SLM opt-in, copy applied_value into the caller's properties
only after a successful set. Each get reads the current limit.

>>> props = {"max_dynamic_smem_bytes": 256}
>>> attr = ATTR_MAX_DYNAMIC_SHARED_SIZE_BYTES
>>> result = compute_set_value(attr, 768, static_slm_bytes=256, hw_slm_bytes=1024)
>>> result
{'ok': True, 'error_code': 0, 'applied_value': 768}
>>> if result["ok"]:
...     props["max_dynamic_smem_bytes"] = result["applied_value"]
>>> check_func_entry(True, False, attr, props)
{'return_code': 0, 'out_written': True, 'value': 768}

Run the CPU tests, including the fixed-seed randomized checks, from the repo root.

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_cu_func_attr_policy.py" -v
"""

CUDA_SUCCESS = 0
CUDA_ERROR_INVALID_VALUE = 1
CUDA_ERROR_INVALID_HANDLE = 400
CUDA_ERROR_NOT_SUPPORTED = 801

ATTR_MAX_THREADS_PER_BLOCK = 0
ATTR_SHARED_SIZE_BYTES = 1
ATTR_CONST_SIZE_BYTES = 2
ATTR_LOCAL_SIZE_BYTES = 3
ATTR_NUM_REGS = 4
ATTR_PTX_VERSION = 5
ATTR_BINARY_VERSION = 6
ATTR_CACHE_MODE_CA = 7
ATTR_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
ATTR_PREFERRED_SHARED_MEMORY_CARVEOUT = 9

_FIELDS = {
    ATTR_MAX_THREADS_PER_BLOCK: ("max_threads_per_block",),
    ATTR_SHARED_SIZE_BYTES: ("static_slm_bytes",),
    ATTR_CONST_SIZE_BYTES: ("const_size_bytes",),
    ATTR_LOCAL_SIZE_BYTES: ("private_mem_bytes", "spill_mem_bytes"),
    ATTR_NUM_REGS: ("num_regs",),
    ATTR_PTX_VERSION: ("ptx_major", "ptx_minor"),
    ATTR_BINARY_VERSION: ("binary_version",),
    ATTR_CACHE_MODE_CA: ("cache_mode_ca",),
    ATTR_MAX_DYNAMIC_SHARED_SIZE_BYTES: ("max_dynamic_smem_bytes",),
    ATTR_PREFERRED_SHARED_MEMORY_CARVEOUT: ("preferred_carveout",),
}
_PROP_NAMES = frozenset(name for fields in _FIELDS.values() for name in fields)
_DEFAULTS = {
    "const_size_bytes": 0,
    "spill_mem_bytes": 0,
    "cache_mode_ca": 0,
    "preferred_carveout": 0,
}


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def encode_ptx_version(major: int, minor: int) -> int:
    """Encode CUDA CU_FUNC_ATTRIBUTE_PTX_VERSION as major * 10 + minor."""
    if not _is_int(major) or major < 1:
        raise ValueError("major must be an integer >= 1")
    if not _is_int(minor) or not 0 <= minor <= 99:
        raise ValueError("minor must be an integer in [0, 99]")
    return major * 10 + minor


def _validate_props(props: dict) -> None:
    if not isinstance(props, dict):
        raise ValueError("props must be a dict")
    for name, value in props.items():
        if name not in _PROP_NAMES:
            raise ValueError(f"unknown kernel property {name!r}")
        if name == "num_regs" and value is None:
            continue
        if not _is_int(value):
            raise ValueError(f"{name} must be a non-bool int")


def compute_get_value(attrib: int, props: dict) -> dict:
    """Resolve one attribute without checking the output pointer or handle.

    CUDA local size includes spill scratch, so LOCAL_SIZE_BYTES sums
    private_mem_bytes and spill_mem_bytes. Only the requested attribute's
    fields must be available and in range. An unavailable value yields 801.
    """
    if not _is_int(attrib) or attrib not in _FIELDS:
        return {"ok": False, "value": None, "error_code": CUDA_ERROR_INVALID_VALUE}
    _validate_props(props)
    values = [props.get(name, _DEFAULTS.get(name)) for name in _FIELDS[attrib]]
    unsupported = {"ok": False, "value": None, "error_code": CUDA_ERROR_NOT_SUPPORTED}
    if any(v is None or v < 0 for v in values):
        return unsupported

    if attrib == ATTR_PTX_VERSION:
        try:
            value = encode_ptx_version(*values)
        except ValueError:
            return unsupported
    elif attrib == ATTR_LOCAL_SIZE_BYTES:
        value = sum(values)
    else:
        value = values[0]
        if attrib == ATTR_CACHE_MODE_CA and value not in (0, 1):
            return unsupported
    return {"ok": True, "value": value, "error_code": CUDA_SUCCESS}


def compute_set_value(
    attrib: int, value: int, *, static_slm_bytes: int, hw_slm_bytes: int
) -> dict:
    """Check the combined SLM budget or the inclusive 0 to 100 carveout range."""
    if not _is_int(static_slm_bytes) or static_slm_bytes < 0:
        raise ValueError("static_slm_bytes must be a non-negative integer")
    if not _is_int(hw_slm_bytes) or hw_slm_bytes < 0:
        raise ValueError("hw_slm_bytes must be a non-negative integer")

    invalid = {"ok": False, "error_code": CUDA_ERROR_INVALID_VALUE, "applied_value": None}
    if not _is_int(attrib) or attrib not in (
        ATTR_MAX_DYNAMIC_SHARED_SIZE_BYTES, ATTR_PREFERRED_SHARED_MEMORY_CARVEOUT
    ):
        return invalid
    if not _is_int(value):
        raise ValueError("value must be a non-bool int")
    if attrib == ATTR_MAX_DYNAMIC_SHARED_SIZE_BYTES:
        if value < 0 or static_slm_bytes + value > hw_slm_bytes:
            return invalid
    elif not 0 <= value <= 100:
        return invalid
    return {"ok": True, "error_code": CUDA_SUCCESS, "applied_value": value}


def _check_handle(handle_valid: bool) -> bool:
    if type(handle_valid) is not bool:
        raise ValueError("handle_valid must be a bool")
    return handle_valid


def check_func_entry(handle_valid: bool, pi_is_none: bool | None, attrib, props: dict) -> dict:
    """Check the output pointer first, then the handle, then the attribute.

    pi_is_none is a strict bool. True represents a NULL pointer. Passing None
    as the flag itself raises ValueError. Only a successful get writes *pi.
    """
    if type(pi_is_none) is not bool:
        raise ValueError("pi_is_none must be a bool")
    if pi_is_none:
        return {"return_code": CUDA_ERROR_INVALID_VALUE, "out_written": False}
    if not _check_handle(handle_valid):
        return {"return_code": CUDA_ERROR_INVALID_HANDLE, "out_written": False}
    result = compute_get_value(attrib, props)
    if not result["ok"]:
        return {"return_code": result["error_code"], "out_written": False}
    return {"return_code": CUDA_SUCCESS, "out_written": True, "value": result["value"]}


def check_func_set_entry(
    handle_valid: bool, attrib, value, *, static_slm_bytes: int, hw_slm_bytes: int
) -> dict:
    """Check the handle first. out_written indicates that the setting was applied."""
    if not _check_handle(handle_valid):
        return {"return_code": CUDA_ERROR_INVALID_HANDLE, "out_written": False}
    result = compute_set_value(
        attrib, value, static_slm_bytes=static_slm_bytes, hw_slm_bytes=hw_slm_bytes
    )
    return {"return_code": result["error_code"], "out_written": result["ok"]}

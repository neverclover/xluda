"""CPU-only policy for cuLaunchKernelEx. No driver is loaded or kernel launched.

The C++ adapter owns the mapping between these names and CUlaunchAttributeID
using the CUDA header's symbolic constants. Numeric IDs may vary by header.
Check the function handle, configuration and dimensions before processing the
attribute list in order. Only a fully accepted plan exposes effective settings.
CUDA_ERROR_INVALID_VALUE = 1, CUDA_ERROR_INVALID_HANDLE = 400 and
CUDA_ERROR_NOT_SUPPORTED = 801 distinguish bad input from unavailable behavior.

Only a (1, 1, 1) cluster can pass through as an ordinary launch. A larger
max_cluster_size describes a size limit only. Execution of non-trivial clusters
and cluster scheduling preferences is unimplemented, so both are rejected.
Non-default synchronization policies require an explicit Level Zero binding
in supported_sync_policies. Invalid capability overrides raise ValueError.

Pass a list of name/value dictionaries in config["attributes"]. On failure,
inspect error_kind and rejected_attribute. The effective mapping and the
emulated_or_trivial list are both empty even after a valid prefix. On success,
the plan owns a deep copy of any access policy window, including nested
metadata, so editing the plan or the input leaves the other unchanged.

Example from the repository root

    >>> from tools.launch_ex_attribute_policy import plan_launch_ex
    >>> config = {"grid": [8, 1, 1], "block": [64, 1, 1], "shared_mem_bytes": 0}
    >>> config["attributes"] = [{"name": "cooperative", "value": True}]
    >>> plan_launch_ex(config, True)["error_kind"]
    'unsupported_cooperative'
    >>> plan_launch_ex(config, True, caps={"supports_cooperative": True})["effective"]
    {'cooperative': True}

Run the CPU tests for this module from the repository root

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_launch_ex_attribute_policy.py" -v

The randomized cases use a fixed seed. Each valid prefix is followed by
unknown, duplicate and malformed attributes in three different orders to
check which error wins and that the rejected plan exposes no partial state.
"""

from copy import deepcopy
from math import prod


CUDA_ERROR_INVALID_VALUE = 1
CUDA_ERROR_INVALID_HANDLE = 400
CUDA_ERROR_NOT_SUPPORTED = 801

KNOWN_ATTRIBUTES = frozenset({
    "access_policy_window",
    "cooperative",
    "synchronization_policy",
    "cluster_dimension",
    "cluster_scheduling_policy_preference",
    "programmatic_stream_serialization",
    "programmatic_event",
    "priority",
    "mem_sync_domain",
    "ignore",
})

_DEFAULT_CAPS = {
    "max_cluster_size": 1,
    "supports_cooperative": False,
    "supports_programmatic": False,
    "supports_access_policy_window": False,
    "supports_priority": True,
    "supported_sync_policies": [],
}
_SYNC_POLICIES = ("spin", "yield", "blocking_sync", "default")


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _valid_dims(dims: object) -> bool:
    if not isinstance(dims, (tuple, list)):
        return False
    try:
        return len(dims) == 3 and all(_is_int(axis) and axis > 0 for axis in dims)
    except TypeError:
        # A sequence with an invalid length cannot describe a launch.
        return False


def validate_launch_config(
    grid: tuple,
    block: tuple,
    shared_mem_bytes: int,
    max_threads_per_block: int = 1024,
    hw_slm_bytes: int = 65536,
) -> dict:
    """Check dimensions, thread count and shared memory against inclusive limits."""
    threads = 0
    if not _valid_dims(grid) or not _valid_dims(block):
        reason = "null_or_bad_dim"
    elif not _is_int(max_threads_per_block) or max_threads_per_block <= 0:
        reason = "null_or_bad_dim"
    else:
        threads = prod(block)
        if threads > max_threads_per_block:
            reason = "block_threads_exceed_limit"
        elif (
            not _is_int(shared_mem_bytes)
            or not _is_int(hw_slm_bytes)
            or not 0 <= shared_mem_bytes <= hw_slm_bytes
        ):
            reason = "bad_shared_mem"
        else:
            reason = "ok"

    return {
        "ok": reason == "ok",
        "error_code": 0 if reason == "ok" else CUDA_ERROR_INVALID_VALUE,
        "reason": reason,
        "block_threads": threads,
    }


def _validated_caps(caps: dict | None) -> dict:
    if caps is None:
        return _DEFAULT_CAPS
    if not isinstance(caps, dict):
        raise ValueError("caps must be a dict")
    for name, value in caps.items():
        if name not in _DEFAULT_CAPS:
            raise ValueError(f"Unknown capability {name!r}")
        if name == "max_cluster_size":
            valid = _is_int(value) and value >= 0
        elif name == "supported_sync_policies":
            valid = isinstance(value, list) and all(isinstance(item, str) for item in value)
        else:
            valid = isinstance(value, bool)
        if not valid:
            raise ValueError(f"Invalid capability value for {name}")
    return _DEFAULT_CAPS | caps


def _failure(code: int, kind: str, name: str | None = None) -> dict:
    return {
        "accepted": False,
        "error_code": code,
        "rejected_attribute": name,
        "error_kind": kind,
        "effective": {},
        "emulated_or_trivial": [],
    }


def _valid_window(window: dict) -> bool:
    ratio = window.get("hit_ratio")
    size = window.get("num_bytes")
    return (
        isinstance(ratio, (float, int)) and not isinstance(ratio, bool)
        and 0 <= ratio <= 1 and _is_int(size) and size >= 0
    )


def plan_launch_attributes(attributes: list[dict] | None, *, caps: dict | None = None) -> dict:
    """Validate in input order and publish normalized values only on success."""
    caps = _validated_caps(caps)
    if attributes is None:
        attributes = []
    if not isinstance(attributes, list):
        return _failure(CUDA_ERROR_INVALID_VALUE, "invalid_value")

    effective = {}
    trivial = []
    for item in attributes:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            return _failure(CUDA_ERROR_INVALID_VALUE, "invalid_value")
        name = item["name"]
        if "value" not in item:
            return _failure(CUDA_ERROR_INVALID_VALUE, "invalid_value", name)
        # Each successful attribute except ignore contributes exactly one entry.
        if name in effective:
            return _failure(CUDA_ERROR_INVALID_VALUE, "duplicate_attribute", name)
        if name not in KNOWN_ATTRIBUTES:
            return _failure(CUDA_ERROR_NOT_SUPPORTED, "unknown_attribute", name)

        value = item["value"]
        if name == "ignore":
            if value is not None and not (_is_int(value) and value == 0):
                return _failure(CUDA_ERROR_INVALID_VALUE, "invalid_value", name)
            continue
        elif name == "cooperative":
            if value is not True:
                return _failure(CUDA_ERROR_INVALID_VALUE, "invalid_value", name)
            if not caps["supports_cooperative"]:
                return _failure(CUDA_ERROR_NOT_SUPPORTED, "unsupported_cooperative", name)
        elif name == "cluster_dimension":
            if not _valid_dims(value):
                return _failure(CUDA_ERROR_INVALID_VALUE, "invalid_value", name)
            value = tuple(value)
            if value != (1, 1, 1):
                if prod(value) > caps["max_cluster_size"]:
                    return _failure(CUDA_ERROR_NOT_SUPPORTED, "unsupported_cluster_dimension", name)
                return _failure(
                    CUDA_ERROR_NOT_SUPPORTED, "non_trivial_cluster_not_implemented", name
                )
            trivial.append(name)
        elif name == "cluster_scheduling_policy_preference":
            return _failure(
                CUDA_ERROR_NOT_SUPPORTED, "unsupported_cluster_scheduling_policy_preference", name
            )
        elif name == "programmatic_stream_serialization":
            if not isinstance(value, bool):
                return _failure(CUDA_ERROR_INVALID_VALUE, "invalid_value", name)
            if value and not caps["supports_programmatic"]:
                return _failure(CUDA_ERROR_NOT_SUPPORTED, "unsupported_programmatic", name)
        elif name == "programmatic_event":
            if not isinstance(value, dict) or not isinstance(value.get("enabled"), bool):
                return _failure(CUDA_ERROR_INVALID_VALUE, "invalid_value", name)
            flags = value.get("flags", 0)
            if not _is_int(flags) or flags < 0:
                return _failure(CUDA_ERROR_INVALID_VALUE, "invalid_value", name)
            if value["enabled"] and not caps["supports_programmatic"]:
                return _failure(CUDA_ERROR_NOT_SUPPORTED, "unsupported_programmatic", name)
            value = {"enabled": value["enabled"], "flags": flags}
        elif name == "priority":
            if not _is_int(value):
                return _failure(CUDA_ERROR_INVALID_VALUE, "invalid_value", name)
            if value != 0 and not caps["supports_priority"]:
                return _failure(CUDA_ERROR_NOT_SUPPORTED, "unsupported_priority", name)
        elif name == "synchronization_policy":
            if not isinstance(value, str) or value not in _SYNC_POLICIES:
                return _failure(CUDA_ERROR_INVALID_VALUE, "invalid_value", name)
            if value != "default" and value not in caps["supported_sync_policies"]:
                return _failure(CUDA_ERROR_NOT_SUPPORTED, "unsupported_sync_policy", name)
        elif name == "mem_sync_domain":
            if not isinstance(value, str) or value != "default":
                return _failure(CUDA_ERROR_NOT_SUPPORTED, "unsupported_mem_sync_domain", name)
        elif name == "access_policy_window" and value is not None:
            if not isinstance(value, dict):
                return _failure(CUDA_ERROR_INVALID_VALUE, "invalid_value", name)
            if not caps["supports_access_policy_window"]:
                return _failure(CUDA_ERROR_NOT_SUPPORTED, "unsupported_access_policy_window", name)
            if not _valid_window(value):
                return _failure(CUDA_ERROR_INVALID_VALUE, "invalid_value", name)
            value = deepcopy(value)

        effective[name] = value

    return {
        "accepted": True,
        "error_code": 0,
        "rejected_attribute": None,
        "error_kind": "",
        "effective": effective,
        "emulated_or_trivial": sorted(trivial),
    }


def plan_launch_ex(config: dict | None, f_valid: bool, *, caps: dict | None = None) -> dict:
    """Check the handle first, then required launch fields, then optional attributes."""
    if f_valid is not True:
        return _failure(CUDA_ERROR_INVALID_HANDLE, "invalid_handle")
    if not isinstance(config, dict):
        return _failure(CUDA_ERROR_INVALID_VALUE, "null_config")

    grid = config.get("grid")
    block = config.get("block")
    smem = config.get("shared_mem_bytes")
    check = validate_launch_config(grid, block, smem)
    if not check["ok"]:
        return _failure(check["error_code"], check["reason"])

    plan = plan_launch_attributes(config.get("attributes"), caps=caps)
    if plan["accepted"]:
        plan.update(launch_grid=tuple(grid), launch_block=tuple(block), launch_smem=int(smem))
    return plan

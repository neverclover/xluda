"""纯 CPU 的 CUDA occupancy 参考模型，所有容量和对齐运算都使用整数。

从仓库根目录导入即可使用，例如

    from tools.occupancy_curve_model import occupancy_max_potential_block_size

    caps = dict(
        max_threads_per_block=1024, max_threads_per_sm=1536,
        hw_slm_bytes=131072, default_dynamic_slm_cap_bytes=49152,
        optin_slm_bytes=98304, regs_per_sm=65536, regs_per_block_limit=65536,
        max_blocks_per_sm=16, warp_size=32, smem_allocation_granularity=256,
        reg_allocation_granularity=256, sm_count=8,
    )
    result = occupancy_max_potential_block_size(0, 0, 16, device_caps=caps)
    # 每个 SM 可驻留 16 个 96 线程的 block，整个设备需要 128 个 block。

    calls = []
    result = occupancy_max_potential_block_size(
        0, 0, 16, device_caps=caps, candidate_blocks=[64, 128, 256],
        callback=lambda b: 16 * b, callback_calls=calls,
    )
    # calls 为 [64, 128, 256]，最佳块大小为 128，最小网格为 96 个 block。

在仓库根目录运行本模块的 CPU 测试，包含固定种子的随机用例和小设备穷举。

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_occupancy_curve_model.py" -v

单个 SM 的驻留数取以下四项的最小值，所有除法均向下取整。
线程数使用 max_threads_per_sm // block_threads，非法块大小对应 0。
SLM 用量按静态与动态字节之和计算。默认预算为静态字节加默认动态上限，
最多为 optin_slm_bytes。启用 opt-in 后直接使用该硬顶。静态超顶时预算为
0，否则以预算除以用量。hw_slm_bytes 和 smem_allocation_granularity 是
必填设备信息，公式直接使用上述预算和实际字节数，不再截断或对齐 SLM。
寄存器先将线程数补齐到完整 warp，乘每线程寄存器数，再将整个 block 的
总量向上对齐一次到 reg_allocation_granularity，以 regs_per_sm 除以该值。
SLM 用量为 0、寄存器用量为 0 或 regs_per_sm 为 0 时，对应项取第四项
max_blocks_per_sm。禁用寄存器限制时也忽略单 block 寄存器上限。

limiting_factor 按下表从上到下取首个匹配项，包括无资源用量时的并列。
前三项均使 num_blocks 为 0。

    static_slm_exceeds    静态 SLM 超过 optin_slm_bytes
    regs_per_block_limit  对齐后的寄存器数超过单 block 上限
    threads_per_block     线程数小于 1 或超过 block、SM 任一上限
    threads               by_threads 达到最小值
    slm                   by_slm 达到最小值
    regs                  by_regs 达到最小值
    max_blocks_per_sm     by_max_blocks 达到最小值

query_max_active_blocks 单独处理调用错误。非正数或超过设备单 block 线程上限
返回 invalid_block_size 和错误码 1。仅超过 SM 容量、默认动态 SLM 上限或
opt-in 总预算等资源不足的查询仍然成功，错误码为 0，驻留数为 0。

搜索默认按 32 的倍数升序枚举，最大化每 SM 驻留线程数 n * block_size，
并列选较小的 block_size。min_grid_size 为填满所有 SM 的 n * sm_count，
sm_count 默认为 1。全部无法驻留时选首个候选，网格和驻留线程数均为 0。
单 block 线程上限小于 32 时须显式传入非空、严格递增的候选列表。
每次搜索固定使用开始时的设备参数。callback(b) 覆盖固定动态 SLM 用量，
返回值必须是非 bool 的非负整数。若回调返回非法值，搜索立即抛出 ValueError，
callback_calls 的记录包含这次调用。
"""


_CAP_MINIMUMS = {
    "max_threads_per_block": 1,
    "max_threads_per_sm": 1,
    "hw_slm_bytes": 0,
    "default_dynamic_slm_cap_bytes": 0,
    "optin_slm_bytes": 0,
    "regs_per_sm": 0,
    "regs_per_block_limit": 1,
    "max_blocks_per_sm": 1,
    "warp_size": 1,
    "smem_allocation_granularity": 1,
    "reg_allocation_granularity": 1,
}


def _check_int(name: str, value: int, minimum: int | None = 0) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be a non-bool integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")


def validate_device_caps(device_caps: dict) -> None:
    """Validate required device limits and the optional positive SM count."""
    if not isinstance(device_caps, dict):
        raise ValueError("device_caps must be a dict")
    for name, minimum in _CAP_MINIMUMS.items():
        if name not in device_caps:
            raise ValueError(f"missing device capability: {name}")
        _check_int(name, device_caps[name], minimum)
    _check_int("sm_count", device_caps.get("sm_count", 1), 1)
    if device_caps["optin_slm_bytes"] < device_caps["default_dynamic_slm_cap_bytes"]:
        raise ValueError("optin_slm_bytes must cover default_dynamic_slm_cap_bytes")


def _validate_resources(static_slm_bytes, dynamic_slm_bytes, regs_per_thread,
                        use_optin_slm, device_caps):
    validate_device_caps(device_caps)
    _check_int("static_slm_bytes", static_slm_bytes)
    _check_int("dynamic_slm_bytes", dynamic_slm_bytes)
    _check_int("regs_per_thread", regs_per_thread)
    if not isinstance(use_optin_slm, bool):
        raise ValueError("use_optin_slm must be a bool")


def _round_up(value: int, multiple: int) -> int:
    return (value + multiple - 1) // multiple * multiple


def max_active_blocks_per_sm(
    static_slm_bytes: int,
    dynamic_slm_bytes: int,
    block_threads: int,
    regs_per_thread: int,
    *,
    use_optin_slm: bool,
    device_caps: dict,
) -> dict:
    """Return the four independent limits, SLM budget and first limiting factor."""
    _validate_resources(static_slm_bytes, dynamic_slm_bytes, regs_per_thread,
                        use_optin_slm, device_caps)
    _check_int("block_threads", block_threads, minimum=None)
    caps = device_caps
    max_blocks = caps["max_blocks_per_sm"]
    valid_threads = 1 <= block_threads <= min(
        caps["max_threads_per_block"], caps["max_threads_per_sm"]
    )
    by_threads = caps["max_threads_per_sm"] // block_threads if valid_threads else 0

    slm_cap = caps["optin_slm_bytes"]
    if static_slm_bytes > slm_cap:
        budget = 0
    elif use_optin_slm:
        budget = slm_cap
    else:
        budget = min(slm_cap, static_slm_bytes + caps["default_dynamic_slm_cap_bytes"])
    used_slm = static_slm_bytes + dynamic_slm_bytes
    by_slm = budget // used_slm if used_slm else max_blocks

    by_regs = max_blocks
    exceeds_reg_limit = False
    if caps["regs_per_sm"] and regs_per_thread and block_threads > 0:
        padded_threads = _round_up(block_threads, caps["warp_size"])
        aligned_regs = _round_up(
            padded_threads * regs_per_thread, caps["reg_allocation_granularity"]
        )
        exceeds_reg_limit = aligned_regs > caps["regs_per_block_limit"]
        by_regs = 0 if exceeds_reg_limit else caps["regs_per_sm"] // aligned_regs

    # min keeps the first key in insertion order on ties.
    limits = {
        "threads": by_threads,
        "slm": by_slm,
        "regs": by_regs,
        "max_blocks_per_sm": max_blocks,
    }
    factor = min(limits, key=limits.__getitem__)
    num_blocks = limits[factor]
    if static_slm_bytes > slm_cap:
        factor = "static_slm_exceeds"
    elif exceeds_reg_limit:
        factor = "regs_per_block_limit"
    elif not valid_threads:
        factor = "threads_per_block"

    return {
        "num_blocks": num_blocks,
        "limiting_factor": factor,
        "by_threads": by_threads,
        "by_slm": by_slm,
        "by_regs": by_regs,
        "by_max_blocks": max_blocks,
        "slm_budget_bytes": budget,
    }


def query_max_active_blocks(
    dynamic_slm_bytes: int,
    block_threads: int,
    static_slm_bytes: int,
    regs_per_thread: int,
    *,
    use_optin_slm: bool = False,
    device_caps: dict,
) -> dict:
    """Report invalid block sizes as CUDA error 1 and resource exhaustion as success."""
    result = max_active_blocks_per_sm(
        static_slm_bytes, dynamic_slm_bytes, block_threads, regs_per_thread,
        use_optin_slm=use_optin_slm, device_caps=device_caps,
    )
    if block_threads <= 0 or block_threads > device_caps["max_threads_per_block"]:
        return {"num_blocks": 0, "error_code": 1, "limiting_factor": "invalid_block_size"}
    return {
        "num_blocks": result["num_blocks"],
        "error_code": 0,
        "limiting_factor": result["limiting_factor"],
    }


def occupancy_max_potential_block_size(
    static_slm_bytes: int,
    dynamic_slm_bytes_fixed: int,
    regs_per_thread: int,
    *,
    candidate_blocks: list[int] | None = None,
    use_optin_slm: bool = False,
    device_caps: dict,
    callback_calls: list[int] | None = None,
    callback=None,
) -> dict:
    """Evaluate each candidate once, using callback(b) in place of fixed dynamic SLM.

    Explicit candidates must be a nonempty, strictly increasing list. Devices
    with fewer than 32 threads per block require explicit candidates. Only
    actual callback invocations are appended to callback_calls.
    """
    _validate_resources(static_slm_bytes, dynamic_slm_bytes_fixed, regs_per_thread,
                        use_optin_slm, device_caps)
    if callback is not None and not callable(callback):
        raise ValueError("callback must be callable")
    if callback_calls is not None and not isinstance(callback_calls, list):
        raise ValueError("callback_calls must be a list")

    # A callback may refresh the caller's device information between candidates.
    caps = device_caps.copy()
    limit = caps["max_threads_per_block"]
    if candidate_blocks is None:
        candidates = range(32, limit + 1, 32)
    else:
        if not isinstance(candidate_blocks, list):
            raise ValueError("candidate_blocks must be a list")
        candidates = tuple(candidate_blocks)
        previous = 0
        for b in candidates:
            _check_int("candidate block size", b, 1)
            if b <= previous or b > limit:
                raise ValueError("candidate sizes must increase within the block limit")
            previous = b
    if not candidates:
        raise ValueError("at least one candidate block size is required")

    best_size = candidates[0]
    best_threads = best_blocks = 0
    for b in candidates:
        dynamic = dynamic_slm_bytes_fixed
        if callback is not None:
            if callback_calls is not None:
                callback_calls.append(b)
            dynamic = callback(b)
        active = max_active_blocks_per_sm(
            static_slm_bytes, dynamic, b, regs_per_thread,
            use_optin_slm=use_optin_slm, device_caps=caps,
        )["num_blocks"]
        threads = active * b
        if threads > best_threads:
            best_size, best_threads, best_blocks = b, threads, active

    return {
        "min_grid_size": best_blocks * caps.get("sm_count", 1),
        "block_size": best_size,
        "max_occupancy_threads": best_threads,
        "candidates_evaluated": len(candidates),
    }

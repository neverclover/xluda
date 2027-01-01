"""Plan exact logical KV page visits for bottom-right attention on the CPU.

From the repository root, plan one query per block and two slots per page::

    from tools.window_block_skip_plan import plan_batch_varlen, plan_window_blocks

    plan = plan_window_blocks(q_len=2, kv_len=6, block_m=1, block_n=2,
                              causal=True, window_left=0, leftpad=2)
    assert plan["blocks"][0]["active_kv_blocks"] == [2]

For a batch, each dict supplies q_len and kv_len. Defaults are causal=True,
window_left=None and leftpad=0. Results retain input order and support JSON::

    import json

    plans = plan_batch_varlen([
        dict(q_len=9, kv_len=5, leftpad=2, window_left=0),
        dict(q_len=3, kv_len=17, causal=False, leftpad=7, window_left=1),
    ], block_m=7, block_n=13)
    assert json.loads(json.dumps(plans, allow_nan=False)) == plans

As in the KV cache path of python/cuda_a770/shims/flash_attn_shim.py,
kv_len includes leftpad slots. There are kv_len - leftpad valid tokens,
but delta = kv_len - q_len uses the full slot count. For 0 <= q_pos < q_len
and 0 <= kv_pos < kv_len, a True entry allows attention exactly when::

    kv_pos >= leftpad
    and (not causal or kv_pos <= q_pos + delta)
    and (window_left is None or window_left < 0
         or kv_pos >= q_pos + delta - window_left)

The shim's diff is kv_pos - (q_pos + delta). Its right window is 0 for
causal attention and unrestricted here otherwise. The left distance is
inclusive. With causal=True, window_left=0 permits only the aligned diagonal
and 1 also permits the preceding slot. Without causality, slots to the right
remain visible even for window_left=0. Padding is always excluded.
When delta is negative, causal rows aligned before slot zero are empty.
The first causal row that can see a slot satisfies q_pos + delta >= leftpad.

Page indices count from slot zero, including padding. Each query block gets
an ascending active_kv_blocks list and its smallest enclosing half-open range
[n_block_start, n_block_end). Every page outside is entirely masked for these
rows. Both endpoint pages of a nonempty range are active. Use the list to
exclude any fully masked interior pages too. An empty list and two None
bounds mean skip all pages. Zero query rows produce no query blocks.

The planner scans exact mask entries one row at a time for reference use.
If leftpad == kv_len, including an empty cache, it preserves the logical
page count and emits empty ranges without allocating per-page or row masks.

Run the CPU matrix, boundary and stress tests from the repository root::

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_window_block_skip_plan.py" -v
"""


def _require_int(name: str, value: int, minimum: int) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _validate_sequence(
    q_len: int, kv_len: int, causal: bool, window_left: int | None, leftpad: int
) -> None:
    _require_int("q_len", q_len, 0)
    _require_int("kv_len", kv_len, 0)
    _require_int("leftpad", leftpad, 0)
    if leftpad > kv_len:
        raise ValueError("leftpad must be <= kv_len")
    if type(causal) is not bool:
        raise ValueError("causal must be a bool")
    if window_left is not None and type(window_left) is not int:
        raise ValueError("window_left must be an integer or None")


def _validate_blocks(block_m: int, block_n: int) -> None:
    _require_int("block_m", block_m, 1)
    _require_int("block_n", block_n, 1)


def reference_mask_row(
    q_pos: int,
    q_len: int,
    kv_len: int,
    *,
    causal: bool,
    window_left: int | None,
    leftpad: int,
) -> list[bool]:
    """Return one boolean per KV slot for a valid zero-based query row."""
    _validate_sequence(q_len, kv_len, causal, window_left, leftpad)
    _require_int("q_pos", q_pos, 0)
    if q_pos >= q_len:
        raise ValueError("q_pos must be < q_len")

    aligned = q_pos + (kv_len - q_len)
    return [
        kv_pos >= leftpad
        and (not causal or kv_pos <= aligned)
        and (window_left is None or window_left < 0 or kv_pos >= aligned - window_left)
        for kv_pos in range(kv_len)
    ]


def plan_window_blocks(
    *,
    q_len: int,
    kv_len: int,
    block_m: int,
    block_n: int,
    causal: bool,
    window_left: int | None = None,
    leftpad: int = 0,
) -> dict:
    """Return exact active pages and the minimal contiguous range per query block."""
    _validate_sequence(q_len, kv_len, causal, window_left, leftpad)
    _validate_blocks(block_m, block_n)
    num_q_blocks = (q_len + block_m - 1) // block_m
    num_kv_blocks = (kv_len + block_n - 1) // block_n

    def active_pages(q_start: int, q_end: int) -> list[int]:
        if leftpad == kv_len:
            return []
        active = [False] * num_kv_blocks
        for q_pos in range(q_start, q_end):
            row = reference_mask_row(
                q_pos, q_len, kv_len,
                causal=causal, window_left=window_left, leftpad=leftpad,
            )
            for b_kv in range(num_kv_blocks):
                if active[b_kv]:
                    continue
                start = b_kv * block_n
                stop = min(start + block_n, kv_len)
                if any(row[kv_pos] for kv_pos in range(start, stop)):
                    active[b_kv] = True

        return [idx for idx, visible in enumerate(active) if visible]

    blocks = []
    for m_idx in range(num_q_blocks):
        q_start = m_idx * block_m
        q_end = min(q_start + block_m, q_len)
        pages = active_pages(q_start, q_end)
        blocks.append({
            "m_block": m_idx,
            "q_start": q_start,
            "q_end": q_end,
            "n_block_start": pages[0] if pages else None,
            "n_block_end": pages[-1] + 1 if pages else None,
            "active_kv_blocks": pages,
        })

    return {
        "q_len": q_len,
        "kv_len": kv_len,
        "block_m": block_m,
        "block_n": block_n,
        "causal": causal,
        "window_left": window_left,
        "leftpad": leftpad,
        "num_q_blocks": num_q_blocks,
        "num_kv_blocks": num_kv_blocks,
        "blocks": blocks,
    }


def plan_batch_varlen(batch_specs: list[dict], *, block_m: int, block_n: int) -> list[dict]:
    """Plan sequences in input order using common query and KV block sizes."""
    if not isinstance(batch_specs, list):
        raise ValueError("batch_specs must be a list")
    _validate_blocks(block_m, block_n)
    plans = []
    for spec in batch_specs:
        if not isinstance(spec, dict) or "q_len" not in spec or "kv_len" not in spec:
            raise ValueError("each sequence must be a dict with q_len and kv_len")
        plans.append(plan_window_blocks(
            q_len=spec["q_len"],
            kv_len=spec["kv_len"],
            block_m=block_m,
            block_n=block_n,
            causal=spec.get("causal", True),
            window_left=spec.get("window_left"),
            leftpad=spec.get("leftpad", 0),
        ))
    return plans

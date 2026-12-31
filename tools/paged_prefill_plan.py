"""CPU reference for ROADMAP Track 2D paged prefill and fi_paged_prefill.

Use plan_batch_prefill to model FlashInfer/FlashAttention KV reads, check each
returned batch with verify_page_runs_bruteforce and its original table row,
then call pack_work_descriptors for split-K scheduling. All logical intervals
are half-open. Each physical page contains block_size token slots.

    >>> row = [5, 9, 2]
    >>> plan = plan_batch_prefill([{"q_len": 3, "kv_len": 10}], [row], 4)
    >>> batch = plan["batches"][0]
    >>> [q["kv_end"] for q in batch["queries"]]
    [8, 9, 10]
    >>> verify_page_runs_bruteforce(batch, row, 4)
    True
    >>> chunks = pack_work_descriptors(plan, max_kv_tile=4)
    >>> [(c["kv_chunk_start"], c["kv_chunk_end"]) for c in chunks if c["q_index"] == 2]
    [(0, 4), (4, 8), (8, 10)]

Decode (q_len=1) and longer prefill rows can share a plan. Use each returned
batch_index to select the original table row, including after skipped rows.
For an early causal window, set q_start_in_kv explicitly. A visible interval
ending at a page boundary never reads the next page, so that page may be -1.

Planning visits one entry per visible page per query. For large KV sequences,
check the page_runs count and final run length directly. The brute-force
verifier scans all kv_len positions for every query and is best suited to
small reference cases.

Public API
    map_logical_pos(pos: int, block_table_row: list[int], block_size: int) -> dict
        Return logical_block, offset_in_block, physical_block and flat_slot.
        The flat slot equals physical_block * block_size + offset_in_block.
    plan_batch_prefill(seq_info: list[dict], block_tables: list[list[int]],
                       block_size: int, *, causal: bool = True) -> dict
        Row i serves sequence i regardless of batch_id. Each sequence needs
        0 <= q_len <= kv_len. Zero-query rows appear only in skipped_batches.
        q_start_in_kv defaults to kv_len - q_len and the entire query window
        must fit in KV. Causal query j sees [0, q_start_in_kv + j + 1),
        including its own position. Noncausal queries see [0, kv_len).
        Runs split at page boundaries. Only visible pages are looked up.
    verify_page_runs_bruteforce(batch_plan: dict, block_table_row: list[int],
                                block_size: int) -> bool
        Check a single batch's declared intervals and ordered physical slots
        token by token. A mismatch or invalid mapping returns False.
    pack_work_descriptors(plan: dict, max_kv_tile: int) -> list[dict]
        Partition each query interval into consecutive tiles of at most
        max_kv_tile tokens, restarting chunk_index at zero for each query.

Block sizes and tile limits must be positive integers. Positions and lengths must be
nonnegative integers. Booleans are invalid integers here. Invalid values
raise ValueError, malformed containers raise TypeError and missing fields
raise KeyError. Access past a table row raises IndexError. NULL_BLOCK_ID
and all other negative page IDs raise ValueError before slot calculation.
The boolean verifier reports these failures as False.

Run the examples and the full offline CPU test suite from the repository root
with Python 3.13. The suite includes a 4096-token KV case, mixed query lengths,
unmapped tail pages, invalid positions and 100 seeded random tile intervals.
    python -B -m doctest tools/paged_prefill_plan.py
    python -B -m unittest discover -s tests/runtime_reliability -p "test_paged_prefill_plan.py" -v
"""

NULL_BLOCK_ID = -1


def _integer(value: int, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def _require_list(value: list, name: str) -> None:
    if not isinstance(value, list):
        raise TypeError(f"{name} must be a list")


def map_logical_pos(pos: int, block_table_row: list[int], block_size: int) -> dict:
    """Look up exactly one token, rejecting holes before computing a slot."""
    _integer(pos, "pos")
    _integer(block_size, "block_size", minimum=1)
    _require_list(block_table_row, "block_table_row")
    logical_block, offset = divmod(pos, block_size)
    if logical_block >= len(block_table_row):
        raise IndexError(
            f"position {pos} needs logical block {logical_block}, "
            f"but block_table_row has {len(block_table_row)} entries"
        )

    phys = block_table_row[logical_block]
    if isinstance(phys, bool) or not isinstance(phys, int):
        raise ValueError(f"physical_block at logical block {logical_block} must be an integer")
    if phys == NULL_BLOCK_ID or phys < 0:
        raise ValueError(f"unmapped_null_block_for_position {pos} (physical_block={phys})")

    return {
        "logical_block": logical_block,
        "offset_in_block": offset,
        "physical_block": phys,
        "flat_slot": phys * block_size + offset,
    }


def _page_runs(row: list[int], block_size: int, start: int, end: int) -> list[dict]:
    """Advance one page at a time, even if adjacent pages reuse a block ID."""
    runs = []
    while start < end:
        mapping = map_logical_pos(start, row, block_size)
        offset = mapping["offset_in_block"]
        stop = min(end, start + block_size - offset)
        runs.append({
            "physical_block": mapping["physical_block"],
            "start_offset": offset,
            "length": stop - start,
            "kv_start": start,
            "kv_end": stop,
        })
        start = stop
    return runs


def plan_batch_prefill(
    seq_info: list[dict],
    block_tables: list[list[int]],
    block_size: int,
    *,
    causal: bool = True,
) -> dict:
    """Plan visible KV pages in input order using absolute query positions."""
    _integer(block_size, "block_size", minimum=1)
    _require_list(seq_info, "seq_info")
    _require_list(block_tables, "block_tables")
    if len(block_tables) != len(seq_info):
        raise ValueError("block_tables must have one row per sequence in seq_info")
    if not isinstance(causal, bool):
        raise ValueError("causal must be a bool")

    batches = []
    skipped_batches = []
    total_queries = 0
    for i, (info, row) in enumerate(zip(seq_info, block_tables)):
        if not isinstance(info, dict):
            raise TypeError(f"seq_info[{i}] must be a dict")
        _require_list(row, f"block_tables[{i}]")
        q_len = _integer(info["q_len"], "q_len")
        kv_len = _integer(info["kv_len"], "kv_len")
        if kv_len < q_len:
            raise ValueError(f"seq_info[{i}] has kv_len < q_len")
        q_start = _integer(info.get("q_start_in_kv", kv_len - q_len), "q_start_in_kv")
        if q_start + q_len > kv_len:
            raise ValueError(f"seq_info[{i}] has q_start_in_kv + q_len > kv_len")
        if q_len == 0:
            skipped_batches.append(i)
            continue

        queries = []
        for j in range(q_len):
            abs_q = q_start + j
            kv_start = 0
            kv_end = abs_q + 1 if causal else kv_len
            if not kv_start <= kv_end <= kv_len:
                raise ValueError(f"invalid KV interval for batch {i}, query {j}")
            queries.append({
                "q_index": j,
                "abs_kv_pos": abs_q,
                "kv_start": kv_start,
                "kv_end": kv_end,
                "page_runs": _page_runs(row, block_size, kv_start, kv_end),
            })
        batches.append({
            "batch_index": i,
            "q_len": q_len,
            "kv_len": kv_len,
            "q_start_in_kv": q_start,
            "queries": queries,
        })
        total_queries += q_len

    return {
        "block_size": block_size,
        "causal": causal,
        "total_queries": total_queries,
        "skipped_batches": skipped_batches,
        "batches": batches,
    }


def _query_interval(query: dict) -> tuple[int, int]:
    start = _integer(query["kv_start"], "kv_start")
    end = _integer(query["kv_end"], "kv_end")
    if end < start:
        raise ValueError("kv_end must be >= kv_start")
    return start, end


def verify_page_runs_bruteforce(
    batch_plan: dict, block_table_row: list[int], block_size: int
) -> bool:
    """Compare every visible token's flat slot with the ordered run expansion."""
    try:
        _integer(block_size, "block_size", minimum=1)
        _require_list(block_table_row, "block_table_row")
        kv_len = _integer(batch_plan["kv_len"], "kv_len")
        queries = batch_plan["queries"]
        _require_list(queries, "queries")
        for query in queries:
            start, end = _query_interval(query)
            if end > kv_len:
                return False
            expected = []
            for kv_idx in range(kv_len):
                if start <= kv_idx < end:
                    slot = map_logical_pos(kv_idx, block_table_row, block_size)
                    expected.append(slot["flat_slot"])

            actual = []
            cursor = start
            _require_list(query["page_runs"], "page_runs")
            for run in query["page_runs"]:
                phys = _integer(run["physical_block"], "physical_block")
                offset = _integer(run["start_offset"], "start_offset")
                length = _integer(run["length"], "length", minimum=1)
                run_start = _integer(run["kv_start"], "run kv_start")
                run_end = _integer(run["kv_end"], "run kv_end")
                # Reused physical pages can hide a logical gap in a slot comparison.
                if run_start != cursor or run_end != cursor + length or run_end > end:
                    return False
                if offset + length > block_size:
                    return False
                first_slot = phys * block_size + offset
                actual.extend(range(first_slot, first_slot + length))
                cursor = run_end
            if cursor != end or actual != expected:
                return False
    except (KeyError, TypeError, ValueError, IndexError):
        return False
    return True


def pack_work_descriptors(plan: dict, max_kv_tile: int) -> list[dict]:
    """Tile the logical KV dimension independently for each query."""
    _integer(max_kv_tile, "max_kv_tile", minimum=1)
    _require_list(plan["batches"], "batches")
    descriptors = []
    for batch in plan["batches"]:
        batch_index = _integer(batch["batch_index"], "batch_index")
        _require_list(batch["queries"], "queries")
        for query in batch["queries"]:
            q_index = _integer(query["q_index"], "q_index")
            start, end = _query_interval(query)
            for chunk_index, s in enumerate(range(start, end, max_kv_tile)):
                descriptors.append({
                    "batch_index": batch_index,
                    "q_index": q_index,
                    "chunk_index": chunk_index,
                    "kv_chunk_start": s,
                    "kv_chunk_end": min(s + max_kv_tile, end),
                })
    return descriptors

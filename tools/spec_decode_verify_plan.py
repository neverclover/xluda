"""CPU reference for P4.2 greedy speculative decoding and paged KV rollback.

greedy_verify uses teacher forcing. For K draft tokens, target_top1[i] is the
target's greedy prediction after committed_prefix + draft_tokens[:i], for
0 <= i <= K. Only the first K+1 predictions are validated and used. At the
first mismatch, subsequent predictions condition on a rejected token. Accept
only the matching prefix of length n and emit it followed by target_top1[n].
This last token is a correction for n < K or a bonus for n == K, including K=0.
The exact result fields are emitted_tokens (a list), accepted_draft_count (n),
num_draft_tokens (K), bonus_emitted (n == K), start_pos (committed_len),
new_committed_len (committed_len + n + 1) and num_committed_new (n + 1).

greedy_verify_batch takes four equally sized sequences and returns rows
(in input order), batch_size, total_draft_tokens, total_accepted_drafts,
total_emitted_tokens and mean_acceptance_rate. The denominator of the rate
is the total number of draft tokens across all rows. Divide total accepted
drafts by that count, or return None for zero drafts, including an empty batch.

plan_paged_kv_rollback models writes to [start_pos, written_end) after a
committed prefix [0, start_pos). Pass the end of the *valid KV* as committed_end.
A correction or bonus counts toward emitted length immediately, but counts
toward valid KV only once its own KV has been written. The plan returns exactly
    next_seq_len = committed_end
    needed_pages_for_commit = ceil(committed_end / page_size)
    kept_block_table = the unchanged prefix of that many physical page IDs
    fully_reclaimable_logical_pages and fully_reclaimable_phys_pages = paired
        lists in ascending logical page order, covering only whole pages
        contained in [committed_end, written_end). A partially written tail
        beyond the retained pages and untouched spare pages are excluded.
    boundary_partial_pages = [] for an aligned end, otherwise a single entry
        for the retained last page with logical_page i, phys_page, and three
        offsets relative to base = i * page_size. valid_tokens_in_page and
        reusable_start_offset both equal committed_end - base. The exclusive
        page_end_offset is min(written_end - base, page_size). The reusable
        interval can be empty. This page stays allocated to the sequence.
    physical_slot_map_for_committed = [pos, physical_page * page_size +
        pos % page_size] pairs for start_pos <= pos < committed_end, or []
        when committed_end - start_pos exceeds 4096 to bound diagnostic work.

Of the physical pages listed for reclamation or boundary reuse, those outside
kept_block_table are fully written pages safe to release. Those inside it are
retained boundary pages. On the next append, start at next_seq_len and use
the kept table as the prefix of the new allocation.

All sequences must be lists or tuples. Tokens, lengths, positions and page IDs
must be nonnegative built-in ints (booleans excluded). The target must supply
at least K+1 predictions. max_len must accommodate the prefix and all emitted
tokens. Rollback requires 0 <= start_pos <= committed_end <= written_end,
positive page_size and distinct page IDs throughout a row covering written_end.
If supplied, max_pages_total must be a positive int, bound the row length and
exceed every page ID. Any violation raises ValueError without displaying input
values, including when a sequence reports an invalid length. Capacity failures
never truncate a step and batch failures return no rows.

Verify a draft and roll back its KV before writing the correction.

    >>> step = greedy_verify([1, 2, 1], [1, 9, 1, 4], committed_len=3, max_len=8)
    >>> step["emitted_tokens"]
    [1, 9]
    >>> start = step["start_pos"]
    >>> plan = plan_paged_kv_rollback([5, 2], start_pos=start, written_end=6,
    ...     committed_end=start + step["accepted_draft_count"], page_size=4)
    >>> plan["next_seq_len"], plan["kept_block_table"]
    (4, [5])

Batch rows can have different draft lengths and capacities.

    >>> batch = greedy_verify_batch([[1, 2], []], [[1, 9, 3], [7]], [3, 0], [5, 1])
    >>> [row["emitted_tokens"] for row in batch["rows"]]
    [[1, 9], [7]]
    >>> batch["mean_acceptance_rate"]
    0.5

Run the examples and full CPU suite from the repository root with Python 3.13.
The suite includes 363 exhaustive greedy comparisons and 200 reproducible KV
layouts. It checks slot maps for 4096 and 4097 new positions across many pages.

    python -B -X utf8 -m doctest tools/spec_decode_verify_plan.py
    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_spec_decode_verify_plan.py" -v
"""


def _sequence_length(value, name) -> int:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{name} must be a list or tuple")
    try:
        return len(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must have a valid nonnegative integer length") from None


def _require_int(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def greedy_verify(draft_tokens, target_top1, *, committed_len: int, max_len: int) -> dict:
    """Accept a contiguous prefix and emit exactly one target prediction."""
    k = _sequence_length(draft_tokens, "draft_tokens")
    predictions = _sequence_length(target_top1, "target_top1")
    _require_int(committed_len, "committed_len")
    _require_int(max_len, "max_len")
    if max_len < committed_len:
        raise ValueError("max_len must cover committed_len")

    if predictions < k + 1:
        raise ValueError("target_top1 must include a prediction after the last draft")
    # Validate even the suffix that cannot be accepted after a mismatch.
    for token in draft_tokens:
        _require_int(token, "draft token")
    for i in range(k + 1):
        _require_int(target_top1[i], "target prediction")

    accepted = 0
    while accepted < k and draft_tokens[accepted] == target_top1[accepted]:
        accepted += 1

    new_len = committed_len + accepted + 1
    if new_len > max_len:
        raise ValueError("max_len cannot accommodate the full verification step")
    emitted = list(draft_tokens[:accepted])
    emitted.append(target_top1[accepted])
    return {
        "emitted_tokens": emitted,
        "accepted_draft_count": accepted,
        "num_draft_tokens": k,
        "bonus_emitted": accepted == k,
        "start_pos": committed_len,
        "new_committed_len": new_len,
        "num_committed_new": len(emitted),
    }


def greedy_verify_batch(
    drafts: list | tuple,
    target_top1_batch: list | tuple,
    committed_lens: list | tuple,
    max_lens: list | tuple,
) -> dict:
    """Verify every row and compute a draft-token-weighted acceptance rate."""
    batch_size = _sequence_length(drafts, "drafts")
    for values, name in (
        (target_top1_batch, "target_top1_batch"),
        (committed_lens, "committed_lens"),
        (max_lens, "max_lens"),
    ):
        if _sequence_length(values, name) != batch_size:
            raise ValueError("batch inputs must have equal lengths")

    inputs = zip(drafts, target_top1_batch, committed_lens, max_lens, strict=True)
    rows = [
        greedy_verify(draft, target, committed_len=start, max_len=limit)
        for draft, target, start, limit in inputs
    ]
    total_drafts = sum(row["num_draft_tokens"] for row in rows)
    total_accepted = sum(row["accepted_draft_count"] for row in rows)
    return {
        "rows": rows,
        "batch_size": len(rows),
        "total_draft_tokens": total_drafts,
        "total_accepted_drafts": total_accepted,
        "total_emitted_tokens": sum(row["num_committed_new"] for row in rows),
        "mean_acceptance_rate": total_accepted / total_drafts if total_drafts else None,
    }


def plan_paged_kv_rollback(
    block_table_row,
    *,
    start_pos: int,
    written_end: int,
    committed_end: int,
    page_size: int,
    max_pages_total: int | None = None,
) -> dict:
    """Keep committed slots in place and identify whole pages safe to reclaim."""
    page_count = _sequence_length(block_table_row, "block_table_row")
    _require_int(start_pos, "start_pos")
    _require_int(written_end, "written_end")
    _require_int(committed_end, "committed_end")
    _require_int(page_size, "page_size", minimum=1)
    if not start_pos <= committed_end <= written_end:
        raise ValueError("expected start_pos <= committed_end <= written_end")
    if page_count * page_size < written_end:
        raise ValueError("block_table_row does not cover written_end")
    if max_pages_total is not None:
        _require_int(max_pages_total, "max_pages_total", minimum=1)
        if page_count > max_pages_total:
            raise ValueError("block_table_row exceeds the page count limit")

    seen = set()
    for page in block_table_row:
        _require_int(page, "physical page ID")
        if max_pages_total is not None and page >= max_pages_total:
            raise ValueError("physical page ID exceeds the page range")
        if page in seen:
            raise ValueError("block_table_row contains duplicate physical pages")
        seen.add(page)

    needed = (committed_end + page_size - 1) // page_size
    kept = list(block_table_row[:needed])
    # Round the left edge up and the right edge down to exclude partial pages.
    reclaimable = list(range(needed, written_end // page_size))
    boundary = []
    valid = committed_end % page_size
    if valid:
        i = needed - 1
        boundary.append({
            "logical_page": i,
            "phys_page": kept[i],
            "valid_tokens_in_page": valid,
            "reusable_start_offset": valid,
            "page_end_offset": min(written_end - i * page_size, page_size),
        })

    slots = []
    if committed_end - start_pos <= 4096:
        for pos in range(start_pos, committed_end):
            page, offset = divmod(pos, page_size)
            slots.append([pos, kept[page] * page_size + offset])

    return {
        "next_seq_len": committed_end,
        "needed_pages_for_commit": needed,
        "kept_block_table": kept,
        "fully_reclaimable_logical_pages": reclaimable,
        "fully_reclaimable_phys_pages": [block_table_row[i] for i in reclaimable],
        "boundary_partial_pages": boundary,
        "physical_slot_map_for_committed": slots,
    }

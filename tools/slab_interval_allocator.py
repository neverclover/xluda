"""纯 CPU、同步且确定性的 slab 区间分配参考模型。

本模型精确维护每个 slab 内的字节区间 ``[offset, size)``。普通请求只
使用普通 slab，大请求（请求大小达到 ``large_threshold_bytes`` 或超过
普通 slab 容量）只使用 large slab。候选区间采用确定性的 best-fit，候选
评分为 ``(aligned_off - off) + rem_after``，即对齐产生的头部损耗加尾部
剩余空间，分数相同再按 ``(slab_id, aligned_off)`` 排序。

空 slab 进入有界缓存。缓存修剪优先驱逐 ``last_free_tick`` 最小者，时间
由公开操作推进的单调整数 tick 模拟，因此相同输入序列始终得到相同结果。
``trim_to`` 只释放空 slab，活跃 slab 永远保留。该模块只依赖 Python 标准库，
不触碰设备内存，也不依赖 wall-clock。

Usage and verification are intentionally small and synchronous. Construct
``SlabAllocator`` with byte capacities, call ``alloc`` and ``free`` with the
returned allocation id, and use ``trim_to`` for explicit cache pressure.
The reliability suite exercises alignment, VA disjointness, coalescing, LRU
limits, pressure failures, and deterministic randomized accounting.
"""

from __future__ import annotations

from typing import Any


class SlabAllocator:
    """Deterministic interval allocator with small and large slab classes."""

    def __init__(
        self,
        *,
        slab_size_bytes: int = 16 * 1024 * 1024,
        align_bytes: int = 64,
        large_threshold_bytes: int = 4 * 1024 * 1024,
        max_cached_slabs: int = 2,
        max_cached_bytes: int = 64 * 1024 * 1024,
        large_slab_size_bytes: int | None = None,
        max_total_slabs: int | None = None,
    ) -> None:
        self._positive_int("slab_size_bytes", slab_size_bytes)
        self._positive_int("align_bytes", align_bytes)
        self._positive_int("large_threshold_bytes", large_threshold_bytes)
        self._nonnegative_int("max_cached_slabs", max_cached_slabs)
        self._nonnegative_int("max_cached_bytes", max_cached_bytes)
        if slab_size_bytes % align_bytes:
            raise ValueError("slab_size_bytes must be divisible by align_bytes")
        if not self._is_power_of_two(align_bytes):
            raise ValueError("align_bytes must be a power of two")
        if large_slab_size_bytes is None:
            large_slab_size_bytes = max(slab_size_bytes, 32 * 1024 * 1024)
        elif type(large_slab_size_bytes) is not int or large_slab_size_bytes <= 0:
            raise ValueError("large_slab_size_bytes must be a positive int")
        if large_slab_size_bytes < slab_size_bytes:
            raise ValueError("large_slab_size_bytes must be >= slab_size_bytes")
        if large_slab_size_bytes % align_bytes:
            raise ValueError("large_slab_size_bytes must be divisible by align_bytes")
        if max_total_slabs is not None:
            if type(max_total_slabs) is not int or max_total_slabs < 1:
                raise ValueError("max_total_slabs must be None or an int >= 1")

        self.slab_size_bytes = slab_size_bytes
        self.align_bytes = align_bytes
        self.large_threshold_bytes = large_threshold_bytes
        self.max_cached_slabs = max_cached_slabs
        self.max_cached_bytes = max_cached_bytes
        self.large_slab_size_bytes = large_slab_size_bytes
        self.max_total_slabs = max_total_slabs

        self._slabs: dict[int, dict[str, Any]] = {}
        self._allocations: dict[int, dict[str, Any]] = {}
        self._next_slab_id = 1
        self._next_alloc_id = 1
        self._next_va = 0
        self._tick = 0
        self.total_os_slabs_allocated = 0
        self.total_os_slabs_released = 0

    @staticmethod
    def _is_power_of_two(value: int) -> bool:
        return value > 0 and (value & (value - 1)) == 0

    @staticmethod
    def _positive_int(name: str, value: object) -> None:
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive int")

    @staticmethod
    def _nonnegative_int(name: str, value: object) -> None:
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a non-negative int")

    @staticmethod
    def _align_up(value: int, align: int) -> int:
        return ((value + align - 1) // align) * align

    def _advance(self) -> None:
        self._tick += 1

    def _is_empty(self, slab: dict[str, Any]) -> bool:
        return slab["free_intervals"] == [(0, slab["size_bytes"])]

    def _empty_slabs(self) -> list[dict[str, Any]]:
        return [slab for slab in self._slabs.values() if self._is_empty(slab)]

    def _release_slab(self, slab_id: int) -> None:
        slab = self._slabs.get(slab_id)
        if slab is None:
            return
        if not self._is_empty(slab):
            raise ValueError("cannot release a slab with active allocations")
        del self._slabs[slab_id]
        self.total_os_slabs_released += 1

    def _eviction_key(self, slab: dict[str, Any]) -> tuple[int, int]:
        # Oldest tick first. For equal ticks, larger slab_id is evicted first.
        return (slab["last_free_tick"], -slab["slab_id"])

    def _trim_cache_limits(self) -> list[int]:
        released: list[int] = []
        while True:
            empty = self._empty_slabs()
            empty_bytes = sum(s["size_bytes"] for s in empty)
            if len(empty) <= self.max_cached_slabs and empty_bytes <= self.max_cached_bytes:
                return released
            victim = min(empty, key=self._eviction_key)
            released.append(victim["slab_id"])
            self._release_slab(victim["slab_id"])

    def _release_oldest_empty_for_capacity(self) -> int | None:
        empty = self._empty_slabs()
        if not empty:
            return None
        victim = min(empty, key=self._eviction_key)
        slab_id = victim["slab_id"]
        self._release_slab(slab_id)
        return slab_id

    def _make_slab(self, size_bytes: int, is_large: bool) -> dict[str, Any]:
        if self.max_total_slabs is not None and len(self._slabs) >= self.max_total_slabs:
            while len(self._slabs) >= self.max_total_slabs:
                if self._release_oldest_empty_for_capacity() is None:
                    raise MemoryError("max_total_slabs reached with no empty slab")
        va_base = self._align_up(self._next_va, self.align_bytes)
        self._next_va = va_base + size_bytes
        slab_id = self._next_slab_id
        self._next_slab_id += 1
        slab = {
            "slab_id": slab_id,
            "size_bytes": size_bytes,
            "va_base": va_base,
            "free_intervals": [(0, size_bytes)],
            "is_large": is_large,
            "last_free_tick": self._tick,
        }
        self._slabs[slab_id] = slab
        self.total_os_slabs_allocated += 1
        return slab

    def _candidate(
        self, size_bytes: int, align: int, is_large: bool
    ) -> tuple[dict[str, Any], int] | None:
        best: tuple[tuple[int, int, int], dict[str, Any], int] | None = None
        for slab in self._slabs.values():
            if slab["is_large"] != is_large:
                continue
            for off, length in slab["free_intervals"]:
                aligned_off = self._align_up(off, align)
                end = off + length
                if aligned_off + size_bytes > end:
                    continue
                rem_after = end - (aligned_off + size_bytes)
                score = ((aligned_off - off) + rem_after, slab["slab_id"], aligned_off)
                if best is None or score < best[0]:
                    best = (score, slab, aligned_off)
        if best is None:
            return None
        return best[1], best[2]

    def _place(
        self, slab: dict[str, Any], aligned_off: int, size_bytes: int
    ) -> None:
        end = aligned_off + size_bytes
        new_intervals: list[tuple[int, int]] = []
        found = False
        for off, length in slab["free_intervals"]:
            interval_end = off + length
            if off <= aligned_off and end <= interval_end and not found:
                found = True
                if aligned_off > off:
                    new_intervals.append((off, aligned_off - off))
                if end < interval_end:
                    new_intervals.append((end, interval_end - end))
            else:
                new_intervals.append((off, length))
        if not found:
            raise RuntimeError("allocation candidate disappeared")
        slab["free_intervals"] = new_intervals

    def alloc(self, size_bytes: int, align_bytes: int | None = None) -> dict[str, Any]:
        self._advance()
        self._positive_int("size_bytes", size_bytes)
        if align_bytes is None:
            align = self.align_bytes
        else:
            if type(align_bytes) is not int or align_bytes <= 0:
                raise ValueError("align_bytes must be a positive int")
            if not self._is_power_of_two(align_bytes) or align_bytes > self.slab_size_bytes:
                raise ValueError("align_bytes must be a power of two no larger than slab_size_bytes")
            align = align_bytes

        is_large = size_bytes >= self.large_threshold_bytes or size_bytes > self.slab_size_bytes
        candidate = self._candidate(size_bytes, align, is_large)
        if candidate is None:
            if is_large:
                capacity = max(
                    self.large_slab_size_bytes,
                    self._align_up(size_bytes, self.align_bytes),
                )
            else:
                capacity = self.slab_size_bytes
            slab = self._make_slab(capacity, is_large)
            aligned_off = self._align_up(0, align)
        else:
            slab, aligned_off = candidate

        self._place(slab, aligned_off, size_bytes)
        alloc_id = self._next_alloc_id
        self._next_alloc_id += 1
        record = {
            "alloc_id": alloc_id,
            "slab_id": slab["slab_id"],
            "va_offset": slab["va_base"] + aligned_off,
            "slab_offset": aligned_off,
            "size": size_bytes,
            "align": align,
            "is_large": is_large,
        }
        self._allocations[alloc_id] = {
            "alloc_id": alloc_id,
            "slab_id": slab["slab_id"],
            "slab_offset": aligned_off,
            "size": size_bytes,
            "align": align,
            "is_large": is_large,
        }
        return dict(record)

    @staticmethod
    def _insert_and_coalesce(
        intervals: list[tuple[int, int]], new_off: int, new_len: int
    ) -> list[tuple[int, int]]:
        all_intervals = list(intervals) + [(new_off, new_len)]
        all_intervals.sort()
        merged: list[tuple[int, int]] = []
        for off, length in all_intervals:
            if not merged:
                merged.append((off, length))
                continue
            prev_off, prev_len = merged[-1]
            prev_end = prev_off + prev_len
            if off <= prev_end:
                end = max(prev_end, off + length)
                merged[-1] = (prev_off, end - prev_off)
            else:
                merged.append((off, length))
        return merged

    def free(self, alloc_id: int) -> dict[str, Any]:
        self._advance()
        if type(alloc_id) is not int or alloc_id not in self._allocations:
            raise ValueError("unknown or already freed alloc_id")
        record = self._allocations.pop(alloc_id)
        slab = self._slabs.get(record["slab_id"])
        if slab is None:
            raise RuntimeError("allocation refers to a released slab")
        slab["free_intervals"] = self._insert_and_coalesce(
            slab["free_intervals"], record["slab_offset"], record["size"]
        )
        slab_now_empty = self._is_empty(slab)
        released = False
        if slab_now_empty:
            slab["last_free_tick"] = self._tick
            if self.max_cached_slabs == 0 or self.max_cached_bytes == 0:
                self._release_slab(slab["slab_id"])
                released = True
            else:
                self._trim_cache_limits()
                released = slab["slab_id"] not in self._slabs
        return {
            "alloc_id": alloc_id,
            "slab_id": record["slab_id"],
            "slab_now_empty": slab_now_empty,
            "slab_released_to_os": released,
            "freed_intervals_count": (
                len(self._slabs[record["slab_id"]]["free_intervals"])
                if record["slab_id"] in self._slabs
                else 1
            ),
        }

    def trim_to(self, target_cached_bytes: int) -> dict[str, Any]:
        self._advance()
        self._nonnegative_int("target_cached_bytes", target_cached_bytes)
        released: list[int] = []
        released_bytes = 0
        while True:
            empty = self._empty_slabs()
            cached_bytes = sum(s["size_bytes"] for s in empty)
            if cached_bytes <= target_cached_bytes:
                break
            victim = min(empty, key=self._eviction_key)
            released.append(victim["slab_id"])
            released_bytes += victim["size_bytes"]
            self._release_slab(victim["slab_id"])
        return {
            "released_slab_ids": sorted(released),
            "released_bytes": released_bytes,
            "cached_empty_bytes_after": sum(s["size_bytes"] for s in self._empty_slabs()),
            "cached_empty_count_after": len(self._empty_slabs()),
        }

    def release_all_empty(self) -> list[int]:
        self._advance()
        released = sorted(s["slab_id"] for s in self._empty_slabs())
        for slab_id in released:
            self._release_slab(slab_id)
        return released

    def stats(self) -> dict[str, int]:
        self._advance()
        empty = self._empty_slabs()
        active_bytes = sum(record["size"] for record in self._allocations.values())
        free_bytes = sum(
            length
            for slab in self._slabs.values()
            for _, length in slab["free_intervals"]
        )
        reserved = sum(slab["size_bytes"] for slab in self._slabs.values())
        return {
            "live_slabs": len(self._slabs),
            "live_large_slabs": sum(1 for slab in self._slabs.values() if slab["is_large"]),
            "live_small_slabs": sum(1 for slab in self._slabs.values() if not slab["is_large"]),
            "cached_empty_slabs": len(empty),
            "cached_empty_bytes": sum(slab["size_bytes"] for slab in empty),
            "active_allocations": len(self._allocations),
            "active_bytes": active_bytes,
            "reserved_bytes": reserved,
            "free_bytes": free_bytes,
            "total_os_slabs_allocated": self.total_os_slabs_allocated,
            "total_os_slabs_released": self.total_os_slabs_released,
        }

    def check_invariants(self) -> list[str]:
        self._advance()
        errors: list[str] = []
        active_by_slab: dict[int, list[dict[str, Any]]] = {}
        for record in self._allocations.values():
            slab = self._slabs.get(record["slab_id"])
            if slab is None:
                errors.append(f"allocation {record['alloc_id']} references missing slab")
                continue
            active_by_slab.setdefault(record["slab_id"], []).append(record)
            off = record["slab_offset"]
            end = off + record["size"]
            if off < 0 or end > slab["size_bytes"]:
                errors.append(f"allocation {record['alloc_id']} out of bounds")
            if off % record["align"]:
                errors.append(f"allocation {record['alloc_id']} is misaligned")

        for slab_id, slab in self._slabs.items():
            intervals = slab["free_intervals"]
            previous_end = 0
            free_sum = 0
            for index, (off, length) in enumerate(intervals):
                if type(off) is not int or type(length) is not int or length <= 0:
                    errors.append(f"slab {slab_id} has invalid free interval")
                    continue
                if off < 0 or off + length > slab["size_bytes"]:
                    errors.append(f"slab {slab_id} free interval out of bounds")
                if index and off <= previous_end:
                    errors.append(f"slab {slab_id} free intervals overlap or touch")
                previous_end = off + length
                free_sum += length
            active = active_by_slab.get(slab_id, [])
            ordered = sorted(active, key=lambda r: r["slab_offset"])
            active_sum = 0
            previous_active_end = -1
            for record in ordered:
                off = record["slab_offset"]
                end = off + record["size"]
                if off < previous_active_end:
                    errors.append(f"slab {slab_id} active allocations overlap")
                previous_active_end = max(previous_active_end, end)
                active_sum += record["size"]
                for free_off, free_len in intervals:
                    if off < free_off + free_len and free_off < end:
                        errors.append(f"slab {slab_id} active/free overlap")
                        break
            if active_sum + free_sum != slab["size_bytes"]:
                errors.append(f"slab {slab_id} accounting mismatch")

        cached = self._empty_slabs()
        cached_bytes = sum(slab["size_bytes"] for slab in cached)
        if len(cached) > self.max_cached_slabs:
            errors.append("cached empty slab count exceeds limit")
        if cached_bytes > self.max_cached_bytes:
            errors.append("cached empty slab bytes exceed limit")
        if len(cached) != sum(1 for slab in self._slabs.values() if self._is_empty(slab)):
            errors.append("cached empty slab count mismatch")
        active_total = sum(record["size"] for record in self._allocations.values())
        free_total = sum(
            length for slab in self._slabs.values() for _, length in slab["free_intervals"]
        )
        reserved = sum(slab["size_bytes"] for slab in self._slabs.values())
        if active_total + free_total != reserved:
            errors.append("global accounting mismatch")
        return errors

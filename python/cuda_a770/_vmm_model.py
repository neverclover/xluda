"""CPU reference for ROADMAP P3.3 VMM access semantics and Principle 5 Tier-1.

This model tracks half-open byte ranges [start, end), physical handle references
and page permissions for cuMemCreate, cuMemMap, cuMemSetAccess, cuMemUnmap
and cuMemRelease. It allocates no device memory and makes no driver calls.
The default read/write access follows XLUDA's a770_vmm_map. The flags and the
rule against releasing a mapped handle are part of this model's contract.

Public API (sizes, addresses, offsets, flags and IDs are integers, excluding bool)

* round_up_to_granularity(size, granularity) -> int rounds positive sizes up.
* VMMModel(granularity=2*1024*1024, va_base=0x100000000, va_size=1<<34)
  requires a positive granularity, aligned nonnegative base and aligned positive
  size. Each instance has its own VA space and monotonically increasing IDs.
* reserve(size) -> dict rounds up and takes the first fitting VA interval.
  create_physical(alloc_size) -> int rounds up and returns a new handle ID.
* map(va_start, size, handle_id, offset=0) -> dict maps an aligned physical
  slice into one reservation without overlapping another mapping.
* set_access(va_start, size, flags) -> dict sets ACCESS_READ (1), ACCESS_WRITE
  (2) or ACCESS_RW (3) on a fully mapped aligned range, including adjacent maps.
  get_effective_access(addr) -> int | None queries one byte. The last write
  wins, with ACCESS_RW as the default and None for an unmapped byte.
* unmap(va_start, size) -> dict requires one exact aligned mapping. It drops
  contained access records and retains records crossing its boundaries. A new
  map writes a fresh RW record so old permissions cannot leak into it.
* release_physical(handle_id) -> dict requires zero mapping references.
  unmap_and_free_reservation(va_start, size) -> dict requires an exact, empty
  reservation after rounding size up. It clips access records to preserve
  neighboring permissions and never implicitly unmaps memory.

Invalid configuration or rounding inputs raise ValueError. A non-integer
query address raises TypeError. Operations returning dicts report success or
failure via ok and a symbolic reason, with no state change on failure. The
CUDA_ERROR_* constants are CUresult references only. Partial unmaps and frees
are unsupported. Treat the public state containers as read-only diagnostics.

Example with two pages and a read-only first page

>>> vm = VMMModel(granularity=4096)
>>> start = vm.reserve(8192)["va_start"]
>>> handle = vm.create_physical(8192)
>>> vm.map(start, 8192, handle)["ok"]
True
>>> vm.set_access(start, 4096, ACCESS_READ)["ok"]
True
>>> vm.get_effective_access(start), vm.get_effective_access(start + 4096)
(1, 3)

Unmap the whole mapping before releasing its handle and reservation. A reused
address has no permissions until mapped again, then starts with ACCESS_RW.

>>> vm.unmap(start, 4096)["reason"]
'partial_unmap_not_supported'
>>> vm.unmap(start, 8192)["ok"]
True
>>> vm.release_physical(handle)["ok"]
True
>>> vm.unmap_and_free_reservation(start, 8192)["ok"]
True
>>> reused = vm.reserve(8192)["va_start"]
>>> reused == start and vm.get_effective_access(reused) is None
True
>>> vm.map(reused, 8192, vm.create_physical(8192))["ok"]
True
>>> vm.get_effective_access(reused) == ACCESS_RW
True

Run the offline CPU tests from the repository root with
python -B -m unittest discover -s tests/runtime_reliability -p "test_vmm_model.py" -v

Append -k test_seeded_random_state_machine_500_steps to replay the stress test.
It uses seed 0xA770 and checks mapping boundaries, handle reference counts
and every byte's effective permissions after each of 500 operations.
"""

from collections.abc import Iterator


ACCESS_READ = 1
ACCESS_WRITE = 2
ACCESS_RW = ACCESS_READ | ACCESS_WRITE

CUDA_ERROR_INVALID_VALUE = 1
CUDA_ERROR_INVALID_HANDLE = 400
CUDA_ERROR_INVALID_ADDRESS_SPACE = 717


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def round_up_to_granularity(size: int, granularity: int) -> int:
    if not _is_int(size) or size <= 0:
        raise ValueError("size must be a positive integer")
    if not _is_int(granularity) or granularity <= 0:
        raise ValueError("granularity must be a positive integer")
    return ((size + granularity - 1) // granularity) * granularity


class VMMModel:
    """Track reservations, mappings, permissions and handles in one VA space."""

    def __init__(
        self,
        granularity: int = 2 * 1024 * 1024,
        va_base: int = 0x100000000,
        va_size: int = 1 << 34,
    ) -> None:
        if not _is_int(granularity) or granularity <= 0:
            raise ValueError("granularity must be a positive integer")
        if not _is_int(va_base) or va_base < 0 or va_base % granularity:
            raise ValueError("va_base must be a nonnegative multiple of granularity")
        if not _is_int(va_size) or va_size <= 0 or va_size % granularity:
            raise ValueError("va_size must be a positive multiple of granularity")

        self.granularity = granularity
        self.va_base = va_base
        self.va_size = va_size
        self.physical_handles: dict[int, dict] = {}
        self.reserved_ranges: list[tuple[int, int]] = []
        self.mappings: list[dict] = []
        self.access_table: list[tuple[int, int, int]] = []
        self._next_handle_id = 1
        self._next_map_id = 1

    def reserve(self, size: int) -> dict:
        alloc_size = round_up_to_granularity(size, self.granularity)
        candidate = self.va_base
        for start, end in sorted(self.reserved_ranges):
            if candidate + alloc_size <= start:
                break
            candidate = end

        if candidate + alloc_size > self.va_base + self.va_size:
            return {
                "ok": False,
                "va_start": None,
                "size": 0,
                "reason": "out_of_virtual_address_space",
            }
        self.reserved_ranges.append((candidate, candidate + alloc_size))
        return {"ok": True, "va_start": candidate, "size": alloc_size, "reason": "reserved"}

    def create_physical(self, alloc_size: int) -> int:
        size = round_up_to_granularity(alloc_size, self.granularity)
        handle_id = self._next_handle_id
        self._next_handle_id += 1
        self.physical_handles[handle_id] = {
            "alloc_size": size,
            "mapped_refs": 0,
            "released": False,
        }
        return handle_id

    def _live_handle(self, handle_id: int) -> dict | None:
        handle = self.physical_handles.get(handle_id) if _is_int(handle_id) else None
        if handle is None or handle["released"]:
            return None
        return handle

    def _aligned_range(self, start: int, size: int) -> bool:
        return (
            _is_int(start)
            and start % self.granularity == 0
            and _is_int(size)
            and size > 0
            and size % self.granularity == 0
        )

    def _mapped_ranges(self) -> Iterator[tuple[int, int]]:
        for mapping in self.mappings:
            start = mapping["va_start"]
            yield start, start + mapping["size"]

    def _overlaps_mapping(self, start: int, end: int) -> bool:
        return any(start < hi and lo < end for lo, hi in self._mapped_ranges())

    def map(self, va_start: int, size: int, handle_id: int, offset: int = 0) -> dict:
        if (
            not self._aligned_range(va_start, size)
            or not _is_int(offset)
            or offset < 0
            or offset % self.granularity
        ):
            return {"ok": False, "reason": "alignment_or_size_invalid"}
        handle = self._live_handle(handle_id)
        if handle is None:
            return {"ok": False, "reason": "invalid_or_released_handle"}
        if offset + size > handle["alloc_size"]:
            return {"ok": False, "reason": "physical_range_exceeds_allocation"}
        end = va_start + size
        if not any(lo <= va_start and end <= hi for lo, hi in self.reserved_ranges):
            return {"ok": False, "reason": "va_not_reserved"}
        if self._overlaps_mapping(va_start, end):
            return {"ok": False, "reason": "va_already_mapped"}

        map_id = self._next_map_id
        self._next_map_id += 1
        self.mappings.append({
            "map_id": map_id,
            "handle": handle_id,
            "va_start": va_start,
            "size": size,
            "offset": offset,
            "flags": ACCESS_RW,
        })
        handle["mapped_refs"] += 1
        self.access_table.append((va_start, end, ACCESS_RW))
        return {"ok": True, "map_id": map_id, "reason": "mapped"}

    def _fully_mapped(self, start: int, end: int) -> bool:
        spans = sorted(
            (lo, hi) for lo, hi in self._mapped_ranges() if lo < end and start < hi
        )
        # cursor is the first byte not covered by the merged prefix.
        cursor = start
        for lo, hi in spans:
            if lo > cursor:
                return False
            cursor = max(cursor, hi)
            if cursor >= end:
                return True
        return False

    def set_access(self, va_start: int, size: int, flags: int) -> dict:
        if not _is_int(flags) or flags not in (ACCESS_READ, ACCESS_WRITE, ACCESS_RW):
            return {"ok": False, "reason": "invalid_access_flags"}
        if not self._aligned_range(va_start, size):
            return {"ok": False, "reason": "alignment_or_size_invalid"}
        end = va_start + size
        if not self._fully_mapped(va_start, end):
            return {"ok": False, "reason": "range_not_fully_mapped"}

        self.access_table.append((va_start, end, flags))
        return {"ok": True, "reason": "access_set", "flags": flags}

    def get_effective_access(self, addr: int) -> int | None:
        if not _is_int(addr):
            raise TypeError("addr must be an integer byte address")
        if not self._overlaps_mapping(addr, addr + 1):
            return None
        for start, end, flags in reversed(self.access_table):
            if start <= addr < end:
                return flags
        return ACCESS_RW

    def unmap(self, va_start: int, size: int) -> dict:
        if not self._aligned_range(va_start, size):
            return {"ok": False, "reason": "alignment_or_size_invalid"}
        end = va_start + size
        # Mappings are disjoint, so any non-exact overlap rules out a match.
        for index, (lo, hi) in enumerate(self._mapped_ranges()):
            if lo == va_start and hi == end:
                break
            if va_start < hi and lo < end:
                return {"ok": False, "reason": "partial_unmap_not_supported"}
        else:
            return {"ok": False, "reason": "mapping_not_found"}

        mapping = self.mappings.pop(index)
        handle = self.physical_handles[mapping["handle"]]
        handle["mapped_refs"] -= 1
        assert handle["mapped_refs"] >= 0, "negative physical mapping reference count"
        self.access_table[:] = [
            (lo, hi, flags)
            for lo, hi, flags in self.access_table
            if not (va_start <= lo and hi <= end)
        ]
        return {"ok": True, "reason": "unmapped"}

    def release_physical(self, handle_id: int) -> dict:
        handle = self._live_handle(handle_id)
        if handle is None:
            return {"ok": False, "reason": "invalid_or_released_handle"}
        if handle["mapped_refs"] > 0:
            return {"ok": False, "reason": "handle_still_mapped"}
        handle["released"] = True
        return {"ok": True, "reason": "released"}

    def unmap_and_free_reservation(self, va_start: int, size: int) -> dict:
        alloc_size = round_up_to_granularity(size, self.granularity)
        if not _is_int(va_start) or va_start % self.granularity:
            return {"ok": False, "reason": "partial_or_unaligned_free_not_supported"}
        end = va_start + alloc_size
        if (va_start, end) not in self.reserved_ranges:
            if any(va_start < hi and lo < end for lo, hi in self.reserved_ranges):
                return {"ok": False, "reason": "partial_or_unaligned_free_not_supported"}
            return {"ok": False, "reason": "invalid_address_range"}
        if self._overlaps_mapping(va_start, end):
            return {"ok": False, "reason": "memory_still_mapped"}

        self.reserved_ranges.remove((va_start, end))
        # Access writes can span reservations. Keep both outside pieces in
        # their original write order so neighboring permissions stay intact.
        remaining = []
        for lo, hi, flags in self.access_table:
            if lo < va_start:
                remaining.append((lo, min(hi, va_start), flags))
            if hi > end:
                remaining.append((max(lo, end), hi, flags))
        self.access_table[:] = remaining
        return {"ok": True, "reason": "unreserved"}

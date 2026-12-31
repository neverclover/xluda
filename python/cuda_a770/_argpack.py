"""Compile and pack x86-64 C argument blocks for ESIMD kernels.

ROADMAP Phase 2 Track 2A covers _KernelSpec support for struct_args blobs.
This module computes natural C offsets, including tail padding. All struct
formats start with "<" for little-endian standard sizes. The compiled offsets
supply all alignment and padding. A ptr is an unsigned 64-bit address.
It neither dereferences addresses nor loads a GPU runtime.

build_layout(fields: Iterable[dict]) -> StructLayout
    Compile a nonempty iterable of fields into frozen StructLayout and
    FieldLayout records. Each field has a unique identifier "name", a "type"
    from SCALAR_TYPES or a nested {"struct": fields} or ("struct", fields)
    descriptor, and an optional positive integer "count" (default 1).
    Arrays use the element alignment and the full padded element stride.
    Nested types normalize to "struct" with a child layout in field.nested.
    Only individual scalar fields have a non-None field.struct_char.
    Invalid descriptions raise ValueError.
field_offsets(layout: StructLayout) -> dict[str, int]
    Return byte offsets relative to the start of this struct.
pack_struct(layout: StructLayout, values: Mapping[str, object] | Sequence,
            *, allow_nonfinite: bool = False) -> bytes
    Supply exactly the named fields or a positional sequence in field order.
    Nested structs follow the same rule. Only count > 1 takes an array
    (list or tuple). A scalar with count == 1 always takes a single number,
    never a one-element list. Padding is zero. Integers and pointers require
    int, floats take int or float, and bool is excluded. NaN and infinity
    require explicit opt-in, including in nested structs and arrays.
    Wrong value types raise TypeError. Key, length and range errors raise
    ValueError.
unpack_struct(layout: StructLayout, data: bytes | bytearray | memoryview) -> dict
    Decode structs to dicts, arrays to lists and numbers to int or float.
    Data must have exactly layout.size bytes or ValueError is raised.
    A memoryview must also have length layout.size.

Compile a layout once and reuse it for multiple launches. Threads can share
the frozen layout because each pack call allocates its own buffer. Keep input
values and buffers stable for the duration of each call.

Example::

    layout = build_layout([{"name": "src", "type": "ptr"},
                           {"name": "dims", "type": "u32", "count": 2}])
    blob = pack_struct(layout, {"src": 0x1000, "dims": [32, 64]})
    assert blob == pack_struct(layout, (0x1000, (32, 64)))
    assert field_offsets(layout) == {"src": 0, "dims": 8}
    assert unpack_struct(layout, blob)["dims"] == [32, 64]

Run the full CPU suite from the repository root::

    python -B -m unittest discover -s tests/runtime_reliability -p "test_argpack.py" -v

To run only the ABI boundary and stress tests, append -k ArgPackBoundaryTests
to that command. They check explicit formats, nested arrays, odd-length array
padding, a 100-field round trip in under 0.2 seconds and 16 concurrent workers.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import math
import struct


SCALAR_TYPES = {
    "u8": (1, 1, "B"),
    "i8": (1, 1, "b"),
    "u16": (2, 2, "H"),
    "i16": (2, 2, "h"),
    "u32": (4, 4, "I"),
    "i32": (4, 4, "i"),
    "u64": (8, 8, "Q"),
    "i64": (8, 8, "q"),
    "f32": (4, 4, "f"),
    "f64": (8, 8, "d"),
    "ptr": (8, 8, "Q"),
}


@dataclass(frozen=True)
class FieldLayout:
    name: str
    type: object
    offset: int
    size: int
    align: int
    count: int
    elem_size: int
    struct_char: str | None
    nested: object | None


@dataclass(frozen=True)
class StructLayout:
    fields: tuple[FieldLayout, ...]
    size: int
    align: int


def _align_up(end: int, align: int) -> int:
    return (end + align - 1) // align * align


def build_layout(fields: Iterable[dict]) -> StructLayout:
    """Compile the fields in declaration order, normalizing nested types to 'struct'."""
    return _build_layout(fields, set())


def _build_layout(fields: Iterable[dict], ancestors: set[int]) -> StructLayout:
    if id(fields) in ancestors:
        raise ValueError("recursive struct definitions cannot be stored by value")
    try:
        specs = iter(fields)
    except TypeError as exc:
        raise ValueError("expected an iterable of field dictionaries") from exc

    result = []
    names = set()
    end = 0
    max_align = 1
    for index, spec in enumerate(specs):
        if not isinstance(spec, dict):
            raise ValueError(f"field {index} must be a dictionary")
        name = spec.get("name")
        if not isinstance(name, str) or not name.isidentifier():
            raise ValueError(f"field {index} needs a valid identifier, got {name!r}")
        if name in names:
            raise ValueError(f"duplicate field name {name!r}")
        names.add(name)

        count = spec.get("count", 1)
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError(f"{name} count must be a positive integer")

        kind = spec.get("type")
        nested = None
        if isinstance(kind, str) and kind in SCALAR_TYPES:
            elem_size, align, char = SCALAR_TYPES[kind]
        else:
            if isinstance(kind, dict) and kind.keys() == {"struct"}:
                children = kind["struct"]
            elif isinstance(kind, tuple) and len(kind) == 2 and kind[0] == "struct":
                children = kind[1]
            else:
                raise ValueError(f"{name} has an invalid field type {kind!r}")
            nested = _build_layout(children, ancestors | {id(fields)})
            kind = "struct"
            elem_size, align, char = nested.size, nested.align, None

        offset = _align_up(end, align)
        size = elem_size * count
        result.append(
            FieldLayout(
                name=name,
                type=kind,
                offset=offset,
                size=size,
                align=align,
                count=count,
                elem_size=elem_size,
                struct_char=char if count == 1 else None,
                nested=nested,
            )
        )
        end = offset + size
        max_align = max(max_align, align)

    if not result:
        raise ValueError("a struct must contain at least one field")
    return StructLayout(tuple(result), _align_up(end, max_align), max_align)


def _require_layout(layout: StructLayout) -> None:
    if not isinstance(layout, StructLayout):
        raise TypeError("layout must be a StructLayout returned by build_layout")


def field_offsets(layout: StructLayout) -> dict[str, int]:
    """Return the top-level byte offsets for kernel argument descriptors."""
    _require_layout(layout)
    return {field.name: field.offset for field in layout.fields}


def _ordered_values(
    layout: StructLayout, values: Mapping[str, object] | Sequence
) -> Iterable[object]:
    if isinstance(values, Mapping):
        expected = {field.name for field in layout.fields}
        actual = set(values)
        if actual != expected:
            raise ValueError(
                f"missing fields {expected - actual!r}, unknown fields {actual - expected!r}"
            )
        return (values[field.name] for field in layout.fields)
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray, memoryview)):
        raise TypeError("struct values must be a mapping or a positional sequence")
    if len(values) != len(layout.fields):
        raise ValueError(f"expected {len(layout.fields)} fields, got {len(values)}")
    return values


def _checked_scalar(kind: str, value: object, label: str, allow_nonfinite: bool) -> int | float:
    if kind in ("f32", "f64"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{label} ({kind}) requires an int or float")
        try:
            number = float(value)
        except OverflowError as exc:
            raise ValueError(f"{label} is out of range for {kind}") from exc
        if not allow_nonfinite and not math.isfinite(number):
            raise ValueError(f"{label} ({kind}) must be finite")
        return number

    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} ({kind}) requires a non-bool int")
    bits = 8 * SCALAR_TYPES[kind][0]
    if kind.startswith("i"):
        lower, upper = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    else:
        lower, upper = 0, (1 << bits) - 1
    if not lower <= value <= upper:
        raise ValueError(f"{label} ({kind}) must be in [{lower}, {upper}]")
    return value


def pack_struct(
    layout: StructLayout,
    values: Mapping[str, object] | Sequence,
    *,
    allow_nonfinite: bool = False,
) -> bytes:
    """Encode one struct, leaving all internal and trailing padding zero."""
    _require_layout(layout)
    if not isinstance(allow_nonfinite, bool):
        raise TypeError("allow_nonfinite must be a bool")
    ordered = _ordered_values(layout, values)
    buf = bytearray(layout.size)
    for field, value in zip(layout.fields, ordered, strict=True):
        if field.count == 1:
            elements = (value,)
        else:
            if not isinstance(value, (list, tuple)):
                raise TypeError(f"{field.name} requires an array (list or tuple)")
            if len(value) != field.count:
                raise ValueError(f"{field.name} requires {field.count} elements, got {len(value)}")
            elements = value

        for index, element in enumerate(elements):
            offset = field.offset + index * field.elem_size
            if field.nested is not None:
                child = pack_struct(field.nested, element, allow_nonfinite=allow_nonfinite)
                buf[offset:offset + field.elem_size] = child
                continue
            label = field.name if field.count == 1 else f"{field.name}[{index}]"
            number = _checked_scalar(field.type, element, label, allow_nonfinite)
            char = SCALAR_TYPES[field.type][2]
            try:
                struct.pack_into("<" + char, buf, offset, number)
            except OverflowError as exc:
                # A finite Python float can still overflow a C float.
                raise ValueError(f"{label} is out of range for {field.type}") from exc
    return bytes(buf)


def unpack_struct(layout: StructLayout, data: bytes | bytearray | memoryview) -> dict:
    """Decode exactly one argument block using the compiled byte offsets."""
    _require_layout(layout)
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("data must be bytes, bytearray or memoryview")
    if len(data) != layout.size:
        raise ValueError(f"expected buffer length {layout.size}, got {len(data)}")
    if isinstance(data, memoryview):
        if data.nbytes != layout.size:
            raise ValueError(f"expected {layout.size} bytes, got {data.nbytes}")
        if not data.c_contiguous:
            data = data.tobytes()
    return _unpack_from(layout, data, 0)


def _unpack_from(layout: StructLayout, data: bytes | bytearray | memoryview, base: int) -> dict:
    result = {}
    for field in layout.fields:
        elements = []
        for index in range(field.count):
            offset = base + field.offset + index * field.elem_size
            if field.nested is not None:
                value = _unpack_from(field.nested, data, offset)
            else:
                char = SCALAR_TYPES[field.type][2]
                value = struct.unpack_from("<" + char, data, offset)[0]
            elements.append(value)
        result[field.name] = elements[0] if field.count == 1 else elements
    return result

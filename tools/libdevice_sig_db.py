"""Check scalar NVRTC libdevice calls before linking (ROADMAP.md Phase 1 P1.4).

This offline subset describes the C ABI used by the embedded CUDA headers.
NVRTC passes libdevice bitcode to Clang in src/nvrtc/nvrtc.cpp:1793-1796.
Sources in src/nvrtc/clang_cuda_headers_embed.h (embedded declarations)

* Floating-point pairs, double and float respectively, at 458-459, 469-470,
  475-476, 544-547, 550-551, 595-598, 611-614, 660-661, 681-682, 685-686,
  689-690, 705-708, 717-718, 739-742, 753-754, 759-762 and 767-768.
  For example, lines 753-754 declare __nv_sin(double) and __nv_sinf(float).
* Integer functions at 449, 471-472, 672, 698, 715-716 and 793. Packed
  vector additions at 806-807 take and return scalar int containers.

CTYPE_TO_CANON: dict[str, str] maps C/CUDA spellings to scalar names

    __half                 f16       nv_bfloat16            bf16
    float                  f32       double                 f64
    signed char, int8_t    s8        unsigned char, uint8_t u8
    short, int16_t         s16       unsigned short, uint16_t u16
    int, int32_t           s32       unsigned, unsigned int, uint32_t u32
    long long, int64_t     s64       unsigned long long, uint64_t u64

Public API

* validate_db() -> dict reports ok, count and errors for BUILTIN_SIGNATURES.
* lookup_signature(name: str) -> dict | None returns a deep copy or None.
* normalize_ctype(t: str) -> str folds case and whitespace, drops leading
  const/volatile and maps any pointer to "ptr". Unknown names stay folded.
* match_call(name: str, arg_types: Sequence[str], db: Mapping | None = None)
  -> dict reports ok and reason, with the result type on success or arity /
  zero-based argument differences on failure. No implicit promotions or
  precision conversions.
* parse_prototype_decl(decl_text: str) -> dict extracts name, ret, arg_types
  and is_variadic from one C-style prototype with a return type. Each parameter
  is a type alone or a type followed by a name. Whitespace may span lines.
  A known complete type wins over stripping an identifier from a known
  prefix. A final ellipsis does not contribute an argument.
* check_decl_matches_db(decl_text: str, db: Mapping | None = None) -> dict
  reports in_db, matches and ordered mismatches. A variadic prototype
  cannot match a fixed arity.

In parameter declarations and call arguments, C arrays decay to pointers.
For example, float a[N], float[], and float m[2][3] each contribute one
"ptr". Bounds are never evaluated. This adjustment is specific to argument
position. The standalone normalize_ctype function preserves array suffixes.

Both matchers default to BUILTIN_SIGNATURES when db is None. Passing a
mapping, even an empty one, confines lookup to that mapping. Each custom
entry needs a canonical "ret" and an ordered "args" sequence. An optional
"arity" must agree with len(args) or the matcher raises ValueError.
Custom entries may use "ptr" and "void" beyond the built-in scalar set.

Examples
    >>> match_call("__nv_sin", ["float"])["reason"]
    'arg_type_mismatch'
    >>> local = {"consume": {"ret": "void", "args": ["ptr"]}}
    >>> check_decl_matches_db("void consume(float data[8])", db=local)["matches"]
    True
    >>> match_call("consume", ["float[8]"], db=local)["ok"]
    True

The parser accepts simple C prototypes. Raw PTX, templates and function
bodies are outside its scope. Invalid input types raise TypeError, malformed
prototype structure raises ValueError and missing fields in a supplied
signature raise KeyError. Unknown symbols are ordinary lookup or match failures.

Run the offline CPU suite from the repository root. Tests also read the
embedded declarations and scan source identifiers under src and include.
    python -B -m unittest discover -s tests/runtime_reliability -p "test_libdevice_signature_db.py" -v
    python -B -m doctest tools/libdevice_sig_db.py
"""

import re
from collections.abc import Mapping, Sequence
from copy import deepcopy


SCALAR_TYPES = frozenset({
    "f16", "bf16", "f32", "f64", "s8", "u8", "s16", "u16", "s32", "u32", "s64", "u64",
})
KNOWN_TYPES = SCALAR_TYPES | {"ptr"}
CTYPE_TO_CANON: dict[str, str] = {
    "__half": "f16",
    "nv_bfloat16": "bf16",
    "__nv_bfloat16": "bf16",
    "float": "f32",
    "double": "f64",
    "signed char": "s8",
    "unsigned char": "u8",
    "short": "s16",
    "short int": "s16",
    "signed short": "s16",
    "signed short int": "s16",
    "unsigned short": "u16",
    "unsigned short int": "u16",
    "int": "s32",
    "signed": "s32",
    "signed int": "s32",
    "unsigned": "u32",
    "unsigned int": "u32",
    "long long": "s64",
    "long long int": "s64",
    "signed long long": "s64",
    "signed long long int": "s64",
    "unsigned long long": "u64",
    "unsigned long long int": "u64",
    "int8_t": "s8",
    "uint8_t": "u8",
    "int16_t": "s16",
    "uint16_t": "u16",
    "int32_t": "s32",
    "uint32_t": "u32",
    "int64_t": "s64",
    "uint64_t": "u64",
}


def _signature(ret: str, args: list[str], note: str) -> dict:
    entry = {"ret": ret, "args": args, "note": note, "arity": len(args)}
    assert entry["arity"] == len(entry["args"])
    return entry


def _build_signatures() -> dict[str, dict]:
    db = {
        "__nv_abs": _signature("s32", ["s32"], "Integer absolute value"),
        "__nv_llabs": _signature("s64", ["s64"], "64-bit integer absolute value"),
        "__nv_clz": _signature("s32", ["s32"], "Count leading zeros"),
        "__nv_clzll": _signature("s32", ["s64"], "Count leading zeros in 64 bits"),
        "__nv_popc": _signature("s32", ["u32"], "Population count"),
        "__nv_popcll": _signature("s32", ["u64"], "Population count in 64 bits"),
        "__nv_mulhi": _signature("s32", ["s32", "s32"], "High half of signed product"),
        "__nv_umulhi": _signature("u32", ["u32", "u32"], "High half of unsigned product"),
        "__nv_vadd2": _signature("s32", ["s32", "s32"], "Add two packed 16-bit lanes"),
        "__nv_vadd4": _signature("s32", ["s32", "s32"], "Add four packed 8-bit lanes"),
    }
    # Only these paired declarations use the same precision for every operand.
    pairs = {
        "sin": (1, "Sine"),
        "cos": (1, "Cosine"),
        "tan": (1, "Tangent"),
        "exp": (1, "Natural exponential"),
        "exp2": (1, "Base-2 exponential"),
        "log": (1, "Natural logarithm"),
        "log2": (1, "Base-2 logarithm"),
        "log10": (1, "Base-10 logarithm"),
        "sqrt": (1, "Square root"),
        "rsqrt": (1, "Reciprocal square root"),
        "fabs": (1, "Absolute value"),
        "floor": (1, "Round toward negative infinity"),
        "ceil": (1, "Round toward positive infinity"),
        "round": (1, "Round to nearest, ties away from zero"),
        "trunc": (1, "Round toward zero"),
        "pow": (2, "Raise a base to a power"),
        "atan2": (2, "Quadrant-aware arctangent"),
        "fmin": (2, "Floating-point minimum"),
        "fmax": (2, "Floating-point maximum"),
        "fma": (3, "Fused multiply-add"),
        "norm3d": (3, "Euclidean norm of three coordinates"),
        "norm4d": (4, "Euclidean norm of four coordinates"),
    }
    for suffix, scalar in (("", "f64"), ("f", "f32")):
        for stem, (arity, note) in pairs.items():
            db[f"__nv_{stem}{suffix}"] = _signature(scalar, [scalar] * arity, note)
        db[f"__nv_ldexp{suffix}"] = _signature(scalar, [scalar, "s32"], "Scale by 2**n")
    return db


BUILTIN_SIGNATURES: dict[str, dict] = _build_signatures()


def validate_db() -> dict:
    """Collect all schema errors, including invalid scalar types and stale arities."""
    errors = []
    for name, entry in BUILTIN_SIGNATURES.items():
        if not isinstance(name, str) or not re.fullmatch(r"__nv_\w+", name):
            errors.append(f"{name!r}: invalid libdevice symbol")
        if not isinstance(entry, dict):
            errors.append(f"{name}: expected a signature dictionary")
            continue
        ret, args = entry.get("ret"), entry.get("args")
        if not isinstance(ret, str) or ret not in SCALAR_TYPES:
            errors.append(f"{name}: invalid ret {ret!r}")
        if not isinstance(entry.get("note"), str) or not entry["note"].strip():
            errors.append(f"{name}: missing or empty note")
        if not isinstance(args, list):
            errors.append(f"{name}: args must be a list")
            continue
        for i, arg in enumerate(args):
            if not isinstance(arg, str) or arg not in SCALAR_TYPES:
                errors.append(f"{name}: invalid args[{i}] {arg!r}")
        if type(entry.get("arity")) is not int or entry["arity"] != len(args):
            errors.append(f"{name}: arity must equal {len(args)}")
    return {"ok": not errors, "count": len(BUILTIN_SIGNATURES), "errors": errors}


def lookup_signature(name: str) -> dict | None:
    """Look up a case-sensitive symbol without exposing its mutable arguments."""
    return deepcopy(_resolve_signature(name, None))


def normalize_ctype(t: str) -> str:
    """Canonicalize a C type or scalar name without inferring an ABI for unknowns."""
    if not isinstance(t, str):
        raise TypeError("C type must be a string")
    folded = " ".join(t.lower().split())
    folded = re.sub(r"^(?:(?:const|volatile) )+", "", folded)
    if "*" in folded:
        return "ptr"
    return CTYPE_TO_CANON.get(folded, folded)


def _argument_type(t: str) -> str:
    """Apply C array-to-pointer adjustment only in argument position."""
    folded = normalize_ctype(t)
    if "[" in folded and re.fullmatch(r"[^\[\]]+(?:\[[^\[\]]*\]\s*)+", folded):
        return "ptr"
    return folded


def _require_arg_types(arg_types: Sequence[str]) -> None:
    if (
        isinstance(arg_types, (str, bytes))
        or not isinstance(arg_types, Sequence)
        or not all(isinstance(t, str) for t in arg_types)
    ):
        raise TypeError("argument types must be a sequence of strings")


def _resolve_signature(name: str, db: Mapping | None) -> Mapping | None:
    """Borrow one entry from the selected database, including an explicitly empty one."""
    if not isinstance(name, str):
        raise TypeError("name must be a string")
    if db is None:
        return BUILTIN_SIGNATURES.get(name)
    if not isinstance(db, Mapping):
        raise TypeError("db must be a mapping of names to signatures")
    if name not in db:
        return None
    entry = db[name]
    if not isinstance(entry, Mapping) or not isinstance(entry["ret"], str):
        raise TypeError(f"{name}: expected a signature mapping with a string return type")
    args = entry["args"]
    _require_arg_types(args)
    arity = entry.get("arity", len(args))
    if type(arity) is not int or arity != len(args):
        raise ValueError(f"{name}: arity must equal the number of argument types")
    return entry


def match_call(name: str, arg_types: Sequence[str], db: Mapping | None = None) -> dict:
    """Check the symbol, arity and all argument types, in that order."""
    entry = _resolve_signature(name, db)
    if entry is None:
        return {"ok": False, "reason": "unknown_libdevice_symbol", "name": name}
    _require_arg_types(arg_types)
    expected = entry["args"]
    if len(arg_types) != len(expected):
        return {
            "ok": False,
            "reason": "arity_mismatch",
            "expected_arity": len(expected),
            "got_arity": len(arg_types),
        }
    got = [_argument_type(arg) for arg in arg_types]
    positions = [i for i, (a, b) in enumerate(zip(expected, got)) if a != b]
    if positions:
        return {
            "ok": False,
            "reason": "arg_type_mismatch",
            "mismatched_positions": positions,
            "expected_args": list(expected),
            "got_args": got,
        }
    return {
        "ok": True,
        "reason": "exact_signature_match",
        "ret": entry["ret"],
        "arity": len(got),
    }


# A type keyword cannot name a parameter or a function. In particular, an
# unsupported "unsigned long" must not collapse to "unsigned" with a name.
_TYPE_KEYWORDS = {"void", "bool", "char", "short", "int", "long", "signed", "unsigned",
                  "float", "double"}
_MODIFIERS = re.compile(
    r'^(?:(?:extern\s*"C"|extern|static|inline|__device__|__DEVICE__|__host__|'
    r'__forceinline__|__noinline__|__inline__|_)\s+)+'
)
_PROTOTYPE = re.compile(
    r"(?P<ret>[A-Za-z_][\w\s*]*?)(?<!\w)(?P<name>[A-Za-z_]\w*)\s*"
    r"\((?P<params>.*)\)\s*;?",
    re.DOTALL,
)


def _split_parameters(text: str) -> list[str]:
    """Split on top-level commas, keeping quoted text and nested lists intact."""
    if text.strip() in ("", "void"):
        return []
    parts = []
    start = depth = 0
    quote = ""
    escaped = False
    for i, char in enumerate(text):
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = ""
        elif char in "\"'":
            quote = char
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth < 0:
                raise ValueError("unexpected closing parenthesis in parameter list")
        elif char == "," and depth == 0:
            parts.append(text[start:i].strip())
            start = i + 1
    if quote or depth:
        raise ValueError("unclosed quote or parenthesis in parameter list")
    parts.append(text[start:].strip())
    if "" in parts or "void" in parts:
        raise ValueError("empty parameter or void mixed with other parameters")
    return parts


def _parameter_type(param: str) -> str:
    # Check the whole spelling first, since both "unsigned" and "unsigned int"
    # are complete types. Pointers also normalize in full, with or without a name.
    whole = _argument_type(param)
    if whole in KNOWN_TYPES:
        return whole
    last = re.search(r"\b[A-Za-z_]\w*$", param)
    if last and last[0] not in _TYPE_KEYWORDS:
        prefix = normalize_ctype(param[:last.start()])
        if prefix in KNOWN_TYPES:
            return prefix
    return whole


def parse_prototype_decl(decl_text: str) -> dict:
    """Parse one named C prototype and omit the ellipsis from its fixed arguments."""
    if not isinstance(decl_text, str):
        raise TypeError("decl_text must be a string")
    decl = _MODIFIERS.sub("", decl_text.strip())
    match = _PROTOTYPE.fullmatch(decl)
    if not match or match["name"] in _TYPE_KEYWORDS:
        raise ValueError("expected a C prototype of the form 'return_type name(parameters)'")
    params = _split_parameters(match["params"])
    variadic = bool(params and params[-1] == "...")
    if variadic:
        params.pop()
    if "..." in params:
        raise ValueError("ellipsis must be the final parameter")
    return {
        "name": match["name"],
        "ret": normalize_ctype(match["ret"]),
        "arg_types": [_parameter_type(param) for param in params],
        "is_variadic": variadic,
    }


def check_decl_matches_db(decl_text: str, db: Mapping | None = None) -> dict:
    """Compare a prototype with a fixed signature, including shared positions."""
    decl = parse_prototype_decl(decl_text)
    name = decl["name"]
    entry = _resolve_signature(name, db)
    if entry is None:
        return {"name": name, "in_db": False, "matches": False, "mismatches": []}
    expected, got = entry["args"], decl["arg_types"]
    mismatches = []
    if decl["ret"] != entry["ret"]:
        mismatches.append("ret_type")
    if len(got) != len(expected) or decl["is_variadic"]:
        mismatches.append("arity")
    for i, (want, actual) in enumerate(zip(expected, got)):
        if want != actual:
            mismatches.append(f"arg[{i}]_type")
    return {"name": name, "in_db": True, "matches": not mismatches, "mismatches": mismatches}

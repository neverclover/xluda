"""PTX module identity and entry ABI summaries for ROADMAP P1.2 Track B
kernel replacement and the P1.1 kernel inventory. All operations are in memory.

strip_ptx_comments(text: str) -> str
    Remove // and non-nesting /* ... */ comments outside double-quoted
    literals. Escaped quotes stay inside the literal. Preserve line endings
    and separate tokens across inline comments. An unterminated block
    comment extends to EOF.
normalize_ptx_for_hash(text: str, *, strip_file_directives: bool = True) -> str
    Drop comments and, by default, entire .file and .loc lines. These encode
    build-specific source paths and debug locations, which do not affect
    execution. Keep .section (including debug sections), instructions, spelling
    and order. Collapse whitespace only outside literals. LF and CRLF input
    with or without a final newline yields one LF per retained line.
    Empty input normalizes to the empty string.
ptx_module_hash(text: str) -> str
    Lowercase SHA-256 hex digest of the canonical UTF-8 text.
parse_param_decl(param_text: str) -> dict
    Read one scalar, pointer or fixed array. The leading .param and the name
    are optional. Report the element and total byte counts, explicit alignment
    (None if absent), type and pointer metadata. The width may precede .ptr
    or follow it (reported as pointee_type). Bare .ptr defaults to eight
    bytes with ptr_default_width=True. A single .align N may precede or
    follow the type. The scanner also accepts it after the scalar name or
    the array's closing bracket. N and the single array dimension must be
    positive decimal integers. Modifiers inside brackets are invalid.
extract_ptx_entries(text: str) -> dict
    Return version, targets, entries in source order and module_hash. Each
    entry has its 1-based .entry line, body_found, params, param_abi, maxntid
    and reqntid. ABI rows are [total bytes, alignment, kind]. Alignment
    defaults to scalar size or, for arrays, element size. Pointer kind is
    .ptr. Missing launch dimensions default to 1 within a supplied triple.
    An empty parameter list yields empty params and param_abi lists.

The scanner skips balanced bodies without validating the instructions and
records declarations without a body. Non-string input raises TypeError.
Malformed recognized headers, unbalanced groups, unterminated strings and
unsupported parameter types raise ValueError.

Pass the PTX source string directly to extract_ptx_entries to obtain both
the module digest and the ordered signatures in one call.

    >>> source = ".entry k(.param .align 16 .b16 buf[12]) { ret; }"
    >>> result = extract_ptx_entries(source)
    >>> result["entries"][0]["param_abi"]
    [[24, 16, '.b16']]
    >>> result["module_hash"] == ptx_module_hash(source)
    True

Run the CPU-only suite from the repository root. The 500-entry test times
extraction, including hashing, with a two-second limit. Append --durations 5
to report the slowest tests.

    python -B -m unittest discover -s tests/runtime_reliability -p "test_ptx_canonical_hash.py" -v
"""

import hashlib
import re


# An escape consumes the next character, including an escaped backslash or
# quote. Match the entire literal before interpreting any delimiters inside.
_QUOTED = r'"(?:[^"\\]|\\.)*"'
_COMMENT_OR_STRING = re.compile(_QUOTED + r'|"|//[^\r\n]*|/\*.*?(?:\*/|\Z)', re.DOTALL)
_LINE_PART = re.compile(_QUOTED + r'|[^\s"]+|[^\S\r\n]+|\r\n?|\n', re.DOTALL)
_DELIMITERS = "()[]{};,"


def _require_text(value: str, argument: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{argument} must be str, got {type(value).__name__}")


def strip_ptx_comments(text: str) -> str:
    """Preserve quoted literals and line numbers, even for a final open /*."""
    _require_text(text, "text")

    def replace(match: re.Match) -> str:
        token = match[0]
        if token == '"':
            raise ValueError(f"unterminated PTX string at offset {match.start()}")
        if token.startswith('"'):
            return token
        if token.startswith("//"):
            return ""
        breaks = re.sub(r"[^\r\n]+", "", token)
        start, end = match.span()
        if breaks or start == 0 or end == len(text):
            return breaks
        # Existing whitespace or punctuation already separates the tokens.
        left, right = text[start - 1], text[end]
        if left.isspace() or right.isspace() or left in _DELIMITERS or right in _DELIMITERS:
            return ""
        return " "

    return _COMMENT_OR_STRING.sub(replace, text)


def _canonical_lines(clean: str):
    # Quoted literals arrive as a single piece. Delay emitting an outside
    # space until another piece arrives, trimming both ends of each line.
    parts = []
    pending_space = False
    for match in _LINE_PART.finditer(clean):
        piece = match[0]
        if piece in ("\n", "\r", "\r\n"):
            if parts:
                yield "".join(parts)
                parts.clear()
            pending_space = False
        elif piece.isspace():
            pending_space = bool(parts)
        else:
            if pending_space:
                parts.append(" ")
                pending_space = False
            parts.append(piece)
    if parts:
        yield "".join(parts)


def normalize_ptx_for_hash(text: str, *, strip_file_directives: bool = True) -> str:
    """Canonicalize whitespace and optionally discard source debug locations."""
    if not isinstance(strip_file_directives, bool):
        raise TypeError("strip_file_directives must be bool")
    lines = _canonical_lines(strip_ptx_comments(text))
    return "".join(
        line + "\n" for line in lines
        if not strip_file_directives or line.partition(" ")[0] not in (".file", ".loc")
    )


def ptx_module_hash(text: str) -> str:
    """Hash the canonical text using SHA-256 and UTF-8."""
    return hashlib.sha256(normalize_ptx_for_hash(text).encode("utf-8")).hexdigest()


_SCALAR_BYTES = {
    ".b8": 1, ".u8": 1, ".s8": 1,
    ".b16": 2, ".u16": 2, ".s16": 2, ".f16": 2, ".bf16": 2,
    ".b32": 4, ".u32": 4, ".s32": 4, ".f32": 4,
    ".b64": 8, ".u64": 8, ".s64": 8, ".f64": 8,
}
_IDENTIFIER = r"[a-zA-Z_$%][a-zA-Z0-9_$%]*"
_PTR_SPACES = (".global", ".const", ".local", ".shared")
_ARRAY_DECL = re.compile(
    r"(?P<head>[^\[\]]*)\[(?P<length>[^\[\]]*)\](?P<trailing>\s+\.align\s+\S+)?"
)


def _positive_int(token: str, what: str) -> int:
    value = int(token) if token.isascii() and token.isdecimal() else 0
    if value == 0:
        raise ValueError(f"{what} must be a positive integer, got {token!r}")
    return value


def parse_param_decl(param_text: str) -> dict:
    """Parse one parameter, accepting both .ptr .u64 and PTX's .u64 .ptr."""
    _require_text(param_text, "param_text")
    decl = strip_ptx_comments(param_text).strip()
    array_len = None
    if "[" in decl or "]" in decl:
        array = _ARRAY_DECL.fullmatch(decl)
        if not array:
            raise ValueError(f"invalid parameter array suffix in {decl!r}")
        # Validate the entire dimension before handling any alignment modifier.
        array_len = _positive_int(array["length"].strip(), "array length")
        decl = array["head"] + (array["trailing"] or "")

    tokens = decl.split()
    had_param_keyword = tokens[:1] == [".param"]
    if had_param_keyword:
        tokens.pop(0)
    align = None
    if ".align" in tokens:
        if tokens.count(".align") > 1:
            raise ValueError(f"repeated .align in {param_text!r}")
        index = tokens.index(".align")
        if index + 1 == len(tokens):
            raise ValueError("missing alignment after .align")
        align = _positive_int(tokens[index + 1], "alignment")
        del tokens[index:index + 2]

    name = tokens.pop() if tokens and re.fullmatch(_IDENTIFIER, tokens[-1]) else None
    if not tokens:
        raise ValueError(f"missing param type in {param_text!r}")
    is_ptr = ".ptr" in tokens
    if is_ptr and tokens[-1] in _PTR_SPACES:
        tokens.pop()
    for token in tokens:
        if token != ".ptr" and token not in _SCALAR_BYTES:
            raise ValueError(f"unknown param type {token!r}")

    # Keep the scalar width separate from the ABI kind so even an address
    # declared with a leading integer type is classified as a pointer.
    pointee_type = tokens[1] if tokens[0] == ".ptr" and len(tokens) == 2 else None
    if is_ptr:
        tokens.remove(".ptr")
    if len(tokens) > 1 or ".ptr" in tokens:
        raise ValueError(f"conflicting param types in {param_text!r}")
    ptr_default_width = is_ptr and not tokens
    elem_size = 8 if ptr_default_width else _SCALAR_BYTES[tokens[0]]
    return {
        "name": name,
        "had_param_keyword": had_param_keyword,
        "type": ".ptr" if is_ptr else tokens[0],
        "is_ptr": is_ptr,
        "pointee_type": pointee_type,
        "ptr_default_width": ptr_default_width,
        "align": align,
        "array_len": array_len,
        "elem_size": elem_size,
        "size_bytes": elem_size * (array_len or 1),
    }


# A new declaration terminates the previous header even without a semicolon.
# In particular a following .func or .entry must never donate its body.
_BOUNDARY = re.compile(
    r"(?<![\w.$%])\.(?:version|target|entry|func|section|visible|extern|weak|"
    r"global|const|shared|common)(?![\w.$%])|[{};]"
)
_GROUP_MARKERS = {"(": re.compile(r"[()]"), "{": re.compile(r"[{}]")}
_VERSION = re.compile(r"\s+([0-9]+\.[0-9]+)(?=\s|;|\Z)")
_TARGETS = re.compile(r"\s+([a-zA-Z0-9_]+(?:\s*,\s*[a-zA-Z0-9_]+)*)(?!\s*,)(?=\s|;|\Z)")
_ENTRY_HEAD = re.compile(rf"\s+({_IDENTIFIER})\s*\(")
_LAUNCH_ATTR = re.compile(r"(?<![\w.$%])\.(maxntid|reqntid)(?![\w.$%])")
_DIMENSIONS = re.compile(r"\s+([0-9]+(?:\s*,\s*[0-9]+){0,2})(?=\s*(?:\.[a-zA-Z]|\Z))")


def _after_group(source: str, start: int) -> int:
    """Skip one balanced parameter list or body, including nested groups."""
    opening = source[start]
    depth = 0
    for match in _GROUP_MARKERS[opening].finditer(source, start):
        depth += 1 if match[0] == opening else -1
        if depth == 0:
            return match.end()
    line = source.count("\n", 0, start) + 1
    raise ValueError(f"unclosed {opening!r} at line {line}")


def _read_entry(source: str, start: int, line: int) -> tuple[dict, int]:
    head = _ENTRY_HEAD.match(source, start)
    if not head:
        raise ValueError(f"expected .entry name and parameter list at line {line}")
    end = _after_group(source, head.end() - 1)
    declarations = source[head.end():end - 1].strip()
    params = [parse_param_decl(p) for p in declarations.split(",")] if declarations else []
    abi = [
        [p["size_bytes"], p["align"] if p["align"] is not None else p["elem_size"], p["type"]]
        for p in params
    ]

    boundary = _BOUNDARY.search(source, end)
    next_pos = boundary.start() if boundary else len(source)
    attributes = source[end:next_pos]
    limits = {"maxntid": None, "reqntid": None}
    for attr in _LAUNCH_ATTR.finditer(attributes):
        dims = _DIMENSIONS.match(attributes, attr.end())
        if not dims or limits[attr[1]] is not None:
            raise ValueError(f"invalid or repeated {attr[0]} for entry {head[1]}")
        values = [_positive_int(v.strip(), attr[0]) for v in dims[1].split(",")]
        limits[attr[1]] = values + [1] * (3 - len(values))

    return {
        "name": head[1],
        "line": line,
        "body_found": boundary is not None and boundary[0] == "{",
        "params": params,
        "param_abi": abi,
        **limits,
    }, next_pos


def extract_ptx_entries(text: str) -> dict:
    """Read module directives and entry headers, skipping strings and bodies."""
    clean = strip_ptx_comments(text).replace("\r\n", "\n").replace("\r", "\n")
    # Literal contents (including braces and apparent directives) are opaque.
    # Keep the line count, and leave a placeholder so invalid names stay invalid.
    source = re.sub(_QUOTED, lambda m: '""' + "\n" * m[0].count("\n"), clean, flags=re.DOTALL)
    version = None
    targets = []
    entries = []
    pos = previous = 0
    line = 1
    while event := _BOUNDARY.search(source, pos):
        line += source.count("\n", previous, event.start())
        previous = event.start()
        pos = event.end()
        if event[0] == "{":
            pos = _after_group(source, event.start())
        elif event[0] == "}":
            raise ValueError(f"unexpected closing brace at line {line}")
        elif event[0] == ".version":
            match = _VERSION.match(source, pos)
            if not match:
                raise ValueError(f"invalid .version at line {line}")
            version = match[1]
            pos = match.end()
        elif event[0] == ".target":
            match = _TARGETS.match(source, pos)
            if not match:
                raise ValueError(f"invalid .target at line {line}")
            targets.extend(item.strip() for item in match[1].split(","))
            pos = match.end()
        elif event[0] == ".entry":
            entry, pos = _read_entry(source, pos, line)
            entries.append(entry)

    return {
        "version": version,
        "targets": targets,
        "entries": entries,
        "module_hash": ptx_module_hash(text),
    }

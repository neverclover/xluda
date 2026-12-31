"""Build deterministic NVRTC compilation keys (ROADMAP P0.8 and P1.4).

This module only processes text and caller-supplied data. It never opens a
header, runs a compiler, or stores artifacts. For a source that includes
config.h, pass the digest of the bytes used for compilation.

    result = build_nvrtc_cache_key(
        src, ["-Iinc", "-D", "SIZE=32"],
        include_hashes={"config.h": hashlib.sha256(config_bytes).hexdigest()},
    )
    cache_id = result["key"]

The joined spelling -DSIZE=32 produces the same key. Keep -I directories
in search order and supply repeated, order-dependent switches together with
their arguments in order_sensitive_extra.

Public API
----------
normalize_include_dir(path, *, case_insensitive=True) -> str
    Normalize separators, quotes, drive letters and dot segments lexically.
    The default assumes a case-insensitive filesystem.
normalize_options_for_key(options, *, order_sensitive_extra=()) -> list[str]
    Keep the first occurrence of each -I directory in search order, then
    emit sorted definitions, the standard, the architecture and sorted unique
    ordinary flags. Architecture values such as sm_86, compute_86 and 86
    become sm_86. Ordinary flags (including joined -L/-l arguments) are
    assumed to be order independent. Pass unknown order-sensitive sequences
    in order_sensitive_extra to append their tokens verbatim, including repeats.
strip_source_comments_for_key(source) -> str
    Remove line comments and replace block comments with a space, retaining
    newlines. Protect quoted literals and direct #include header names.
normalize_source_for_key(source) -> str
    Canonicalize physical CRLF line endings to LF, including inside continued
    and raw strings. Written escape sequences keep their original spelling.
    Additionally trim and collapse horizontal whitespace outside literals,
    drop empty lines and remove spaces before semicolons. Only lexical rules
    apply. For code sensitive to layout (e.g. __LINE__, macro stringification
    or tokens split by line splicing), include a digest of the original
    source in extra_context.
build_nvrtc_cache_key(source, options, *, include_hashes=None,
                      arch_fingerprint="sm_86", extra_context=None,
                      order_sensitive_extra=()) -> dict
    Hash canonical JSON and return key, payload_digest_input_len,
    used_include_hashes and warning. Supply logical header names mapped to
    SHA-256 hex digests for all external dependencies, including transitive
    ones. Names use forward slashes. Both names and digests are lowercased.
    None issues a metadata warning. An explicit {} declares no dependencies.
    extra_context is a JSON-serializable dict, e.g. for compiler versions,
    and defaults to {}. order_sensitive_extra is forwarded to the normalizer.

Invalid paths, missing arguments, conflicting options, empty header fields
and unterminated literals, block comments or header names raise ValueError.
Wrong source or container types raise TypeError. JSON serialization errors
propagate as TypeError or ValueError.

Run all CPU-only tests from the repository root with
python -B -m unittest discover -s tests/runtime_reliability -p "test_nvrtc_key.py" -v
Append -k CacheKeyBoundaryTests to run only the five boundary tests.
"""

from __future__ import annotations

import hashlib
import json
import posixpath
import re
from collections.abc import Iterable, Iterator, Mapping


KEY_FORMAT_VERSION = 1
CACHE_NAMESPACE = "xluda_nvrtc_cache"


def normalize_include_dir(path: str, *, case_insensitive: bool = True) -> str:
    """Canonicalize a textual include path without consulting the filesystem."""
    if not isinstance(path, str):
        raise ValueError("include directory must be a string")
    path = path.strip()
    if len(path) >= 2 and path[0] in "\"'" and path[-1] == path[0]:
        path = path[1:-1].strip()
    if not path:
        raise ValueError("include directory must not be empty")

    path = path.replace("\\", "/")
    if re.match(r"[A-Za-z]:", path):
        # Normalize the tail independently so '..' cannot consume a drive root.
        drive, tail = path[:2].upper(), path[2:]
        if tail.startswith("/"):
            tail = "/" + tail.lstrip("/")
        path = drive + (posixpath.normpath(tail) if tail else "")
    else:
        path = posixpath.normpath(path)
    return path.lower() if case_insensitive else path


def _option_tokens(tokens: Iterable[str], name: str) -> Iterator[str]:
    if isinstance(tokens, (str, bytes)):
        raise TypeError(f"{name} must be an iterable of string tokens")
    for token in tokens:
        if not isinstance(token, str):
            raise TypeError(f"{name} must contain only strings")
        yield token


def _argument(tokens: Iterator[str], flag: str) -> str:
    value = next(tokens, None)
    if value is None or not value.strip() or value.startswith("-"):
        raise ValueError(f"missing argument for {flag}")
    return value


def _architecture(value: str) -> str:
    match = re.fullmatch(r"(?:(?:sm|compute)_?)?([0-9]{2,3}[a-z]?)", value.strip().lower())
    if not match:
        raise ValueError(f"invalid GPU architecture {value!r}")
    return "sm_" + match[1]


def normalize_options_for_key(
    options: Iterable[str], *, order_sensitive_extra: Iterable[str] = ()
) -> list[str]:
    """Canonicalize equivalent spellings while preserving header search order."""
    includes: dict[str, None] = {}
    definitions: dict[str, str] = {}
    standard = architecture = None
    flags: set[str] = set()
    tokens = _option_tokens(options, "options")
    for token in tokens:
        flag, separator, attached = token.partition("=")
        if token.startswith("-I"):
            value = token[2:] or _argument(tokens, "-I")
            includes[normalize_include_dir(value)] = None
        elif token.startswith("-D"):
            definition = (token[2:] or _argument(tokens, "-D")).lstrip()
            name = definition.partition("=")[0].strip()
            if not name:
                raise ValueError("missing macro name for -D")
            if name in definitions and definitions[name] != definition:
                raise ValueError(f"conflicting definitions for macro {name!r}")
            definitions[name] = definition
        elif flag in ("-std", "--std"):
            value = attached.strip()
            if not value:
                raise ValueError("missing language standard for --std=")
            if standard is not None and standard != value:
                raise ValueError("conflicting language standards")
            standard = value
        elif flag in ("-arch", "--gpu-architecture"):
            arch = _architecture(attached if separator else _argument(tokens, flag))
            if architecture is not None and architecture != arch:
                raise ValueError("conflicting GPU architectures")
            architecture = arch
        elif token in ("-L", "-l"):
            flags.add(token + _argument(tokens, token))
        elif token.startswith("-"):
            flags.add(token)
        else:
            raise ValueError(f"unexpected bare option token {token!r}")

    result = ["-I" + directory for directory in includes]
    result.extend("-D" + definition for definition in sorted(definitions.values()))
    if standard is not None:
        result.append("--std=" + standard)
    if architecture is not None:
        result.append("--gpu-architecture=" + architecture)
    result.extend(sorted(flags))
    result.extend(_option_tokens(order_sensitive_extra, "order_sensitive_extra"))
    return result


# Match the start of each lexical region. Only enter a comment from ordinary
# code. Consume a whole literal or header name before looking for the next token.
_NEWLINE = re.compile(r"\r\n?|\n")
_TOKEN = re.compile(
    r"(?P<space>[ \t]+)|(?P<newline>\r\n?|\n)"
    r"|(?P<splice>\\(?:\r\n?|\n))"
    r"|(?P<line>//)|(?P<block>/\*)"
    r'|(?P<raw>(?:u8|[uUL])?R"(?P<delimiter>[^ ()\\\t\v\f\r\n]{0,16})\()'
    r"""|(?P<quote>["'])"""
    # A digit separator in a number is not the start of a character literal.
    r"|(?P<code>[0-9][\w']*|\w+|.)"
)


def _quoted_end(source: str, start: int) -> int:
    quote = source[start]
    pos = start + 1
    while pos < len(source):
        if source[pos] == quote:
            return pos + 1
        pos += 2 if source[pos] == "\\" else 1
    raise ValueError(f"unterminated quoted literal at offset {start}")


def _source_tokens(source: str) -> Iterator[tuple[str, str]]:
    """Yield whitespace, newlines and indivisible code tokens after comment removal."""
    if not isinstance(source, str):
        raise TypeError("source must be a string")
    pos = 0
    directive = "start"
    while pos < len(source):
        match = _TOKEN.match(source, pos)
        kind = match.lastgroup
        start, pos = match.span()
        if kind == "space":
            yield "space", match[0]
            continue
        if kind == "newline":
            directive = "start"
            yield "newline", match[0]
            continue
        if kind == "splice":
            # Keep the physical newline and the current directive state.
            yield "code", "\\"
            yield "newline", match[0][1:]
            continue
        if kind == "line":
            # A backslash before a newline extends a // comment to the next line.
            while True:
                end = _NEWLINE.search(source, pos)
                if end is None:
                    return
                if source[end.start() - 1] != "\\":
                    pos = end.start()
                    break
                yield "newline", end[0]
                pos = end.end()
            continue
        if kind == "block":
            end = source.find("*/", pos)
            if end == -1:
                raise ValueError(f"unterminated block comment at offset {start}")
            yield "space", " "
            for newline in _NEWLINE.finditer(source, pos, end):
                directive = "start"
                yield "newline", newline[0]
            pos = end + 2
            continue

        if kind == "quote":
            pos = _quoted_end(source, start)
        elif kind == "raw":
            terminator = ")" + match["delimiter"] + '"'
            end = source.find(terminator, pos)
            if end == -1:
                raise ValueError(f"unterminated raw string at offset {start}")
            pos = end + len(terminator)
        elif directive == "include" and match[0] == "<":
            end = source.find(">", pos)
            if end == -1 or _NEWLINE.search(source, pos, end):
                raise ValueError(f"unterminated include name at offset {start}")
            pos = end + 1

        if directive == "start" and match[0] == "#":
            directive = "hash"
        elif directive == "hash" and match[0] == "include":
            directive = "include"
        else:
            directive = "code"
        yield "code", source[start:pos]


def strip_source_comments_for_key(source: str) -> str:
    """Strip C/C++ comments, preserving literal text and physical line breaks."""
    return "".join(text for _, text in _source_tokens(source))


def normalize_source_for_key(source: str) -> str:
    """Fold whitespace between tokens only, retaining nonempty line boundaries."""
    # Multiline literals are single tokens, so their internal line endings
    # bypass the newline handling below. Comment stripping preserves them.
    stripped = strip_source_comments_for_key(source).replace("\r\n", "\n")
    lines = []
    line = []
    pending_space = False
    for kind, text in _source_tokens(stripped):
        if kind == "newline":
            if line:
                lines.append("".join(line))
                line.clear()
            pending_space = False
        elif kind == "space":
            pending_space = True
        else:
            if pending_space and line and text != ";":
                line.append(" ")
            line.append(text)
            pending_space = False
    if line:
        lines.append("".join(line))
    return "\n".join(lines)


def _include_pairs(include_hashes: Mapping[str, str] | None) -> list[list[str]]:
    if include_hashes is None:
        return []
    if not isinstance(include_hashes, Mapping):
        raise TypeError("include_hashes must be a mapping of header names to digests")
    pairs = []
    for name, digest in include_hashes.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("header name must be a nonempty string")
        if not isinstance(digest, str) or not digest.strip():
            raise ValueError(f"digest for header {name!r} must be a nonempty string")
        pairs.append([name.replace("\\", "/").lower(), digest.lower()])
    return sorted(pairs)


def build_nvrtc_cache_key(
    source: str,
    options: Iterable[str],
    *,
    include_hashes: Mapping[str, str] | None = None,
    arch_fingerprint: str = "sm_86",
    extra_context: Mapping | None = None,
    order_sensitive_extra: Iterable[str] = (),
) -> dict:
    """Return a SHA-256 key and metadata describing header coverage."""
    if not isinstance(source, str):
        raise TypeError("source must be a string")
    if extra_context is None:
        extra_context = {}
    if not isinstance(extra_context, dict):
        raise TypeError("extra_context must be a JSON-serializable dict")
    extra_json = json.dumps(extra_context, sort_keys=True, separators=(",", ":"))
    payload = {
        "ns": CACHE_NAMESPACE,
        "fmt": KEY_FORMAT_VERSION,
        "source_norm": normalize_source_for_key(source),
        "options_norm": normalize_options_for_key(
            options, order_sensitive_extra=order_sensitive_extra
        ),
        "includes": _include_pairs(include_hashes),
        "arch": str(arch_fingerprint),
        "extra": extra_json,
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    warning = None
    if include_hashes is None:
        warning = "no_include_hashes_provided_header_changes_will_not_invalidate_cache"
    return {
        "key": hashlib.sha256(encoded).hexdigest(),
        "payload_digest_input_len": len(encoded),
        "used_include_hashes": include_hashes is not None,
        "warning": warning,
    }

r"""Edit a single delimited block in text or in an explicitly supplied file.

Example usage::

    markers = dict(begin_marker="# >>> myapp begin >>>",
                   end_marker="# <<< myapp end <<<")
    updated = upsert_block("user setting\n", "managed setting", **markers)
    assert remove_block(updated, **markers) == "user setting\n"
    def install(path):
        return upsert_block_atomic(path, "managed setting", **markers)["changed"]

    def uninstall(path):
        return remove_block_atomic(path, **markers)["changed"]

Run the CPU-only tests from the worktree root::

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_marker_block_editor.py" -v

The tests use temporary files and a seeded line-list model to check each
step of alternating upserts and removals. No user profile is opened.

Both markers must be distinct nonempty strings without CR, LF or surrounding
whitespace. Only CRLF and LF terminate source lines. A marker matches the
entire line after strip(), even if one marker is a substring of the other.
Indentation belongs to the marker line and is removed with it.
find_marker_lines returns zero-based begin_indices
and end_indices and a status. No matches means "absent". Exactly one ordered
pair means "present" and adds start_line and end_line. All other arrangements
are "invalid". The editing functions reject invalid arrangements.

upsert_block replaces both marker lines, their endings and everything between
them. It appends a missing block, first adding one separator only if the input
is nonempty and lacks a final LF. Each block line, including the final marker,
gets a terminator even when the old block ended at EOF without one. newline
accepts "\r\n" or "\n". None selects CRLF if found anywhere, otherwise LF.
If a source without CRLF ends in a lone CR, appending LF creates the first
CRLF. A second automatic edit then switches the block to CRLF. Pass a fixed
newline to upsert_block for stable output in this case.

In the body, CRLF, LF and lone CR delimit lines. Trailing empty lines disappear,
internal blank lines and spaces remain, and an empty body gives adjacent markers.
A body line matching either marker after strip() would create an invalid block
and raises ValueError. Inline mentions of markers are ordinary content.
remove_block deletes the same inclusive range including the end marker's EOL.
It leaves an absent block alone. Any separator before a block stays in place.
Both edits splice the original text at character offsets to preserve its sides.

upsert_block_atomic and remove_block_atomic accept str or PathLike paths and
use binary I/O with the supplied text encoding (default UTF-8). For utf-8-sig,
utf-16 and utf-32, a nonempty file retains the presence or absence of a byte
order mark and its byte order. Without a mark, utf-16 and utf-32 use native
order. New and empty files use the requested encoder's default signature.
For other encodings, choose a codec that round-trips the original bytes.
Upsert creates missing parent directories
and files. Removal of a missing file returns status "absent_file" without
creating anything. Both return changed, the original status, bytes_before and
bytes_after. Identical bytes skip the write. Changes use a same-directory
temporary file and os.replace. Callers must serialize concurrent edits.

Invalid arguments and unsafe marker arrangements raise ValueError. Encoding
errors (UnicodeError) and filesystem errors (OSError) propagate. No edit writes
the destination until validation, encoding and the temporary write succeed.
"""

import codecs
import os
import re
from pathlib import Path


def _split_lines_exact(text: str) -> list[tuple[str, str]]:
    """Return (content, terminator) pairs, keeping an unterminated last line."""
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    lines = []
    start = 0
    for match in re.finditer(r"\r?\n", text):
        lines.append((text[start:match.start()], match.group()))
        start = match.end()
    if start < len(text):
        lines.append((text[start:], ""))
    return lines


def _join_lines(lines: list[tuple[str, str]]) -> str:
    """Reconstruct the input of _split_lines_exact without translating EOLs."""
    return "".join(content + eol for content, eol in lines)


def _body_lines(body: str) -> list[str]:
    """Normalize body separators and discard only trailing empty lines."""
    if not isinstance(body, str):
        raise ValueError("body must be a string")
    lines = body.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    while lines and lines[-1] == "":
        lines.pop()
    return lines


def _scan(text: str, begin_marker: str, end_marker: str) -> tuple[dict, int, int]:
    """Return public line metadata and a half-open edit span, at EOF if absent."""
    for marker in (begin_marker, end_marker):
        if not isinstance(marker, str) or not marker or marker != marker.strip():
            raise ValueError("markers must be nonempty strings without outer whitespace")
        if "\r" in marker or "\n" in marker:
            raise ValueError("markers must fit on one line")
    if begin_marker == end_marker:
        raise ValueError("markers must be distinct")

    lines = _split_lines_exact(text)
    begins, ends = [], []
    start = stop = len(text)
    offset = 0
    for index, (content, eol) in enumerate(lines):
        stripped = content.strip()
        if stripped == begin_marker:
            begins.append(index)
            start = offset
        offset += len(content) + len(eol)
        if stripped == end_marker:
            ends.append(index)
            stop = offset

    info = {"begin_indices": begins, "end_indices": ends}
    if not begins and not ends:
        info["status"] = "absent"
    elif len(begins) == len(ends) == 1 and begins[0] < ends[0]:
        info.update(status="present", start_line=begins[0], end_line=ends[0])
    else:
        info["status"] = "invalid"
    return info, start, stop


def find_marker_lines(text: str, begin_marker: str, end_marker: str) -> dict:
    """Report every matching line and classify the marker arrangement."""
    info, _, _ = _scan(text, begin_marker, end_marker)
    return info


def _edit(
    text: str,
    lines: list[str] | None,
    begin_marker: str,
    end_marker: str,
    newline: str | None = None,
) -> tuple[str, str]:
    """Return edited text and prior status. None requests removal, [] an empty block."""
    info, start, stop = _scan(text, begin_marker, end_marker)
    status = info["status"]
    if status == "invalid":
        raise ValueError("expected a single ordered marker pair or no markers")

    if lines is None:
        if status == "absent":
            return text, status
        replacement = ""
    else:
        if newline is None:
            newline = "\r\n" if "\r\n" in text else "\n"
        elif not isinstance(newline, str) or newline not in ("\r\n", "\n"):
            raise ValueError("newline must be CRLF, LF or None")
        if any(line.strip() in (begin_marker, end_marker) for line in lines):
            raise ValueError("body contains a standalone marker line")
        replacement = newline.join([begin_marker, *lines, end_marker, ""])
        if status == "absent" and text and not text.endswith("\n"):
            replacement = newline + replacement
    return text[:start] + replacement + text[stop:], status


def upsert_block(
    text: str,
    body: str,
    *,
    begin_marker: str,
    end_marker: str,
    newline: str | None = None,
) -> str:
    """Append or replace one complete block and return the resulting text."""
    return _edit(text, _body_lines(body), begin_marker, end_marker, newline)[0]


def remove_block(text: str, *, begin_marker: str, end_marker: str) -> str:
    """Remove one complete block or return the original text if absent."""
    return _edit(text, None, begin_marker, end_marker)[0]


def _replace_bytes(path: Path, data: bytes) -> None:
    """Create a sibling exclusively so a collision never overwrites another file."""
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    stream = temporary.open("xb")
    try:
        with stream:
            stream.write(data)
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _encode_for_file(updated: str, encoding: str, original: bytes) -> bytes:
    """Keep the input signature and byte order when a codec can read several."""
    if not original:
        return updated.encode(encoding)

    name = codecs.lookup(encoding).name
    if name == "utf-8-sig" and not original.startswith(codecs.BOM_UTF8):
        return updated.encode("utf-8")
    if name in ("utf-16", "utf-32"):
        if name == "utf-16":
            little, big = codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE
        else:
            little, big = codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE
        if original.startswith(little):
            return little + updated.encode(name + "-le")
        if original.startswith(big):
            return big + updated.encode(name + "-be")
        # Without a BOM, bytes.decode used native order. Drop the encoder's BOM.
        return updated.encode(name)[len(little):]
    return updated.encode(encoding)


def _edit_atomic(
    path: str | os.PathLike[str],
    lines: list[str] | None,
    begin_marker: str,
    end_marker: str,
    encoding: str,
) -> dict:
    try:
        path = Path(path)
    except TypeError as exc:
        raise ValueError("path must be a string or path-like object") from exc
    if not isinstance(encoding, str):
        raise ValueError("encoding must be a string")

    missing = False
    try:
        before = path.read_bytes()
    except FileNotFoundError:
        missing = True
        before = b""
    try:
        if not before:
            # Decoding zero bytes can skip codec lookup in Python.
            "".encode(encoding)
        text = before.decode(encoding)
    except LookupError as exc:
        raise ValueError("unknown text encoding") from exc
    updated, status = _edit(text, lines, begin_marker, end_marker)
    if missing and lines is None:
        status = "absent_file"
    after = before if updated == text else _encode_for_file(updated, encoding, before)
    changed = after != before
    if changed:
        if missing:
            path.parent.mkdir(parents=True, exist_ok=True)
        _replace_bytes(path, after)
    return {
        "changed": changed,
        "status": status,
        "bytes_before": len(before),
        "bytes_after": len(after),
    }


def upsert_block_atomic(
    path: str | os.PathLike[str],
    body: str,
    *,
    begin_marker: str,
    end_marker: str,
    encoding: str = "utf-8",
) -> dict:
    """Apply upsert_block with automatic EOL selection, creating the path as needed."""
    return _edit_atomic(path, _body_lines(body), begin_marker, end_marker, encoding)


def remove_block_atomic(
    path: str | os.PathLike[str],
    *,
    begin_marker: str,
    end_marker: str,
    encoding: str = "utf-8",
) -> dict:
    """Apply remove_block if the file exists and report the original status."""
    return _edit_atomic(path, None, begin_marker, end_marker, encoding)

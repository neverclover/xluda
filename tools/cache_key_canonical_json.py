r"""Canonical JSON for P0.8 .a770bin cache keys, using only the standard library.

Pass the six fields used by compute_cache_key as a dict, including cache_version
and extra_salt even when they have their default values. Hash the ASCII bytes
directly (identical to UTF-8), with no BOM, spaces between fields or final LF.

    >>> payload = {"z": [True, None], "a": "\u4e2d"}
    >>> print(encode_canonical_json(payload))
    {"a":"\u4e2d","z":[true,null]}
    >>> decode_canonical_json(encode_canonical_json(payload)) == payload
    True
    >>> len(compute_canonical_sha256_hex(payload))
    64

Use encode_canonical_utf8(payload) to compare the bytes with a C++ writer.
Run the CPU-only compatibility and boundary tests from the repository root.

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_cache_key_canonical_json.py" -v

For C++ implementations, sort unescaped object keys by Unicode code point
before quoting. Preserve array order and treat tuples as arrays. Write integers
in decimal. Match Python 3.13 repr for finite floats, including -0.0, 1.0,
the plus sign in 1e+20 and the leading zero in 1e-07. Use the short escapes
below for strings. Only U+0020 through U+007E can appear literally inside
quotes. Use lowercase four-digit \u escapes for other characters, splitting
supplementary characters into UTF-16 surrogate pairs.

Non-string keys, cycles and non-finite numbers raise ValueError. Unsupported
value types raise TypeError. The reader accepts standard JSON whitespace and
unsorted keys but rejects duplicate decoded keys, float overflow and nesting
beyond 100 containers by default. An escaped high/low pair decodes to one
code point, even if the input to the writer was two explicit surrogate units.
Unpaired surrogates survive the round trip, including two consecutive high
surrogates. The writer uses an explicit stack to detect cycles at any depth
while allowing repeated references to a completed container.
"""

import hashlib
import math
from collections.abc import Iterator
from decimal import Decimal


_ESCAPES = {
    '"': r'\"',
    "\\": r"\\",
    "\b": r"\b",
    "\f": r"\f",
    "\n": r"\n",
    "\r": r"\r",
    "\t": r"\t",
}
_UNESCAPES = {escape[1]: ch for ch, escape in _ESCAPES.items()}
_UNESCAPES["/"] = "/"


def _quote(text: str) -> str:
    parts = ['"']
    for ch in text:
        cp = ord(ch)
        if ch in _ESCAPES:
            parts.append(_ESCAPES[ch])
        elif 0x20 <= cp <= 0x7E:
            parts.append(ch)
        elif cp <= 0xFFFF:
            # Python 3.13 emits \u007f for DEL and \ud800 for a lone U+D800.
            parts.append(f"\\u{cp:04x}")
        else:
            # U+1F600 and explicit U+D83D U+DE00 both emit \ud83d\ude00.
            offset = cp - 0x10000
            high = 0xD800 + (offset >> 10)
            low = 0xDC00 + (offset & 0x3FF)
            parts.append(f"\\u{high:04x}\\u{low:04x}")
    parts.append('"')
    return "".join(parts)


def _encode_scalar(value: object) -> str:
    if value is None:
        return "null"
    if type(value) is bool:
        return "true" if value else "false"
    if type(value) is int:
        try:
            return str(value)
        except ValueError:
            # Keep arbitrary precision without changing Python's global digit limit.
            return str(Decimal(value))
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("non-finite JSON number")
        return repr(value)
    if type(value) is str:
        return _quote(value)
    raise TypeError(f"unsupported JSON type: {type(value).__name__}")


def _members(container: list | tuple | dict) -> Iterator[tuple[str, object]]:
    """Yield the punctuation and optional quoted key preceding each child."""
    if type(container) is dict:
        if any(type(key) is not str for key in container):
            raise ValueError("JSON object keys must be strings")
        for index, key in enumerate(sorted(container)):
            yield ("," if index else "") + _quote(key) + ":", container[key]
    else:
        for index, item in enumerate(container):
            yield ("," if index else ""), item


def encode_canonical_json(value: object) -> str:
    """Return compact ASCII JSON with keys sorted by Unicode code point."""
    parts = []
    active = set()
    stack = []

    def write(item: object) -> None:
        if type(item) not in (list, tuple, dict):
            parts.append(_encode_scalar(item))
            return
        marker = id(item)
        if marker in active:
            raise ValueError("circular reference in JSON value")
        active.add(marker)
        opening, closing = "{}" if type(item) is dict else "[]"
        parts.append(opening)
        stack.append((marker, _members(item), closing))

    write(value)
    while stack:
        # Suspend each parent at its next child until the child is complete.
        marker, members, closing = stack[-1]
        member = next(members, None)
        if member is None:
            parts.append(closing)
            active.remove(marker)
            stack.pop()
        else:
            prefix, child = member
            parts.append(prefix)
            write(child)
    return "".join(parts)


def encode_canonical_utf8(value: object) -> bytes:
    """Return the exact bytes used for hashing a canonical JSON value."""
    return encode_canonical_json(value).encode("ascii")


def compute_canonical_sha256_hex(value: object) -> str:
    """Return the lowercase SHA-256 digest of the canonical UTF-8 bytes."""
    return hashlib.sha256(encode_canonical_utf8(value)).hexdigest()


class _Parser:
    def __init__(self, text: str, max_depth: int):
        self.text = text
        self.pos = 0
        self.max_depth = max_depth

    def _error(self, message: str) -> ValueError:
        return ValueError(f"{message} at character {self.pos}")

    def _space(self) -> None:
        while self.pos < len(self.text) and self.text[self.pos] in " \t\r\n":
            self.pos += 1

    def _take(self, literal: str) -> bool:
        if self.text.startswith(literal, self.pos):
            self.pos += len(literal)
            return True
        return False

    def parse(self) -> object:
        result = self._value(0)
        self._space()
        if self.pos != len(self.text):
            raise self._error("trailing data")
        return result

    def _value(self, depth: int) -> object:
        self._space()
        if self.pos == len(self.text):
            raise self._error("expected a JSON value")
        ch = self.text[self.pos]
        if ch == '"':
            return self._string()
        if ch in "[{":
            if depth >= self.max_depth:
                raise self._error("maximum JSON depth exceeded")
            self.pos += 1
            self._space()
            if ch == "[":
                return self._array(depth + 1)
            return self._object(depth + 1)
        if ch == "-" or "0" <= ch <= "9":
            return self._number()
        if self._take("true"):
            return True
        if self._take("false"):
            return False
        if self._take("null"):
            return None
        raise self._error("expected a JSON value")

    def _array(self, depth: int) -> list:
        items = []
        if self._take("]"):
            return items
        while True:
            items.append(self._value(depth))
            self._space()
            if self._take("]"):
                return items
            if not self._take(","):
                raise self._error("expected ',' or ']'")

    def _object(self, depth: int) -> dict:
        result = {}
        if self._take("}"):
            return result
        while True:
            key = self._string()
            if key in result:
                raise self._error("duplicate object key")
            self._space()
            if not self._take(":"):
                raise self._error("expected ':'")
            result[key] = self._value(depth)
            self._space()
            if self._take("}"):
                return result
            if not self._take(","):
                raise self._error("expected ',' or '}'")
            self._space()

    def _string(self) -> str:
        if not self._take('"'):
            raise self._error("expected a quoted string")
        chars = []
        while self.pos < len(self.text):
            ch = self.text[self.pos]
            self.pos += 1
            if ch == '"':
                return "".join(chars)
            if ch < " ":
                raise self._error("unescaped control character")
            if ch == "\\":
                if self.pos == len(self.text):
                    raise self._error("unfinished escape")
                escape = self.text[self.pos]
                self.pos += 1
                if escape == "u":
                    ch = self._unicode_escape()
                elif escape in _UNESCAPES:
                    ch = _UNESCAPES[escape]
                else:
                    raise self._error("invalid escape")
            chars.append(ch)
        raise self._error("unterminated string")

    def _hex4(self) -> int:
        digits = self.text[self.pos:self.pos + 4]
        if len(digits) != 4 or any(ch not in "0123456789abcdefABCDEF" for ch in digits):
            raise self._error("expected four hexadecimal digits")
        self.pos += 4
        return int(digits, 16)

    def _unicode_escape(self) -> str:
        code = self._hex4()
        if 0xD800 <= code <= 0xDBFF:
            following = self.pos
            if self._take(r"\u"):
                low = self._hex4()
                if 0xDC00 <= low <= 0xDFFF:
                    return chr(0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00))
                # The next escape may itself start a pair.
                self.pos = following
        return chr(code)

    def _digits(self) -> None:
        start = self.pos
        while self.pos < len(self.text) and "0" <= self.text[self.pos] <= "9":
            self.pos += 1
        if self.pos == start:
            raise self._error("expected a decimal digit")

    def _number(self) -> int | float:
        start = self.pos
        self._take("-")
        if not self._take("0"):
            self._digits()
        # A leading zero consumes the entire integer part. Any extra digit
        # will fail the enclosing delimiter or end-of-input check.
        is_float = self._take(".")
        if is_float:
            self._digits()
        if self._take("e") or self._take("E"):
            is_float = True
            if not self._take("+"):
                self._take("-")
            self._digits()
        digits = self.text[start:self.pos]
        if is_float:
            number = float(digits)
            if not math.isfinite(number):
                raise self._error("non-finite JSON number")
            return number
        try:
            return int(digits)
        except ValueError:
            # The grammar above has already validated every digit.
            return int(Decimal(digits))


def decode_canonical_json(text: str, max_depth: int = 100) -> object:
    """Read one JSON value. Reject duplicate keys and excess nesting with ValueError.

    Each open array or object counts as one level. At depth zero only scalars
    are allowed. Number syntax determines whether a value is an int or float.
    """
    if not isinstance(text, str):
        raise TypeError("JSON input must be a string")
    if type(max_depth) is not int or max_depth < 0:
        raise ValueError("max_depth must be a non-negative integer")
    return _Parser(text, max_depth).parse()

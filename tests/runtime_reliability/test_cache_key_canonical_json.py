"""CPU-only byte comparisons against Python's JSON writer and the P0.8 model."""

import ast
import hashlib
import json
import math
import random
import struct
import unittest
from pathlib import Path

from tools import cache_key_canonical_json
from tools.cache_fingerprint_retry_model import compute_cache_key
from tools.cache_key_canonical_json import (
    compute_canonical_sha256_hex,
    decode_canonical_json,
    encode_canonical_json,
    encode_canonical_utf8,
)


def _oracle(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )


_CONTROLS = "".join(map(chr, range(32)))
_FRAGMENTS = (
    "", "A", "a", "Z", "z", "Cache", "cache", " ", '"', "\\", "/", "\x7f",
    _CONTROLS, "\x80", "中文", "é", "e\u0301", "\u2028\u2029", "😀", "\U00010000",
    "\U0010ffff", "\ud800", "\udfff", "\ue000",
)


def _random_string(rng):
    # Keep lone surrogates apart. An adjacent high/low pair has its own test.
    return "-".join(rng.choices(_FRAGMENTS, k=rng.randint(1, 4)))


def _random_value(rng, depth):
    kind = rng.randrange(10 if depth else 6)
    if kind == 0:
        return rng.choice((None, False, True))
    if kind == 1:
        return rng.randrange(-(1 << 160), 1 << 160)
    if kind == 2:
        while True:
            number = struct.unpack(">d", rng.randbytes(8))[0]
            if math.isfinite(number):
                return number
    if kind == 3:
        return rng.choice((-0.0, 0.0, 1.0, 1e-7, 5e-324, 1e20))
    if kind < 6:
        return _random_string(rng)
    if kind < 8:
        return [_random_value(rng, depth - 1) for _ in range(rng.randrange(5))]
    return {
        _random_string(rng): _random_value(rng, depth - 1)
        for _ in range(rng.randrange(5))
    }


class EncoderTests(unittest.TestCase):
    def test_literals_and_integers(self):
        values = [None, True, False, 0, -42, 2**128]
        self.assertEqual(
            encode_canonical_json(values), f"[null,true,false,0,-42,{2**128}]"
        )
        self.assertEqual(encode_canonical_json(values), _oracle(values))

    def test_arbitrary_precision_decimal(self):
        magnitude = 10**5000 + 37
        for sign in (1, -1):
            text = ("-" if sign < 0 else "") + "1" + "0" * 4998 + "37"
            self.assertEqual(encode_canonical_json(sign * magnitude), text)
            decoded = decode_canonical_json(text)
            self.assertIs(type(decoded), int)
            self.assertEqual(decoded, sign * magnitude)

    def test_finite_float_spelling(self):
        values = [1e20, 1e-5, 0.0001, -0.0, 100.0, 1.0, 1e-7, 5e-324]
        expected = "[1e+20,1e-05,0.0001,-0.0,100.0,1.0,1e-07,5e-324]"
        self.assertEqual(_oracle(values), expected)
        self.assertEqual(encode_canonical_json(values), expected)

    def test_non_finite_floats(self):
        for number in (math.nan, math.inf, -math.inf):
            with self.subTest(number=number), self.assertRaises(ValueError):
                encode_canonical_json({"numbers": [number]})

    def test_all_control_characters(self):
        expected = (
            r'"\u0000\u0001\u0002\u0003\u0004\u0005\u0006\u0007\b\t\n\u000b\f\r'
            r'\u000e\u000f\u0010\u0011\u0012\u0013\u0014\u0015\u0016\u0017'
            r'\u0018\u0019\u001a\u001b\u001c\u001d\u001e\u001f"'
        )
        self.assertEqual(encode_canonical_json(_CONTROLS), expected)
        self.assertEqual(decode_canonical_json(expected), _CONTROLS)

    def test_ascii_del_and_bmp(self):
        value = ' "/\\~\x7f\x80\u2028\u2029中文'
        expected = r'" \"/\\~\u007f\u0080\u2028\u2029\u4e2d\u6587"'
        self.assertEqual(_oracle("\x7f"), r'"\u007f"')
        self.assertEqual(_oracle(value), expected)
        self.assertEqual(encode_canonical_json(value), expected)

    def test_surrogate_boundaries(self):
        for value, expected in (
            (chr(0xD800), r'"\ud800"'),
            (chr(0xDFFF), r'"\udfff"'),
            (chr(0xFFFF), r'"\uffff"'),
            (chr(0x10000), r'"\ud800\udc00"'),
            (chr(0x10FFFF), r'"\udbff\udfff"'),
        ):
            with self.subTest(value=value):
                self.assertEqual(_oracle(value), expected)
                self.assertEqual(encode_canonical_json(value), expected)
                self.assertEqual(decode_canonical_json(expected), value)

    def test_explicit_surrogate_pair_and_emoji(self):
        expected = r'"\ud83d\ude00"'
        for value in (chr(0xD83D) + chr(0xDE00), "😀"):
            self.assertEqual(_oracle(value), expected)
            self.assertEqual(encode_canonical_json(value), expected)
        self.assertEqual(decode_canonical_json(expected), "😀")

    def test_key_order_before_escaping_and_surrogate_splitting(self):
        value = {"😀": 6, "\ue000": 5, "a": 4, "Z": 3, "A": 2, "\n": 1}
        expected = r'{"\n":1,"A":2,"Z":3,"a":4,"\ue000":5,"\ud83d\ude00":6}'
        self.assertEqual(encode_canonical_json(value), expected)
        self.assertEqual(_oracle(value), expected)

    def test_non_string_keys_fail_before_sorting(self):
        for key in (None, False, 2, 1.5, ("x",)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                encode_canonical_json([{"a": 1, key: 2}])

    def test_unsupported_types(self):
        for value in (b"abc", {1, 2}, bytearray(), object()):
            with self.subTest(value=value), self.assertRaises(TypeError):
                encode_canonical_json([value])

    def test_cycles(self):
        items = []
        items.append(items)
        mapping = {}
        mapping["self"] = mapping
        mixed = []
        mixed.append(({"items": mixed},))
        for value in (items, mapping, mixed):
            with self.assertRaises(ValueError):
                encode_canonical_json(value)

    def test_tuple_and_repeated_shared_container(self):
        shared = {"b": [1, 2], "a": ()}
        value = (shared, shared)
        text = encode_canonical_json(value)
        self.assertEqual(text, _oracle(value))
        self.assertEqual(decode_canonical_json(text), [{"a": [], "b": [1, 2]}] * 2)


class DecoderTests(unittest.TestCase):
    def test_whitespace_and_unsorted_objects(self):
        text = ' \r\n{ "z" : [ true, false , null, { } ],\t"a": [ ] }\n'
        self.assertEqual(
            decode_canonical_json(text), {"z": [True, False, None, {}], "a": []}
        )

    def test_number_types_and_negative_zero(self):
        result = decode_canonical_json("[-0,0,23,-0.0,1.00,2E+3,4e-2]")
        self.assertEqual(result, [0, 0, 23, -0.0, 1.0, 2000.0, 0.04])
        self.assertEqual(list(map(type, result)), [int] * 3 + [float] * 4)
        self.assertEqual(math.copysign(1.0, result[3]), -1.0)

    def test_escape_sequences_and_literal_unicode(self):
        text = r'"\"\\\/\b\f\n\r\t\u0041\uAbCd中文😀"'
        self.assertEqual(decode_canonical_json(text), '"\\/\b\f\n\r\tA\uabcd中文😀')

    def test_surrogate_lookahead(self):
        text = r'"\ud800\uD83D\uDE00\udfff\ud800\u0041\\udc00"'
        self.assertEqual(decode_canonical_json(text), "\ud800😀\udfff\ud800A\\udc00")

    def test_duplicate_decoded_keys(self):
        for text in (
            '{"k":1,"k":1}', r'[{"a":0,"\u0061":1}]', r'{"😀":1,"\uD83D\uDE00":2}',
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                decode_canonical_json(text)

    def test_depth_limit_counts_only_containers(self):
        for start, end in (("[", "]"), ('{"x":', "}"), ('[{"x":', "}]")):
            count = 100 // len(end)
            text = start * count + "0" + end * count
            self.assertEqual(encode_canonical_json(decode_canonical_json(text)), text)
            with self.assertRaises(ValueError):
                decode_canonical_json("[" + text + "]")
        self.assertEqual(decode_canonical_json("0", max_depth=0), 0)
        with self.assertRaises(ValueError):
            decode_canonical_json("[[]]", max_depth=1)

    def test_invalid_arguments(self):
        with self.assertRaises(TypeError):
            decode_canonical_json(b"null")
        for limit in (-1, True, 1.5):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                decode_canonical_json("null", max_depth=limit)

    def test_malformed_numbers(self):
        for text in (
            "01", "-00", "[01]", "1.", ".5", "-.5", "+1", "-", "1e", "1e+",
            "1E-", "1.e3", "1e+-3", "1_0", "0x10", "NaN", "Infinity", "-Infinity",
            "1e9999", "-1e9999", "１", "1.２", "1e３",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                decode_canonical_json(text)

    def test_unescaped_controls(self):
        for ch in _CONTROLS:
            with self.subTest(code=ord(ch)), self.assertRaises(ValueError):
                decode_canonical_json('"a' + ch + 'b"')

    def test_malformed_strings(self):
        for text in (
            '"', '"abc', '"abc\\', r'"\x41"', r'"\v"', r'"\q"', r'"\u"',
            r'"\u012"', r'"\u12g4"', r'"\u+123"', r'"\u0_12"', r'"\u１２３４"',
            r'"\ud800\uDC0"', r'"\ud800\z"',
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                decode_canonical_json(text)

    def test_malformed_documents(self):
        for text in (
            "", " \t\n", "true!", "True", "nul", "null false", "0 1", "[]{}",
            '""x', "\ufeff0", "\v1", "1\u00a0", "[", "[1", "[,]", "[1,]", "[1 2]",
            "{", "{1:2}", '{"x"}', '{"x":}', '{"x":1,}', '{"x":1 "y":2}', '{"x":1',
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                decode_canonical_json(text)


class CompatibilityTests(unittest.TestCase):
    def assert_same_value(self, actual, expected):
        self.assertIs(type(actual), type(expected))
        if isinstance(expected, float):
            self.assertEqual(struct.pack(">d", actual), struct.pack(">d", expected))
        elif isinstance(expected, list):
            self.assertEqual(len(actual), len(expected))
            for left, right in zip(actual, expected):
                self.assert_same_value(left, right)
        elif isinstance(expected, dict):
            self.assertEqual(actual.keys(), expected.keys())
            for key in expected:
                self.assert_same_value(actual[key], expected[key])
        else:
            self.assertEqual(actual, expected)

    def test_3000_seeded_values(self):
        rng = random.Random(770_313)
        for case in range(3000):
            with self.subTest(case=case):
                value = _random_value(rng, 5)
                text = encode_canonical_json(value)
                self.assertEqual(text, _oracle(value))
                self.assert_same_value(decode_canonical_json(text), value)

    def test_utf8_bytes_and_sha256(self):
        value = {"中文": ["\ud800", "😀", "\x7f", -0.0, None]}
        expected = _oracle(value).encode("utf-8")
        self.assertEqual(encode_canonical_utf8(value), expected)
        digest = compute_canonical_sha256_hex(value)
        self.assertRegex(digest, r"^[0-9a-f]{64}$")
        self.assertEqual(digest, hashlib.sha256(expected).hexdigest())

    def test_cache_key_defaults(self):
        source = hashlib.sha256(b"kernel void example() {}").hexdigest()
        expected = compute_cache_key(source, 86, compiler_fp="ocloc 2", driver_fp="umd 1")
        payload = {
            "source_sha256": source, "target_sm": 86, "compiler_fp": "ocloc 2",
            "driver_fp": "umd 1", "cache_version": 2, "extra_salt": "",
        }
        self.assertEqual(compute_canonical_sha256_hex(payload), expected)

    def test_cache_key_custom_fields(self):
        payload = {
            "source_sha256": hashlib.sha256(b"kernel void sample() {}").hexdigest(),
            "target_sm": 120,
            "compiler_fp": ' 编译器 "A"\\v3 ',
            "driver_fp": "umd\n😀",
            "cache_version": 7,
            "extra_salt": "\0\x7f\u2029\ud800",
        }
        self.assertEqual(compute_canonical_sha256_hex(payload), compute_cache_key(**payload))


class BoundaryTests(unittest.TestCase):
    def test_escaped_emoji_round_trip(self):
        text = r'"\ud83d\ude00"'
        value = decode_canonical_json(text)
        self.assertEqual(value, "😀")
        self.assertEqual(encode_canonical_json(value), text)

    def test_consecutive_high_surrogates_remain_unpaired(self):
        text = r'"\ud800\ud800"'
        value = decode_canonical_json(text)
        self.assertEqual(value, chr(0xD800) * 2)
        self.assertEqual(value, json.loads(text))
        self.assertEqual(encode_canonical_json(value), text)

    def test_depth_99_and_101(self):
        accepted = "[" * 99 + "true" + "]" * 99
        self.assertEqual(encode_canonical_json(decode_canonical_json(accepted)), accepted)
        rejected = "[" * 101 + "true" + "]" * 101
        with self.assertRaisesRegex(ValueError, "maximum JSON depth"):
            decode_canonical_json(rejected)

    def test_positive_exponent_keeps_plus_sign(self):
        self.assertEqual(repr(1e20), "1e+20")
        self.assertEqual(_oracle(1e20), "1e+20")
        for text in ("1e20", "1e+20", "1E20"):
            with self.subTest(text=text):
                value = decode_canonical_json(text)
                self.assertIs(type(value), float)
                self.assertEqual(encode_canonical_json(value), "1e+20")

    def test_implementation_has_no_json_imports(self):
        path = Path(cache_key_canonical_json.__file__)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        modules = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules.append(node.module)
        self.assertEqual([name for name in modules if name.split(".")[0] == "json"], [])

    def test_100_shuffled_dicts(self):
        rng = random.Random(770_100)
        pairs = [(f"{_random_string(rng)}:{i}", i) for i in range(100)]
        expected = _oracle(dict(pairs))
        for case in range(100):
            with self.subTest(case=case):
                rng.shuffle(pairs)
                self.assertEqual(encode_canonical_json(dict(pairs)), expected)

    def test_deep_acyclic_encoding(self):
        # Only the reader imposes the default 100-container limit.
        value = 0
        for _ in range(600):
            value = [value]
        self.assertEqual(encode_canonical_json(value), "[" * 600 + "0" + "]" * 600)

    def test_cycle_at_end_of_long_chain(self):
        root = []
        tail = root
        for _ in range(1500):
            child = []
            tail.append(child)
            tail = child
        tail.append(root)
        with self.assertRaisesRegex(ValueError, "circular reference"):
            encode_canonical_json(root)


if __name__ == "__main__":
    unittest.main()

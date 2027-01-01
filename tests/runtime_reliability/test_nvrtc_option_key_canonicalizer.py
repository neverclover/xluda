"""CPU-only regression tests for the NVRTC cache key reference."""

import hashlib
import json
from pathlib import Path
import random
import unittest

from tools.nvrtc_option_key_canonicalizer import (
    build_nvrtc_cache_key_dict,
    canonicalize_nvrtc_options,
    compute_nvrtc_cache_key_sha256,
    extract_target_sm,
)


def _inputs(**changes):
    return {
        "source": '__global__ void f() {}',
        "options": [],
        "header_names": None,
        "header_sources": None,
        "num_headers": 0,
        "compiler_fp": "clang-18",
        **changes,
    }


def _key(**changes):
    return compute_nvrtc_cache_key_sha256(**_inputs(**changes))


class ArchitectureTests(unittest.TestCase):
    def test_same_source_different_architectures_have_different_keys(self):
        self.assertNotEqual(_key(options=["-arch=sm_80"]), _key(options=["-arch=sm_86"]))

    def test_split_and_attached_architectures_have_identical_keys(self):
        expected = _key(options=["-arch=sm_80"])
        for options in (
            ["-arch", "sm_80"],
            ["-arch=compute_80"],
            ["--gpu-architecture", "sm_80"],
            ["--gpu-architecture=compute_80"],
            ["-arch=80"],
        ):
            with self.subTest(options=options):
                self.assertEqual(_key(options=options), expected)

    def test_compute_architecture_preserves_residual_order(self):
        options = ["-Ipath with spaces", "--gpu-architecture=compute_86", "-O2", "-O2"]
        original = options.copy()
        self.assertEqual(extract_target_sm(options), (86, ["-Ipath with spaces", "-O2", "-O2"]))
        self.assertEqual(options, original)

    def test_repeated_equivalent_architectures_are_all_removed(self):
        options = ["sm_61", "-G", "-arch=sm_61", "--gpu-architecture", "compute_61", "-g"]
        self.assertEqual(extract_target_sm(options), (61, ["-G", "-g"]))

    def test_conflicting_architectures_are_rejected(self):
        with self.assertRaises(ValueError):
            _key(options=["-arch=sm_80", "-arch=sm_90"])

    def test_range_includes_both_endpoints(self):
        self.assertEqual(extract_target_sm(["sm_30"]), (30, []))
        self.assertEqual(extract_target_sm(["-arch", "compute_120"]), (120, []))

    def test_out_of_range_and_malformed_architectures_are_rejected(self):
        for value in ("sm_10", "sm_29", "compute_121", "sm_999", "sm_8", "sm_0080",
                      "sm_８６", "sm_86a", "sm_86 ", "bad", ""):
            with self.subTest(value=value), self.assertRaises(ValueError):
                extract_target_sm(["-arch=" + value])
        for option in ("sm_10", "sm_999", "-arch", "--gpu-architecture"):
            with self.subTest(option=option), self.assertRaises(ValueError):
                extract_target_sm([option])

    def test_no_target_is_distinct_from_explicit_target(self):
        self.assertEqual(extract_target_sm(["-G"]), (None, ["-G"]))
        self.assertNotEqual(_key(), _key(options=["-arch=sm_86"]))

    def test_separate_values_and_embedded_text_are_not_architecture_flags(self):
        options = ["-I", "sm_80", "-D", "compute_86", "-DARG=-arch=sm_90", "-arch sm_75"]
        self.assertEqual(extract_target_sm(options), (None, options))

    def test_cache_key_target_boundaries_for_both_argument_forms(self):
        for sm in (29, 30, 120, 121):
            for arch in ([f"-arch=sm_{sm}"], ["-arch", f"sm_{sm}"]):
                with self.subTest(arch=arch):
                    options = ["-G", *arch, "-DA=1"]
                    if sm in (29, 121):
                        with self.assertRaises(ValueError):
                            _key(options=options)
                    else:
                        fields = build_nvrtc_cache_key_dict(**_inputs(options=options))
                        self.assertEqual(fields["target_sm"], sm)
                        self.assertEqual(fields["options"], ["-G", "-DA=1"])


class MacroTests(unittest.TestCase):
    def test_default_preserves_every_option_and_makes_a_copy(self):
        options = ["-DB=2", "-G", "-DA=1", "-G", "", "-arch=sm_80"]
        result = canonicalize_nvrtc_options(options)
        self.assertEqual(result, options)
        self.assertIsNot(result, options)
        fields = build_nvrtc_cache_key_dict(**_inputs(options=options))
        self.assertEqual(fields["options"], options[:-1])

    def test_distinct_macros_only_share_keys_when_sorting_is_enabled(self):
        first = ["-DA=1", "-DB=2"]
        second = first[::-1]
        self.assertNotEqual(_key(options=first), _key(options=second))
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                left = canonicalize_nvrtc_options(first, sort_define_macros=enabled)
                right = canonicalize_nvrtc_options(second, sort_define_macros=enabled)
                self.assertEqual(_key(options=left) == _key(options=right), enabled)

    def test_redefinitions_never_share_keys_when_reversed(self):
        first = ["-DA=1", "-DA=2"]
        left = canonicalize_nvrtc_options(first, sort_define_macros=True)
        right = canonicalize_nvrtc_options(first[::-1], sort_define_macros=True)
        self.assertNotEqual(_key(options=left), _key(options=right))

    def test_sort_by_name_in_original_slots_preserves_values(self):
        options = ["-DA0=1", "-I", "my path", "-DA=x=y", "-G", "-DB="]
        original = options.copy()
        result = canonicalize_nvrtc_options(options, sort_define_macros=True)
        self.assertEqual(result, ["-DA=x=y", "-I", "my path", "-DA0=1", "-G", "-DB="])
        self.assertEqual(options, original)
        self.assertIsNot(result, options)

    def test_any_duplicate_name_stops_the_entire_sort(self):
        for duplicate in (["-DA=1"], ["-DA=2"], ["-DA"], ["-D", "A=3"],
                          ["--define-macro=A=4"], ["--define-macro", "A=5"],
                          ["-DA(x)=x"], ["-UA"]):
            options = ["-DZ=9", "-DA=1", *duplicate, "-DB=2"]
            with self.subTest(duplicate=duplicate):
                result = canonicalize_nvrtc_options(options, sort_define_macros=True)
                self.assertEqual(result, options)
                self.assertIsNot(result, options)

    def test_noncompact_definitions_stay_in_place(self):
        options = ["-DZ=9", "--define-macro=B=2", "-D", "X=3", "-DFLAG", "-DA=1"]
        self.assertEqual(
            canonicalize_nvrtc_options(options, sort_define_macros=True),
            ["-DZ=9", "--define-macro=B=2", "-D", "X=3", "-DFLAG", "-DA=1"],
        )

    def test_long_definitions_keep_their_slots_during_compact_sort(self):
        options = ["-DZ=9", "--define-macro=B=2", "--define-macro", "X=3", "-DFLAG", "-DA=1"]
        self.assertEqual(
            canonicalize_nvrtc_options(options, sort_define_macros=True),
            ["-DA=1", "--define-macro=B=2", "--define-macro", "X=3", "-DFLAG", "-DZ=9"],
        )

    def test_split_define_disables_sorting_for_the_entire_list(self):
        for index in (0, 1, 3):
            with self.subTest(index=index):
                options = ["-DZ=9", "-G", "-DA=1"]
                options[index:index] = ["-D", "FOO=1"]
                original = options.copy()
                result = canonicalize_nvrtc_options(options, sort_define_macros=True)
                self.assertEqual(result, original)
                self.assertIsNot(result, options)
                self.assertEqual(options, original)

    def test_include_argument_spelled_like_a_define_is_not_a_flag(self):
        options = ["-DZ=9", "-I", "-D", "-DA=1"]
        self.assertEqual(
            canonicalize_nvrtc_options(options, sort_define_macros=True),
            ["-DA=1", "-I", "-D", "-DZ=9"],
        )

    def test_invalid_options_rejected_even_after_redefinitions(self):
        for bad in (None, 5, b"-DNO", "-DVAL=a\x00b"):
            options = ["-DA=2", "-DA=1", bad]
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    canonicalize_nvrtc_options(options, sort_define_macros=True)
                with self.assertRaises(ValueError):
                    _key(options=options)


class CacheKeyTests(unittest.TestCase):
    def test_exact_fields_and_canonical_json_with_unicode(self):
        args = _inputs(
            source="// 核函数\r\n", options=["-I目录", "-arch", "sm_86", "-G"],
            num_headers=2, header_names=["乙.h", "a.h"], header_sources=["值\n", ""],
        )
        expected = {
            "source_sha256": hashlib.sha256("// 核函数\r\n".encode("utf-8")).hexdigest(),
            "target_sm": 86,
            "options": ["-I目录", "-G"],
            "headers": [
                ["乙.h", hashlib.sha256("值\n".encode("utf-8")).hexdigest()],
                ["a.h", hashlib.sha256(b"").hexdigest()],
            ],
            "compiler_fp": "clang-18",
            "driver_fp": "unknown",
        }
        self.assertEqual(build_nvrtc_cache_key_dict(**args), expected)
        payload = json.dumps(expected, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        self.assertEqual(compute_nvrtc_cache_key_sha256(**args), digest)

    def test_key_is_lowercase_sha256_hex(self):
        digest = _key()
        self.assertEqual(len(digest), 64)
        self.assertTrue(set(digest) <= set("0123456789abcdef"))

    def test_compiler_and_driver_each_affect_key(self):
        self.assertNotEqual(_key(), _key(compiler_fp="clang-19"))
        self.assertNotEqual(_key(), _key(driver_fp="driver-2"))

    def test_source_bytes_and_include_order_affect_key(self):
        self.assertNotEqual(_key(source="a\n"), _key(source="a\r\n"))
        self.assertNotEqual(_key(options=["-Ia", "-Ib"]), _key(options=["-Ib", "-Ia"]))

    def test_reordering_two_header_pairs_changes_key(self):
        first = _key(num_headers=2, header_names=["a.h", "b.h"], header_sources=["A", "B"])
        second = _key(num_headers=2, header_names=["b.h", "a.h"], header_sources=["B", "A"])
        self.assertNotEqual(first, second)

    def test_duplicate_header_names_preserve_both_bodies_in_order(self):
        args = dict(num_headers=2, header_names=["a.h", "a.h"])
        self.assertNotEqual(
            _key(**args, header_sources=["A", "B"]),
            _key(**args, header_sources=["B", "A"]),
        )

    def test_no_headers_allows_two_nulls_or_two_empty_lists(self):
        self.assertEqual(_key(), _key(header_names=[], header_sources=[]))
        self.assertEqual(build_nvrtc_cache_key_dict(**_inputs())["headers"], [])

    def test_header_count_must_match_both_lists(self):
        for count, names, sources in (
            (2, ["a"], ["A", "B"]), (2, ["a", "b"], ["A"]), (1, [], []),
            (1, ["a", "b"], ["A", "B"]), (0, ["a"], ["A"]),
        ):
            with self.subTest(count=count, names=names, sources=sources):
                with self.assertRaises(ValueError):
                    _key(num_headers=count, header_names=names, header_sources=sources)

    def test_invalid_null_header_combinations(self):
        for count, names, sources in (
            (0, None, []), (0, [], None), (1, None, None),
            (1, None, ["A"]), (1, ["a"], None),
        ):
            with self.subTest(count=count, names=names, sources=sources):
                with self.assertRaises(ValueError):
                    _key(num_headers=count, header_names=names, header_sources=sources)

    def test_header_count_rejects_bool_negative_and_noninteger(self):
        for count in (True, False, -1, 0.0, "0", None):
            with self.subTest(count=count), self.assertRaises(ValueError):
                _key(num_headers=count, header_names=[], header_sources=[])

    def test_header_names_and_bodies_must_be_nul_free_strings(self):
        for name, body in (("a\x00.h", "A"), ("a.h", "A\x00"), (3, "A"), ("a.h", None)):
            with self.subTest(name=name, body=body), self.assertRaises(ValueError):
                _key(num_headers=1, header_names=[name], header_sources=[body])

    def test_source_must_be_a_nul_free_string(self):
        for source in ("foo\x00bar", b"abc", None):
            with self.subTest(source=source), self.assertRaises(ValueError):
                _key(source=source)

    def test_invalid_fingerprints_are_rejected(self):
        for compiler in ("", None, 18):
            with self.subTest(compiler=compiler), self.assertRaises(ValueError):
                _key(compiler_fp=compiler)
        with self.assertRaises(ValueError):
            _key(driver_fp=None)

    def test_seeded_arch_rewrites_and_single_input_changes(self):
        rng = random.Random(20270102)
        for case in range(500):
            with self.subTest(case=case):
                sm = rng.choice((50, 61, 70, 75, 80, 86, 89, 90, 100, 120))
                groups = [
                    ["-I", f"include dir {rng.randrange(20)}"],
                    [f"-DBLOCK={rng.choice((32, 64, 128))}"],
                    ["-D", f"LANES={rng.randint(1, 32)}"],
                    ["--define-macro=USE_TILE=1"],
                    ["--std=c++17"],
                    ["--use_fast_math"],
                    ["-lineinfo"],
                ]
                # Insert the architecture only at a boundary between complete options.
                groups = rng.sample(groups, rng.randrange(len(groups) + 1))
                split = rng.randrange(len(groups) + 1)
                before = [arg for group in groups[:split] for arg in group]
                after = [arg for group in groups[split:] for arg in group]
                attached = [*before, f"-arch=sm_{sm}", *after]
                separate = [*before, "-arch", f"sm_{sm}", *after]
                self.assertEqual(extract_target_sm(attached), (sm, before + after))
                self.assertEqual(extract_target_sm(separate), (sm, before + after))

                count = rng.randint(1, 5)
                headers = [f"#define V{i} {rng.randrange(100000)}\n" for i in range(count)]
                args = dict(
                    options=attached,
                    num_headers=count,
                    header_names=[f"h{i}.h" for i in range(count)],
                    header_sources=headers,
                    compiler_fp=f"clang-{rng.randint(15, 20)}",
                )
                digest = _key(**args)
                self.assertEqual(digest, _key(**(args | {"options": separate})))

                changed = headers.copy()
                index = rng.randrange(count)
                body = bytearray(headers[index], "ascii")
                body[rng.randrange(len(body))] ^= 1
                changed[index] = body.decode("ascii")
                self.assertNotEqual(digest, _key(**(args | {"header_sources": changed})))
                self.assertNotEqual(digest, _key(**(args | {"compiler_fp": "clang-21"})))

    def test_reference_key_is_independent_of_nvrtc_cpp_implementation(self):
        path = Path(__file__).resolve().parents[2] / "src" / "nvrtc" / "nvrtc.cpp"
        source = path.read_text(encoding="utf-8")
        # At introduction, key_material was built before arch_digits was parsed.
        # Treat the real file as opaque text so adding arch_digits in C++ stays valid.
        self.assertTrue(source.strip())
        fields = build_nvrtc_cache_key_dict(**_inputs(source=source, options=["-arch=sm_80"]))
        self.assertEqual(
            fields["source_sha256"], hashlib.sha256(source.encode("utf-8")).hexdigest()
        )
        self.assertEqual(fields["target_sm"], 80)
        self.assertNotEqual(
            _key(source=source, options=["-arch=sm_80"]),
            _key(source=source, options=["-arch=sm_86"]),
        )


if __name__ == "__main__":
    unittest.main()

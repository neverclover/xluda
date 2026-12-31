"""CPU-only tests for launch-boundary substitution policy v1."""

import importlib.util
import sys
import unittest
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
from itertools import permutations
from math import nextafter
from pathlib import Path
from threading import Barrier

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "python/cuda_a770/_subst_catalog.py"
spec = importlib.util.spec_from_file_location("_runtime_reliability_subst_catalog", TARGET)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

Predicate = mod.Predicate
SubstitutionCatalog = mod.SubstitutionCatalog
HASH = "a1" * 32
OTHER_HASH = "bc" * 32
LAYOUT = ((8, 8, "ptr"), (4, 4, "int"))
BASE = mod.SubstitutionRule(
    rule_id="base",
    module_hashes=(HASH.upper(),),
    symbol_pattern="gemm",
    arg_layout=LAYOUT,
    replacement_entry="esimd_gemm",
)
NO_MATCH = {
    "substitute": False, "entry": None, "rule_id": None,
    "reason": "no_matching_rule", "matched_candidates": [],
}
ZERO_STATS = {"lookups": 0, "substituted": 0, "fallbacks": 0, "conflicts": 0}


def lookup(catalog, **overrides):
    launch = dict(module_sha256=HASH, kernel_symbol="gemm", arg_layout=LAYOUT, dims={})
    launch.update(overrides)
    return catalog.lookup(**launch)


class PredicateTests(unittest.TestCase):
    def test_supported_fields_require_their_own_value(self):
        for field in (
            "m", "n", "k", "batch", "heads", "head_dim", "q_len", "kv_len",
            "stride_m", "stride_n", "stride_k",
        ):
            with self.subTest(field=field):
                predicate = Predicate(field, "eq", 8)
                self.assertTrue(predicate.evaluate({field: 8}))
                self.assertFalse(predicate.evaluate({}))

    def test_rejects_invalid_fields_operators_and_constants(self):
        for args in (
            ("dtype", "eq", 1),
            ("k", "ne", 1),
            ("k", "mod_eq", 0),
            ("k", "mod_eq", 0, 0),
            ("k", "mod_eq", 0, True),
            ("k", "mod_eq", -1, 16),
            ("k", "mod_eq", 16, 16),
            ("k", "eq", True),
            ("k", "lt", 8, 2),
            ("k", "in", ()),
            ("k", "in", (1, False)),
            ("k", "in", "16"),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                Predicate(*args)

    def test_modulus_membership_and_frozen_values(self):
        aligned = Predicate("k", "mod_eq", 0, mod=16)
        self.assertTrue(aligned.evaluate({"k": 1024}))
        self.assertFalse(aligned.evaluate({"k": 1000}))
        self.assertTrue(Predicate("k", "mod_eq", 8, 16).evaluate({"k": 1000}))
        sizes = [64, 128]
        allowed = Predicate("head_dim", "in", sizes)
        sizes.append(256)
        self.assertEqual(allowed.value, (64, 128))
        self.assertTrue(allowed.evaluate({"head_dim": 128}))
        self.assertFalse(allowed.evaluate({"head_dim": 256}))
        with self.assertRaises(FrozenInstanceError):
            aligned.mod = 8

    def test_numeric_comparisons_and_boundaries(self):
        for op, expected in (
            ("eq", [False, True, False]),
            ("le", [True, True, False]),
            ("lt", [True, False, False]),
            ("ge", [False, True, True]),
            ("gt", [False, False, True]),
        ):
            with self.subTest(op=op):
                predicate = Predicate("m", op, 2)
                actual = [predicate.evaluate({"m": value}) for value in (1.5, 2, 2.5)]
                self.assertEqual(actual, expected)
                with self.assertRaises(TypeError):
                    predicate.evaluate({"m": True})
        with self.assertRaises(ValueError):
            Predicate("m", "gt", 0).evaluate({"m": float("inf")})


class RuleTests(unittest.TestCase):
    def test_rule_validation_and_hash_normalization(self):
        self.assertEqual(mod.SUBSTITUTION_POLICY_VERSION, 1)
        self.assertEqual(BASE.module_hashes, (HASH,))
        with self.assertRaises(FrozenInstanceError):
            BASE.priority = 10
        for changes in (
            {"rule_id": ""},
            {"replacement_entry": " "},
            {"module_hashes": ()},
            {"module_hashes": [HASH]},
            {"module_hashes": (HASH, "*"), "allow_wildcard_hash": False},
            {"module_hashes": (HASH[:-1],)},
            {"module_hashes": ("g" * 64,)},
            {"symbol_pattern": "gemm("},
            {"min_slack_slm_bytes": -1},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(BASE, **changes)
        with self.assertRaises(TypeError):
            replace(BASE, priority=True)
        with self.assertRaises(TypeError):
            replace(BASE, predicates=("k == 16",))
        with self.assertRaises(TypeError):
            replace(BASE, module_hashes=("*",), allow_wildcard_hash=1)

    def test_invalid_argument_layouts(self):
        for arg in (
            (6, 3, "int"), (6, 4, "int"), (0, 1, "int"), (8, 0, "ptr"),
            (True, 1, "int"), (4, 4, ""), (4, 4),
        ):
            with self.subTest(arg=arg), self.assertRaisesRegex(ValueError, "arg_layout"):
                replace(BASE, arg_layout=(arg,))


class LookupTests(unittest.TestCase):
    def test_hash_and_full_symbol_match(self):
        catalog = SubstitutionCatalog([BASE], module_hash_salt="reserved")
        self.assertEqual(lookup(catalog, module_sha256=HASH.upper()), {
            "substitute": True, "entry": "esimd_gemm", "rule_id": "base",
            "reason": "matched", "matched_candidates": ["base"],
        })
        self.assertEqual(lookup(catalog, module_sha256=OTHER_HASH), NO_MATCH)
        self.assertEqual(lookup(catalog, kernel_symbol="gemm_small"), NO_MATCH)
        self.assertEqual(lookup(catalog, kernel_symbol="prefix_gemm"), NO_MATCH)
        variants = replace(
            BASE, module_hashes=(HASH, OTHER_HASH.upper()), symbol_pattern=r"gemm_(?:small|large)"
        )
        catalog = SubstitutionCatalog([variants])
        result = lookup(catalog, module_sha256=OTHER_HASH, kernel_symbol="gemm_small")
        self.assertTrue(result["substitute"])
        self.assertEqual(lookup(catalog, kernel_symbol="gemm_small_v2"), NO_MATCH)

    def test_wildcard_requires_both_flag_and_marker(self):
        opted_in = replace(BASE, allow_wildcard_hash=True)
        catalog = SubstitutionCatalog([opted_in])
        self.assertEqual(lookup(catalog, module_sha256=OTHER_HASH), NO_MATCH)
        wildcard = replace(opted_in, module_hashes=("*",))
        catalog = SubstitutionCatalog([wildcard])
        self.assertTrue(lookup(catalog, module_sha256=OTHER_HASH)["substitute"])
        self.assertEqual(lookup(catalog, kernel_symbol="gemm_small"), NO_MATCH)
        with self.assertRaises(ValueError):
            lookup(catalog, module_sha256="*")
        self.assertEqual(catalog.get_stats()["lookups"], 2)

    def test_layout_checks_every_argument_in_order(self):
        catalog = SubstitutionCatalog([BASE])
        self.assertTrue(lookup(catalog, arg_layout=list(LAYOUT))["substitute"])
        for layout in (
            ((8, 8, "int"), LAYOUT[1]),
            ((8, 8, "PTR"), LAYOUT[1]),
            ((16, 8, "ptr"), LAYOUT[1]),
            ((8, 4, "ptr"), LAYOUT[1]),
            LAYOUT[::-1],
            LAYOUT[:1],
            LAYOUT + ((4, 4, "int"),),
        ):
            with self.subTest(layout=layout):
                self.assertEqual(lookup(catalog, arg_layout=layout), NO_MATCH)
        with self.assertRaises(ValueError):
            lookup(catalog, arg_layout=((8.0, 8, "ptr"), LAYOUT[1]))

    def test_all_dimensions_and_strides_are_required(self):
        rule = replace(BASE, predicates=(
            Predicate("k", "mod_eq", 0, 16),
            Predicate("n", "ge", 128),
            Predicate("stride_k", "eq", 1),
        ))
        catalog = SubstitutionCatalog([rule])
        dims = defaultdict(lambda: 1, k=1024, n=128)
        self.assertEqual(lookup(catalog, dims=dims), NO_MATCH)
        self.assertNotIn("stride_k", dims)
        dims["stride_k"] = 1
        self.assertTrue(lookup(catalog, dims=dims)["substitute"])
        self.assertEqual(lookup(catalog, dims=dict(dims, stride_k=2)), NO_MATCH)
        self.assertEqual(lookup(catalog, dims=dict(dims, n=127)), NO_MATCH)
        self.assertEqual(lookup(catalog, dims=dict(dims, k=1000)), NO_MATCH)

    def test_conflicting_top_targets_rejected_in_every_input_order(self):
        first = replace(BASE, rule_id="alpha", priority=10)
        second = replace(BASE, rule_id="beta", priority=10, replacement_entry="esimd_v2")
        for rules in permutations([first, second, BASE]):
            with self.subTest(ids=[rule.rule_id for rule in rules]):
                catalog = SubstitutionCatalog(iter(rules))
                result = lookup(catalog, arg_layout=iter(LAYOUT))
                self.assertFalse(result["substitute"])
                self.assertEqual(result["reason"], "ambiguous_rules_conflict")
                self.assertIsNone(result["entry"])
                self.assertIsNone(result["rule_id"])
                self.assertEqual(result["matched_candidates"], ["alpha", "beta"])
                self.assertEqual(catalog.get_stats()["conflicts"], 1)
                self.assertEqual(catalog.get_stats()["fallbacks"], 1)

        catalog = SubstitutionCatalog([first, BASE, replace(second, priority=20)])
        result = lookup(catalog)
        self.assertTrue(result["substitute"])
        self.assertEqual(result["entry"], "esimd_v2")
        self.assertEqual(result["rule_id"], "beta")
        self.assertEqual(result["matched_candidates"], ["beta", "alpha", "base"])
        self.assertEqual(catalog.get_stats()["conflicts"], 0)

    def test_same_target_tie_uses_first_id_and_keeps_lower_matches(self):
        rules = [
            replace(BASE, rule_id="z", priority=10),
            replace(BASE, rule_id="a", priority=10),
            replace(BASE, rule_id="lower", replacement_entry="other"),
            replace(BASE, rule_id="skip", priority=20, predicates=(Predicate("k", "gt", 0),)),
        ]
        catalog = SubstitutionCatalog(rules)
        rules.clear()
        result = lookup(catalog)
        self.assertTrue(result["substitute"])
        self.assertEqual(result["entry"], "esimd_gemm")
        self.assertEqual(result["rule_id"], "a")
        self.assertEqual(result["matched_candidates"], ["a", "z", "lower"])
        self.assertEqual(catalog.get_stats()["conflicts"], 0)

    def test_disabled_short_circuits_before_validation(self):
        catalog = SubstitutionCatalog([BASE], enabled=False)
        disabled = dict(NO_MATCH, reason="disabled")
        self.assertEqual(lookup(catalog), disabled)
        self.assertEqual(lookup(catalog, module_sha256="", arg_layout=None), disabled)
        self.assertEqual(catalog.get_stats(), dict(ZERO_STATS, lookups=2, fallbacks=2))


class StatisticsTests(unittest.TestCase):
    def test_mixed_lookups_snapshot_and_reset(self):
        other = replace(
            BASE, rule_id="other", replacement_entry="esimd_v2",
            predicates=(Predicate("k", "eq", 16),),
        )
        catalog = SubstitutionCatalog([BASE, other])
        self.assertEqual(catalog.get_stats(), ZERO_STATS)
        for k in range(32):
            digest = HASH if k % 2 == 0 else OTHER_HASH
            lookup(catalog, module_sha256=digest, dims={"k": k})
            stats = catalog.get_stats()
            self.assertEqual(stats["lookups"], stats["substituted"] + stats["fallbacks"])

        self.assertEqual(stats, {
            "lookups": 32, "substituted": 15, "fallbacks": 17, "conflicts": 1,
        })
        stats["lookups"] = -1
        self.assertEqual(catalog.get_stats()["lookups"], 32)
        catalog.reset_stats()
        self.assertEqual(catalog.get_stats(), ZERO_STATS)
        self.assertEqual(stats["substituted"], 15)

    def test_concurrent_counts_are_per_catalog(self):
        catalog = SubstitutionCatalog([BASE])
        empty = SubstitutionCatalog([])

        def run_batch():
            for _ in range(25):
                lookup(catalog)
                lookup(catalog, kernel_symbol="other")

        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(run_batch) for _ in range(8)]
            for future in futures:
                future.result()
        self.assertEqual(catalog.get_stats(), {
            "lookups": 400, "substituted": 200, "fallbacks": 200, "conflicts": 0,
        })
        self.assertEqual(empty.get_stats(), ZERO_STATS)
        self.assertEqual(lookup(empty), NO_MATCH)
        self.assertEqual(empty.get_stats()["fallbacks"], 1)

    def test_record_stats_rejects_inconsistent_decisions(self):
        catalog = SubstitutionCatalog([])
        catalog.record_stats(False, "ambiguous_rules_conflict")
        with self.assertRaises(ValueError):
            catalog.record_stats(True, "disabled")
        expected = dict(ZERO_STATS, lookups=1, fallbacks=1, conflicts=1)
        self.assertEqual(catalog.get_stats(), expected)


class BoundaryAndStressTests(unittest.TestCase):
    def test_32_threads_200_lookups_each(self):
        other = replace(
            BASE, rule_id="other", replacement_entry="esimd_v2",
            predicates=(Predicate("k", "eq", 16),),
        )
        catalog = SubstitutionCatalog([BASE, other])
        launches = ({}, {"dims": {"k": 16}}, {"dims": {"k": 32}}, {"module_sha256": OTHER_HASH})
        start = Barrier(32, timeout=30)

        def run_batch():
            start.wait()
            for i in range(200):
                lookup(catalog, **launches[i % len(launches)])

        with ThreadPoolExecutor(max_workers=32) as pool:
            futures = [pool.submit(run_batch) for _ in range(32)]
            for future in futures:
                future.result()
        stats = catalog.get_stats()
        self.assertEqual(stats["lookups"], 6400)
        self.assertEqual(stats["lookups"], stats["substituted"] + stats["fallbacks"])
        self.assertEqual(stats["substituted"], 3200)
        self.assertEqual(stats["fallbacks"], 3200)
        self.assertEqual(stats["conflicts"], 1600)

    def test_bool_dims_rejected_by_every_operator(self):
        for predicate in (
            Predicate("k", "eq", 1), Predicate("k", "le", 1), Predicate("k", "lt", 2),
            Predicate("k", "ge", 0), Predicate("k", "gt", -1),
            Predicate("k", "in", (0, 1)), Predicate("k", "mod_eq", 0, 1),
        ):
            catalog = SubstitutionCatalog([replace(BASE, predicates=(predicate,))])
            for value in (True, False):
                with self.subTest(op=predicate.op, value=value):
                    with self.assertRaises(TypeError):
                        lookup(catalog, dims={"k": value})
            self.assertEqual(catalog.get_stats(), ZERO_STATS)

    def test_float_dims_preserve_comparison_and_modulus_boundaries(self):
        above = nextafter(16.0, 17.0)
        below = nextafter(16.0, 15.0)
        self.assertTrue(Predicate("k", "lt", 16).evaluate({"k": below}))
        self.assertTrue(Predicate("k", "gt", 16).evaluate({"k": above}))
        self.assertTrue(Predicate("k", "eq", 16).evaluate({"k": 16.0}))
        self.assertFalse(Predicate("k", "eq", 16).evaluate({"k": above}))

        for actual, modulus, remainder, expected in (
            (1024.0, 16, 0, True),
            (above, 16, 0, False),
            (-1.0, 16, 15, True),
            (nextafter(-1.0, -2.0), 16, 15, False),
            (float(2**53), 2**53 + 1, 0, False),
        ):
            with self.subTest(actual=actual, modulus=modulus):
                predicate = Predicate("stride_k", "mod_eq", remainder, modulus)
                catalog = SubstitutionCatalog([replace(BASE, predicates=(predicate,))])
                result = lookup(catalog, dims={"stride_k": actual})
                self.assertEqual(result["substitute"], expected)

    def test_module_sha256_case_normalization(self):
        mixed = "aBcDeF09" * 8
        rule = replace(BASE, module_hashes=(mixed.swapcase(),))
        self.assertEqual(rule.module_hashes, (mixed.lower(),))
        catalog = SubstitutionCatalog([rule])
        expected = lookup(catalog, module_sha256=mixed.lower())
        self.assertTrue(expected["substitute"])
        for digest in (mixed, mixed.upper(), mixed.swapcase()):
            with self.subTest(digest=digest):
                self.assertEqual(lookup(catalog, module_sha256=digest), expected)
        self.assertEqual(lookup(catalog, module_sha256=mixed[:-1] + "8"), NO_MATCH)

    def test_module_hashes_tuple_order_does_not_affect_lookup(self):
        digests = (HASH, OTHER_HASH, "de" * 32)
        expected = lookup(SubstitutionCatalog([BASE]))
        self.assertTrue(expected["substitute"])
        for order in permutations(digests):
            with self.subTest(order=order):
                catalog = SubstitutionCatalog([replace(BASE, module_hashes=order)])
                for digest in digests:
                    self.assertEqual(lookup(catalog, module_sha256=digest), expected)
                self.assertEqual(lookup(catalog, module_sha256="ff" * 32), NO_MATCH)


if __name__ == "__main__":
    unittest.main()

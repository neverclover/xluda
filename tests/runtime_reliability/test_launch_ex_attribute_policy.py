"""CPU-only contract tests for launch configuration and attribute planning."""

from copy import deepcopy
import random
import unittest

from tools import launch_ex_attribute_policy as policy


def attr(name, value):
    return {"name": name, "value": value}


def single(name, value, **caps):
    return policy.plan_launch_attributes([attr(name, value)], caps=caps)


class ConfigTests(unittest.TestCase):
    grid = (8, 1, 1)
    block = (32, 8, 4)

    def test_inclusive_default_limits(self):
        self.assertEqual(
            policy.validate_launch_config(list(self.grid), self.block, 65536),
            {"ok": True, "error_code": 0, "reason": "ok", "block_threads": 1024},
        )

    def test_thread_limit_uses_all_three_axes(self):
        self.assertEqual(
            policy.validate_launch_config(self.grid, [4, 5, 6], 0, max_threads_per_block=119),
            {"ok": False, "error_code": 1, "reason": "block_threads_exceed_limit",
             "block_threads": 120},
        )

    def test_invalid_grid_and_block(self):
        class BadLength(list):
            def __len__(self):
                return None

        for bad in (None, 1, "111", range(1, 4), [], (1, 1), [1] * 4, BadLength([1] * 3),
                    (1, True, 1), (1, 1, 0), (-1, 1, 1), (1, 2.0, 1), (1, 1, None)):
            for grid, block in ((bad, self.block), (self.grid, bad)):
                with self.subTest(grid=grid, block=block):
                    self.assertEqual(
                        policy.validate_launch_config(grid, block, 0),
                        {"ok": False, "error_code": 1, "reason": "null_or_bad_dim",
                         "block_threads": 0},
                    )

    def test_bad_thread_limits(self):
        for limit in (None, True, False, 0, -1, 1024.0):
            with self.subTest(limit=limit):
                result = policy.validate_launch_config(self.grid, self.block, 0, limit)
                self.assertFalse(result["ok"])
                self.assertEqual(result["error_code"], 1)
                self.assertEqual(result["reason"], "null_or_bad_dim")

    def test_shared_memory_size_and_hardware_limit(self):
        check = policy.validate_launch_config
        self.assertTrue(check(self.grid, self.block, 0, hw_slm_bytes=0)["ok"])
        for size, limit in ((1, 0), (65537, 65536), (-1, 10), (True, 1), (0.0, 1),
                            (None, 8), (0, False), (0, -1), (0, 1.5), (0, None)):
            with self.subTest(size=size, limit=limit):
                self.assertEqual(
                    check(self.grid, self.block, size, hw_slm_bytes=limit),
                    {"ok": False, "error_code": 1, "reason": "bad_shared_mem",
                     "block_threads": 1024},
                )


class PlanTests(unittest.TestCase):
    def assertAccepted(self, result, effective, trivial=(), **launch):
        self.assertEqual(result, {
            "accepted": True,
            "error_code": 0,
            "rejected_attribute": None,
            "error_kind": "",
            "effective": effective,
            "emulated_or_trivial": list(trivial),
            **launch,
        })

    def assertRejected(self, result, code, kind, name=None):
        self.assertEqual(result, {
            "accepted": False,
            "error_code": code,
            "rejected_attribute": name,
            "error_kind": kind,
            "effective": {},
            "emulated_or_trivial": [],
        })

    def assertInvalidValues(self, name, values, **caps):
        for value in values:
            with self.subTest(name=name, value=value):
                self.assertRejected(single(name, value, **caps), 1, "invalid_value", name)

    def test_known_names_and_codes(self):
        self.assertEqual(policy.CUDA_ERROR_INVALID_VALUE, 1)
        self.assertEqual(policy.CUDA_ERROR_NOT_SUPPORTED, 801)
        self.assertEqual(policy.KNOWN_ATTRIBUTES, {
            "access_policy_window", "cooperative", "synchronization_policy",
            "cluster_dimension", "cluster_scheduling_policy_preference",
            "programmatic_stream_serialization", "programmatic_event",
            "priority", "mem_sync_domain", "ignore",
        })

    def test_empty_attributes(self):
        for attributes in (None, []):
            self.assertAccepted(policy.plan_launch_attributes(attributes), {})

    def test_malformed_list_and_entries(self):
        for bad in ((), {}, False, "priority", [None], [1], [{}], [{"value": 0}],
                    [attr([], 0)], [attr(None, 0)], [attr(1, 0)]):
            with self.subTest(bad=bad):
                self.assertRejected(policy.plan_launch_attributes(bad), 1, "invalid_value")
        self.assertRejected(policy.plan_launch_attributes([{"name": "ignore"}]),
                            1, "invalid_value", "ignore")

    def test_caps_are_checked_even_for_empty_attributes(self):
        for bad in ([], False, {"other": True}, {"supports_priority": 0},
                    {"supports_cooperative": 1}, {"supports_programmatic": None},
                    {"supports_access_policy_window": "yes"}, {"max_cluster_size": True},
                    {"max_cluster_size": -1}, {"max_cluster_size": 2.0},
                    {"supported_sync_policies": ("spin",)}, {"supported_sync_policies": [1]},
                    {"supported_sync_policies": "spin"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                policy.plan_launch_attributes(None, caps=bad)

    def test_unknown_attribute(self):
        self.assertRejected(single("future_attribute", None), 801,
                            "unknown_attribute", "future_attribute")

    def test_duplicate_precedes_invalid_second_value(self):
        for name, value in (("priority", 0), ("access_policy_window", None),
                            ("programmatic_stream_serialization", False)):
            with self.subTest(name=name):
                items = [attr(name, value), attr(name, "invalid")]
                self.assertRejected(policy.plan_launch_attributes(items),
                                    1, "duplicate_attribute", name)

    def test_failure_discards_first_value_and_trivial_marker(self):
        items = [attr("cluster_dimension", [1, 1, 1]), attr("cooperative", True)]
        self.assertRejected(policy.plan_launch_attributes(items),
                            801, "unsupported_cooperative", "cooperative")

    def test_first_error_wins_over_later_duplicate(self):
        items = [attr("priority", 2), attr("unknown", 0), attr("priority", 2)]
        self.assertRejected(policy.plan_launch_attributes(items),
                            801, "unknown_attribute", "unknown")

    def test_multiple_ignores_have_no_effect(self):
        items = [attr("ignore", None), attr("priority", 1), attr("ignore", 0)]
        self.assertAccepted(policy.plan_launch_attributes(items), {"priority": 1})
        self.assertInvalidValues("ignore", (True, False, 0.0, 1, -1, "0", []))

    def test_cooperative_requires_explicit_support_and_true(self):
        name = "cooperative"
        self.assertRejected(single(name, True), 801, "unsupported_cooperative", name)
        self.assertAccepted(single(name, True, supports_cooperative=True), {name: True})
        self.assertInvalidValues(name, (False, 0, 1, None, "true"))

    def test_trivial_cluster_is_normalized(self):
        name = "cluster_dimension"
        for dims in ((1, 1, 1), [1, 1, 1]):
            self.assertAccepted(single(name, dims), {name: (1, 1, 1)}, [name])
        self.assertAccepted(single(name, [1, 1, 1], max_cluster_size=0),
                            {name: (1, 1, 1)}, [name])

    def test_non_trivial_cluster_rejected_even_within_size_limit(self):
        name = "cluster_dimension"
        self.assertRejected(single(name, (1, 2, 1)), 801, "unsupported_cluster_dimension", name)
        self.assertRejected(single(name, [2, 1, 2], max_cluster_size=3),
                            801, "unsupported_cluster_dimension", name)
        self.assertRejected(single(name, [2, 1, 2], max_cluster_size=4),
                            801, "non_trivial_cluster_not_implemented", name)

    def test_bad_cluster_dimensions(self):
        self.assertInvalidValues("cluster_dimension", (
            None, 1, "111", [1, 1], (1, 1, 1, 1), (0, 1, 1), (1, -1, 1),
            (True, 1, 1), (1, 1, 1.0),
        ))

    def test_unmodeled_cluster_scheduling_is_explicitly_unsupported(self):
        name = "cluster_scheduling_policy_preference"
        self.assertRejected(single(name, "spread", max_cluster_size=8),
                            801, "unsupported_cluster_scheduling_policy_preference", name)

    def test_stream_serialization(self):
        name = "programmatic_stream_serialization"
        self.assertAccepted(single(name, False), {name: False})
        self.assertRejected(single(name, True), 801, "unsupported_programmatic", name)
        self.assertAccepted(single(name, True, supports_programmatic=True), {name: True})
        self.assertInvalidValues(name, (1, 0, None, "false"))

    def test_programmatic_event_defaults_and_capability(self):
        name = "programmatic_event"
        self.assertAccepted(single(name, {"enabled": False}),
                            {name: {"enabled": False, "flags": 0}})
        event = {"enabled": True, "flags": 3}
        self.assertRejected(single(name, event), 801, "unsupported_programmatic", name)
        self.assertAccepted(single(name, event, supports_programmatic=True), {name: event})

    def test_event_flags_checked_before_support(self):
        self.assertInvalidValues("programmatic_event", (
            None, True, {}, {"enabled": 1}, {"enabled": "true"},
            {"enabled": True, "flags": -1}, {"enabled": True, "flags": True},
            {"enabled": False, "flags": 0.0}, {"enabled": False, "flags": None},
        ))

    def test_priority_zero_and_signed_values(self):
        name = "priority"
        self.assertAccepted(single(name, 0, supports_priority=False), {name: 0})
        for value in (-4, 5):
            self.assertAccepted(single(name, value), {name: value})
            self.assertRejected(single(name, value, supports_priority=False),
                                801, "unsupported_priority", name)
        self.assertInvalidValues(name, (None, False, True, 1.0, "0"))

    def test_sync_requires_known_name_and_explicit_binding(self):
        name = "synchronization_policy"
        self.assertAccepted(single(name, "default"), {name: "default"})
        for value in ("spin", "yield", "blocking_sync"):
            with self.subTest(value=value):
                self.assertRejected(single(name, value), 801, "unsupported_sync_policy", name)
                self.assertAccepted(single(name, value, supported_sync_policies=[value]),
                                    {name: value})
        self.assertRejected(single(name, "spin", supported_sync_policies=["yield"]),
                            801, "unsupported_sync_policy", name)
        self.assertInvalidValues(name, ("other", None, ["spin"]), supported_sync_policies=["other"])

    def test_memory_sync_domain(self):
        name = "mem_sync_domain"
        self.assertAccepted(single(name, "default"), {name: "default"})
        for value in ("remote", None, 0, []):
            self.assertRejected(single(name, value), 801, "unsupported_mem_sync_domain", name)

    def test_access_window_clear_and_support_check(self):
        name = "access_policy_window"
        self.assertAccepted(single(name, None), {name: None})
        for value in ({}, {"hit_ratio": 0.5, "num_bytes": 2048}):
            self.assertRejected(single(name, value), 801, "unsupported_access_policy_window", name)
        self.assertInvalidValues(name, (False, [], 0))

    def test_access_window_numeric_bounds(self):
        name = "access_policy_window"
        for ratio in (0, 0.5, 1):
            window = {"hit_ratio": ratio, "num_bytes": 0}
            self.assertAccepted(single(name, window, supports_access_policy_window=True),
                                {name: window})
        bad = [{"hit_ratio": 0}, {"num_bytes": 1}]
        bad.extend({"hit_ratio": ratio, "num_bytes": 1}
                   for ratio in (True, -0.1, 1.1, float("nan"), "1", None))
        bad.extend({"hit_ratio": 0.2, "num_bytes": size} for size in (-1, True, 1.0, None))
        self.assertInvalidValues(name, bad, supports_access_policy_window=True)

    def test_launch_error_precedence(self):
        self.assertRejected(policy.plan_launch_ex(None, False), 400, "invalid_handle")
        for config in (None, [], "config"):
            with self.subTest(config=config):
                self.assertRejected(policy.plan_launch_ex(config, True), 1, "null_config")
        config = {
            "grid": (1, 1, 1), "block": (32, 32, 2), "shared_mem_bytes": -1,
            "attributes": [attr("cooperative", True)],
        }
        self.assertRejected(policy.plan_launch_ex(config, False), 400, "invalid_handle")
        self.assertRejected(policy.plan_launch_ex(config, True), 1, "block_threads_exceed_limit")
        config["block"] = (32, 1, 1)
        self.assertRejected(policy.plan_launch_ex(config, True), 1, "bad_shared_mem")
        config["shared_mem_bytes"] = 0
        self.assertRejected(policy.plan_launch_ex(config, True),
                            801, "unsupported_cooperative", "cooperative")

    def test_launch_required_fields_and_optional_attributes(self):
        config = {"grid": [2, 1, 1], "block": [8, 4, 1], "shared_mem_bytes": 0}
        self.assertAccepted(policy.plan_launch_ex(config, True), {},
                            launch_grid=(2, 1, 1), launch_block=(8, 4, 1), launch_smem=0)
        for field in config:
            with self.subTest(field=field):
                partial = config.copy()
                del partial[field]
                kind = "bad_shared_mem" if field == "shared_mem_bytes" else "null_or_bad_dim"
                self.assertRejected(policy.plan_launch_ex(partial, True), 1, kind)

    def test_launch_inputs_unchanged_on_failure_and_success(self):
        window = {"hit_ratio": 0.75, "num_bytes": 512}
        items = [
            attr("cluster_dimension", [1, 1, 1]),
            attr("programmatic_event", {"enabled": False}),
            attr("access_policy_window", window),
            attr("priority", -1),
        ]
        config = {"grid": [5, 1, 1], "block": [4, 2, 1], "shared_mem_bytes": 32,
                  "attributes": items}
        caps = {"supports_access_policy_window": True}
        original = deepcopy((config, caps))
        self.assertRejected(policy.plan_launch_ex(config, True),
                            801, "unsupported_access_policy_window", "access_policy_window")
        self.assertEqual((config, caps), original)
        result = policy.plan_launch_ex(config, True, caps=caps)
        self.assertAccepted(result, {
            "cluster_dimension": (1, 1, 1),
            "programmatic_event": {"enabled": False, "flags": 0},
            "access_policy_window": window,
            "priority": -1,
        }, ["cluster_dimension"], launch_grid=(5, 1, 1), launch_block=(4, 2, 1), launch_smem=32)
        result["effective"]["access_policy_window"]["num_bytes"] = 0
        result["effective"]["programmatic_event"]["enabled"] = True
        self.assertEqual((config, caps), original)

    def test_known_attribute_matrix(self):
        caps = {
            "supports_access_policy_window": True,
            "supports_cooperative": True,
            "supports_programmatic": True,
            "supported_sync_policies": ["blocking_sync"],
            "max_cluster_size": 8,
        }
        window = {"hit_ratio": 1.0, "num_bytes": 0}
        cases = {
            "access_policy_window": (window, window),
            "cooperative": (True, True),
            "synchronization_policy": ("blocking_sync", "blocking_sync"),
            "cluster_dimension": ([1, 1, 1], (1, 1, 1)),
            "programmatic_stream_serialization": (True, True),
            "programmatic_event": ({"enabled": True}, {"enabled": True, "flags": 0}),
            "priority": (-7, -7),
            "mem_sync_domain": ("default", "default"),
            "ignore": (0, None),
        }
        scheduling = "cluster_scheduling_policy_preference"
        self.assertEqual(cases.keys() | {scheduling}, policy.KNOWN_ATTRIBUTES)
        for name, (value, normalized) in cases.items():
            with self.subTest(name=name):
                expected = {} if name == "ignore" else {name: normalized}
                trivial = [name] if name == "cluster_dimension" else []
                self.assertAccepted(single(name, value, **caps), expected, trivial)

        # A scheduling preference must also invalidate an otherwise valid plan.
        items = [attr(name, value) for name, (value, _) in cases.items()]
        expected = {name: value for name, (_, value) in cases.items() if name != "ignore"}
        self.assertAccepted(policy.plan_launch_attributes(items, caps=caps),
                            expected, ["cluster_dimension"])
        items.append(attr(scheduling, "default"))
        self.assertRejected(policy.plan_launch_attributes(items, caps=caps),
                            801, "unsupported_cluster_scheduling_policy_preference", scheduling)

    def test_randomized_failures_discard_every_effective_attribute(self):
        rng = random.Random(7163)
        invalid = [
            attr("priority", True), attr("cluster_dimension", [1, 1, 0]),
            attr("cooperative", 1), attr("programmatic_event", {"enabled": 0}),
            attr("programmatic_stream_serialization", 0), attr("ignore", -1),
            attr("synchronization_policy", "unknown"), attr("access_policy_window", []),
        ]
        for case in range(512):
            bad = rng.choice(invalid)
            valid = [
                attr("priority", rng.randint(-32, 32)), attr("cluster_dimension", [1, 1, 1]),
                attr("synchronization_policy", "default"), attr("mem_sync_domain", "default"),
                attr("programmatic_event", {"enabled": False, "flags": rng.randrange(16)}),
                attr("programmatic_stream_serialization", False), attr("access_policy_window", None),
            ]
            # Keep the malformed value distinct from every name in the valid prefix.
            pool = [item for item in valid if item["name"] != bad["name"]]
            prefix = rng.sample(pool, rng.randint(1, len(pool)))
            errors = [
                (attr(f"unknown_{case}", None), 801, "unknown_attribute"),
                (deepcopy(rng.choice(prefix)), 1, "duplicate_attribute"),
                (bad, 1, "invalid_value"),
            ]
            rng.shuffle(errors)
            # Rotate the suffix so every error must win exactly once per prefix.
            for index, (first, code, kind) in enumerate(errors):
                with self.subTest(case=case, first=kind, name=first["name"]):
                    suffix = errors[index:] + errors[:index]
                    items = prefix + [item for item, _, _ in suffix]
                    result = policy.plan_launch_attributes(items)
                    self.assertIs(result["accepted"], False)
                    self.assertRejected(result, code, kind, first["name"])

    def test_boolean_values_rejected_in_numeric_attribute_fields(self):
        for flag in (True, False):
            with self.subTest(flag=flag):
                self.assertInvalidValues("priority", [flag])
                self.assertInvalidValues("ignore", [flag])
                self.assertInvalidValues("programmatic_event", [{"enabled": False, "flags": flag}])
                self.assertInvalidValues("access_policy_window", [
                    {"hit_ratio": flag, "num_bytes": 1},
                    {"hit_ratio": 1, "num_bytes": flag},
                ], supports_access_policy_window=True)
                with self.assertRaises(ValueError):
                    policy.plan_launch_attributes([], caps={"max_cluster_size": flag})

    def test_boolean_dimensions_and_launch_limits(self):
        unit = (1, 1, 1)
        for flag in (True, False):
            for axis in range(3):
                with self.subTest(flag=flag, axis=axis):
                    dims = list(unit)
                    dims[axis] = flag
                    self.assertInvalidValues("cluster_dimension", [dims])
                    for grid, block in ((dims, unit), (unit, dims)):
                        result = policy.validate_launch_config(grid, block, 0)
                        self.assertIs(result["ok"], False)
                        self.assertEqual(result["reason"], "null_or_bad_dim")
            for field in ("shared_mem_bytes", "max_threads_per_block", "hw_slm_bytes"):
                with self.subTest(flag=flag, field=field):
                    options = {"shared_mem_bytes": 0, field: flag}
                    result = policy.validate_launch_config(unit, unit, **options)
                    self.assertIs(result["ok"], False)
                    self.assertEqual(result["error_code"], 1)

    def test_nested_window_and_launch_inputs_are_independent(self):
        window = {
            "hit_ratio": 0.25,
            "num_bytes": 256,
            "metadata": {"ranges": [{"offsets": [0, 64]}]},
        }
        config = {
            "grid": [4, 1, 1], "block": [16, 1, 1], "shared_mem_bytes": 0,
            "attributes": [
                attr("access_policy_window", window),
                attr("synchronization_policy", "spin"),
                attr("cluster_dimension", [1, 1, 1]),
            ],
        }
        caps = {"supports_access_policy_window": True, "supported_sync_policies": ["spin"]}
        original = deepcopy((config, caps))
        rejected = policy.plan_launch_ex(config, True, caps={"supports_access_policy_window": True})
        self.assertRejected(rejected, 801, "unsupported_sync_policy", "synchronization_policy")
        self.assertEqual((config, caps), original)

        plan = policy.plan_launch_ex(config, True, caps=caps)
        self.assertIs(plan["accepted"], True)
        self.assertEqual((config, caps), original)
        planned_window = plan["effective"]["access_policy_window"]
        self.assertEqual(planned_window, window)
        planned_window["metadata"]["ranges"][0]["offsets"].append(128)
        self.assertEqual((config, caps), original)
        snapshot = deepcopy(plan)
        window["metadata"]["ranges"].clear()
        config["attributes"][-1]["value"][0] = 2
        config["grid"][0] = 8
        caps["supported_sync_policies"].clear()
        self.assertEqual(plan, snapshot)


if __name__ == "__main__":
    unittest.main()

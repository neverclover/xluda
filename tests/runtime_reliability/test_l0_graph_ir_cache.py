"""CPU-only tests for the cross-process Level Zero graph manifest."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from threading import Barrier
import unittest
from unittest import mock


MODULE_PATH = Path(__file__).resolve().parents[2] / "tools" / "l0_graph_ir_cache.py"
spec = importlib.util.spec_from_file_location("l0_graph_ir_cache", MODULE_PATH)
cache = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cache)

TEMP_ROOT = Path(r"G:\xluda-esimd\tmp") / "NX1C01_GRAPH_IR_CACHE"


def graph_inputs():
    return {
        "target_sm": 90,
        "driver_fingerprint": "驱动 32.0 / compiler 2",
        "kernel_hashes": {
            "reduce": hashlib.sha256(b"reduce kernel").hexdigest(),
            "add": hashlib.sha256(b"add kernel").hexdigest(),
        },
        "arena_slots": [
            {"slot_id": 9, "byte_offset": 0, "byte_size": 32, "alignment": 16},
            {"slot_id": 2, "byte_offset": 128, "byte_size": 48, "alignment": 64},
            {"slot_id": 0, "byte_offset": 32, "byte_size": 16, "alignment": 1},
        ],
        "nodes": [
            {"id": 3, "stem": "reduce", "gx": 4, "args": [], "deps": [5, 1]},
            {
                "id": 20, "stem": "add", "gx": 2,
                "args": [
                    {"kind": "scalar_i", "value": -7},
                    {"kind": "scalar_f", "value": 3},
                    {"kind": "arena", "slot_id": 9, "offset": 31},
                    {"kind": "arena", "slot_id": 2, "offset": 16, "byte_size": 32},
                ],
            },
            {
                "id": 5, "stem": "reduce", "gx": 3, "deps": [20, 10],
                "args": [{"kind": "arena", "slot_id": 0, "offset": 0, "byte_size": 16}],
            },
            {"id": 1, "stem": "add", "gx": 1, "args": [], "deps": [10]},
            {
                "id": 10, "stem": "add", "gx": 1,
                "args": [{"kind": "scalar_f", "value": -1.25}],
            },
        ],
    }


class GraphManifestTests(unittest.TestCase):
    def setUp(self):
        self.inputs = graph_inputs()
        self.manifest = cache.build_ir_manifest(**self.inputs)

    def assertInvalid(self, candidate):
        errors = cache.validate_ir_manifest(candidate)
        self.assertIsInstance(errors, list)
        self.assertGreater(len(errors), 0)
        for message in errors:
            self.assertIsInstance(message, str)
            self.assertTrue(message.strip())

    def assertRejectedGraph(self, candidate):
        with self.assertRaises(ValueError):
            cache.build_ir_manifest(**{key: candidate[key] for key in self.inputs})
        self.assertInvalid(candidate)

    def test_schema_and_deterministic_levels(self):
        m = self.manifest
        self.assertEqual(cache.SCHEMA_VERSION, 1)
        self.assertEqual(m["schema_version"], 1)
        self.assertEqual(set(m), set(self.inputs) | {"schema_version", "arena_bytes"})
        self.assertEqual(m["target_sm"], 90)
        self.assertEqual(m["driver_fingerprint"], self.inputs["driver_fingerprint"])
        self.assertEqual(list(m["kernel_hashes"]), ["add", "reduce"])
        self.assertEqual(m["kernel_hashes"], self.inputs["kernel_hashes"])
        self.assertEqual(m["arena_bytes"], 176)
        self.assertEqual([s["slot_id"] for s in m["arena_slots"]], [0, 2, 9])
        self.assertEqual([s["byte_offset"] for s in m["arena_slots"]], [32, 128, 0])
        # Node 1 becomes ready after 10, but cannot jump ahead of root 20.
        nodes = m["nodes"]
        self.assertEqual([n["id"] for n in nodes], [10, 20, 1, 5, 3])
        self.assertEqual([n["deps"] for n in nodes], [[], [], [10], [10, 20], [1, 5]])
        self.assertEqual([n["gx"] for n in nodes], [1, 2, 1, 3, 4])
        for node in nodes:
            self.assertEqual(set(node), {"id", "stem", "gx", "args", "deps"})
        self.assertEqual(cache.validate_ir_manifest(m), [])

    def test_scalar_normalization_and_exact_slot_ends(self):
        nodes = self.manifest["nodes"]
        args = nodes[1]["args"]
        self.assertEqual(nodes[0]["args"][0]["value"], -1.25)
        self.assertEqual(args[0], {"kind": "scalar_i", "value": -7})
        self.assertIs(type(args[0]["value"]), int)
        self.assertEqual(args[1], {"kind": "scalar_f", "value": 3.0})
        self.assertIs(type(args[1]["value"]), float)
        self.assertEqual(args[2], {"kind": "arena", "slot_id": 9, "offset": 31})
        self.assertEqual(args[3]["offset"] + args[3]["byte_size"], 48)
        self.assertEqual(nodes[3]["args"][0]["byte_size"], 16)
        self.assertEqual(nodes[3]["args"][0]["offset"], 0)

    def test_no_slots_and_inclusive_sm_limits(self):
        inputs = graph_inputs()
        inputs["arena_slots"] = []
        inputs["nodes"] = [{"id": 0, "stem": "add", "gx": 1, "args": []}]
        for sm in (80, 120):
            with self.subTest(sm=sm):
                inputs["target_sm"] = sm
                m = cache.build_ir_manifest(**inputs)
                self.assertEqual(m["target_sm"], sm)
                self.assertEqual(m["arena_slots"], [])
                self.assertEqual(m["arena_bytes"], 0)
                self.assertEqual(m["nodes"][0]["deps"], [])
                self.assertEqual(cache.validate_ir_manifest(m), [])
                self.assertInvalid(dict(m, arena_bytes=False))
                self.assertInvalid(dict(m, arena_bytes=1))

    def test_detached_snapshot_and_no_input_mutation(self):
        inputs = graph_inputs()
        before = deepcopy(inputs)
        result = cache.build_ir_manifest(**inputs)
        self.assertEqual(inputs, before)
        self.assertIs(type(inputs["nodes"][1]["args"][1]["value"]), int)
        self.assertIsNot(result["kernel_hashes"], inputs["kernel_hashes"])
        self.assertIsNot(result["arena_slots"], inputs["arena_slots"])
        self.assertIsNot(result["arena_slots"][2], inputs["arena_slots"][0])
        self.assertIsNot(result["nodes"], inputs["nodes"])
        self.assertIsNot(result["nodes"][1], inputs["nodes"][1])
        self.assertIsNot(result["nodes"][1]["args"], inputs["nodes"][1]["args"])
        self.assertIsNot(result["nodes"][4]["deps"], inputs["nodes"][0]["deps"])
        result["nodes"][4]["deps"].clear()
        result["nodes"][1]["args"][2]["offset"] = 0
        result["nodes"][1]["args"][0]["value"] = 100
        result["arena_slots"][2]["alignment"] = 1
        result["kernel_hashes"].clear()
        self.assertEqual(inputs, before)
        inputs["nodes"][0]["deps"].append(3)
        invalid_before = deepcopy(inputs)
        with self.assertRaises(ValueError):
            cache.build_ir_manifest(**inputs)
        self.assertEqual(inputs, invalid_before)

    def test_shuffled_input_is_identical(self):
        inputs = self.inputs
        inputs["nodes"].reverse()
        inputs["arena_slots"].reverse()
        inputs["kernel_hashes"] = dict(reversed(inputs["kernel_hashes"].items()))
        for node in inputs["nodes"]:
            if "deps" in node:
                node["deps"].reverse()
        reordered = cache.build_ir_manifest(**inputs)
        self.assertEqual(reordered, self.manifest)
        self.assertEqual(cache.canonical_json_bytes(reordered),
                         cache.canonical_json_bytes(self.manifest))
        self.assertEqual(cache.manifest_digest(reordered), cache.manifest_digest(self.manifest))

    def test_iterative_long_chain_with_forward_references(self):
        nodes = [
            {"id": i, "stem": "add", "gx": 1, "args": [], "deps": [i - 1] if i else []}
            for i in reversed(range(1500))
        ]
        result = cache.build_ir_manifest(**dict(self.inputs, nodes=nodes))
        self.assertEqual([node["id"] for node in result["nodes"]], list(range(1500)))
        self.assertEqual(cache.validate_ir_manifest(result), [])
        nodes[-1]["deps"] = [1499]
        with self.assertRaisesRegex(ValueError, "cycle"):
            cache.build_ir_manifest(**dict(self.inputs, nodes=nodes))

    def test_target_driver_and_container_types(self):
        cases = {
            "target_sm": [True, False, 79, 121, -90, 90.0, "90", None],
            "driver_fingerprint": ["", None, 1, b"driver", False, "\ud800"],
            "kernel_hashes": [None, [], (), {}],
            "arena_slots": [None, {}, (), ["slot"]],
            "nodes": [None, {}, (), [], [1]],
        }
        for key, values in cases.items():
            for index, value in enumerate(values):
                with self.subTest(key=key, index=index):
                    self.assertRejectedGraph(dict(self.manifest, **{key: value}))

    def test_kernel_stem_and_digest_format(self):
        digest = self.manifest["kernel_hashes"]["add"]
        invalid = [None, 12, b"bad", "", digest[1:], digest + "0", digest + "\n",
                   "g" + digest[1:], "A" + digest[1:]]
        for index, value in enumerate(invalid):
            with self.subTest(index=index):
                m = deepcopy(self.manifest)
                m["kernel_hashes"]["add"] = value
                self.assertRejectedGraph(m)
        for stem in ("", 0, False, None, b"add"):
            with self.subTest(stem=stem):
                m = deepcopy(self.manifest)
                m["kernel_hashes"][stem] = digest
                self.assertRejectedGraph(m)

    def test_slot_alignment_overlap_and_integer_fields(self):
        # Slot 0 starts exactly where slot 9 ends. Move either end into the other.
        changes = [
            (0, {"byte_offset": 31}), (2, {"byte_size": 33}),
            (1, {"byte_offset": 0}), (1, {"byte_offset": 129}),
            (1, {"alignment": 3}), (1, {"slot_id": 0}),
            (0, {"byte_size": 0}), (0, {"alignment": 0}), (0, {"extra": 2}),
        ]
        for key in ("slot_id", "byte_offset", "byte_size", "alignment"):
            changes.extend((0, {key: bad}) for bad in (False, True, -1, 1.0, "1", None))
        for index, change in changes:
            with self.subTest(slot=index, change=change):
                m = deepcopy(self.manifest)
                m["arena_slots"][index].update(change)
                self.assertRejectedGraph(m)
        for size in (True, 176.0, -1, 175, 177, "176"):
            with self.subTest(size=size):
                self.assertInvalid(dict(self.manifest, arena_bytes=size))

    def test_arena_argument_bounds_and_span(self):
        base = {"kind": "arena", "slot_id": 9, "offset": 31}
        changes = [
            {"slot_id": 99}, {"slot_id": False}, {"slot_id": 9.0}, {"slot_id": -1},
            {"offset": -1}, {"offset": 32}, {"offset": 33}, {"offset": True},
            {"offset": 0.0}, {"byte_size": 2}, {"byte_size": 0}, {"byte_size": -1},
            {"byte_size": True}, {"byte_size": 1.0}, {"byte_size": None},
            {"offset": 0, "byte_size": 33}, {"value": 0},
        ]
        for change in changes:
            with self.subTest(change=change):
                m = deepcopy(self.manifest)
                m["nodes"][0]["args"] = [base | change]
                self.assertRejectedGraph(m)
        for key in ("slot_id", "offset"):
            m = deepcopy(self.manifest)
            m["nodes"][1]["args"][2].pop(key)
            self.assertRejectedGraph(m)

    def test_scalar_types_finiteness_and_closed_argument_shapes(self):
        invalid = [
            1, [], {}, None, {"kind": "unknown"}, {"kind": []},
            {"kind": "scalar_arena", "slot_id": 0, "offset": 0},
            {"kind": "scalar_i"}, {"kind": "scalar_f", "value": 2, "offset": 0},
            {"kind": "scalar_i", "value": 1, "byte_size": 1},
        ]
        for kind in ("scalar_i", "scalar_f"):
            for value in (False, True, None, "1", math.inf, -math.inf, math.nan):
                invalid.append({"kind": kind, "value": value})
        invalid.append({"kind": "scalar_i", "value": 1.0})
        invalid.append({"kind": "scalar_f", "value": 10 ** 400})
        for index, arg in enumerate(invalid):
            with self.subTest(index=index):
                m = deepcopy(self.manifest)
                m["nodes"][0]["args"] = [arg]
                self.assertRejectedGraph(m)

    def test_node_field_errors(self):
        invalid = {
            "id": [-1, 20, True, False, 10.0, "10"],
            "stem": ["missing", "", None, [], 1],
            "gx": [0, -1, True, 1.0, "1"],
            "args": [None, {}, (), "args"],
            "deps": [None, {}, (10,), [10.0], [True], [False], [-1], [[]]],
            "extra": [1],
        }
        for key, values in invalid.items():
            for value in values:
                with self.subTest(key=key, value=value):
                    m = deepcopy(self.manifest)
                    m["nodes"][2][key] = value
                    self.assertRejectedGraph(m)

    def test_self_duplicate_unknown_and_cyclic_dependencies(self):
        for deps, diagnostic in (([10], "self"), ([20, 20], "duplicate"),
                                 ([77], "unknown"), ([3], "cycle")):
            with self.subTest(diagnostic=diagnostic):
                m = deepcopy(self.manifest)
                m["nodes"][0]["deps"] = deps
                self.assertRejectedGraph(m)
                self.assertIn(diagnostic, cache.validate_ir_manifest(m)[0])

    def test_stored_schema_and_order(self):
        for version in (0, 2, True, 1.0, None, "1"):
            with self.subTest(version=version):
                self.assertInvalid(dict(self.manifest, schema_version=version))
        for key in self.manifest:
            with self.subTest(missing=key):
                m = self.manifest.copy()
                del m[key]
                self.assertInvalid(m)
        self.assertInvalid(dict(self.manifest, extra=1))
        m = deepcopy(self.manifest)
        m["nodes"].reverse()
        self.assertInvalid(m)
        m = deepcopy(self.manifest)
        m["nodes"][-1]["deps"].reverse()
        self.assertInvalid(m)
        m = deepcopy(self.manifest)
        m["arena_slots"].reverse()
        self.assertInvalid(m)

    def test_validator_handles_non_json_objects_and_cycles(self):
        class ForeignKey:
            def __hash__(self):
                return hash("kind")

            def __eq__(self, other):
                raise TypeError("unsupported key comparison")

        circular = {}
        circular["nodes"] = [circular]
        for candidate in (None, True, 0, "{}", [], (), object(), b"{}", circular):
            self.assertInvalid(candidate)
        m = deepcopy(self.manifest)
        m["nodes"][0]["args"].append(m)
        self.assertInvalid(m)
        self.assertInvalid(dict(self.manifest, kernel_hashes={1: object()}))
        m = deepcopy(self.manifest)
        m["nodes"][0]["args"] = [{ForeignKey(): "scalar_i", "value": 0}]
        self.assertRejectedGraph(m)

    def test_one_hundred_seeded_malformed_manifests(self):
        rng = random.Random(3101)
        for index in range(100):
            m = deepcopy(self.manifest)
            record = rng.choice([m, rng.choice(m["arena_slots"]), rng.choice(m["nodes"]),
                                 rng.choice(m["nodes"][1]["args"]), m["kernel_hashes"]])
            field = rng.choice(list(record))
            record[field] = rng.choice([None, False, {"bad": index}, [object()]])
            with self.subTest(index=index, field=field):
                self.assertInvalid(m)

    def test_usability_hit_and_invalidation_priority(self):
        m = self.manifest
        before = deepcopy(m)
        current = {
            "current_target_sm": m["target_sm"],
            "current_driver_fingerprint": m["driver_fingerprint"],
            "current_kernel_hashes": dict(reversed(m["kernel_hashes"].items())),
        }
        self.assertEqual(cache.check_ir_usable(m, **current),
                         {"usable": True, "reason": None, "errors": []})
        hashes = current["current_kernel_hashes"]
        for changed in ({}, {"add": hashes["add"]}, dict(hashes, other=hashes["add"]),
                        dict(hashes, add=hashlib.sha256(b"changed").hexdigest())):
            current["current_kernel_hashes"] = changed
            self.assertEqual(cache.check_ir_usable(m, **current),
                             {"usable": False, "reason": "kernel_hash_mismatch", "errors": []})
        current["current_driver_fingerprint"] = "another compiler"
        self.assertEqual(cache.check_ir_usable(m, **current),
                         {"usable": False, "reason": "driver_fingerprint_mismatch", "errors": []})
        current["current_target_sm"] = 100
        self.assertEqual(cache.check_ir_usable(m, **current),
                         {"usable": False, "reason": "target_sm_mismatch", "errors": []})
        for candidate in (None, dict(m, schema_version=2), dict(m, arena_bytes=0)):
            result = cache.check_ir_usable(candidate, **current)
            self.assertFalse(result["usable"])
            self.assertEqual(result["reason"], "invalid_manifest")
            self.assertTrue(result["errors"])
            self.assertEqual(result["errors"], cache.validate_ir_manifest(candidate))
        self.assertEqual(m, before)

    def test_canonical_utf8_bytes_and_digest(self):
        m = self.manifest
        expected = json.dumps(m, sort_keys=True, separators=(",", ":"),
                              ensure_ascii=False, allow_nan=False).encode("utf-8")
        encoded = cache.canonical_json_bytes(m)
        self.assertIsInstance(encoded, bytes)
        self.assertEqual(encoded, expected)
        self.assertIn("驱动".encode("utf-8"), encoded)
        self.assertEqual(json.loads(encoded), m)
        reordered = dict(reversed(m.items()))
        reordered["kernel_hashes"] = dict(reversed(m["kernel_hashes"].items()))
        reordered["nodes"] = [dict(reversed(n.items())) for n in m["nodes"]]
        self.assertEqual(cache.canonical_json_bytes(reordered), expected)
        digest = hashlib.sha256(expected).hexdigest()
        self.assertEqual(cache.manifest_digest(m), digest)
        self.assertEqual(cache.manifest_digest(reordered), digest)
        self.assertEqual(len(digest), 64)
        self.assertNotEqual(cache.manifest_digest(dict(m, target_sm=100)), digest)

    def test_canonical_encoder_rejects_invalid_data(self):
        circular = {}
        circular["loop"] = circular
        for bad in (None, [], "{}", 1, circular, {"v": object()}, {"v": math.nan},
                    {"v": math.inf}, {"v": -math.inf}):
            with self.assertRaises(ValueError):
                cache.canonical_json_bytes(bad)
            with self.assertRaises(ValueError):
                cache.manifest_digest(bad)

    def test_boundary_seeded_200_node_dag_is_deterministic(self):
        rng = random.Random(310200)
        inputs = self.inputs
        stems = [f"op_{i}" for i in range(8)]
        inputs["kernel_hashes"] = {
            stem: hashlib.sha256(stem.encode("ascii")).hexdigest() for stem in stems
        }
        nodes = []
        depths = []
        for i in range(200):
            deps = rng.sample(range(i), rng.randint(0, min(i, 6)))
            # Every parent has a smaller ID, so depth is known without sorting the DAG.
            depths.append(1 + max((depths[d] for d in deps), default=-1))
            slot = rng.choice(inputs["arena_slots"])
            arg = {"kind": "arena", "slot_id": slot["slot_id"],
                   "offset": rng.randrange(slot["byte_size"])}
            nodes.append({"id": i, "stem": rng.choice(stems), "gx": rng.randint(1, 32),
                          "args": [arg], "deps": deps})
        inputs["nodes"] = nodes
        expected = sorted(range(200), key=lambda i: (depths[i], i))
        self.assertNotEqual(expected, list(range(200)))
        built = cache.build_ir_manifest(**inputs)
        self.assertEqual([n["id"] for n in built["nodes"]], expected)
        self.assertEqual(cache.validate_ir_manifest(built), [])
        for node in built["nodes"]:
            self.assertEqual(node["deps"], sorted(nodes[node["id"]]["deps"]))

        encoded = cache.canonical_json_bytes(built)
        shuffled = deepcopy(inputs)
        items = list(inputs["kernel_hashes"].items())
        for iteration in range(4):
            rng.shuffle(items)
            shuffled["kernel_hashes"] = dict(items)
            rng.shuffle(shuffled["arena_slots"])
            rng.shuffle(shuffled["nodes"])
            for node in shuffled["nodes"]:
                rng.shuffle(node["deps"])
            with self.subTest(iteration=iteration):
                rebuilt = cache.build_ir_manifest(**shuffled)
                self.assertEqual([n["id"] for n in rebuilt["nodes"]], expected)
                self.assertEqual(cache.canonical_json_bytes(rebuilt), encoded)
                self.assertEqual(cache.manifest_digest(rebuilt), cache.manifest_digest(built))

    def test_boundary_touching_slots_and_one_byte_overlap(self):
        first = {"slot_id": 8, "byte_offset": 64, "byte_size": 16, "alignment": 64}
        second = {"slot_id": 2, "byte_offset": 80, "byte_size": 11, "alignment": 16}
        self.inputs["arena_slots"] = [second, first]
        self.inputs["nodes"] = [{"id": 0, "stem": "add", "gx": 1, "args": []}]
        self.assertEqual(second["byte_offset"], first["byte_offset"] + first["byte_size"])
        m = cache.build_ir_manifest(**self.inputs)
        self.assertEqual(m["arena_bytes"], 91)
        self.assertEqual(m["arena_slots"], [second, first])
        self.assertEqual(cache.validate_ir_manifest(m), [])

        # Extend the first range so both starts stay aligned and the last end is unchanged.
        first["byte_size"] += 1
        with self.assertRaisesRegex(ValueError, "overlap"):
            cache.build_ir_manifest(**self.inputs)
        m["arena_slots"][1]["byte_size"] += 1
        self.assertIn("overlap", cache.validate_ir_manifest(m)[0])

    def test_boundary_arena_offset_without_size(self):
        for size in (1, 17, 4096):
            with self.subTest(size=size):
                slot = {"slot_id": 1, "byte_offset": 128, "byte_size": size, "alignment": 64}
                arg = {"kind": "arena", "slot_id": 1, "offset": size - 1}
                self.inputs["arena_slots"] = [slot]
                self.inputs["nodes"] = [{"id": 0, "stem": "add", "gx": 1, "args": [arg]}]
                m = cache.build_ir_manifest(**self.inputs)
                self.assertEqual(m["nodes"][0]["args"], [arg])
                self.assertEqual(cache.validate_ir_manifest(m), [])
                arg["offset"] = size
                with self.assertRaisesRegex(ValueError, "slot bounds"):
                    cache.build_ir_manifest(**self.inputs)
                m["nodes"][0]["args"][0]["offset"] = size
                self.assertInvalid(m)


class GraphManifestFileTests(unittest.TestCase):
    def setUp(self):
        TEMP_ROOT.mkdir(parents=True, exist_ok=True)
        directory = self.enterContext(tempfile.TemporaryDirectory(dir=TEMP_ROOT))
        self.path = Path(directory) / "nested" / "cache" / "graph.json"
        self.tmp = self.path.with_name(self.path.name + f".tmp.{os.getpid()}")
        self.manifest = cache.build_ir_manifest(**graph_inputs())

    def test_save_replace_and_load_exact_bytes(self):
        m = self.manifest
        before = deepcopy(m)
        self.assertFalse(self.path.parent.exists())
        with mock.patch.object(cache.os, "replace", wraps=os.replace) as replace:
            self.assertIsNone(cache.save_ir_manifest(self.path, m))
            replace.assert_called_once_with(self.tmp, self.path)
        self.assertTrue(self.path.is_file())
        self.assertFalse(self.tmp.exists())
        self.assertEqual(self.path.read_bytes(), cache.canonical_json_bytes(m))
        loaded = cache.load_ir_manifest(str(self.path))
        self.assertEqual(loaded, before)
        self.assertIsNot(loaded, m)
        self.assertEqual(cache.validate_ir_manifest(loaded), [])
        self.assertEqual(cache.manifest_digest(loaded), cache.manifest_digest(m))
        self.assertEqual(m, before)
        updated = dict(m, target_sm=100)
        cache.save_ir_manifest(str(self.path), updated)
        self.assertEqual(cache.load_ir_manifest(self.path), updated)
        self.assertEqual(self.path.read_bytes(), cache.canonical_json_bytes(updated))
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_reuse_after_writer_process_exits(self):
        writer = (
            "import sys\n"
            "from test_l0_graph_ir_cache import cache, graph_inputs\n"
            "cache.save_ir_manifest(sys.argv[1], cache.build_ir_manifest(**graph_inputs()))"
        )
        subprocess.run(
            [sys.executable, "-B", "-X", "utf8", "-c", writer, str(self.path)],
            cwd=Path(__file__).resolve().parent, check=True,
        )
        loaded = cache.load_ir_manifest(self.path)
        self.assertEqual(loaded, self.manifest)
        self.assertEqual(self.path.read_bytes(), cache.canonical_json_bytes(self.manifest))
        self.assertEqual(cache.manifest_digest(loaded), cache.manifest_digest(self.manifest))
        result = cache.check_ir_usable(
            loaded,
            current_driver_fingerprint=self.manifest["driver_fingerprint"],
            current_target_sm=self.manifest["target_sm"],
            current_kernel_hashes=self.manifest["kernel_hashes"],
        )
        self.assertEqual(result, {"usable": True, "reason": None, "errors": []})

    def test_duplicate_json_fields_cannot_hide_invalid_data(self):
        self.path.parent.mkdir(parents=True)
        data = cache.canonical_json_bytes(self.manifest)
        for field in (b'"schema_version":', b'"byte_offset":', b'"gx":'):
            with self.subTest(field=field):
                self.assertIn(field, data)
                self.path.write_bytes(data.replace(field, field + b"-1," + field, 1))
                with self.assertRaises(ValueError):
                    cache.load_ir_manifest(self.path)

    def test_load_rejects_bad_utf8_json_truncation_and_schema(self):
        self.path.parent.mkdir(parents=True)
        data = cache.canonical_json_bytes(self.manifest)
        wrong_schema = json.dumps(dict(self.manifest, schema_version=2)).encode("utf-8")
        for index, payload in enumerate((b"", b"\xff", b"{bad}", data[:-1], data[:50],
                                         b"[]", b"null", b"{}", wrong_schema, data + b"{}")):
            with self.subTest(index=index):
                self.path.write_bytes(payload)
                with self.assertRaises(ValueError):
                    cache.load_ir_manifest(self.path)
                self.assertEqual(self.path.read_bytes(), payload)

    def test_validation_failure_never_writes_or_replaces(self):
        with self.assertRaises(ValueError):
            cache.save_ir_manifest(self.path, {})
        self.assertFalse(self.path.parent.exists())
        cache.save_ir_manifest(self.path, self.manifest)
        original = self.path.read_bytes()
        invalid = deepcopy(self.manifest)
        invalid["nodes"][1]["args"][3]["byte_size"] += 1
        with mock.patch.object(Path, "write_bytes") as write, mock.patch.object(
            cache.os, "replace"
        ) as replace:
            for bad in (None, [], invalid, dict(self.manifest, schema_version=True),
                        dict(self.manifest, arena_bytes=175)):
                with self.assertRaises(ValueError):
                    cache.save_ir_manifest(self.path, bad)
                self.assertEqual(self.path.read_bytes(), original)
                self.assertFalse(self.tmp.exists())
            write.assert_not_called()
            replace.assert_not_called()
        self.assertEqual(cache.load_ir_manifest(self.path), self.manifest)

    def test_replace_failure_keeps_previous_file_and_cleans_temp(self):
        cache.save_ir_manifest(self.path, self.manifest)
        original = self.path.read_bytes()
        with mock.patch.object(cache.os, "replace", side_effect=OSError("replace failed")):
            with self.assertRaisesRegex(OSError, "replace failed"):
                cache.save_ir_manifest(self.path, dict(self.manifest, target_sm=100))
        self.assertEqual(self.path.read_bytes(), original)
        self.assertFalse(self.tmp.exists())
        self.assertEqual(cache.load_ir_manifest(self.path), self.manifest)

    def test_boundary_nested_scalar_f_signed_zero_and_integer(self):
        inputs = graph_inputs()
        for node in inputs["nodes"]:
            node["args"].extend([{"kind": "scalar_f", "value": -0.0},
                                 {"kind": "scalar_f", "value": 5}])
        built = cache.build_ir_manifest(**inputs)
        explicit = deepcopy(inputs)
        for node in explicit["nodes"]:
            node["args"][-1]["value"] = 5.0
        expected = cache.canonical_json_bytes(cache.build_ir_manifest(**explicit))
        self.assertEqual(cache.canonical_json_bytes(built), expected)
        cache.save_ir_manifest(self.path, built)
        self.assertEqual(self.path.read_bytes(), expected)
        loaded = cache.load_ir_manifest(self.path)
        for manifest in (built, loaded):
            for node in manifest["nodes"]:
                zero, five = (arg["value"] for arg in node["args"][-2:])
                self.assertIs(type(zero), float)
                self.assertEqual(zero, 0.0)
                self.assertEqual(math.copysign(1.0, zero), -1.0)
                self.assertIs(type(five), float)
                self.assertEqual(five, 5.0)
        self.assertEqual(cache.canonical_json_bytes(loaded), expected)
        self.assertIs(type(inputs["nodes"][0]["args"][-1]["value"]), int)

    def test_boundary_load_normalizes_integer_scalar_f(self):
        self.path.parent.mkdir(parents=True)
        for value in (5, 2 ** 53 + 1):
            with self.subTest(value=value):
                self.manifest["nodes"][1]["args"][1]["value"] = value
                raw = cache.canonical_json_bytes(self.manifest)
                self.path.write_bytes(raw)
                loaded = cache.load_ir_manifest(self.path)
                number = loaded["nodes"][1]["args"][1]["value"]
                self.assertIs(type(number), float)
                self.assertEqual(number, float(value))
                self.assertEqual(self.path.read_bytes(), raw)
                self.assertEqual(cache.validate_ir_manifest(loaded), [])

    def test_boundary_save_normalizes_integer_scalar_f(self):
        for value in (5, 2 ** 53 + 1):
            with self.subTest(value=value):
                arg = self.manifest["nodes"][1]["args"][1]
                arg["value"] = value
                expected = deepcopy(self.manifest)
                expected["nodes"][1]["args"][1]["value"] = float(value)
                self.assertEqual(cache.validate_ir_manifest(self.manifest), [])
                cache.save_ir_manifest(self.path, self.manifest)
                stored = json.loads(self.path.read_bytes())
                self.assertIs(type(stored["nodes"][1]["args"][1]["value"]), float)
                self.assertEqual(self.path.read_bytes(), cache.canonical_json_bytes(expected))
                self.assertIs(type(arg["value"]), int)
                self.assertEqual(arg["value"], value)

    def test_boundary_eight_threads_round_trip_distinct_paths(self):
        paths = [self.path.with_name(f"graph-{i}.json") for i in range(8)]
        manifests = [
            cache.build_ir_manifest(**dict(graph_inputs(), target_sm=80 + i))
            for i in range(8)
        ]
        expected = [cache.canonical_json_bytes(m) for m in manifests]
        self.assertEqual(len(set(expected)), 8)
        start = Barrier(8, timeout=30)

        def round_trip(index):
            path = paths[index]
            start.wait()
            cache.save_ir_manifest(path, manifests[index])
            return cache.load_ir_manifest(path), path.read_bytes()

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(round_trip, range(8)))
        self.assertEqual(len(results), 8)
        for index, (loaded, payload) in enumerate(results):
            with self.subTest(index=index):
                self.assertEqual(loaded, manifests[index])
                self.assertEqual(payload, expected[index])
                self.assertEqual(cache.canonical_json_bytes(loaded), expected[index])
                self.assertEqual(paths[index].read_bytes(), expected[index])
        self.assertCountEqual(self.path.parent.iterdir(), paths)


if __name__ == "__main__":
    unittest.main()

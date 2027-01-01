"""CPU-only tests for offline tuning policy validation, merging and lookup."""

from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools import tune_policy as tp


ROOT = Path(__file__).resolve().parents[2]
SPEC_FILE = ROOT / "python/cuda_a770/shims/esimd_l0.py"
SCRIPT = ROOT / "tools/tune_policy.py"


def measurement(family="A", **overrides):
    """Synthetic entry for tests only."""
    return {
        "family": family,
        "shape": [8, 128],
        "chosen_stem": "kv_append_paged_f16",
        "measured_us": 7.25,
        "metric_kind": "median_us",
        "gpu_driver": "",
        "compiler": "",
        "measured_at": "2026-12-01T02:03:04Z",
        **overrides,
    }


class TunePolicyTests(unittest.TestCase):
    def test_bucket_keys(self):
        self.assertEqual(tp.make_bucket_key("norm", [256]), "norm:256")
        self.assertEqual(tp.make_bucket_key("kv", (2, 0, 128)), "kv:2x0x128")
        self.assertEqual(tp.make_bucket_key("scalar", ()), "scalar:")
        with self.assertRaises(ValueError):
            tp.make_bucket_key("kv", [2, -1])

    def test_duration_must_be_positive_and_finite(self):
        for value in (True, False, float("nan"), float("inf"), -float("inf"), 0, -1, "2"):
            with self.subTest(value=value):
                errors = tp.validate_entry(measurement(measured_us=value))
                self.assertTrue(any("measured_us" in message for message in errors))
        self.assertEqual(tp.validate_entry(measurement(measured_us=1)), [])

    def test_required_fields_and_types(self):
        self.assertEqual(tp.validate_entry(measurement(shape=())), [])
        for field in measurement():
            with self.subTest(missing=field):
                entry = measurement()
                del entry[field]
                self.assertIn(field, " ".join(tp.validate_entry(entry)))
        for field, value in (
            ("family", ""), ("shape", None), ("shape", [True]), ("shape", [-1]),
            ("shape", [1.0]), ("chosen_stem", []), ("metric_kind", ""),
            ("gpu_driver", None), ("compiler", 0), ("measured_at", ""),
            ("measured_at", "2026-02-30T00:00:00Z"), ("measured_at", 1),
        ):
            with self.subTest(field=field, value=value):
                entry = measurement(**{field: value})
                self.assertIn(field, " ".join(tp.validate_entry(entry, {"kv_append_paged_f16"})))

    def test_policy_reports_all_indexed_errors_and_duplicates(self):
        for invalid in (
            None, [], {}, {"schema_version": True, "entries": []},
            {"schema_version": 1, "entries": {}},
            {"schema_version": 1, "entries": [], "metadata": []},
        ):
            with self.subTest(invalid=invalid):
                self.assertTrue(tp.validate_policy(invalid))
        policy = {
            "schema_version": 1,
            "entries": [measurement(), None, measurement(shape=(8, 128), measured_us=0)],
        }
        errors = "\n".join(tp.validate_policy(policy))
        self.assertIn("entries[1]", errors)
        self.assertIn("entries[2].measured_us", errors)
        self.assertIn("entries[2]: duplicate bucket", errors)
        with self.assertRaisesRegex(ValueError, "duplicate bucket"):
            tp.merge_policies(policy, [])

    def test_real_kernel_specs(self):
        stems = tp.load_allowed_stems_from_specs(SPEC_FILE)
        self.assertEqual(len(stems), 42)
        self.assertTrue({"layernorm_bf16_wg64", "gemv_bf16_r1", "softmax_f16", "gemv_bf16_t2b_opt", "layernorm_f16_t2b_opt_bx16", "layernorm_f16_t2b_opt_bx48", "swiglu_bf16_opt", "row_absmax_f16_opt", "gemm_skinny_f16_opt", "int8_dot_gemv_i32_opt"}.issubset(stems))
        self.assertIn("kv_append_paged_f16", stems)
        self.assertEqual(tp.validate_entry(measurement(), stems), [])
        unknown = measurement(chosen_stem="nonexistent_kernel_xyz")
        self.assertIn("chosen_stem", " ".join(tp.validate_entry(unknown, stems)))
        self.assertEqual(tp.validate_entry(unknown, set()), [])
        with self.assertRaisesRegex(ValueError, "chosen_stem"):
            tp.merge_policies(None, [unknown], allowed_stems=stems)

    def test_duplicate_measurements_and_invalid_existing_are_refused(self):
        with self.assertRaisesRegex(ValueError, "duplicate bucket"):
            tp.merge_policies(None, [measurement(), measurement(shape=(8, 128))])
        with self.assertRaisesRegex(ValueError, "schema_version"):
            tp.merge_policies({"schema_version": 2, "entries": []}, [measurement()])
        existing = tp.merge_policies(None, [measurement()])
        with self.assertRaisesRegex(ValueError, "chosen_stem"):
            tp.merge_policies(existing, [], allowed_stems={"rmsnorm_f16"})

    def test_sort_by_string_key_and_match_both_family_and_shape(self):
        policy = tp.merge_policies(None, [
            measurement("B", shape=[2]), measurement(shape=[2]), measurement(shape=[10])
        ])
        keys = [tp.make_bucket_key(e["family"], e["shape"]) for e in policy["entries"]]
        self.assertEqual(keys, ["A:10", "A:2", "B:2"])

    def test_exact_and_nearest(self):
        first = measurement(shape=[4, 8])
        second = measurement(shape=(8, 8))
        policy = tp.merge_policies(None, [
            measurement("B", shape=[7, 8]), measurement(shape=[7]), second, first
        ])
        self.assertEqual(tp.select_policy_entry(policy, "A", [8, 8]), second)
        self.assertEqual(tp.select_policy_entry(policy, "A", (4, 8), nearest=True), first)
        self.assertIsNone(tp.select_policy_entry(policy, "A", (7, 8)))
        self.assertEqual(tp.select_policy_entry(policy, "A", (7, 8), nearest=True), second)
        self.assertEqual(tp.select_policy_entry(policy, "A", (6, 8), nearest=True), first)
        self.assertIsNone(tp.select_policy_entry(policy, "A", (), nearest=True))
        self.assertIsNone(tp.select_policy_entry(policy, "C", [7, 8], nearest=True))

    def test_nearest_uses_manhattan_distance_across_all_dimensions(self):
        # From (1, 1), the diagonal is closer in Euclidean distance only.
        diagonal = measurement(shape=[4, 4])
        axial = measurement(shape=[6, 1])
        policy = tp.merge_policies(None, [diagonal, axial])
        self.assertEqual(tp.select_policy_entry(policy, "A", [1, 1], nearest=True), axial)

    def test_metadata_defaults_and_shallow_overrides(self):
        empty = {"schema_version": 1, "entries": []}
        for base in (None, empty):
            self.assertEqual(tp.merge_policies(base, []), {**empty, "metadata": {}})
        prior = {**empty, "metadata": {"keep": "v1", "device": {"old": True}}}
        self.assertEqual(tp.merge_policies(prior, [], metadata={}), prior)
        overrides = {"device": {"new": True}, "note": ""}
        merged = tp.merge_policies(prior, [], metadata=overrides)
        self.assertEqual(merged["metadata"], {"keep": "v1", "device": {"new": True}, "note": ""})
        self.assertEqual(prior["metadata"]["device"], {"old": True})

    def test_tuple_and_list_update_one_bucket(self):
        for shape in ((), (0,), (2, 0, 32)):
            with self.subTest(shape=shape):
                self.assertEqual(
                    tp.make_bucket_key("A", shape), tp.make_bucket_key("A", list(shape))
                )
                old = measurement(shape=shape)
                update = measurement(shape=list(shape), measured_us=2)
                for first, second in ((old, update), (update, old)):
                    base = tp.merge_policies(None, [first])
                    merged = tp.merge_policies(base, [second])
                    self.assertEqual(merged["entries"], [second])
                    self.assertEqual(tp.select_policy_entry(merged, "A", first["shape"]), second)
                    self.assertEqual(tp.validate_policy(merged), [])

    def test_invalid_query_shape_cannot_select_a_kernel(self):
        policy = tp.merge_policies(None, [measurement(shape=[1, 0])])
        for shape in ([True, 0], (1, False), [1.0, 0], [1, -1]):
            for nearest in (False, True):
                with self.subTest(shape=shape, nearest=nearest):
                    self.assertIsNone(tp.select_policy_entry(policy, "A", shape, nearest=nearest))

    def test_merge_200_buckets_and_find_each_nearest_neighbor(self):
        # The grid spacing makes (x+1, y+2) strictly closest to (x, y).
        grid = [(4 * x, 8 * y) for x in range(20) for y in range(10)]
        original = [measurement(shape=s) for s in grid[:120]]
        base = tp.merge_policies(None, original)
        updates = [measurement(shape=list(s), measured_us=3) for s in grid[100:]]
        merged = tp.merge_policies(base, updates[::-1])
        self.assertEqual(len(merged["entries"]), 200)
        self.assertEqual(tp.validate_policy(merged), [])
        for expected in original[:100] + updates:
            x, y = expected["shape"]
            with self.subTest(x=x, y=y):
                self.assertEqual(tp.select_policy_entry(merged, "A", (x, y)), expected)
                query = (x + 1, y + 2)
                self.assertIsNone(tp.select_policy_entry(merged, "A", query))
                self.assertEqual(tp.select_policy_entry(merged, "A", query, nearest=True), expected)


class TunePolicyFileTests(unittest.TestCase):
    def setUp(self):
        root = None
        if sys.platform == "win32":
            root = Path(r"G:\xluda-esimd\tmp\RB3_TUNE_POLICY")
            root.mkdir(parents=True, exist_ok=True)
        self.work = Path(tempfile.mkdtemp(dir=root))
        self.addCleanup(shutil.rmtree, self.work)
        self.path = self.work / "policy.json"

    def run_cli(self, *args, status=0):
        result = subprocess.run(
            [sys.executable, "-B", SCRIPT, *args],
            cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
        )
        self.assertEqual(result.returncode, status, result.stdout + result.stderr)
        report = json.loads(result.stdout)
        self.assertIs(report["ok"], status == 0)
        self.assertEqual(bool(report["errors"]), status != 0)
        return report["errors"]

    def test_partial_merge_preserves_entries_and_is_byte_stable(self):
        original = tp.merge_policies(
            None,
            [measurement(name, extra={"tag": name, "note": "保留"}) for name in "EDCBA"],
            metadata={"keep": "yes", "run": "old"},
        )
        snapshot = deepcopy(original)
        updates = [measurement("F", measured_us=3), measurement("A", measured_us=4.5)]
        metadata = {"run": "new"}
        merged = tp.merge_policies(original, updates, metadata=metadata)
        self.assertEqual(original, snapshot)
        self.assertEqual(merged["metadata"], {"keep": "yes", "run": "new"})
        entries = merged["entries"]
        self.assertEqual([entry["family"] for entry in entries], list("ABCDEF"))
        self.assertEqual(entries[0], updates[1])
        self.assertEqual(entries[5], updates[0])
        self.assertEqual(entries[1:5], snapshot["entries"][1:])
        self.assertEqual(json.dumps(entries[1:5]), json.dumps(snapshot["entries"][1:]))

        tp.save_policy(merged, self.path)
        expected = self.path.read_bytes()
        self.assertEqual(expected, (json.dumps(merged, ensure_ascii=False, indent=2) + "\n").encode())
        for base in (original, json.loads(expected)):
            again = tp.merge_policies(base, updates, metadata=metadata)
            tp.save_policy(again, self.path)
            self.assertEqual(self.path.read_bytes(), expected)

    def test_invalid_batch_refused_without_changing_disk(self):
        existing = tp.merge_policies(None, [measurement()])
        tp.save_policy(existing, self.path)
        before = self.path.read_bytes()
        batch = [measurement("B"), measurement("C", measured_us=True), measurement("D", shape=[-1])]
        with self.assertRaises(ValueError) as caught:
            tp.merge_policies(existing, batch)
        self.assertIn("measured_entries[1].measured_us", str(caught.exception))
        self.assertIn("measured_entries[2].shape", str(caught.exception))
        with self.assertRaisesRegex(ValueError, "measured_us"):
            tp.save_policy({"schema_version": 1, "entries": batch}, self.path)
        measured = self.work / "batch.json"
        measured.write_text(json.dumps(batch), encoding="utf-8")
        self.run_cli(
            "merge", "--existing", self.path, "--measured", measured, "--out", self.path,
            status=2,
        )
        self.assertEqual(self.path.read_bytes(), before)

    def test_cli_merge_refuses_to_overwrite_invalid_existing_file(self):
        measured = self.work / "batch.json"
        measured.write_text(json.dumps([measurement()]), encoding="utf-8")
        for contents in (b"null", b"{}", b"{"):
            with self.subTest(contents=contents):
                self.path.write_bytes(contents)
                self.run_cli(
                    "merge", "--existing", self.path, "--measured", measured, "--out", self.path,
                    status=2,
                )
                self.assertEqual(self.path.read_bytes(), contents)

    def test_failed_replace_leaves_only_original(self):
        tp.save_policy(tp.merge_policies(None, []), self.path)
        before = self.path.read_bytes()
        with patch.object(tp.os, "replace", side_effect=PermissionError("in use")):
            with self.assertRaises(PermissionError):
                tp.save_policy(tp.merge_policies(None, [measurement()]), self.path)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(list(self.work.iterdir()), [self.path])

    def test_spec_source_is_not_executed(self):
        source = self.work / "spec.py"
        source.write_text(
            'raise RuntimeError("must never run")\n'
            '_KERNEL_SPECS: dict = {"literal": unknown(), dynamic: None, 1: None}\n',
            encoding="utf-8",
        )
        self.assertEqual(tp.load_allowed_stems_from_specs(source), {"literal"})

    def test_cli_validate(self):
        policy = tp.merge_policies(None, [measurement()])
        tp.save_policy(policy, self.path)
        args = ("validate", "--policy", self.path)
        self.run_cli(*args, "--spec-file", SPEC_FILE)
        self.run_cli(*args, "--allowed-stem", "rmsnorm_f16", "--allowed-stem", "kv_append_paged_f16")
        self.run_cli(*args, "--allowed-stem", "rmsnorm_f16", status=2)
        policy["entries"].append(measurement())
        self.path.write_text(json.dumps(policy), encoding="utf-8")
        self.assertIn("duplicate bucket", " ".join(self.run_cli(*args, status=2)))
        self.path.write_text("{", encoding="utf-8")
        self.run_cli(*args, status=2)

    def test_cli_merge_missing_then_existing(self):
        measured = self.work / "batch.json"
        args = ("merge", "--existing", self.path, "--measured", measured, "--out", self.path)
        measured.write_text(json.dumps([measurement("B")]), encoding="utf-8")
        self.run_cli(*args, "--meta", "run=old", "--meta", "note=a=b")
        measured.write_text(json.dumps([measurement()]), encoding="utf-8")
        self.run_cli(*args, "--meta", "run=new")
        result = json.loads(self.path.read_bytes())
        self.assertEqual(result["metadata"], {"run": "new", "note": "a=b"})
        self.assertEqual(result["entries"], [measurement(), measurement("B")])

    def test_cli_missing_existing_creates_only_requested_output(self):
        missing = self.work / "missing.json"
        measured = self.work / "batch.json"
        measured.write_text(json.dumps([measurement()]), encoding="utf-8")
        self.run_cli("merge", "--existing", missing, "--measured", measured, "--out", self.path)
        self.assertEqual(set(self.work.iterdir()), {measured, self.path})
        self.assertEqual(
            json.loads(self.path.read_bytes()),
            {"schema_version": 1, "metadata": {}, "entries": [measurement()]},
        )

    def test_cli_merge_to_separate_output_preserves_inputs_and_leaves_no_temp(self):
        tp.save_policy(tp.merge_policies(None, [measurement("B")]), self.path)
        measured = self.work / "batch.json"
        measured.write_text(json.dumps([measurement()]), encoding="utf-8")
        before = {path: path.read_bytes() for path in (self.path, measured)}
        out = self.work / "merged.json"
        out.write_bytes(b"previous output")
        self.run_cli(
            "merge", "--existing", self.path, "--measured", measured, "--out", out,
            "--meta", "run=first", "--meta", "run=last",
        )
        result = json.loads(out.read_bytes())
        self.assertEqual(result["entries"], [measurement(), measurement("B")])
        self.assertEqual(result["metadata"], {"run": "last"})
        self.assertEqual(set(self.work.iterdir()), {self.path, measured, out})
        for path, contents in before.items():
            self.assertEqual(path.read_bytes(), contents)

    def test_cli_rejects_duplicate_entries_fields_without_losing_old_buckets(self):
        entries = json.dumps([measurement("B")])
        original = ('{"schema_version":1,"entries":' + entries + ',"entries":[]}').encode()
        self.path.write_bytes(original)
        measured = self.work / "batch.json"
        measured.write_text(json.dumps([measurement()]), encoding="utf-8")
        with self.subTest(command="validate"):
            errors = self.run_cli("validate", "--policy", self.path, status=2)
            self.assertIn("entries", " ".join(errors))
        with self.subTest(command="merge"):
            self.run_cli(
                "merge", "--existing", self.path, "--measured", measured, "--out", self.path,
                status=2,
            )
        self.assertEqual(self.path.read_bytes(), original)

    def test_cli_rejects_repeated_field_inside_measurement_before_writing(self):
        measured = self.work / "batch.json"
        entry = json.dumps(measurement())
        measured.write_text('[{"measured_us":false,' + entry[1:] + ']', encoding="utf-8")
        errors = self.run_cli("merge", "--measured", measured, "--out", self.path, status=2)
        self.assertIn("duplicate JSON field 'measured_us'", errors)
        self.assertEqual(list(self.work.iterdir()), [measured])


if __name__ == "__main__":
    unittest.main()

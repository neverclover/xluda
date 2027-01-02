"""CPU-only contract tests for the public prebuilt binary scorecard."""

import random
import unittest

from tools import prebuilt_binary_scorecard as card


def run_record(snapshot, **changes):
    record = {
        "cold": True,
        "clean_snapshot_id": snapshot,
        "exit_ok": True,
        "task_ok": True,
        "gpu_proof": "CUDA0 offloaded 24 layers",
        "env_check_ok": True,
        "manifest_ok": True,
        "predicted_doctor": "likely_works",
    }
    record.update(changes)
    return record


def three_runs(**changes):
    return [run_record(snapshot, **changes) for snapshot in ("a", "b", "c")]


class ManifestTests(unittest.TestCase):
    entry = {"size": 0, "sha256": "ab" * 32}

    def test_empty_manifests(self):
        self.assertEqual(card.validate_directory_manifest({}, {}), {
            "ok": True, "added": [], "removed": [], "modified": [], "invalid_reasons": [],
        })

    def test_equal_nested_files(self):
        files = {"bin/v1.0/lib.dll": self.entry, "model..data": self.entry}
        self.assertTrue(card.validate_directory_manifest(files, files.copy())["ok"])

    def test_added_dll_despite_unchanged_originals(self):
        old = {"bin/app.exe": self.entry}
        new = {**old, "z.dll": self.entry, "bin/a.dll": self.entry}
        diff = card.validate_directory_manifest(old, new)
        self.assertFalse(diff["ok"])
        self.assertEqual(diff["added"], ["bin/a.dll", "z.dll"])
        self.assertEqual(diff["modified"], [])

    def test_modified_size_or_hash(self):
        old = {"z.dll": self.entry, "a.dll": self.entry}
        new = {"z.dll": dict(self.entry, size=1), "a.dll": dict(self.entry, sha256="0" * 64)}
        diff = card.validate_directory_manifest(old, new)
        self.assertFalse(diff["ok"])
        self.assertEqual(diff["modified"], ["a.dll", "z.dll"])
        self.assertEqual(diff["invalid_reasons"], [])

    def test_removed_files(self):
        diff = card.validate_directory_manifest({"z": self.entry, "a": self.entry}, {})
        self.assertFalse(diff["ok"])
        self.assertEqual(diff["removed"], ["a", "z"])

    def test_rename_counts_as_removal_and_addition(self):
        diff = card.validate_directory_manifest({"x.dll": self.entry}, {"y.dll": self.entry})
        self.assertEqual(diff["removed"], ["x.dll"])
        self.assertEqual(diff["added"], ["y.dll"])

    def test_unsafe_paths_rejected_even_if_unchanged(self):
        for path in ("", " ", "/app", "//host/app", "C:/app", "d:app", r"bin\a",
                     "../a", "bin/../app", "bin/..", "bin//app", "./app", 1):
            with self.subTest(path=path):
                files = {path: self.entry}
                diff = card.validate_directory_manifest(files, files)
                self.assertFalse(diff["ok"])
                self.assertEqual(len(diff["invalid_reasons"]), 2)

    def test_invalid_sizes_and_hashes_on_both_sides(self):
        entries = [dict(self.entry, size=size) for size in (-1, False, True, 0.0, "0", None)]
        entries.extend(dict(self.entry, sha256=digest) for digest in (
            "A" * 64, "a" * 63, "a" * 65, "g" * 64, "a" * 64 + "\n", None, 123,
        ))
        for entry in [*entries, {}, None]:
            with self.subTest(entry=entry):
                files = {"app": entry}
                diff = card.validate_directory_manifest(files, files)
                self.assertFalse(diff["ok"])
                reasons = diff["invalid_reasons"]
                self.assertGreaterEqual(len(reasons), 2)
                self.assertEqual(reasons, sorted(reasons))

    def test_dotted_names_and_noncanonical_file_paths(self):
        for path in (".hidden", ".config/app.dll", "bin.v2/sub.dir/file..v1"):
            with self.subTest(path=path):
                files = {path: self.entry}
                self.assertTrue(card.validate_directory_manifest(files, files)["ok"])

        for path in (".", "bin/./app", "bin/.", "C:", "d:bin/app", "C:/bin/app",
                     "bin/C:app", "bin/app:stream", "bin/", "bin/app.dll/"):
            with self.subTest(path=path):
                files = {path: self.entry}
                for before, after in ((files, {}), ({}, files), (files, files)):
                    diff = card.validate_directory_manifest(before, after)
                    self.assertFalse(diff["ok"])
                    self.assertEqual(len(diff["invalid_reasons"]), len(before) + len(after))

    def test_size_type_change_counts_as_invalid_and_modified(self):
        for size, invalid in ((0, False), (1, True), (7, 7.0)):
            valid_entry = {"app.dll": dict(self.entry, size=size)}
            invalid_entry = {"app.dll": dict(self.entry, size=invalid)}
            for before, after in ((valid_entry, invalid_entry), (invalid_entry, valid_entry)):
                invalid_side = "before" if before is invalid_entry else "after"
                with self.subTest(size=size, invalid=invalid, invalid_side=invalid_side):
                    diff = card.validate_directory_manifest(before, after)
                    self.assertFalse(diff["ok"])
                    self.assertEqual(len(diff["invalid_reasons"]), 1)
                    self.assertEqual(diff["modified"], ["app.dll"])

    def test_randomized_manifest_invariants(self):
        rng = random.Random(770)
        for case in range(600):
            before, after = {}, {}
            expected = {"added": [], "removed": [], "modified": []}
            for i in range(rng.randint(1, 16)):
                path = f"bin.v2/lib{i}.dll"
                entry = {"size": rng.randrange(2**32), "sha256": f"{rng.getrandbits(256):064x}"}
                action = rng.choice(("keep", *expected)) if case % 2 else "keep"
                if action != "keep":
                    expected[action].append(path)
                if action != "added":
                    before[path] = entry
                if action == "modified":
                    after[path] = dict(entry, size=entry["size"] + 1)
                elif action != "removed":
                    after[path] = entry

            # Identical invalid entries must fail even with no path or content differences.
            invalid = case % 3 == 0
            if invalid:
                path, entry = rng.choice((
                    ("../file", self.entry), ("bin/", self.entry),
                    ("bad-size", dict(self.entry, size=-1)),
                    ("bad-hash", dict(self.entry, sha256="g" * 64)),
                ))
                before[path] = after[path] = entry

            with self.subTest(case=case):
                diff = card.validate_directory_manifest(before, after)
                for field, paths in expected.items():
                    self.assertEqual(diff[field], sorted(paths))
                self.assertEqual(bool(diff["invalid_reasons"]), invalid)
                self.assertEqual(diff["ok"], not invalid and before == after)
                issues = (diff["added"], diff["removed"], diff["modified"], diff["invalid_reasons"])
                self.assertEqual(diff["ok"], not any(issues))


class EnvironmentTests(unittest.TestCase):
    def test_mixed_case_prefix_and_exact_allowlist(self):
        values = {"cuda_a770_Bin": "a", "CUDA_A770_BIN_EXTRA": "b", "CuDa_A770_X": "1",
                  "OTHER_CUDA_A770_Y": "ignored"}
        check = card.check_zero_config_env(values, ("CUDA_A770_BIN",))
        self.assertEqual(check, {
            "ok": False,
            "cuda_a770_key_count": 3,
            "unexpected_keys": ["CUDA_A770_BIN_EXTRA", "CuDa_A770_X"],
            "allowed_present": ["cuda_a770_Bin"],
        })

    def test_allowed_names_keep_original_spelling(self):
        values = {"cuda_a770_Z": "path", "CUDA_A770_A": "1"}
        check = card.check_zero_config_env(values, ("CuDa_A770_z", "cuda_a770_a"))
        self.assertTrue(check["ok"])
        self.assertEqual(check["allowed_present"], ["CUDA_A770_A", "cuda_a770_Z"])

    def test_empty_value_counted_but_inactive(self):
        check = card.check_zero_config_env({"cuda_a770_x": "", "PATH": "other"})
        self.assertTrue(check["ok"])
        self.assertEqual(check["cuda_a770_key_count"], 1)
        self.assertEqual(check["unexpected_keys"], [])
        self.assertFalse(card.check_zero_config_env({"cuda_a770_x": " "})["ok"])

    def test_bin_dir_allowlist_matches_case_variants_but_not_similar_names(self):
        names = ("cuda_a770_bin_dir", "CUDA_A770_BIN_DIR", "CuDa_A770_Bin_Dir")
        for name in names:
            for allowed in names:
                with self.subTest(name=name, allowed=allowed):
                    values = {name: "bin"}
                    check = card.check_zero_config_env(values, (allowed,))
                    self.assertTrue(check["ok"])
                    self.assertEqual(check["allowed_present"], [name])
                    self.assertEqual(check["unexpected_keys"], [])
                    values["cuDA_A770_Bin_Dir2"] = "other"
                    check = card.check_zero_config_env(values, (allowed, allowed.swapcase()))
                    self.assertFalse(check["ok"])
                    self.assertEqual(check["cuda_a770_key_count"], 2)
                    self.assertEqual(check["allowed_present"], [name])
                    self.assertEqual(check["unexpected_keys"], ["cuDA_A770_Bin_Dir2"])


class SampleTests(unittest.TestCase):
    def test_three_independent_cold_runs(self):
        self.assertEqual(card.evaluate_sample("llama_cpp_cuda_zip", three_runs()), {
            "sample": "llama_cpp_cuda_zip",
            "status": "PASS",
            "points": 25,
            "awarded_points": 25,
            "passing_cold_count": 3,
            "failed_cold_count": 0,
            "hot_run_count": 0,
            "distinct_passing_snapshots": 3,
            "weighted_score": 0.25,
        })

    def test_two_cold_and_five_hot_fail(self):
        runs = three_runs()[:2] + [run_record(str(i), cold=False) for i in range(5)]
        sample = card.evaluate_sample("onnxruntime_gpu", runs)
        self.assertEqual(sample["status"], "FAIL")
        self.assertEqual(sample["hot_run_count"], 5)
        self.assertEqual(sample["passing_cold_count"], 2)
        self.assertEqual(sample["awarded_points"], 0)
        self.assertEqual(sample["weighted_score"], 0.0)

    def test_repeated_snapshot_cannot_fill_quota(self):
        runs = [run_record("same") for _ in range(3)]
        sample = card.evaluate_sample("blender_cycles", runs)
        self.assertEqual(sample["status"], "FAIL")
        self.assertEqual(sample["passing_cold_count"], 3)
        self.assertEqual(sample["distinct_passing_snapshots"], 1)

    def test_snapshot_ids_are_nonblank_and_trimmed(self):
        runs = [run_record(key) for key in ("a", "b", " a ", "  ")]
        sample = card.evaluate_sample("cupy_rawkernel", runs)
        self.assertEqual(sample["status"], "FAIL")
        self.assertEqual(sample["distinct_passing_snapshots"], 2)
        self.assertEqual(sample["failed_cold_count"], 1)

    def test_http_success_without_gpu_proof_fails(self):
        for proof in (None, "", " \t", "HTTP 200", "HTTP/1.1 200 OK"):
            with self.subTest(proof=proof):
                runs = three_runs(http_status=200, gpu_proof=proof)
                sample = card.evaluate_sample("llama_cpp_cuda_zip", runs)
                self.assertEqual(sample["status"], "FAIL")
                self.assertEqual(sample["failed_cold_count"], 3)

    def test_xpu_substitution_disallowed_including_torch(self):
        for key in card.SAMPLE_WEIGHTS:
            with self.subTest(sample=key):
                sample = card.evaluate_sample(key, three_runs(used_xpu_substitution=True))
                self.assertEqual(sample["status"], "FAIL")
                self.assertEqual(sample["passing_cold_count"], 0)

    def test_each_required_check_gates_pass(self):
        for field in ("exit_ok", "task_ok", "env_check_ok", "manifest_ok"):
            with self.subTest(field=field):
                runs = three_runs()
                runs[2][field] = False
                sample = card.evaluate_sample("numba_cuda_jit", runs)
                self.assertEqual(sample["status"], "FAIL")
                self.assertEqual(sample["failed_cold_count"], 1)

    def test_hot_retry_never_erases_failed_cold_attempt(self):
        runs = three_runs()[:2] + [run_record("c", task_ok=False), run_record("c", cold=False)]
        sample = card.evaluate_sample("torch_cu124_wheel", runs)
        self.assertEqual(sample["status"], "FAIL")
        self.assertEqual(sample["failed_cold_count"], 1)
        self.assertEqual(sample["hot_run_count"], 1)
        recovered = card.evaluate_sample("torch_cu124_wheel", runs + [run_record("d")])
        self.assertEqual(recovered["status"], "PASS")
        self.assertEqual(recovered["failed_cold_count"], 1)
        self.assertEqual(recovered["distinct_passing_snapshots"], 3)

    def test_multiple_http_responses_alone_are_not_gpu_proof(self):
        statuses = "HTTP/1.1 200 OK\r\n\r\n  HTTP/2 200 OK\n200"
        key = "llama_cpp_cuda_zip"
        sample = card.evaluate_sample(key, three_runs(gpu_proof=statuses))
        self.assertEqual(sample["status"], "FAIL")
        self.assertEqual(sample["failed_cold_count"], 3)
        proof = statuses + "\nCUDA0 offloaded 24 layers"
        self.assertEqual(card.evaluate_sample(key, three_runs(gpu_proof=proof))["status"], "PASS")


class ScorecardTests(unittest.TestCase):
    def test_frozen_samples_and_weights(self):
        self.assertEqual(list(card.SAMPLE_WEIGHTS.items()), [
            ("llama_cpp_cuda_zip", 25), ("onnxruntime_gpu", 20), ("torch_cu124_wheel", 20),
            ("blender_cycles", 15), ("cupy_rawkernel", 10), ("numba_cuda_jit", 10),
        ])
        self.assertEqual(sum(card.SAMPLE_WEIGHTS.values()), 100)
        self.assertEqual(card.EXPECTED_ARTIFACTS, {
            "llama_cpp_cuda_zip": "llama-b13791-bin-win-cuda-12.4-x64.zip",
            "onnxruntime_gpu": "onnxruntime-gpu==1.26.0",
            "torch_cu124_wheel": "torch==2.5.1+cu124",
            "blender_cycles": "Blender-5.1.0-win-x64",
            "cupy_rawkernel": "cupy-cuda12x==13.4.1",
            "numba_cuda_jit": "numba==0.68.1+numba-cuda==0.30.4",
        })

    def test_missing_samples_are_not_run(self):
        result = card.evaluate_scorecard({"blender_cycles": []})
        self.assertEqual([s["status"] for s in result["samples"]], ["NOT_RUN"] * 6)
        self.assertEqual(result["score"], 0.0)
        self.assertEqual(result["pass_count"], 0)
        self.assertEqual(result["doctor"]["truncated_sample_count"], 0)

    def test_partial_results_keep_denominator_and_order(self):
        result = card.evaluate_scorecard({
            "numba_cuda_jit": three_runs(),
            "onnxruntime_gpu": three_runs(task_ok=False),
            "llama_cpp_cuda_zip": three_runs(),
        })
        self.assertEqual(result["points_awarded"], 35)
        self.assertEqual(result["score"], 0.35)
        self.assertEqual(result["points_max"], 100)
        self.assertTrue(result["denominator_lock_ok"])
        self.assertEqual(result["pass_count"], 2)
        self.assertEqual(result["sample_count"], 6)
        self.assertEqual([s["sample"] for s in result["samples"]], list(card.SAMPLE_WEIGHTS))
        self.assertEqual([s["status"] for s in result["samples"]],
                         ["PASS", "FAIL", "NOT_RUN", "NOT_RUN", "NOT_RUN", "PASS"])

    def test_doctor_counts_by_sample_without_affecting_scores(self):
        runs = {
            "llama_cpp_cuda_zip": three_runs(task_ok=False),
            "onnxruntime_gpu": three_runs(predicted_doctor="unlikely_blocked"),
            "torch_cu124_wheel": three_runs(predicted_doctor="partial_or_risky"),
            "blender_cycles": three_runs(),
            "cupy_rawkernel": [run_record("a", cold=False)],
        }
        meta = {"llama_cpp_cuda_zip": {"truncated": True}, "blender_cycles": {"truncated": False}}
        result = card.evaluate_scorecard(runs, meta)
        self.assertEqual(result["doctor"], {
            "false_accept_count": 2,
            "false_accept_sample_keys": ["llama_cpp_cuda_zip", "cupy_rawkernel"],
            "correct_accept_sample_count": 1,
            "false_block_sample_count": 1,
            "partial_or_risky_sample_count": 1,
            "truncated_sample_count": 1,
        })
        self.assertEqual(result["score"], 0.55)
        changed = {key: [dict(run, predicted_doctor="likely_works") for run in records]
                   for key, records in runs.items()}
        control = card.evaluate_scorecard(changed)
        self.assertEqual(control["samples"], result["samples"])
        self.assertEqual(control["score"], result["score"])

    def test_mixed_doctor_predictions_include_hot_runs(self):
        runs = three_runs(predicted_doctor="unlikely_blocked")
        runs += [run_record("a", cold=False, predicted_doctor="partial_or_risky"),
                 run_record("b", cold=False)]
        doctor = card.evaluate_scorecard({"cupy_rawkernel": runs})["doctor"]
        self.assertEqual(doctor["false_block_sample_count"], 0)
        self.assertEqual(doctor["correct_accept_sample_count"], 1)
        self.assertEqual(doctor["partial_or_risky_sample_count"], 1)

    def test_all_pass(self):
        result = card.evaluate_scorecard({key: three_runs() for key in card.SAMPLE_WEIGHTS})
        self.assertEqual(result["score"], 1.0)
        self.assertEqual(result["points_awarded"], 100)
        self.assertEqual(result["pass_count"], 6)
        self.assertEqual(result["doctor"]["correct_accept_sample_count"], 6)

    def test_six_measured_samples_keep_score_when_doctor_predictions_reverse(self):
        passed = {"llama_cpp_cuda_zip", "torch_cu124_wheel", "numba_cuda_jit"}
        failed = ["onnxruntime_gpu", "blender_cycles", "cupy_rawkernel"]

        def records(accepted):
            return {
                key: three_runs(
                    task_ok=key in passed,
                    predicted_doctor="likely_works" if key in accepted else "unlikely_blocked",
                )
                for key in card.SAMPLE_WEIGHTS
            }

        meta = {key: {"truncated": True} for key in failed}
        wrong = card.evaluate_scorecard(records(failed), meta)
        correct = card.evaluate_scorecard(records(passed))

        for result in (wrong, correct):
            self.assertEqual(result["points_max"], 100)
            self.assertTrue(result["denominator_lock_ok"])
            self.assertEqual(result["points_awarded"], 55)
            self.assertEqual(result["score"], 0.55)
            self.assertEqual(result["pass_count"], 3)
            self.assertEqual([s["sample"] for s in result["samples"] if s["status"] == "FAIL"],
                             failed)
        self.assertEqual(wrong["samples"], correct["samples"])
        self.assertEqual(wrong["doctor"]["false_accept_sample_keys"], failed)
        self.assertEqual(wrong["doctor"]["false_accept_count"], 3)
        self.assertEqual(wrong["doctor"]["false_block_sample_count"], 3)
        self.assertEqual(wrong["doctor"]["correct_accept_sample_count"], 0)
        self.assertEqual(wrong["doctor"]["truncated_sample_count"], 3)
        self.assertEqual(correct["doctor"]["false_accept_count"], 0)
        self.assertEqual(correct["doctor"]["false_block_sample_count"], 0)
        self.assertEqual(correct["doctor"]["correct_accept_sample_count"], 3)
        self.assertEqual(correct["doctor"]["truncated_sample_count"], 0)


class ValidationTests(unittest.TestCase):
    def test_doctor_metadata_requires_nested_dicts_and_strict_boolean_flags(self):
        key = "blender_cycles"
        results = {key: three_runs()}
        for meta in (False, 0, [], "", {key: True}, {key: None}, {key: []}, {"unknown": {}}):
            with self.subTest(meta=meta):
                with self.assertRaises(ValueError):
                    card.evaluate_scorecard(results, meta)
        for flag in (0, 1, 0.0, "false", None, [], {}):
            with self.subTest(flag=flag):
                with self.assertRaises(ValueError):
                    card.evaluate_scorecard(results, {key: {"truncated": flag}})
        for meta in (None, {}, {key: {}}, {key: {"truncated": False}}):
            with self.subTest(meta=meta):
                result = card.evaluate_scorecard(results, meta)
                self.assertEqual(result["doctor"]["truncated_sample_count"], 0)
        result = card.evaluate_scorecard(results, {key: {"truncated": True}})
        self.assertEqual(result["doctor"]["truncated_sample_count"], 1)

    def test_bad_arguments_raise_value_error(self):
        for function, args in (
            (card.validate_directory_manifest, ([], {})),
            (card.validate_directory_manifest, ({}, None)),
            (card.check_zero_config_env, ([],)),
            (card.check_zero_config_env, ({"name": 1},)),
            (card.check_zero_config_env, ({}, "cuda_a770_X")),
            (card.check_zero_config_env, ({}, (1,))),
            (card.evaluate_sample, (1, [])),
            (card.evaluate_sample, ("other", [])),
            (card.evaluate_sample, ("blender_cycles", ())),
            (card.evaluate_sample, ("blender_cycles", [None])),
            (card.evaluate_scorecard, ([],)),
            (card.evaluate_scorecard, ({"unknown": []},)),
            (card.evaluate_scorecard, ({"onnxruntime_gpu": None},)),
            (card.evaluate_scorecard, ({}, [])),
            (card.evaluate_scorecard, ({}, {"blender_cycles": {"truncated": 1}})),
        ):
            with self.subTest(function=function.__name__, args=args):
                with self.assertRaises(ValueError):
                    function(*args)

    def test_run_field_types_and_doctor_vocabulary(self):
        for field, value in (
            ("cold", 1), ("exit_ok", 1), ("task_ok", "yes"), ("env_check_ok", 1),
            ("manifest_ok", None), ("used_xpu_substitution", 0), ("gpu_proof", True),
            ("clean_snapshot_id", 5), ("predicted_doctor", "uncertain"),
        ):
            with self.subTest(field=field):
                runs = three_runs()
                runs[-1][field] = value
                with self.assertRaises(ValueError):
                    card.evaluate_sample("onnxruntime_gpu", runs)


if __name__ == "__main__":
    unittest.main()

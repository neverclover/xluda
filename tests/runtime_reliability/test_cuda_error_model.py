"""Offline CUDA error model checks. Load only the reference module."""

import ast
from concurrent.futures import ThreadPoolExecutor
import importlib.util
from pathlib import Path
import re
import sys
import threading
import unittest


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "python/cuda_a770/_cuda_error_model.py"
spec = importlib.util.spec_from_file_location("_cuda_error_model_under_test", TARGET)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

INCLUDE = Path(r"G:\xluda-esimd\runs\cupynvrtc\nvrtc_cuda_root\include")


class ErrorTableTests(unittest.TestCase):
    def test_runtime_core_codes_even_without_headers(self):
        runtime = mod.CUDA_RUNTIME_ERRORS
        self.assertEqual(runtime[0], "cudaSuccess")
        self.assertEqual(runtime[1], "cudaErrorInvalidValue")
        self.assertEqual(runtime[2], "cudaErrorMemoryAllocation")
        self.assertEqual(runtime[3], "cudaErrorInitializationError")
        self.assertEqual(runtime[9], "cudaErrorInvalidConfiguration")
        self.assertEqual(runtime[35], "cudaErrorInsufficientDriver")
        self.assertEqual(runtime[98], "cudaErrorInvalidDeviceFunction")
        self.assertEqual(runtime[100], "cudaErrorNoDevice")
        self.assertEqual(runtime[101], "cudaErrorInvalidDevice")
        self.assertEqual(runtime[400], "cudaErrorInvalidResourceHandle")
        self.assertEqual(runtime[600], "cudaErrorNotReady")
        self.assertEqual(runtime[700], "cudaErrorIllegalAddress")
        self.assertEqual(runtime[719], "cudaErrorLaunchFailure")
        self.assertEqual(runtime[801], "cudaErrorNotSupported")
        self.assertEqual(runtime[999], "cudaErrorUnknown")

    def test_driver_core_codes_even_without_headers(self):
        driver = mod.CUDA_DRIVER_ERRORS
        self.assertEqual(driver[0], "CUDA_SUCCESS")
        self.assertEqual(driver[1], "CUDA_ERROR_INVALID_VALUE")
        self.assertEqual(driver[2], "CUDA_ERROR_OUT_OF_MEMORY")
        self.assertEqual(driver[3], "CUDA_ERROR_NOT_INITIALIZED")
        self.assertEqual(driver[4], "CUDA_ERROR_DEINITIALIZED")
        self.assertEqual(driver[100], "CUDA_ERROR_NO_DEVICE")
        self.assertEqual(driver[101], "CUDA_ERROR_INVALID_DEVICE")
        self.assertEqual(driver[201], "CUDA_ERROR_INVALID_CONTEXT")
        self.assertEqual(driver[400], "CUDA_ERROR_INVALID_HANDLE")
        self.assertEqual(driver[600], "CUDA_ERROR_NOT_READY")
        self.assertEqual(driver[719], "CUDA_ERROR_LAUNCH_FAILED")
        self.assertEqual(driver[801], "CUDA_ERROR_NOT_SUPPORTED")
        self.assertEqual(driver[802], "CUDA_ERROR_SYSTEM_NOT_READY")
        self.assertEqual(driver[803], "CUDA_ERROR_SYSTEM_DRIVER_MISMATCH")
        self.assertEqual(driver[999], "CUDA_ERROR_UNKNOWN")

    def test_unique_literal_codes_and_success_names(self):
        # A dictionary would already have silently overwritten any duplicate key.
        tree = ast.parse(TARGET.read_text(encoding="utf-8"))
        literals = {
            stmt.target.id: stmt.value
            for stmt in tree.body
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)
        }
        for name, success in (
            ("CUDA_RUNTIME_ERRORS", "cudaSuccess"),
            ("CUDA_DRIVER_ERRORS", "CUDA_SUCCESS"),
        ):
            with self.subTest(table=name):
                literal = literals[name]
                self.assertIsInstance(literal, ast.Dict)
                codes = [ast.literal_eval(key) for key in literal.keys]
                self.assertEqual(len(codes), len(set(codes)))
                self.assertEqual(codes.count(0), 1)
                table = getattr(mod, name)
                self.assertEqual([k for k, v in table.items() if v == success], [0])
                self.assertEqual(len(set(table.values())), len(table))
                for code, symbol in table.items():
                    self.assertIs(type(code), int)
                    self.assertIsInstance(symbol, str)
                    self.assertTrue(symbol.strip(), f"Empty symbol at {code}")

    def assert_matches_header(self, filename, symbol_pattern, table):
        path = INCLUDE / filename
        if not path.is_file():
            self.skipTest(f"CUDA 12.8 header unavailable at {path}")
        # The deprecated cudaErrorApiFailureBase has a leading comma.
        pairs = re.findall(
            rf"^\s*,?\s*({symbol_pattern})\s*=\s*(\d+)\b",
            path.read_text(encoding="utf-8"),
            re.MULTILINE,
        )
        self.assertGreaterEqual(len(pairs), 15)
        expected = {name: int(code) for name, code in pairs}
        self.assertEqual({name: code for code, name in table.items()}, expected)

    def test_runtime_matches_driver_types_h(self):
        self.assert_matches_header(
            "driver_types.h", r"cudaSuccess|cudaError\w+", mod.CUDA_RUNTIME_ERRORS
        )

    def test_driver_matches_cuda_h(self):
        self.assert_matches_header(
            "cuda.h", r"CUDA_SUCCESS|CUDA_ERROR_\w+", mod.CUDA_DRIVER_ERRORS
        )

    def test_name_lookup(self):
        runtime = mod.CUDA_RUNTIME_ERRORS
        driver = mod.CUDA_DRIVER_ERRORS
        self.assertEqual(mod.name_for_code(0, runtime), "cudaSuccess")
        self.assertEqual(mod.name_for_code(1, runtime), "cudaErrorInvalidValue")
        self.assertEqual(mod.name_for_code(400, driver), "CUDA_ERROR_INVALID_HANDLE")
        self.assertEqual(mod.name_for_code(801, driver), "CUDA_ERROR_NOT_SUPPORTED")
        self.assertEqual(mod.name_for_code(54321, runtime), "Unknown error 54321")
        self.assertEqual(mod.name_for_code(-5, driver), "Unknown error -5")

    def test_name_lookup_rejects_non_integer_codes(self):
        for code in ("1", True, False, 1.0, None):
            with self.subTest(code=code), self.assertRaisesRegex(TypeError, "code"):
                mod.name_for_code(code, mod.CUDA_RUNTIME_ERRORS)
        with self.assertRaisesRegex(TypeError, "table"):
            mod.name_for_code(1, None)


class LastErrorTests(unittest.TestCase):
    def setUp(self):
        self.model = mod.RuntimeLastErrorModel()

    def test_success_preserves_pending_error_until_get(self):
        model = self.model
        self.assertEqual(model.cuda_peek_at_last_error(), 0)
        self.assertEqual(model.record_cuda_call(1), 1)
        self.assertEqual(model.record_cuda_call(0), 0)
        self.assertEqual(model.cuda_peek_at_last_error(), 1)
        self.assertEqual(model.cuda_peek_at_last_error(), 1)
        self.assertEqual(model.cuda_get_last_error(), 1)
        self.assertEqual(model.cuda_get_last_error(), 0)
        self.assertEqual(model.cuda_peek_at_last_error(), 0)

    def test_latest_failure_wins_including_unlisted_codes(self):
        model = self.model
        self.assertEqual(model.record_cuda_call(2), 2)
        self.assertEqual(model.record_cuda_call(801), 801)
        self.assertEqual(model.record_cuda_call(0), 0)
        self.assertEqual(model.cuda_get_last_error(), 801)
        self.assertEqual(model.record_cuda_call(54321), 54321)
        self.assertEqual(model.cuda_get_last_error(), 54321)

    def test_driver_overwrite_success_and_consumption(self):
        model = self.model
        self.assertEqual(model.cu_get_last_error(), 0)
        self.assertEqual(model.cu_record(400), 400)
        self.assertEqual(model.cu_record(801), 801)
        self.assertEqual(model.cu_record(0), 0)
        self.assertEqual(model.cu_get_last_error(), 801)
        self.assertEqual(model.cu_get_last_error(), 0)

    def test_api_and_instance_isolation_in_one_thread(self):
        other = mod.RuntimeLastErrorModel()
        self.model.record_cuda_call(35)
        self.model.cu_record(201)
        self.assertEqual(other.cuda_get_last_error(), 0)
        self.assertEqual(other.cu_get_last_error(), 0)
        self.assertEqual(self.model.cuda_get_last_error(), 35)
        self.assertEqual(self.model.cu_get_last_error(), 201)
        self.model.cu_record(801)
        self.model.record_cuda_call(1)
        self.assertEqual(self.model.cu_get_last_error(), 801)
        self.assertEqual(self.model.cuda_peek_at_last_error(), 1)

    def test_invalid_status_does_not_change_pending_errors(self):
        self.model.record_cuda_call(400)
        self.model.cu_record(2)
        for bad in (True, False, 0.0, "1", None):
            with self.subTest(status=bad):
                with self.assertRaisesRegex(TypeError, "status_code"):
                    self.model.record_cuda_call(bad)
                with self.assertRaisesRegex(TypeError, "status_code"):
                    self.model.cu_record(bad)
        self.assertEqual(self.model.cuda_get_last_error(), 400)
        self.assertEqual(self.model.cu_get_last_error(), 2)

    def test_sixteen_threads_keep_independent_errors(self):
        codes = (1, 2, 3, 4, 100, 101, 200, 201, 400, 500, 600, 700, 701, 702, 719, 801)
        barrier = threading.Barrier(len(codes), timeout=20)
        shared = self.model
        shared.record_cuda_call(35)
        shared.cu_record(999)

        def exercise(code):
            private = mod.RuntimeLastErrorModel()
            initial = shared.cuda_peek_at_last_error()
            private.record_cuda_call(code)
            shared.record_cuda_call(code)
            shared.cu_record(code)
            barrier.wait()
            before = shared.cuda_peek_at_last_error()
            own = private.cuda_peek_at_last_error()
            barrier.wait()
            # Only the first worker consumes its Runtime error before the last barrier.
            taken = shared.cuda_get_last_error() if code == codes[0] else None
            barrier.wait()
            self.assertEqual(initial, 0)
            self.assertEqual(own, code)
            self.assertEqual(before, code)
            if code == codes[0]:
                self.assertEqual(taken, code)
                self.assertEqual(shared.cuda_peek_at_last_error(), 0)
            else:
                self.assertEqual(shared.cuda_peek_at_last_error(), code)
                self.assertEqual(shared.cuda_get_last_error(), code)
            self.assertEqual(private.cuda_get_last_error(), code)
            self.assertEqual(shared.cu_get_last_error(), code)

        with ThreadPoolExecutor(max_workers=len(codes)) as pool:
            # Consume results so worker exceptions fail the test.
            list(pool.map(exercise, codes))
        self.assertEqual(shared.cuda_get_last_error(), 35)
        self.assertEqual(shared.cu_get_last_error(), 999)


class ErrorTranslatorTests(unittest.TestCase):
    def test_only_explicit_pairs_translate_in_both_directions(self):
        pairs = {0: 0, 100: 1, 200: 2, 801: 801}
        translator = mod.ErrorTranslator(pairs, default_rt=9876)
        self.assertEqual(translator.translate_d2r(0), 0)
        self.assertEqual(translator.translate_r2d(0), 0)
        self.assertEqual(translator.translate_d2r(100), 1)
        self.assertEqual(translator.translate_r2d(1), 100)
        self.assertEqual(translator.translate_d2r(200), 2)
        self.assertEqual(translator.translate_r2d(2), 200)
        self.assertEqual(translator.translate_d2r(801), 801)
        self.assertEqual(translator.translate_r2d(801), 801)
        self.assertEqual(translator.translate_d2r(400), 9876)
        self.assertEqual(translator.translate_r2d(54321), 9876)

    def test_mapping_is_a_snapshot_and_has_no_implicit_success(self):
        pairs = {100: 1}
        translator = mod.ErrorTranslator(pairs)
        pairs[100] = 2
        self.assertEqual(translator.translate_d2r(100), 1)
        self.assertEqual(translator.translate_r2d(1), 100)
        self.assertEqual(translator.translate_r2d(2), 999)
        self.assertEqual(translator.translate_d2r(0), 999)
        self.assertEqual(translator.translate_r2d(0), 999)

    def test_rejects_ambiguous_reverse_mapping(self):
        with self.assertRaisesRegex(ValueError, "runtime code 1.*100 and 200"):
            mod.ErrorTranslator({100: 1, 200: 1}, default_rt=999)

    def test_rejects_invalid_codes_and_mappings(self):
        with self.assertRaisesRegex(TypeError, "driver_to_runtime"):
            mod.ErrorTranslator([(1, 2)])
        with self.assertRaisesRegex(TypeError, "driver code"):
            mod.ErrorTranslator({False: 1})
        with self.assertRaisesRegex(TypeError, "runtime code"):
            mod.ErrorTranslator({1: "2"})
        with self.assertRaisesRegex(TypeError, "default_rt"):
            mod.ErrorTranslator({}, default_rt=True)
        translator = mod.ErrorTranslator({1: 2})
        with self.assertRaisesRegex(TypeError, "d_code"):
            translator.translate_d2r(True)
        with self.assertRaisesRegex(TypeError, "r_code"):
            translator.translate_r2d(2.0)


class ErrorBoundaryTests(unittest.TestCase):
    def test_two_threads_interleave_for_500_rounds(self):
        model = mod.RuntimeLastErrorModel()
        barrier = threading.Barrier(2, timeout=20)

        def exercise(worker):
            observations = []
            for index in range(500):
                code = 2 * index + worker + 1
                model.record_cuda_call(code)
                model.cu_record(1000 + code)
                barrier.wait()

                # Alternate who clears first. The peer reads only after that clear.
                first = worker == index % 2
                if not first:
                    barrier.wait()
                observed = (
                    model.cuda_peek_at_last_error(),
                    model.cuda_get_last_error(),
                    model.cuda_peek_at_last_error(),
                    model.cu_get_last_error(),
                    model.cu_get_last_error(),
                )
                observations.append(observed)
                if first:
                    barrier.wait()
                barrier.wait()
            return observations

        # Check outside the workers so a failed assertion cannot strand a peer.
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(exercise, (0, 1)))
        for worker, observations in enumerate(results):
            self.assertEqual(len(observations), 500)
            for index, observed in enumerate(observations):
                code = 2 * index + worker + 1
                with self.subTest(worker=worker, index=index):
                    self.assertEqual(observed, (code, code, 0, 1000 + code, 0))

    def test_consecutive_failures_replace_each_previous_error(self):
        model = mod.RuntimeLastErrorModel()
        for code in (801, 1, 719, 400, 2):
            self.assertEqual(model.record_cuda_call(code), code)
            self.assertEqual(model.cuda_peek_at_last_error(), code)
        self.assertEqual(model.cuda_get_last_error(), 2)
        self.assertEqual(model.cuda_get_last_error(), 0)

    def test_new_error_sequences_after_clear(self):
        model = mod.RuntimeLastErrorModel()
        for calls, expected in (
            ((35, 0), 35),
            ((0, 2, 0, 801, 0), 801),
            ((400, 1, 0, 0), 1),
        ):
            self.assertEqual(model.cuda_peek_at_last_error(), 0)
            for status in calls:
                self.assertEqual(model.record_cuda_call(status), status)
            self.assertEqual(model.cuda_peek_at_last_error(), expected)
            self.assertEqual(model.cuda_get_last_error(), expected)
            self.assertEqual(model.cuda_peek_at_last_error(), 0)

    def test_negative_and_very_large_unknown_codes(self):
        # Build the expected digits independently of Python's int-to-str limit.
        limit = sys.get_int_max_str_digits()
        huge = 10**5000 + 801
        digits = "1" + "0" * 4997 + "801"
        for table in (mod.CUDA_RUNTIME_ERRORS, mod.CUDA_DRIVER_ERRORS):
            self.assertEqual(mod.name_for_code(-801, table), "Unknown error -801")
            self.assertEqual(mod.name_for_code(huge, table), "Unknown error " + digits)
            self.assertEqual(mod.name_for_code(-huge, table), "Unknown error -" + digits)
        self.assertEqual(sys.get_int_max_str_digits(), limit)

    def test_empty_mapping_uses_default_in_both_directions(self):
        fallback = mod.ErrorTranslator({})
        custom = mod.ErrorTranslator({}, default_rt=9876)
        for code in (0, 1, 801, -1, 54321):
            self.assertEqual(fallback.translate_d2r(code), 999)
            self.assertEqual(fallback.translate_r2d(code), 999)
            self.assertEqual(custom.translate_d2r(code), 9876)
            self.assertEqual(custom.translate_r2d(code), 9876)


if __name__ == "__main__":
    unittest.main()

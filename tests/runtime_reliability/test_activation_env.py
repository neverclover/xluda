"""CPU-only tests for session snapshots and the .pth startup policy."""

import importlib.util
import os
import random
import subprocess
import sys
import unittest
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "python/cuda_a770/_activation_env.py"
spec = importlib.util.spec_from_file_location(
    "_cuda_a770_activation_env_under_test", TARGET
)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

AUTO = mod.ENV_AUTO
DISABLE = mod.ENV_DISABLE
GLOBAL = mod.ENV_OPTIN_GLOBAL


class SessionTests(unittest.TestCase):
    def test_environment_key_names(self):
        self.assertEqual(AUTO, "CUDA_A770_AUTO_ENABLE")
        self.assertEqual(DISABLE, "CUDA_A770_DISABLE")
        self.assertEqual(GLOBAL, "CUDA_A770_GLOBAL_AUTOLOAD")
        self.assertEqual(mod.ENV_MANAGED_KEYS, "CUDA_A770_SESSION_KEYS")

    def test_activation_moves_managed_paths_and_saves_originals(self):
        path = r'D:\Keep\;c:/x;;"E:\Lib";d:/KEEP;F:\End'
        env = {"PATH": path, AUTO: "off", DISABLE: "1", "OTHER": "unchanged"}
        original = env.copy()
        extras = [r"C:\Tools", "c:/tools/", "e:/LIB/", "C:/x"]
        original_extras = extras.copy()

        active, state = mod.activate_session(
            env, "C:\\X\\", snapshot_prompt="PS> ", extra_prepend_path=extras
        )

        self.assertIsNot(active, env)
        self.assertEqual(env, original)
        self.assertEqual(extras, original_extras)
        self.assertEqual(active["PATH"], "C:/X;C:/Tools;e:/LIB;D:/Keep;F:/End")
        self.assertEqual(active["PATH"].casefold().split(";").count("c:/x"), 1)
        self.assertEqual(active[AUTO], "1")
        self.assertNotIn(DISABLE, active)
        self.assertEqual(active["OTHER"], "unchanged")
        self.assertEqual(
            mod.should_pth_autoload(active), (True, "explicit_auto_enable")
        )
        self.assertEqual(
            state,
            {
                "version": 1,
                "previous_auto": "off",
                "previous_disable": "1",
                "previous_path": path,
                "previous_prompt": "PS> ",
                "managed_bin_dir": "C:/X",
            },
        )

    def test_off_blocks_child_even_after_restoring_auto_one(self):
        path = r';"C:\With Spaces\";;d:/Mixed/;D:\mixed;'
        env = {"PATH": path, AUTO: "1", DISABLE: "off", GLOBAL: "yes"}
        active, state = mod.activate_session(env, "X:/bin", snapshot_prompt="old> ")
        active.update({"PATH": "changed", AUTO: "0", "prompt": "new> ", "OTHER": "new"})
        before, saved = active.copy(), state.copy()

        restored = mod.deactivate_session(active, state)

        self.assertIsNot(restored, active)
        self.assertEqual(active, before)
        self.assertEqual(state, saved)
        self.assertEqual(restored["PATH"], path)
        self.assertEqual(restored[AUTO], "1")
        self.assertEqual(restored["prompt"], "old> ")
        self.assertEqual(restored["OTHER"], "new")
        self.assertEqual(restored[DISABLE], "1")
        self.assertEqual(mod.should_pth_autoload(restored), (False, "disabled_by_env"))
        self.assertEqual(
            mod.should_pth_autoload(restored, opted_in_global=True),
            (False, "disabled_by_env"),
        )

    def test_round_trip_without_auto_or_prompt(self):
        path = r"C:\A;C:/a/;;D:\B"
        active, state = mod.activate_session({"PATH": path}, "C:/bin")
        self.assertIsNone(state["previous_auto"])
        self.assertIsNone(state["previous_disable"])
        self.assertIsNone(state["previous_prompt"])
        restored = mod.deactivate_session(active, state)
        self.assertEqual(restored["PATH"], path)
        self.assertNotIn(AUTO, restored)
        self.assertNotIn("prompt", restored)
        self.assertEqual(restored[DISABLE], "1")
        self.assertEqual(mod.should_pth_autoload(restored), (False, "disabled_by_env"))

    def test_absent_path_and_uncaptured_prompt(self):
        active, state = mod.activate_session({}, r"C:\bin")
        self.assertEqual(active["PATH"], "C:/bin")
        self.assertIsNone(state["previous_path"])
        active["prompt"] = "user> "
        restored = mod.deactivate_session(active, state)
        self.assertNotIn("PATH", restored)
        self.assertEqual(restored["prompt"], "user> ")

    def test_empty_strings_are_restored_verbatim(self):
        active, state = mod.activate_session(
            {"PATH": "", AUTO: ""}, "X", snapshot_prompt=""
        )
        restored = mod.deactivate_session(active, state)
        self.assertEqual(restored, {"PATH": "", AUTO: "", "prompt": "", DISABLE: "1"})

    def test_randomized_round_trips(self):
        rng = random.Random(0)
        paths = ["", r"C:\X", "c:/x/", r'"D:\Tools Path"', "E:/Lib/", r"\\host\bin"]
        flags = [None, "", "0", "1", "true", "off", "YES", " on "]
        for i in range(50):
            with self.subTest(iteration=i):
                path = ";".join(rng.choices(paths, k=rng.randrange(10)))
                env = {"PATH": path, GLOBAL: "true"}
                for key in (AUTO, DISABLE):
                    value = rng.choice(flags)
                    if value is not None:
                        env[key] = value
                original = env.copy()
                active, state = mod.activate_session(
                    env, "C:/X", extra_prepend_path=["E:/Lib"]
                )
                restored = mod.deactivate_session(active, state)

                self.assertEqual(env, original)
                self.assertEqual(state["previous_disable"], original.get(DISABLE))
                self.assertEqual(restored["PATH"], path)
                self.assertEqual(restored, {**original, DISABLE: "1"})
                self.assertEqual(
                    mod.should_pth_autoload(restored, opted_in_global=True),
                    (False, "disabled_by_env"),
                )


class AutoloadTests(unittest.TestCase):
    def test_pth_truth_table(self):
        site_off = (False, "user_site_disabled")
        denied = (False, "disabled_by_env")
        off = (False, "auto_enable_explicit_off")
        on = (True, "explicit_auto_enable")
        default = (False, "no_opt_in")
        global_on = (True, "opt_in_global")
        cases = [
            # env, global opt-in, user site disabled, expected decision
            ({}, False, True, site_off),
            ({DISABLE: "1", AUTO: "1", GLOBAL: "1"}, True, True, site_off),
            ({DISABLE: "1"}, False, False, denied),
            ({DISABLE: "true", AUTO: "1"}, False, False, denied),
            ({DISABLE: "ON", AUTO: "1", GLOBAL: "1"}, True, False, denied),
            ({DISABLE: "yes", AUTO: "1"}, True, False, denied),
            ({DISABLE: "  TrUe ", GLOBAL: "true"}, True, False, denied),
            ({DISABLE: "on", AUTO: "0"}, False, False, denied),
            ({AUTO: "0", GLOBAL: "1"}, True, False, off),
            ({AUTO: "off"}, False, False, off),
            ({AUTO: "FALSE"}, True, False, off),
            ({AUTO: " No "}, False, False, off),
            ({AUTO: "1"}, False, False, on),
            ({AUTO: "True", DISABLE: "0"}, False, False, on),
            ({AUTO: "ON", GLOBAL: "1"}, True, False, on),
            ({AUTO: " yes ", DISABLE: "false"}, False, False, on),
            ({}, False, False, default),
            ({}, True, False, default),
            ({GLOBAL: "1"}, False, False, default),
            ({GLOBAL: "off"}, True, False, default),
            ({AUTO: ""}, False, False, default),
            ({AUTO: "unknown", GLOBAL: "1"}, True, False, default),
            ({GLOBAL: "1"}, True, False, global_on),
            ({GLOBAL: "TRUE", AUTO: ""}, True, False, global_on),
            ({GLOBAL: " On ", AUTO: "  "}, True, False, global_on),
            ({GLOBAL: "yes", DISABLE: "no"}, True, False, global_on),
        ]
        for env, opted_in, site_disabled, expected in cases:
            with self.subTest(env=env, opted_in=opted_in, site_disabled=site_disabled):
                original = env.copy()
                actual = mod.should_pth_autoload(
                    env, opted_in_global=opted_in, is_user_site_disabled=site_disabled
                )
                self.assertEqual(actual, expected)
                self.assertEqual(env, original)


class PathTests(unittest.TestCase):
    def test_merge_preserves_existing_order_and_first_spelling(self):
        path = r'C:\Keep;"C:\Tools\";D:\Tail\;c:/KEEP;C:/tools'
        prepend = ["c:/tools", "E:/New/", r"e:\NEW", "F:/Last", r"C:\keep"]
        self.assertEqual(
            mod.merge_path_entries(path, prepend),
            "E:/New;F:/Last;C:/Keep;C:/Tools;D:/Tail",
        )
        self.assertEqual(
            mod.merge_path_entries("C:\\Tools\\", ["c:/tools"]), "C:/Tools"
        )
        self.assertEqual(
            mod.merge_path_entries(r""" ; 'C:\Two Words\' ; "";  ;d:/Next//;""", [""]),
            "C:/Two Words;d:/Next",
        )

    def test_empty_paths_and_custom_separator(self):
        self.assertEqual(mod.merge_path_entries(None, []), "")
        self.assertEqual(mod.merge_path_entries("", ["", " ", "''"]), "")
        self.assertEqual(mod.merge_path_entries(None, [r"C:\A", "c:/a", "B"]), "C:/A;B")
        self.assertEqual(mod.merge_path_entries(";;A;;B;;", []), "A;B")
        self.assertEqual(
            mod.merge_path_entries(
                "/usr/Bin/:/opt::/OPT/", ["/new/", "/usr/bin"], sep=":"
            ),
            "/new:/usr/Bin:/opt",
        )

    def test_absolute_roots_stay_absolute(self):
        self.assertEqual(mod.merge_path_entries("C:\\;d:/;c:/", []), "C:/;d:/")
        self.assertEqual(mod.merge_path_entries("/:/usr/", ["/"], sep=":"), "/:/usr")


class InputValidationTests(unittest.TestCase):
    def test_invalid_paths_and_options(self):
        with self.assertRaisesRegex(TypeError, "env"):
            mod.activate_session(None, "C:/bin")
        with self.assertRaisesRegex(ValueError, "bin_dir"):
            mod.activate_session({}, ' "" ')
        with self.assertRaisesRegex(TypeError, "extra_prepend_path"):
            mod.activate_session({}, "C:/bin", extra_prepend_path="C:/lib")
        with self.assertRaisesRegex(TypeError, "PATH entry"):
            mod.merge_path_entries("", [123])
        with self.assertRaisesRegex(ValueError, "sep"):
            mod.merge_path_entries("abc", [], sep="")
        with self.assertRaisesRegex(TypeError, "opted_in_global"):
            mod.should_pth_autoload({}, opted_in_global="yes")
        with self.assertRaisesRegex(TypeError, AUTO):
            mod.should_pth_autoload({AUTO: 1})

    def test_reject_invalid_snapshots_without_changing_environment(self):
        active, state = mod.activate_session({}, "C:/bin")
        original = active.copy()
        with self.assertRaisesRegex(ValueError, "version"):
            mod.deactivate_session(active, {**state, "version": 2})
        with self.assertRaisesRegex(TypeError, "previous_path"):
            mod.deactivate_session(active, {**state, "previous_path": []})
        del state["previous_prompt"]
        with self.assertRaisesRegex(KeyError, "previous_prompt"):
            mod.deactivate_session(active, state)
        self.assertEqual(active, original)


class BoundaryTests(unittest.TestCase):
    def test_complex_path_quotes_and_trailing_slashes(self):
        path = (
            r"""  '"C:\Program Files\Tools\\"' ; "D:\O'Brien"\\; """
            r"""'\\Server\Share\Lib\\' ; "E:"//;  ""  ; """
        )
        prepend = [
            r'"X:\Extra"//',
            r""" 'x:/EXTRA/' """,
            "c:/program files/tools",
            "//server/share/lib/",
        ]
        merged = mod.merge_path_entries(path, prepend)
        self.assertEqual(
            merged,
            "X:/Extra;C:/Program Files/Tools;D:/O'Brien;//Server/Share/Lib;E:/",
        )
        self.assertEqual(mod.merge_path_entries(merged, prepend), merged)
        self.assertEqual(mod.merge_path_entries(r""" '""' ; " '' " """, []), "")

    def test_two_activations_do_not_accumulate_path_entries(self):
        env = {"PATH": r"D:\Keep;E:\Tail;d:/KEEP/"}
        bin_dir = r'"C:\Bin"\\'
        extras = [r"""'"F:\Extra\\"'""", "f:/extra/"]
        first, outer = mod.activate_session(env, bin_dir, extra_prepend_path=extras)
        before = first.copy()
        second, inner = mod.activate_session(first, bin_dir, extra_prepend_path=extras)

        self.assertEqual(second["PATH"], first["PATH"])
        self.assertEqual(second["PATH"], "C:/Bin;F:/Extra;D:/Keep;E:/Tail")
        self.assertEqual(first, before)
        self.assertEqual(outer["managed_bin_dir"], "C:/Bin")
        self.assertEqual(inner["previous_path"], first["PATH"])
        self.assertEqual(inner["previous_auto"], "1")
        once = mod.deactivate_session(second, inner)
        self.assertEqual(once, {**first, DISABLE: "1"})
        self.assertEqual(mod.deactivate_session(once, outer), {**env, DISABLE: "1"})

    def test_corrupt_snapshot_missing_or_invalid_fields(self):
        active, state = mod.activate_session({"PATH": "D:/Old"}, "C:/Bin")
        before = active.copy()
        for field in state:
            with self.subTest(missing=field):
                damaged = state.copy()
                del damaged[field]
                with self.assertRaisesRegex(KeyError, field):
                    mod.deactivate_session(active, damaged)
        for field, value in [
            ("version", 0),
            ("version", -1),
            ("managed_bin_dir", "  "),
            ("managed_bin_dir", '  ""  '),
            ("managed_bin_dir", "'   '"),
        ]:
            with self.subTest(field=field, value=value):
                damaged = {**state, field: value}
                with self.assertRaisesRegex(ValueError, field):
                    mod.deactivate_session(active, damaged)
        self.assertEqual(active, before)

    def test_explicit_auto_off_precedence_matrix(self):
        priorities = [
            # DISABLE, user site disabled, expected reason with AUTO=off
            (None, False, "auto_enable_explicit_off"),
            ("0", False, "auto_enable_explicit_off"),
            ("ON", False, "disabled_by_env"),
            (None, True, "user_site_disabled"),
            ("0", True, "user_site_disabled"),
            ("ON", True, "user_site_disabled"),
        ]
        for (disable, site_off, reason), opted_in, flag in product(
            priorities, (False, True), (None, "off", "yes")
        ):
            env = {AUTO: "off"}
            if disable is not None:
                env[DISABLE] = disable
            if flag is not None:
                env[GLOBAL] = flag
            with self.subTest(env=env, opted_in=opted_in, site_off=site_off):
                self.assertEqual(
                    mod.should_pth_autoload(
                        env, opted_in_global=opted_in, is_user_site_disabled=site_off
                    ),
                    (False, reason),
                )

    def test_clean_subprocess_all_autoload_branches(self):
        child_env = {
            "TEMP": r"G:\xluda-esimd\tmp",
            "TMP": r"G:\xluda-esimd\tmp",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        if sys.platform == "win32":
            child_env["SystemRoot"] = os.environ["SystemRoot"]

        # This file loads TARGET directly. Select cases explicitly so the child
        # exercises all six reason codes and the session APIs without recursion.
        cases = [
            "AutoloadTests.test_pth_truth_table",
            "SessionTests.test_off_blocks_child_even_after_restoring_auto_one",
            "PathTests.test_merge_preserves_existing_order_and_first_spelling",
        ]
        script = str(Path(__file__).resolve())
        result = subprocess.run(
            [sys.executable, "-B", "-I", "-S", script, "-v", *cases],
            cwd=ROOT,
            env=child_env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"Ran {len(cases)} tests", result.stderr)
        self.assertIn("OK", result.stderr)


if __name__ == "__main__":
    unittest.main()

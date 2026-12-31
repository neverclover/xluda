"""CPU-only tests for NVRTC and nvJitLink option and input handling."""

import importlib.util
import sys
import unittest
from itertools import product
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "python/cuda_a770/_jitlink_options.py"
spec = importlib.util.spec_from_file_location("_test_runtime_jitlink_options_target", TARGET)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


class ArchitectureTests(unittest.TestCase):
    def test_accepted_spellings_and_boundaries(self):
        for value in (
            86, "86", "sm_86", "compute_86", "-arch=sm_86",
            "--gpu-architecture=sm_86", "-arch=compute_86",
        ):
            with self.subTest(value=value):
                self.assertEqual(mod.normalize_arch(value), "sm_86")
        self.assertEqual(mod.normalize_arch(70), "sm_70")
        self.assertEqual(mod.normalize_arch("compute_120"), "sm_120")

    def test_invalid_architectures(self):
        for value in (
            60, "sm_61", 69, 121, "sm_999", True, "abc", 86.0, None,
            "other=sm_86", "sm_86a", "-arch=", "86\n",
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                mod.normalize_arch(value)

    def test_conflicting_architectures_name_both_values(self):
        with self.assertRaises(ValueError) as error:
            mod.normalize_jit_options(["-arch=sm_80", "--gpu-architecture=sm_86"])
        self.assertIn("sm_80", str(error.exception))
        self.assertIn("sm_86", str(error.exception))

    def test_repeated_architecture_and_separate_values(self):
        options = ["-arch", "sm_80", "--gpu-architecture", "compute_80", "-arch=80"]
        result = mod.normalize_jit_options(iter(options))
        self.assertEqual(result["arch"], "sm_80")
        self.assertEqual(result["canonical_argv"], ["-arch=sm_80"])
        with self.assertRaises(ValueError):
            mod.normalize_jit_options(["-arch", "80", "--gpu-architecture", "89"])

    def test_default_architecture(self):
        self.assertEqual(mod.normalize_jit_options([])["arch"], "sm_86")
        custom = mod.normalize_jit_options([], default_arch="sm_89")
        self.assertEqual(custom["arch"], "sm_89")
        self.assertEqual(custom["canonical_argv"], ["-arch=sm_89"])
        with self.assertRaises(ValueError):
            mod.normalize_jit_options([], default_arch="sm_61")


class OptionTests(unittest.TestCase):
    def test_missing_values_and_invalid_tokens(self):
        for token in ("-arch", "--gpu-architecture", "-I", "-L", "-l", "--std="):
            with self.subTest(token=token), self.assertRaises(ValueError):
                mod.normalize_jit_options([token])
        with self.assertRaises(ValueError):
            mod.normalize_jit_options(["kernel.cu"])
        with self.assertRaises(ValueError):
            mod.normalize_jit_options(["-I", "-arch=sm_90"])
        with self.assertRaises(TypeError):
            mod.normalize_jit_options(["-lineinfo", 42])
        with self.assertRaises(TypeError):
            mod.normalize_jit_options(["-arch", 86])
        with self.assertRaises(TypeError):
            mod.normalize_jit_options("-arch=sm_80")

    def test_include_order_and_first_occurrence(self):
        result = mod.normalize_jit_options(["-IB", "-IA", "-IB"])
        self.assertEqual(result["includes"], ["B", "A"])
        self.assertEqual(result["canonical_argv"], ["-arch=sm_86", "-IB", "-IA"])

    def test_search_paths_and_library_names(self):
        result = mod.normalize_jit_options([
            "-I", "C:\\SDK\\inc\\", "-Ia/", "-IC:/SDK/inc", "-IA",
            "-L", "Z:\\lib\\", "-Llib2/", "-LZ:/lib",
            "-lz", "-l", "Foo", "-lz", "-lFoo", "-lfoo",
        ])
        self.assertEqual(result["includes"], ["C:/SDK/inc", "a", "A"])
        self.assertEqual(result["lib_dirs"], ["Z:/lib", "lib2"])
        self.assertEqual(result["libs"], ["z", "Foo", "foo"])

    def test_roots_preserve_absolute_paths(self):
        result = mod.normalize_jit_options(["-I/", "-LC:\\", "-LC:/", "-LC:"])
        self.assertEqual(result["includes"], ["/"])
        self.assertEqual(result["lib_dirs"], ["C:/", "C:"])

    def test_link_switches_and_library_order(self):
        args = ["-lto", "-lineinfo", "-Lz", "-La", "-lz", "-la"]
        result = mod.normalize_jit_options(args)
        self.assertEqual(result["flags"], ["-lineinfo", "-lto"])
        self.assertEqual(result["libs"], ["z", "a"])
        swapped_dirs = mod.normalize_jit_options(["-lto", "-lineinfo", "-La", "-Lz", "-lz", "-la"])
        swapped_libs = mod.normalize_jit_options(["-lto", "-lineinfo", "-Lz", "-La", "-la", "-lz"])
        self.assertNotEqual(result["canonical_argv"], swapped_dirs["canonical_argv"])
        self.assertNotEqual(result["canonical_argv"], swapped_libs["canonical_argv"])

    def test_standard_aliases_and_conflicts(self):
        result = mod.normalize_jit_options(["-std=c++17", "--std=c++17"])
        self.assertEqual(result["flags"], ["--std=c++17"])
        self.assertEqual(result["canonical_argv"], ["-arch=sm_86", "--std=c++17"])
        with self.assertRaises(ValueError):
            mod.normalize_jit_options(["-std=c++14", "-std=c++17"])
        with self.assertRaises(ValueError):
            mod.normalize_jit_options(["--std=c++14", "-std=c++17"])

    def test_flag_permutations_and_include_order(self):
        first = mod.normalize_jit_options(["-lineinfo", "-IB", "-IA", "-rdc=true"])
        permuted = mod.normalize_jit_options(["-rdc=true", "-IB", "-IA", "-lineinfo"])
        reversed_paths = mod.normalize_jit_options(["-lineinfo", "-IA", "-IB", "-rdc=true"])
        self.assertEqual(first["flags"], ["-lineinfo", "-rdc=true"])
        self.assertEqual(first["libs"], [])
        self.assertEqual(first["canonical_argv"], permuted["canonical_argv"])
        self.assertNotEqual(first["canonical_argv"], reversed_paths["canonical_argv"])

    def test_canonical_segments_and_idempotence(self):
        options = [
            "-Lz", "-l", "z", "-rdc=true", "-IB/", "-lineinfo", "-std=c++17",
            "-I", "A", "--gpu-architecture", "compute_90", "-lineinfo", "-La", "-la",
        ]
        result = mod.normalize_jit_options(options)
        self.assertEqual(result["flags"], ["--std=c++17", "-lineinfo", "-rdc=true"])
        self.assertEqual(result["canonical_argv"], [
            "-arch=sm_90", "-IB", "-IA", "--std=c++17", "-lineinfo", "-rdc=true",
            "-Lz", "-La", "-lz", "-la",
        ])
        self.assertEqual(mod.normalize_jit_options(result["canonical_argv"]), result)


class InputTests(unittest.TestCase):
    def test_binary_signatures_precede_extensions(self):
        elf = b"\x7fELF\x02\x01"
        self.assertEqual(mod.classify_jit_input(elf, "code.cubin"), "cubin_elf")
        self.assertEqual(mod.classify_jit_input(elf, "code.CUBIN"), "cubin_elf")
        self.assertEqual(mod.classify_jit_input(elf), "elf_object")
        self.assertEqual(mod.classify_jit_input(elf, "code.ptx"), "elf_object")
        self.assertEqual(mod.classify_jit_input(b"MZ\x90\x00", "a.cubin"), "host_pe")
        self.assertEqual(mod.classify_jit_input(b"!<arch>\n", "a.lib"), "ar_archive")
        self.assertEqual(mod.classify_jit_input(bytearray(elf), "a.o"), "elf_object")

    def test_ptx_preamble(self):
        ptx = b"\xef\xbb\xbf \t\r\n// generated\r\n\n // comment\n .version 8.4\n"
        self.assertEqual(mod.classify_jit_input(ptx, "misnamed.cubin"), "ptx_text")
        self.assertEqual(mod.classify_jit_input(b".version 8.4"), "ptx_text")
        block = bytearray(b"/* comment\n second line */\t.version 8.4")
        self.assertEqual(mod.classify_jit_input(block), "ptx_text")
        self.assertEqual(mod.classify_jit_input(b"// .version 8.4"), "unknown_binary")
        self.assertEqual(mod.classify_jit_input(b".versioned"), "unknown_binary")
        self.assertEqual(mod.classify_jit_input(b"\0\n.version 8.4"), "unknown_binary")

    def test_empty_unknown_and_incorrect_types(self):
        self.assertEqual(mod.classify_jit_input(b""), "empty")
        self.assertEqual(mod.classify_jit_input(b"", "empty.ptx"), "empty")
        self.assertEqual(mod.classify_jit_input(b"\xff\x80\x02", "x.ptx"), "unknown_binary")
        with self.assertRaises(TypeError):
            mod.classify_jit_input(".version 8.4")
        with self.assertRaises(TypeError):
            mod.classify_jit_input(b"\x7fELF", None)


class AddPlanTests(unittest.TestCase):
    def test_stable_groups_and_skipped_indices(self):
        items = [
            (b"\x7fELF", "z.cubin"),
            (b"!<arch>\n", "z.lib"),
            (b".version 8.4", "z.ptx"),
            (b"\x01\xff", "bad.bin"),
            (b"\x7fELF", "a.o"),
            (b".version 8.0", "a.ptx"),
            (b"!<arch>\n", "a.a"),
            (b"", "empty.ptx"),
            (b"\x7fELF", "b.cubin"),
        ]
        plan = mod.build_jitlink_add_plan(items, ["-arch", "90", "-IB", "-IA"])
        self.assertIs(plan["ok"], False)
        self.assertEqual(plan["options"]["canonical_argv"], ["-arch=sm_90", "-IB", "-IA"])
        self.assertEqual(plan["entries"], [
            {"index": 2, "filename": "z.ptx", "kind": "ptx_text"},
            {"index": 5, "filename": "a.ptx", "kind": "ptx_text"},
            {"index": 0, "filename": "z.cubin", "kind": "cubin_elf"},
            {"index": 4, "filename": "a.o", "kind": "elf_object"},
            {"index": 8, "filename": "b.cubin", "kind": "cubin_elf"},
            {"index": 1, "filename": "z.lib", "kind": "ar_archive"},
            {"index": 6, "filename": "a.a", "kind": "ar_archive"},
        ])
        self.assertEqual(plan["skipped_invalid"], [
            {"index": 3, "filename": "bad.bin", "kind": "unknown_binary"},
            {"index": 7, "filename": "empty.ptx", "kind": "empty"},
        ])

    def test_all_recognized(self):
        items = [(b"!<arch>\n", "a.lib"), (b"MZ", "a.dll"), (b".version 8.4", "a.ptx")]
        plan = mod.build_jitlink_add_plan(items, [])
        self.assertIs(plan["ok"], True)
        self.assertEqual(plan["skipped_invalid"], [])
        self.assertEqual([entry["index"] for entry in plan["entries"]], [2, 1, 0])
        self.assertEqual(plan["options"]["arch"], "sm_86")

    def test_each_invalid_kind_alone_fails_the_plan(self):
        for data, kind in ((b"", "empty"), (b"\x01\x02", "unknown_binary")):
            with self.subTest(kind=kind):
                plan = mod.build_jitlink_add_plan([(data, "x.ptx")], [])
                self.assertIs(plan["ok"], False)
                self.assertEqual(plan["entries"], [])
                self.assertEqual(plan["skipped_invalid"], [
                    {"index": 0, "filename": "x.ptx", "kind": kind},
                ])

    def test_invalid_items_and_option_validation_order(self):
        with self.assertRaisesRegex(ValueError, "sm_80.*sm_86"):
            mod.build_jitlink_add_plan([(None, "bad")], ["-arch=sm_80", "-arch=sm_86"])
        with self.assertRaises(TypeError):
            mod.build_jitlink_add_plan([("source", "bad")], [])
        with self.assertRaises(ValueError):
            mod.build_jitlink_add_plan([(b"missing filename",)], [])


class BoundaryTests(unittest.TestCase):
    def test_split_and_joined_arch_have_identical_argv(self):
        rest = ["-IB", "-IA", "-lineinfo", "-Llib", "-lx"]
        for number in range(70, 121):
            with self.subTest(number=number):
                value = f"sm_{number}"
                split = mod.normalize_jit_options(["-arch", value, *rest])
                joined = mod.normalize_jit_options([f"-arch={value}", *rest])
                self.assertEqual(split["canonical_argv"], joined["canonical_argv"])
                self.assertEqual(split["canonical_argv"], [f"-arch={value}", *rest])

    def test_missing_search_path_or_library_value(self):
        for option in ("-I", "-l", "-L"):
            for tail in ([], [""], [" \t"], ["-lineinfo"]):
                with self.subTest(option=option, tail=tail), self.assertRaises(ValueError):
                    mod.normalize_jit_options(["-arch=sm_80", option, *tail])
        # Removing a trailing separator must not produce a blank path on replay.
        for option in ("-I", "-L"):
            with self.subTest(option=option), self.assertRaises(ValueError):
                mod.normalize_jit_options([option, "  /"])

    def test_canonical_argv_round_trip_preserves_every_field(self):
        arches = ([], ["-arch", "70"], ["--gpu-architecture=compute_120", "-arch=120"])
        paths = ([], ["-IB/", "-I", "A", "-IB"], ["-LC:\\", "-Lz/", "-L", "z"])
        flags = ([], ["-std=c++17", "--std=c++17"], ["-lto", "-lineinfo", "-rdc=true"])
        for arch, dirs, switches, name in product(arches, paths, flags, ("foo", "to", "ineinfo")):
            args = [*arch, *dirs, *switches, "-l", name, "-lz", "-l", name]
            with self.subTest(args=args):
                first = mod.normalize_jit_options(iter(args), default_arch="sm_89")
                self.assertEqual(first["libs"], [name, "z"])
                self.assertEqual("-l" + name in first["flags"], "-l" + name in switches)
                second = mod.normalize_jit_options(first["canonical_argv"])
                self.assertDictEqual(second, first)

    def test_ptx_version_must_be_first_after_comments_and_blank_lines(self):
        preamble = b" \t// generated\r\n\r\n  // .version in a comment\n\n" * 1024
        header = b"  .version 8.4\n.target sm_86\n"
        self.assertEqual(mod.classify_jit_input(preamble + header), "ptx_text")
        for body in (b".target sm_86\n", b"prefix ", b"\x00\xff\n"):
            with self.subTest(body=body):
                data = preamble + body + header
                self.assertEqual(mod.classify_jit_input(data, "kernel.ptx"), "unknown_binary")

    def test_archive_requires_exact_magic_at_offset_zero(self):
        magic = b"!<arch>\n"
        self.assertEqual(mod.classify_jit_input(magic), "ar_archive")
        self.assertEqual(mod.classify_jit_input(bytearray(magic + b"\xff")), "ar_archive")
        truncated = [magic[:end] for end in range(1, len(magic))]
        for data in [*truncated, b"!<arch>\r\n", b"!<arch>\x00", b"\x00" + magic, b"\xfe\xff"]:
            with self.subTest(data=data):
                self.assertEqual(mod.classify_jit_input(data, "lib.a"), "unknown_binary")


if __name__ == "__main__":
    unittest.main()

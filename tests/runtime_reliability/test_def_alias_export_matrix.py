"""CPU-only tests for .def policy, named PE exports and versioned DLL aliases."""

from pathlib import Path
import struct
import unittest

from tools.def_alias_export_matrix import (
    audit_versioned_alias_exports,
    check_def_append_only,
    extract_pe_export_names_from_bytes,
    parse_module_def,
)


ROOT = Path(__file__).resolve().parents[2]
CUDART = ROOT / "src/cudart/cudart.def"
NVCUDA = ROOT / "src/nvcuda/nvcuda.def"


class ModuleDefTests(unittest.TestCase):
    def test_real_cudart(self):
        result = parse_module_def(CUDART.read_text(encoding="utf-8"))
        self.assertEqual(result["library"], "cudart64_12")
        self.assertGreater(len(result["exports"]), 50)
        self.assertEqual(result["exports"][0]["name"], "cudaGetLastError")

    def test_real_nvcuda(self):
        result = parse_module_def(NVCUDA.read_text(encoding="utf-8"))
        self.assertEqual(result["library"], "nvcuda")
        self.assertGreater(len(result["exports"]), 50)
        self.assertEqual(result["exports"][0]["name"], "cuInit")

    def test_alias_direction_and_decorated_symbols(self):
        result = parse_module_def(
            '\ufeffLiBrArY "Demo.dll" ; header\r\n'
            "  ; ignored @abc\n\n"
            "eXpOrTs\n"
            "  Bare\n"
            "  Public=_Impl@8 @41 nOnAmE ; comment\n"
            "  Value = ActualData DaTa\n"
            "  Cpp = ?Method@Class@@QEAAHXZ @ 7\n"
        )
        self.assertEqual(result, {
            "library": "Demo.dll",
            "exports": [
                {"name": "Bare", "internal": None, "ordinal": None,
                 "noname": False, "data": False},
                {"name": "Public", "internal": "_Impl@8", "ordinal": 41,
                 "noname": True, "data": False},
                {"name": "Value", "internal": "ActualData", "ordinal": None,
                 "noname": False, "data": True},
                {"name": "Cpp", "internal": "?Method@Class@@QEAAHXZ", "ordinal": 7,
                 "noname": False, "data": False},
            ],
        })

    def test_optional_library_and_section_boundaries(self):
        self.assertEqual(parse_module_def("; EXPORTS\nignored"), {"library": None, "exports": []})
        result = parse_module_def("ignored\nEXPORTS Data @2 NONAME DATA\nSECTIONS\n.other READ")
        self.assertEqual(result, {
            "library": None,
            "exports": [{"name": "Data", "internal": None, "ordinal": 2,
                         "noname": True, "data": True}],
        })

    def test_invalid_ordinals(self):
        for ordinal in ("@abc", "@0", "@-1", "@+2", "@1.5", "@0x10", "@", "@1 @2"):
            with self.subTest(ordinal=ordinal), self.assertRaisesRegex(ValueError, "ordinal"):
                parse_module_def(f"EXPORTS\nName {ordinal}")

    def test_missing_alias_target(self):
        with self.assertRaisesRegex(ValueError, "line 2"):
            parse_module_def("EXPORTS\nPublic= ; no target")

    def test_alias_noname_data_round_trip(self):
        source = "LIBRARY Demo\nEXPORTS\nExport=Internal @41 nOnAmE DaTa ; public alias\n"
        parsed = parse_module_def(source)
        self.assertEqual(parsed, {
            "library": "Demo",
            "exports": [{"name": "Export", "internal": "Internal", "ordinal": 41,
                         "noname": True, "data": True}],
        })
        entry = parsed["exports"][0]
        flags = " ".join(flag.upper() for flag in ("noname", "data") if entry[flag])
        rendered = (
            f"LIBRARY {parsed['library']}\nEXPORTS\n"
            f"{entry['name']} = {entry['internal']} @{entry['ordinal']} {flags}\n"
        )
        self.assertEqual(parse_module_def(rendered), parsed)
        self.assertEqual(check_def_append_only(source, rendered), [])

    def test_quoted_directive_names_preserve_following_exports(self):
        for name in ("DATA", "LIBRARY", "EXPORTS"):
            with self.subTest(name=name):
                old = f'LIBRARY Demo\nEXPORTS\n    "{name}"\nNext=Impl @7\n'
                parsed = parse_module_def(old)
                self.assertEqual(parsed["library"], "Demo")
                self.assertEqual([item["name"] for item in parsed["exports"]], [name, "Next"])
                errors = check_def_append_only(old, old.replace("Impl", "Other"))
                self.assertEqual(len(errors), 1)
                self.assertRegex(errors[0], r"index 1 .*Next.*internal.*Impl.*Other")


class AppendOnlyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = CUDART.read_text(encoding="utf-8")

    def test_append_to_cudart(self):
        candidate = self.source + "\n    cudaNewEntry=Impl @701 DATA\n"
        self.assertEqual(check_def_append_only(self.source, candidate), [])

    def test_reorder_cudart(self):
        lines = self.source.splitlines()
        names = [line.strip() for line in lines]
        first = names.index("cudaGetLastError")
        second = names.index("cudaPeekAtLastError")
        lines[first], lines[second] = lines[second], lines[first]
        errors = check_def_append_only(self.source, "\n".join(lines))
        self.assertEqual(len(errors), 2)
        self.assertRegex(errors[0], r"index 0 .*cudaGetLastError.*cudaPeekAtLastError")
        self.assertRegex(errors[1], r"index 1 .*cudaPeekAtLastError.*cudaGetLastError")

    def test_remove_cudart_export(self):
        candidate = self.source.replace("cudaPeekAtLastError", "", 1)
        errors = check_def_append_only(self.source, candidate)
        self.assertRegex(errors[0], r"index 1 .*cudaPeekAtLastError")
        self.assertIn("removed", errors[-1])

    def test_add_and_change_cudart_ordinal(self):
        # The checked-in file uses implicit ordinals. Give the first entry an
        # explicit ordinal in both copies to exercise a numeric change as well.
        old = self.source.replace("cudaGetLastError", "cudaGetLastError @17", 1)
        new = old.replace("@17", "@23", 1)
        for baseline in (self.source, old):
            with self.subTest(implicit=baseline == self.source):
                errors = check_def_append_only(baseline, new)
                self.assertEqual(len(errors), 1)
                self.assertRegex(errors[0], r"index 0 .*cudaGetLastError.*ordinal.*23")

    def test_change_target_flags_or_case(self):
        old = "EXPORTS\nKeep\nEntry=Target @3"
        for change in ("Entry=Other @3", "Entry=Target @3 NONAME",
                       "Entry=Target @3 DATA", "entry=Target @3"):
            with self.subTest(change=change):
                errors = check_def_append_only(old, "EXPORTS\nKeep\n" + change)
                self.assertEqual(len(errors), 1)
                self.assertRegex(errors[0], r"index 1 .*Entry")

    def test_change_add_or_remove_library(self):
        exports = "EXPORTS\nSame\n"
        old = "LIBRARY Demo\n" + exports
        for before, after in ((old, "LIBRARY demo\n" + exports), (old, exports), (exports, old)):
            with self.subTest(before=before, after=after):
                errors = check_def_append_only(before, after)
                self.assertEqual(len(errors), 1)
                self.assertIn("LIBRARY", errors[0])

    def test_formatting_is_ignored(self):
        old = "LIBRARY Demo\nEXPORTS\nEntry=Impl @7 NONAME DATA"
        new = "library Demo ; ABI\nexports\n Entry = Impl @7 noname data\n; end"
        self.assertEqual(check_def_append_only(old, new), [])

    def test_move_nvcuda_export_to_end_preserves_set_but_breaks_prefix(self):
        source = NVCUDA.read_text(encoding="utf-8")
        lines = source.splitlines()
        index = next(i for i, line in enumerate(lines) if line.partition(";")[0].strip() == "cuInit")
        lines.append(lines.pop(index))
        candidate = "\n".join(lines)
        before = parse_module_def(source)["exports"]
        after = parse_module_def(candidate)["exports"]
        self.assertCountEqual([item["name"] for item in before], [item["name"] for item in after])
        self.assertEqual(after, before[1:] + before[:1])
        errors = check_def_append_only(source, candidate)
        self.assertTrue(errors)
        self.assertRegex(errors[0], r"index 0 .*cuInit.*cuDriverGetVersion")


_PE = 0x80
_OPT = _PE + 24
_DIRECTORY = 0x220
_POINTERS = 0x420


def _pe_image(*, plus=False) -> bytearray:
    """Build a DLL with the directory in .edata and name pointers/strings in .rdata."""
    image = bytearray(0x600)
    image[:2] = b"MZ"
    struct.pack_into("<I", image, 0x3C, _PE)
    machine, magic, fixed = (0x8664, 0x20B, 112) if plus else (0x14C, 0x10B, 96)
    opt_size = fixed + 16 * 8
    image[_PE:_OPT] = struct.pack(
        "<4sHHIIIHH", b"PE\0\0", machine, 2, 0, 0, 0, opt_size, 0x2002
    )
    struct.pack_into("<H", image, _OPT, magic)
    if plus:
        struct.pack_into("<Q", image, _OPT + 24, 0x180000000)
    else:
        struct.pack_into("<I", image, _OPT + 28, 0x10000000)
    struct.pack_into("<II", image, _OPT + 32, 0x1000, 0x200)  # Section/file alignment
    struct.pack_into("<II", image, _OPT + 56, 0x3000, 0x200)
    struct.pack_into("<H", image, _OPT + 68, 3)
    struct.pack_into("<III", image, _OPT + fixed - 4, 16, 0x1020, 0x80)

    table = _OPT + opt_size
    for index, (name, va, raw) in enumerate(((b".edata", 0x1000, 0x200),
                                             (b".rdata", 0x2000, 0x400))):
        struct.pack_into("<8sIIII12xI", image, table + 40 * index,
                         name, 0x200, va, 0x200, raw, 0x40000040)

    struct.pack_into("<IIHHIIIIIII", image, _DIRECTORY,
                     0, 0, 0, 0, 0x1090, 1, 3, 3, 0x1060, 0x2020, 0x1070)
    struct.pack_into("<III", image, 0x260, 0x2000, 0x2004, 0x2008)
    struct.pack_into("<HHH", image, 0x270, 0, 1, 2)
    struct.pack_into("<12s", image, 0x290, b"demo.dll")
    struct.pack_into("<III", image, _POINTERS, 0x2060, 0x2070, 0x2080)
    struct.pack_into("<16s16s16s", image, 0x460, b"Alpha", b"Middle", b"Zulu")
    return image


class PeExportTests(unittest.TestCase):
    def test_pe32_cross_section_exports(self):
        self.assertEqual(extract_pe_export_names_from_bytes(bytes(_pe_image())),
                         ["Alpha", "Middle", "Zulu"])

    def test_pe32_plus_cross_section_exports(self):
        self.assertEqual(extract_pe_export_names_from_bytes(bytes(_pe_image(plus=True))),
                         ["Alpha", "Middle", "Zulu"])

    def test_sorted_utf8_and_repeated_pointers(self):
        image = _pe_image(plus=True)
        struct.pack_into("<16s", image, 0x480, "Z\u00e9ro".encode("utf-8"))
        struct.pack_into("<III", image, _POINTERS, 0x2080, 0x2060, 0x2080)
        self.assertEqual(extract_pe_export_names_from_bytes(bytes(image)),
                         ["Alpha", "Z\u00e9ro", "Z\u00e9ro"])

    def test_no_export_directory(self):
        image = _pe_image()
        struct.pack_into("<II", image, _OPT + 96, 0, 0)
        self.assertEqual(extract_pe_export_names_from_bytes(bytes(image)), [])

    def test_no_named_exports_ignores_missing_pointer_array(self):
        image = _pe_image()
        struct.pack_into("<I", image, _DIRECTORY + 24, 0)
        struct.pack_into("<I", image, _DIRECTORY + 32, 0)
        self.assertEqual(extract_pe_export_names_from_bytes(bytes(image)), [])

    def test_truncated_headers_sections_and_names(self):
        image = _pe_image()
        for length in (0, 63, _PE + 20, _OPT + 92, _OPT + 224 + 79, 0x482):
            with self.subTest(length=length), self.assertRaisesRegex(ValueError, "truncated"):
                extract_pe_export_names_from_bytes(bytes(image[:length]))

    def test_wrong_signatures_or_magic(self):
        for offset in (0, _PE, _OPT):
            image = _pe_image()
            image[offset] = 0
            with self.subTest(offset=offset), self.assertRaisesRegex(ValueError, "signature|magic"):
                extract_pe_export_names_from_bytes(bytes(image))

    def test_huge_number_of_names(self):
        image = _pe_image()
        struct.pack_into("<I", image, _DIRECTORY + 24, (1 << 32) - 1)
        with self.assertRaisesRegex(ValueError, "NumberOfNames"):
            extract_pe_export_names_from_bytes(bytes(image))

    def test_directory_array_and_string_rva_limits(self):
        for offset, invalid_rva in (
            (_OPT + 96, 0x0FFF),        # before first section
            (_OPT + 96, 0x11E0),        # directory extends past raw data
            (_DIRECTORY + 32, 0x21F8),  # only two of three pointers fit
            (_POINTERS, 0x2200),        # first byte after .rdata
            (_POINTERS + 8, 0x8000),
        ):
            image = _pe_image()
            struct.pack_into("<I", image, offset, invalid_rva)
            with self.subTest(rva=invalid_rva), self.assertRaisesRegex(ValueError, "RVA"):
                extract_pe_export_names_from_bytes(bytes(image))

    def test_virtual_tail_is_not_raw_data(self):
        image = _pe_image()
        struct.pack_into("<I", image, _OPT + 224 + 8, 0x500)
        struct.pack_into("<I", image, _POINTERS, 0x1260)  # would alias raw .rdata
        with self.assertRaisesRegex(ValueError, "RVA"):
            extract_pe_export_names_from_bytes(bytes(image))

    def test_no_terminator_in_same_raw_section(self):
        image = _pe_image()
        struct.pack_into("<I", image, _POINTERS, 0x11FC)
        image[0x3FC:0x400] = b"Last"
        with self.assertRaisesRegex(ValueError, "unterminated"):
            extract_pe_export_names_from_bytes(bytes(image))

    def test_overlapping_names_cannot_expand_unboundedly(self):
        image = _pe_image()
        # Four different offsets point into one long string in .rdata.
        struct.pack_into("<I", image, _DIRECTORY + 24, 4)
        struct.pack_into("<IIII", image, _POINTERS, 0x2060, 0x2061, 0x2062, 0x2063)
        image[0x460:-1] = b"x" * (len(image) - 1 - 0x460)
        with self.assertRaisesRegex(ValueError, "lengths"):
            extract_pe_export_names_from_bytes(bytes(image))

    def test_invalid_utf8_name(self):
        image = _pe_image()
        image[0x460] = 255
        with self.assertRaisesRegex(ValueError, "UTF-8"):
            extract_pe_export_names_from_bytes(bytes(image))

    def test_ten_million_names_in_one_kib_rejected_before_pointer_lookup(self):
        image = _pe_image()[:1024]
        # Keep only .edata. The name array is deliberately unmapped so that
        # the diagnostic distinguishes early count rejection from an RVA error.
        struct.pack_into("<H", image, _PE + 6, 1)
        struct.pack_into("<I", image, _DIRECTORY + 24, 10**7)
        self.assertEqual(len(image), 1024)
        with self.assertRaisesRegex(ValueError, "NumberOfNames 10000000 exceeds file size"):
            extract_pe_export_names_from_bytes(bytes(image))

    def test_zero_directory_count_ignores_unused_optional_header_bytes(self):
        for plus, fixed in ((False, 96), (True, 112)):
            with self.subTest(plus=plus):
                image = _pe_image(plus=plus)
                struct.pack_into("<I", image, _OPT + fixed - 4, 0)
                self.assertEqual(extract_pe_export_names_from_bytes(bytes(image)), [])

    def test_directory_count_must_fit_optional_header(self):
        for plus, fixed in ((False, 96), (True, 112)):
            with self.subTest(plus=plus):
                image = _pe_image(plus=plus)
                struct.pack_into("<I", image, _OPT + fixed - 4, 17)  # space for 16
                with self.assertRaisesRegex(ValueError, "NumberOfRvaAndSizes"):
                    extract_pe_export_names_from_bytes(bytes(image))


def _aliases():
    return {
        "cudart64_12.dll": ["Allocate", "Free", "Copy"],
        "cudart64_110.dll": ["Free", "Copy", "Allocate"],
        "cudart64_120.dll": ["Copy", "Allocate", "Free"],
        "cudart64_13.dll": ["Allocate", "Copy", "Free"],
    }


class AliasMatrixTests(unittest.TestCase):
    def test_four_matching_versions_default_reference(self):
        self.assertEqual(audit_versioned_alias_exports(_aliases()), {
            "ok": True, "reference_name": "cudart64_110.dll", "dll_count": 4,
            "mismatches": {}, "duplicate_names": {},
        })

    def test_one_missing_symbol(self):
        aliases = _aliases()
        aliases["cudart64_120.dll"].remove("Copy")
        self.assertEqual(audit_versioned_alias_exports(aliases), {
            "ok": False, "reference_name": "cudart64_110.dll", "dll_count": 4,
            "mismatches": {
                "cudart64_120.dll": {"missing_from_dll": ["Copy"], "extra_in_dll": []},
            },
            "duplicate_names": {},
        })

    def test_explicit_reference_and_strict_internal_exports(self):
        aliases = _aliases()
        aliases["cudart64_110.dll"] = ["Free", "copy", "__runtime"]
        report = audit_versioned_alias_exports(aliases, reference_name="cudart64_13.dll")
        self.assertEqual(report, {
            "ok": False, "reference_name": "cudart64_13.dll", "dll_count": 4,
            "mismatches": {
                "cudart64_110.dll": {
                    "missing_from_dll": ["Allocate", "Copy"],
                    "extra_in_dll": ["__runtime", "copy"],
                },
            },
            "duplicate_names": {},
        })

    def test_duplicate_names_in_reference_and_alias(self):
        aliases = _aliases()
        aliases["cudart64_110.dll"].extend(["Free", "Allocate", "Free"])
        aliases["cudart64_12.dll"].append("Copy")
        self.assertEqual(audit_versioned_alias_exports(aliases), {
            "ok": False, "reference_name": "cudart64_110.dll", "dll_count": 4,
            "mismatches": {},
            "duplicate_names": {
                "cudart64_110.dll": ["Allocate", "Free"],
                "cudart64_12.dll": ["Copy"],
            },
        })

    def test_empty_matrix(self):
        self.assertEqual(audit_versioned_alias_exports({}), {
            "ok": True, "reference_name": None, "dll_count": 0,
            "mismatches": {}, "duplicate_names": {},
        })

    def test_unknown_reference(self):
        with self.assertRaisesRegex(ValueError, "reference"):
            audit_versioned_alias_exports(_aliases(), reference_name="other.dll")

    def test_one_dll_with_many_repetitions_reports_each_duplicate_once(self):
        names = ["Zulu", "Alpha"] * 5000 + ["alpha", "__runtime"]
        report = audit_versioned_alias_exports({"demo.dll": names})
        self.assertIs(report["ok"], False)
        self.assertEqual(report["duplicate_names"], {"demo.dll": ["Alpha", "Zulu"]})
        self.assertEqual(report["mismatches"], {})
        self.assertEqual(report["dll_count"], 1)
        self.assertEqual(report["reference_name"], "demo.dll")


if __name__ == "__main__":
    unittest.main()

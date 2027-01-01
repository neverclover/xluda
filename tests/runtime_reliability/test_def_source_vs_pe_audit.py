"""CPU-only checks using in-memory PE images and the repository's .def files."""

from pathlib import Path
import struct
import unittest

from tools.def_source_vs_pe_audit import (
    audit_def_vs_binary,
    audit_pairs,
    parse_def_file_text,
    parse_pe_exports_from_bytes,
)


ROOT = Path(__file__).resolve().parents[2]
_PE = 0x80
_OPTIONAL = _PE + 24
_DIRECTORIES64 = _OPTIONAL + 112
_EDATA = 0x200
_RDATA = 0x400


def make_pe(*names: str, plus: bool = True) -> bytes:
    """Build a small DLL exporting data, with the name strings in a second section."""
    image = bytearray(0x600)
    image[:2] = b"MZ"
    struct.pack_into("<I", image, 0x3C, _PE)
    machine, magic, optional_size = (0x8664, 0x20B, 240) if plus else (0x14C, 0x10B, 224)
    struct.pack_into("<4sHHIIIHH", image, _PE, b"PE\0\0", machine, 2, 0, 0, 0,
                     optional_size, 0x2022 if plus else 0x2102)
    struct.pack_into("<H", image, _OPTIONAL, magic)
    if plus:
        struct.pack_into("<Q", image, _OPTIONAL + 24, 0x180000000)
    else:
        struct.pack_into("<II", image, _OPTIONAL + 24, 0x1000, 0x10000000)
    struct.pack_into("<II", image, _OPTIONAL + 32, 0x1000, 0x200)
    struct.pack_into("<II", image, _OPTIONAL + 56, 0x3000, 0x200)
    struct.pack_into("<H", image, _OPTIONAL + 68, 3)
    directories = _OPTIONAL + (112 if plus else 96)
    struct.pack_into("<III", image, directories - 4, 16, 0x1000, 0x200)

    table = _OPTIONAL + optional_size
    sections = ((b".edata", 0x1000, _EDATA), (b".rdata", 0x2000, _RDATA))
    for i, (name, rva, raw) in enumerate(sections):
        struct.pack_into("<8sIIII12xI", image, table + 40 * i,
                         name, 0x200, rva, 0x200, raw, 0x40000040)

    count = len(names)
    struct.pack_into("<IIHH7I", image, _EDATA, 0, 0, 0, 0, 0x1030, 1, count, count,
                     0x1040, 0x1080, 0x10C0)
    image[_EDATA + 0x30:_EDATA + 0x39] = b"demo.dll\0"
    cursor = 0
    for i, name in enumerate(sorted(names)):
        encoded = name.encode("ascii") + b"\0"
        if i >= 16 or cursor + len(encoded) > 0x100:
            raise ValueError("fixture exceeds reserved table space")
        struct.pack_into("<I", image, _EDATA + 0x40 + 4 * i, 0x2100 + 4 * i)
        struct.pack_into("<I", image, _EDATA + 0x80 + 4 * i, 0x2000 + cursor)
        struct.pack_into("<H", image, _EDATA + 0xC0 + 2 * i, i)
        image[_RDATA + cursor:_RDATA + cursor + len(encoded)] = encoded
        cursor += len(encoded)
    return bytes(image)


def replace_u32(image: bytes, offset: int, value: int) -> bytes:
    patched = bytearray(image)
    struct.pack_into("<I", patched, offset, value)
    return bytes(patched)


class DefFileTests(unittest.TestCase):
    def test_comments_quoted_library_and_duplicates(self):
        parsed = parse_def_file_text(
            '\ufeff  LiBrArY "Demo Module.dll" BASE=0x1000 ; title\r\n'
            "ignored\r\neXpOrTs\r\n ; comment\r\n\r\n"
            "  Zebra ; NONAME DATA @11\r\nAlpha;comment\r\nZebra\r\n"
        )
        self.assertEqual(parsed, {
            "library": "Demo Module.dll",
            "named_exports": ["Alpha", "Zebra"],
            "ordinal_only_exports": [],
            "noname_count": 0,
            "data_exports_count": 0,
            "malformed_lines": [],
        })

    def test_aliases_keep_left_side_with_or_without_spaces(self):
        parsed = parse_def_file_text(
            "LIBRARY demo.dll\nEXPORTS\nalias=real_fn @5\nalias2 = real2 @6 NONAME\n"
            "alias3 = _internal@8\nalias4= NONAME\n"
        )
        self.assertEqual(parsed["library"], "demo.dll")
        self.assertEqual(parsed["named_exports"], ["alias", "alias3", "alias4"])
        self.assertEqual(parsed["ordinal_only_exports"], [5, 6])
        self.assertEqual(parsed["noname_count"], 1)
        visible = parse_def_file_text("EXPORTS\nalias2 = real2 @6")
        self.assertEqual(visible["named_exports"], ["alias2"])

    def test_flags_and_explicit_ordinals(self):
        parsed = parse_def_file_text(
            "EXPORTS\nTable DATA\nHidden @11 nOnAmE data\nUnnamed NONAME\n"
            "Call@2\nCall @2\nAnother @10 PRIVATE"
        )
        self.assertIsNone(parsed["library"])
        self.assertEqual(parsed["named_exports"], ["Another", "Call", "Table"])
        self.assertEqual(parsed["ordinal_only_exports"], [2, 10, 11])
        self.assertEqual(parsed["noname_count"], 2)
        self.assertEqual(parsed["data_exports_count"], 2)

    def test_leave_and_reenter_exports(self):
        for header in ("sEcTiOnS", "IMPORT", "IMPORTS", "version 2.0", "STACKSIZE 8192"):
            with self.subTest(header=header):
                parsed = parse_def_file_text(
                    f"EXPORTS\nA\n{header}\n.rdata READ\n=ignore\nEXPORTS\nB\n"
                )
                self.assertEqual(parsed["named_exports"], ["A", "B"])
                self.assertEqual(parsed["malformed_lines"], [])

    def test_alias_ordinal_and_flags_disambiguate_directive_names(self):
        parsed = parse_def_file_text(
            "EXPORTS\nData @1 DATA\nCode = implementation\nName NONAME\nAfter\n"
            "DATA READ WRITE\nignore"
        )
        self.assertEqual(parsed["named_exports"], ["After", "Code", "Data"])
        self.assertEqual(parsed["ordinal_only_exports"], [1])
        self.assertEqual(parsed["data_exports_count"], 1)
        self.assertEqual(parsed["noname_count"], 1)

    def test_decorated_names_case_and_length_limits(self):
        names = ["?Query@@YAHXZ", "_Stub", "x", "X", "a" * 512, "!#$%&~"]
        parsed = parse_def_file_text("EXPORTS\n" + "\n".join(names))
        self.assertEqual(parsed["named_exports"], sorted(names))
        self.assertEqual(parsed["malformed_lines"], [])

    def test_malformed_lines_report_original_numbers_and_continue(self):
        parsed = parse_def_file_text(
            "; heading\nEXPORTS\n=missing\n\n@12 NONAME\nbad\x00name\n"
            "é\n" + "a" * 513 + "\nOK ; last\n"
        )
        self.assertEqual(parsed["malformed_lines"], [3, 5, 6, 7, 8])
        self.assertEqual(parsed["named_exports"], ["OK"])
        self.assertEqual(parsed["noname_count"], 0)


class PeExportTests(unittest.TestCase):
    def test_both_formats_map_directory_and_names_in_different_sections(self):
        for plus in (False, True):
            with self.subTest(plus=plus):
                image = make_pe("alpha", "?Fn@@YAXXZ", "_entry", "Alpha", plus=plus)
                self.assertEqual(parse_pe_exports_from_bytes(image),
                                 ["?Fn@@YAXXZ", "Alpha", "_entry", "alpha"])

    def test_no_directory_or_no_named_exports(self):
        self.assertEqual(parse_pe_exports_from_bytes(make_pe()), [])
        no_directories = replace_u32(make_pe("X"), _DIRECTORIES64 - 4, 0)
        self.assertEqual(parse_pe_exports_from_bytes(no_directories), [])
        absent = replace_u32(make_pe("X"), _DIRECTORIES64, 0)
        self.assertEqual(parse_pe_exports_from_bytes(absent), [])

    def test_bad_dos_header(self):
        for image in (b"", b"MZ", b"XX" + make_pe()[2:]):
            with self.assertRaises(ValueError):
                parse_pe_exports_from_bytes(image)

    def test_invalid_lfanew_or_pe_signature(self):
        for offset in (0x3C, 0xFFFFFFF0):
            with self.subTest(offset=offset), self.assertRaises(ValueError):
                parse_pe_exports_from_bytes(replace_u32(make_pe(), 0x3C, offset))
        with self.assertRaises(ValueError):
            parse_pe_exports_from_bytes(replace_u32(make_pe(), _PE, 0))

    def test_invalid_optional_header_fields(self):
        for offset, value in ((_OPTIONAL, 0), (_OPTIONAL + 60, 0xFFFF), (_DIRECTORIES64 - 4, 17)):
            with self.subTest(offset=offset), self.assertRaises(ValueError):
                parse_pe_exports_from_bytes(replace_u32(make_pe("X"), offset, value))

    def test_truncated_section_table(self):
        with self.assertRaises(ValueError):
            parse_pe_exports_from_bytes(make_pe()[:_OPTIONAL + 240 + 79])

    def test_bad_directory_rva(self):
        for rva in (0x1800, 0x11F0, 0xFFFFFFFE):
            with self.subTest(rva=rva), self.assertRaises(ValueError):
                parse_pe_exports_from_bytes(replace_u32(make_pe("A"), _DIRECTORIES64, rva))

    def test_excessive_name_count(self):
        with self.assertRaisesRegex(ValueError, "too many"):
            parse_pe_exports_from_bytes(replace_u32(make_pe("A"), _EDATA + 24, 200_001))

    def test_truncated_name_array_in_file_or_across_section_boundary(self):
        image = make_pe("AA", "BB")
        with self.assertRaises(ValueError):
            parse_pe_exports_from_bytes(image[:_EDATA + 0x80 + 7])
        # Both pointers would resolve if the reader crossed into the next raw section.
        split = replace_u32(image, _EDATA + 32, 0x11FC)
        split = replace_u32(split, _RDATA - 4, 0x2004)
        split = replace_u32(split, _RDATA, 0x2004)
        with self.assertRaises(ValueError):
            parse_pe_exports_from_bytes(split)

    def test_bad_string_rva_and_unterminated_string(self):
        image = make_pe("ABC")
        with self.assertRaises(ValueError):
            parse_pe_exports_from_bytes(replace_u32(image, _EDATA + 0x80, 0x2200))
        with self.assertRaises(ValueError):
            parse_pe_exports_from_bytes(image[:_RDATA + 3])

    def test_invalid_ascii_reports_short_format_error(self):
        image = bytearray(make_pe("ABC"))
        image[_RDATA] = 0xFF
        with self.assertRaisesRegex(ValueError, "^non-ASCII export name$"):
            parse_pe_exports_from_bytes(bytes(image))


class AuditTests(unittest.TestCase):
    def test_exact_match_excludes_ordinal_only_and_includes_data(self):
        result = audit_def_vs_binary(
            "LIBRARY demo\nEXPORTS\nB=actual @1\nA DATA\nA\nHidden @3 NONAME",
            make_pe("A", "B"),
        )
        self.assertEqual(result, {
            "library": "demo",
            "def_named_count": 2,
            "pe_named_count": 2,
            "in_def_missing_from_pe": [],
            "in_pe_not_declared_in_def": [],
            "ok_exact_match": True,
            "malformed_lines": [],
            "noname_count": 1,
        })

    def test_case_sensitive_name_difference(self):
        result = audit_def_vs_binary("EXPORTS\nFoo", make_pe("foo"))
        self.assertFalse(result["ok_exact_match"])
        self.assertEqual(result["in_def_missing_from_pe"], ["Foo"])
        self.assertEqual(result["in_pe_not_declared_in_def"], ["foo"])

    def test_differences_are_sorted_and_unique(self):
        result = audit_def_vs_binary("EXPORTS\nZ\nA\nZ\nCommon", make_pe("Y", "Common", "B", "Y"))
        self.assertEqual(result["in_def_missing_from_pe"], ["A", "Z"])
        self.assertEqual(result["in_pe_not_declared_in_def"], ["B", "Y"])
        self.assertEqual(result["pe_named_count"], 3)
        self.assertFalse(result["ok_exact_match"])

    def test_malformed_line_prevents_equal_sets_passing(self):
        result = audit_def_vs_binary("EXPORTS\nValid\n=invalid", make_pe("Valid"))
        self.assertFalse(result["ok_exact_match"])
        self.assertEqual(result["malformed_lines"], [3])

    def test_multiple_dll_versions_for_one_source(self):
        sources = {"cublas": "EXPORTS\nFoo"}
        images = {"v11": make_pe("Foo"), "v12": make_pe("Foo"), "v13": make_pe("Other")}
        pairs = [("cublas", label) for label in images]
        self.assertTrue(audit_pairs(sources, images, pairs[:2])["ok"])
        result = audit_pairs(sources, images, pairs)
        self.assertFalse(result["ok"])
        self.assertEqual(result["missing_keys"], [])
        self.assertEqual(sorted(result["per_pair"]), ["cublas->v11", "cublas->v12", "cublas->v13"])
        self.assertEqual(result["per_pair"]["cublas->v13"]["in_def_missing_from_pe"], ["Foo"])

    def test_missing_inputs_allow_remaining_pairs_to_run(self):
        result = audit_pairs(
            {"source": "EXPORTS\nA"}, {"ok.dll": make_pe("A")},
            [("absent", "bad.dll"), ("source", "bad.dll"), ("source", "ok.dll")],
        )
        self.assertFalse(result["ok"])
        self.assertEqual(result["missing_keys"], ["absent", "bad.dll"])
        self.assertEqual(list(result["per_pair"]), ["source->ok.dll"])
        self.assertTrue(result["per_pair"]["source->ok.dll"]["ok_exact_match"])


class RepositoryDefTests(unittest.TestCase):
    def test_cublas_and_cusparse_export_counts(self):
        for module, lower_bound in (("cublas", 100), ("cusparse", 200)):
            path = ROOT / "src" / module / f"{module}.def"
            with self.subTest(module=module):
                parsed = parse_def_file_text(path.read_text(encoding="utf-8-sig"))
                self.assertTrue(parsed["library"])
                self.assertGreater(len(parsed["named_exports"]), lower_bound)
                self.assertEqual(parsed["malformed_lines"], [])

    def test_every_repository_def_has_named_exports_and_no_malformed_lines(self):
        paths = sorted((ROOT / "src").rglob("*.def"))
        self.assertGreaterEqual(len(paths), 13)
        for path in paths:
            with self.subTest(path=path):
                parsed = parse_def_file_text(path.read_text(encoding="utf-8-sig"))
                self.assertGreater(len(parsed["named_exports"]), 0)
                self.assertEqual(parsed["malformed_lines"], [])


class BoundaryTests(unittest.TestCase):
    def test_repository_symbols_sampled_from_first_thirty_lines(self):
        paths = list((ROOT / "src").rglob("*.def"))
        self.assertGreaterEqual(len(paths), 10)
        for path in sorted(paths):
            with self.subTest(path=path):
                source = path.read_text(encoding="utf-8-sig")
                # Pick a plain identifier directly from the source, independently
                # of the parser's handling of aliases, flags and ordinals.
                lines = [s.partition(";")[0].strip() for s in source.splitlines()[:30]]
                start = [s.upper() for s in lines].index("EXPORTS") + 1
                sample = next((s for s in lines[start:] if s.isascii() and s.isidentifier()), None)
                self.assertIsNotNone(sample)
                self.assertIn(sample, parse_def_file_text(source)["named_exports"])

    def test_bad_ordinal_tokens_do_not_contribute_names_or_flags(self):
        source = (
            "EXPORTS\n\n@\nBad @ ; incomplete\nAlias = impl @oops NONAME DATA\n"
            " \t \nPartial @3x\nNegative @-1\n; @\nGood @7\n"
        )
        parsed = parse_def_file_text(source)
        self.assertEqual(parsed["malformed_lines"], [3, 4, 5, 7, 8])
        self.assertEqual(parsed["named_exports"], ["Good"])
        self.assertEqual(parsed["ordinal_only_exports"], [7])
        self.assertEqual(parsed["noname_count"], 0)
        self.assertEqual(parsed["data_exports_count"], 0)
        self.assertFalse(audit_def_vs_binary(source, make_pe("Good"))["ok_exact_match"])

    def test_bad_ordinal_on_directive_name_preserves_export_section(self):
        parsed = parse_def_file_text("EXPORTS\nData @\n\nNext\nCode @bad\nLast\n")
        self.assertEqual(parsed["malformed_lines"], [2, 5])
        self.assertEqual(parsed["named_exports"], ["Last", "Next"])

    def test_decorated_symbols_and_blank_lines_around_ordinal(self):
        source = "\r\nEXPORTS\r\n\t\r\n?Read@@YAXXZ\r\nPub = _impl@8 @19\r\n\r\n"
        parsed = parse_def_file_text(source)
        self.assertEqual(parsed["malformed_lines"], [])
        self.assertEqual(parsed["named_exports"], ["?Read@@YAXXZ", "Pub"])
        self.assertEqual(parsed["ordinal_only_exports"], [19])

    def test_separated_ordinal_needs_digits_on_the_same_line(self):
        source = (
            "EXPORTS\nCall @ 23\nMissing @\nNext @\t4 NONAME\n"
            "Alias = @ DATA\nOther = @12\nFinal @ DATA\n"
        )
        parsed = parse_def_file_text(source)
        self.assertEqual(parsed["malformed_lines"], [3, 5, 6, 7])
        self.assertEqual(parsed["named_exports"], ["Call"])
        self.assertEqual(parsed["ordinal_only_exports"], [4, 23])
        self.assertEqual(parsed["noname_count"], 1)
        self.assertEqual(parsed["data_exports_count"], 0)

    def test_missing_keys_are_exact_when_no_pair_can_run(self):
        result = audit_pairs(
            {"source": "EXPORTS\nA"}, {"image": make_pe("A")},
            [("missing", "image"), ("source", "absent.dll"), ("missing", "absent.dll"),
             ("source", "absent.dll"), ("same", "same")],
        )
        self.assertFalse(result["ok"])
        self.assertEqual(result["missing_keys"], ["absent.dll", "missing", "same"])
        self.assertEqual(result["per_pair"], {})

    def test_noname_data_counts_and_name_lookup(self):
        source = (
            "EXPORTS\nVisible = storage DATA\nHidden = slot @41 nOnAmE dAtA\n"
            "Implicit DATA NONAME\nOnlyOrdinal @4 NONAME\nPublicFn\n"
        )
        parsed = parse_def_file_text(source)
        self.assertEqual(parsed["named_exports"], ["PublicFn", "Visible"])
        self.assertEqual(parsed["ordinal_only_exports"], [4, 41])
        self.assertEqual(parsed["noname_count"], 3)
        self.assertEqual(parsed["data_exports_count"], 3)
        self.assertEqual(parsed["malformed_lines"], [])
        match = audit_def_vs_binary(source, make_pe("Visible", "PublicFn"))
        self.assertTrue(match["ok_exact_match"])
        self.assertEqual(match["noname_count"], 3)
        extra = audit_def_vs_binary(source, make_pe("Visible", "PublicFn", "Hidden"))
        self.assertFalse(extra["ok_exact_match"])
        self.assertEqual(extra["in_pe_not_declared_in_def"], ["Hidden"])

    def test_name_pointer_count_at_limit(self):
        count = 200_000
        image = bytearray(make_pe("A", "Z"))
        # Extend .rdata with a repeated pointer and a distinct last name, then
        # the corresponding ordinal indexes. The two original strings stay put.
        pointers = 0x2200
        image.extend(struct.pack("<I", 0x2000) * (count - 1) + struct.pack("<I", 0x2002))
        image.extend(bytes(2 * (count - 1)) + struct.pack("<H", 1))
        image.extend(bytes(-len(image) % 0x200))
        size = len(image) - _RDATA
        section = _OPTIONAL + 240 + 40
        struct.pack_into("<I", image, section + 8, size)
        struct.pack_into("<I", image, section + 16, size)
        struct.pack_into("<I", image, _OPTIONAL + 56, 0x2000 + size + (-size % 0x1000))
        struct.pack_into("<I", image, _EDATA + 24, count)
        struct.pack_into("<II", image, _EDATA + 32, pointers, pointers + 4 * count)
        names = parse_pe_exports_from_bytes(bytes(image))
        self.assertEqual(len(names), count)
        self.assertEqual(names.count("A"), count - 1)
        self.assertEqual(names[-1], "Z")


if __name__ == "__main__":
    unittest.main()

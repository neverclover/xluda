"""CPU-only tests for literal include discovery and NVRTC cache invalidation."""

import hashlib
import importlib.util
import io
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path


spec = importlib.util.spec_from_file_location(
    "_runtime_reliability_nvrtc_header_closure",
    Path(__file__).resolve().parents[2] / "tools/nvrtc_header_closure.py",
)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


def _temp_root() -> Path:
    base = None
    if sys.platform == "win32":
        base = Path(r"G:\xluda-esimd\tmp\W32C13_NVRTC_INC_CLOSURE")
        base.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(dir=base)).resolve()


class ParsingTests(unittest.TestCase):
    def test_comment_blanking_preserves_positions(self):
        text = "A/*x\r\ny*/B//z\r\nC/* open\nend"
        masked = mod.strip_comments_preserve_lines(text)
        self.assertEqual(masked, "A   \r\n   B   \r\nC       \n   ")
        self.assertEqual(len(masked), len(text))
        self.assertEqual(masked.count("\n"), 3)
        self.assertEqual(masked.count("\r\n"), 2)
        self.assertEqual(mod.strip_comments_preserve_lines("/**///"), "      ")
        self.assertEqual(mod.strip_comments_preserve_lines(""), "")
        self.assertEqual(mod.strip_comments_preserve_lines("x//a\\\r\nab\r\ny"), "x    \r\n  \r\ny")

    def test_escape_sequences_and_literals(self):
        literals = (
            r'''auto s = "say \"// /*literal*/\""; '''
            r"""char q = '\''; char d = '"'; char b = '\\';"""
        )
        self.assertEqual(mod.strip_comments_preserve_lines(literals + "//end"), literals + "     ")
        self.assertEqual(mod.strip_comments_preserve_lines(r'"a\\"/*x*/b'), r'"a\\"     b')
        self.assertEqual(mod.strip_comments_preserve_lines("'/' /*c*/ '/'"), "'/'       '/'")
        self.assertEqual(mod.strip_comments_preserve_lines('"a\\\r\n//b"'), '"a\\\r\n//b"')

    def test_digit_separators_do_not_hide_comments(self):
        text = "auto n = 1'000; /*\n#include <hidden>\n*/\n#include <ok>"
        self.assertEqual(mod.extract_includes(text, strict=True), [
            {"path": "ok", "kind": "angle", "line": 4},
        ])
        prefix = """auto c = u8'"'; auto x = 0xCA'FE;"""
        self.assertEqual(mod.strip_comments_preserve_lines(prefix + "//end"), prefix + "     ")

    def test_directive_boundaries_and_comments(self):
        source = (
            '\ufeff\t# include"first.h" // #include <wrong>\r\n'
            '/* #include "bad.h"\r\n'
            ' */ #/**/include /*space*/ <dir/sys.h> /*end*/\r\n'
            '#include_next "next.h"\n#includefoo <foo>\n'
            '#includes <another>\n#include(odd)\n'
            '#define STR "#include <x>"\n'
            'printf("#include <y>");\n'
            '"#include \\"fake.h\\""\n'
            '\t#include<vector>\n'
            '#include "space in path/a.cuh"\n'
        )
        expected = [
            {"path": "first.h", "kind": "quote", "line": 1},
            {"path": "dir/sys.h", "kind": "angle", "line": 3},
            {"path": "vector", "kind": "angle", "line": 11},
            {"path": "space in path/a.cuh", "kind": "quote", "line": 12},
        ]
        self.assertEqual(mod.extract_includes(source), expected)
        self.assertEqual(mod.extract_includes(source, strict=True), expected)
        self.assertEqual(mod.extract_includes("/*\n#include <hidden>\n*/"), [])
        self.assertEqual(mod.extract_includes("//#include \"hidden\"\n"), [])
        self.assertEqual(mod.extract_includes(""), [])

    def test_raw_string_spanning_physical_lines(self):
        text = 'auto s = u8R"tag(// /* " \n#include <fake>\n)tag";\n#include "real"'
        self.assertEqual(mod.strip_comments_preserve_lines(text), text)
        self.assertEqual(mod.extract_includes(text, strict=True), [
            {"path": "real", "kind": "quote", "line": 4},
        ])

    def test_continuations_preserve_first_line(self):
        text = (
            '# inc\\\nlude \\\r\n "sub/\\\r\na.h"\r\n'
            '// continued\\\r\n#include "ignored"\r\n'
            '#define STR \\\n#include <fake>\n'
            '#include \\\n<real>\n'
            '#include "last.h"'
        )
        self.assertEqual(mod.extract_includes(text, strict=True), [
            {"path": "sub/a.h", "kind": "quote", "line": 1},
            {"path": "real", "kind": "angle", "line": 9},
            {"path": "last.h", "kind": "quote", "line": 11},
        ])
        self.assertEqual(mod.extract_includes('#include "a"\r#include "b"')[1]["line"], 2)
        # The first join leaves a backslash before an empty physical line.
        self.assertEqual(mod.extract_includes("//" + "\\" * 2 + "\n\n#include <ok>"), [
            {"path": "ok", "kind": "angle", "line": 3},
        ])
        with self.assertRaisesRegex(ValueError, r"\bline 2\b"):
            mod.extract_includes('\n#include \\\r\nMACRO\n', strict=True)

    def test_strict_and_lenient_malformed_includes(self):
        for operand in ("FOO_MACRO", '"missing', "<missing", '""', "<>", "", '"a" junk'):
            with self.subTest(operand=operand):
                source = '/* start\r\n */\r\n# include ' + operand + '\r\n#include <ok>'
                self.assertEqual(mod.extract_includes(source, strict=False), [
                    {"path": "ok", "kind": "angle", "line": 4},
                ])
                with self.assertRaisesRegex(ValueError, r"\bline 3\b"):
                    mod.extract_includes(source, strict=True)
        with self.assertRaisesRegex(ValueError, r"\bline 1\b"):
            mod.extract_includes("#include", strict=True)


class GraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = _temp_root()
        cls.addClassCleanup(shutil.rmtree, cls.root, ignore_errors=True)
        cls.src = cls.root / "units"
        cls.inc = cls.root / "inc"
        cls.alt = cls.root / "other"
        cls.entry = cls.src / "main.cu"
        cls.dirs = (cls.inc, cls.alt)
        bom = bytes([0xEF, 0xBB, 0xBF])
        cls.contents = {
            "units/main.cu": bom + (
                b'#include "common.h"\r\n#include <common.h>\r\n#include <vector>\r\n'
                b'#include "sub/inside.cuh"\r\n#include "common.h"\r\n'
                b'#include "sub/../common.h"\r\n'
            ),
            "units/common.h": b'#include "shared.cuh"\n',
            "units/shared.cuh": b"// shared\n",
            "units/sub/inside.cuh": b'#include "../shared.cuh"\n#include "private.h"\n',
            "units/sub/private.h": b"// inner\n",
            "units/private.h": b"// outer\n",
            "inc/common.h": b"#include <vector>\n",
            "inc/vector": b"#pragma once\n",
            "other/common.h": b"// fallback\n",
            "shadow.cu": (
                b'#include "units/common.h"\n#include "inc/common.h"\n#include <common.h>\n'
            ),
            "cycles/a.h": (
                b'#include "a.h"\n#include "a.h"\n#include "b.h"\n'
                b'#include "../units/shared.cuh"\n'
            ),
            "cycles/b.h": b'#include "a.h"\n',
            "missing/z.cu": bom + (
                b'#include <stdint.h>\r\n#include "a.h"\r\n'
                b'#include \\\r\n "absent.h"\r\n#include <stdint.h>\r\n'
            ),
            "missing/a.h": b"/*" + bytes([0x80]) + b'\n*/\n#include "nested.cuh"\n',
            "bad.cu": b'#include "macro.h"\n',
            "macro.h": b"// before\n#include FOO_MACRO\n",
        }
        for name, data in cls.contents.items():
            path = cls.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

    def test_quote_and_angle_search_order(self):
        find = mod.resolve_include
        self.assertEqual(find("common.h", "quote", self.entry, self.dirs), self.src / "common.h")
        self.assertEqual(find("common.h", "angle", self.entry, self.dirs), self.inc / "common.h")
        self.assertEqual(
            find("common.h", "angle", self.entry, self.dirs[::-1]), self.alt / "common.h"
        )
        self.assertEqual(find("vector", "quote", self.entry, self.dirs), self.inc / "vector")
        self.assertIsNone(find("common.h", "angle", self.entry, ()))
        self.assertIsNone(find("private.h", "angle", self.entry, self.dirs))
        self.assertIsNone(find("unknown.h", "quote", self.entry, self.dirs))
        self.assertIsNone(find("sub", "quote", self.entry, self.dirs))
        nested = self.src / "sub/inside.cuh"
        self.assertEqual(find("private.h", "quote", nested, ()), self.src / "sub/private.h")
        self.assertEqual(find("../shared.cuh", "quote", nested, ()), self.src / "shared.cuh")
        self.assertEqual(find(str(self.entry), "angle", nested, ()), self.entry)
        with self.assertRaises(ValueError):
            find("common.h", "system", self.entry, self.dirs)

    def test_dependency_postorder_and_unique_files(self):
        expected = [str(self.root / name) for name in (
            "units/shared.cuh", "units/common.h", "inc/vector", "inc/common.h",
            "units/sub/private.h", "units/sub/inside.cuh", "units/main.cu",
        )]
        result = mod.compute_header_closure(self.entry, self.dirs, strict=True, max_files=7)
        self.assertEqual(result["entry"], str(self.entry))
        self.assertEqual(result["order"], expected)
        self.assertEqual(result["files"], sorted(expected))
        self.assertEqual(result["file_count"], 7)
        self.assertEqual(result["cycle_edges"], [])
        self.assertEqual(result["missing"], [])
        self.assertEqual(result, mod.compute_header_closure(str(self.entry), self.dirs))

    def test_mutual_cycle_and_self_include(self):
        a = str(self.root / "cycles/a.h")
        b = str(self.root / "cycles/b.h")
        shared = str(self.src / "shared.cuh")
        result = mod.compute_header_closure(a, strict=True, max_files=3)
        self.assertEqual(result["cycle_edges"], [[a, a], [b, a]])
        self.assertEqual(result["order"], [b, shared, a])
        self.assertEqual(result["files"], sorted([a, b, shared]))
        self.assertEqual(result["file_count"], 3)
        self.assertEqual(result["missing"], [])
        fp = mod.compute_header_fingerprint(a)
        self.assertIs(fp["has_cycles"], True)
        self.assertIs(fp["has_missing"], False)
        self.assertEqual(fp["closure"], result)

    def test_sorted_missing_sites_and_canonical_raw_hash(self):
        z = str(self.root / "missing/z.cu")
        a = str(self.root / "missing/a.h")
        sites = [
            {"included_by": a, "line": 3, "name": "nested.cuh", "kind": "quote"},
            {"included_by": z, "line": 1, "name": "stdint.h", "kind": "angle"},
            {"included_by": z, "line": 3, "name": "absent.h", "kind": "quote"},
            {"included_by": z, "line": 5, "name": "stdint.h", "kind": "angle"},
        ]
        fp = mod.compute_header_fingerprint(z, strict=True)
        self.assertEqual(fp["closure"]["missing"], sites)
        self.assertEqual(fp["closure"]["order"], [a, z])
        self.assertEqual(fp["file_count"], 2)
        self.assertIs(fp["has_missing"], True)
        self.assertEqual(fp["missing_count"], 4)
        self.assertIs(fp["has_cycles"], False)
        payload = {
            "entry": z,
            "files": {
                z: hashlib.sha256(self.contents["missing/z.cu"]).hexdigest(),
                a: hashlib.sha256(self.contents["missing/a.h"]).hexdigest(),
            },
            "targets": {z: [a], a: []},
            "missing": sites,
            "missing_count": 4,
            "has_missing": True,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        self.assertEqual(fp["sha256"], hashlib.sha256(encoded).hexdigest())
        self.assertEqual(fp, mod.compute_header_fingerprint(z))

    def test_search_precedence_with_unchanged_file_set(self):
        entry = self.root / "shadow.cu"
        first = mod.compute_header_fingerprint(entry, (self.src, self.inc))
        second = mod.compute_header_fingerprint(entry, (self.inc, self.src))
        self.assertEqual(first["file_count"], 5)
        self.assertEqual(first["closure"], second["closure"])
        self.assertNotEqual(first["sha256"], second["sha256"])

    def test_file_limit_and_entry_validation(self):
        with self.assertRaisesRegex(RuntimeError, "max_files=6"):
            mod.compute_header_closure(self.entry, self.dirs, max_files=6)
        with self.assertRaisesRegex(RuntimeError, "max_files=0"):
            mod.compute_header_closure(self.inc / "vector", max_files=0)
        with self.assertRaises(FileNotFoundError):
            mod.compute_header_closure(self.root / "not-found.cu")
        with self.assertRaises(FileNotFoundError):
            mod.compute_header_closure(self.src)
        with self.assertRaises(FileNotFoundError):
            mod.compute_header_fingerprint(self.root / "not-found.cu")

    def test_strict_failure_in_nested_header(self):
        entry = self.root / "bad.cu"
        result = mod.compute_header_closure(entry)
        self.assertEqual(result["file_count"], 2)
        self.assertEqual(result["missing"], [])
        with self.assertRaisesRegex(ValueError, r"macro\.h.*line 2\b"):
            mod.compute_header_closure(entry, strict=True)
        with self.assertRaisesRegex(ValueError, r"macro\.h.*line 2\b"):
            mod.compute_header_fingerprint(entry, strict=True)

    def test_cli_json_and_strict_error(self):
        args = [str(self.entry), "-I", str(self.inc), "-I", str(self.alt)]
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(mod.main(args), 0)
        self.assertEqual(
            json.loads(output.getvalue()), mod.compute_header_fingerprint(self.entry, self.dirs)
        )
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(mod.main(args + ["--closure-only"]), 0)
        self.assertEqual(
            json.loads(output.getvalue()), mod.compute_header_closure(self.entry, self.dirs)
        )
        errors = io.StringIO()
        with redirect_stderr(errors), self.assertRaises(SystemExit) as caught:
            mod.main(["--strict", str(self.root / "bad.cu")])
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("macro.h", errors.getvalue())
        self.assertIn("line 2", errors.getvalue())


class FingerprintMutationTests(unittest.TestCase):
    def setUp(self):
        self.root = _temp_root()
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.entry = self.root / "main.cu"

    def test_only_grandchild_changes(self):
        self.entry.write_bytes(b'#include "a.h"\n')
        (self.root / "a.h").write_bytes(b'#include "b.h"\n')
        leaf = self.root / "b.h"
        leaf.write_bytes(b"#define LIMIT 4\n")
        first = mod.compute_header_fingerprint(self.entry)
        self.assertEqual(first["file_count"], 3)
        self.assertEqual(first["closure"]["order"][0], str(leaf))
        self.assertEqual(first, mod.compute_header_fingerprint(self.entry))
        leaf.write_bytes(b"#define LIMIT 5\n")
        second = mod.compute_header_fingerprint(self.entry)
        self.assertEqual(second["closure"], first["closure"])
        self.assertNotEqual(second["sha256"], first["sha256"])

    def test_entry_comment_and_newline_bytes(self):
        self.entry.write_bytes(b"int x; // note a\n")
        first = mod.compute_header_fingerprint(self.entry)
        self.assertEqual(first["file_count"], 1)
        self.assertEqual(first["closure"]["order"], [str(self.entry)])
        self.entry.write_bytes(b"int x; // note b\n")
        second = mod.compute_header_fingerprint(self.entry)
        self.assertNotEqual(first["sha256"], second["sha256"])
        self.entry.write_bytes(b"int x; // note b\r\n")
        third = mod.compute_header_fingerprint(self.entry)
        self.assertNotEqual(second["sha256"], third["sha256"])
        self.assertEqual(first["closure"], third["closure"])

    def test_missing_header_becomes_available(self):
        self.entry.write_bytes(b'#include "generated.cuh"\n')
        before = mod.compute_header_fingerprint(self.entry, strict=True)
        self.assertIs(before["has_missing"], True)
        self.assertEqual(before["missing_count"], 1)
        self.assertEqual(before["file_count"], 1)
        generated = self.root / "generated.cuh"
        generated.write_bytes(b"")
        after = mod.compute_header_fingerprint(self.entry, strict=True)
        self.assertIs(after["has_missing"], False)
        self.assertEqual(after["missing_count"], 0)
        self.assertEqual(after["file_count"], 2)
        self.assertEqual(after["closure"]["order"], [str(generated), str(self.entry)])
        self.assertNotEqual(before["sha256"], after["sha256"])


class ClosureBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = _temp_root()
        cls.addClassCleanup(shutil.rmtree, cls.root, ignore_errors=True)
        headers = {
            "entry.cu": b'#include "A/a.h"\n',
            "A/a.h": b'#include "B/b.h"\n#include "B/C/D/d.cuh"\n',
            "A/B/b.h": b'#include "C/c.h"\n',
            "A/B/C/c.h": b'#include "D/d.cuh"\n',
            "A/B/C/D/d.cuh": b"#pragma once\n",
            "ring/a.h": b'#include "./a.h"\n#include "b.h"\n',
            "ring/b.h": b'#include "c.h"\n',
            "ring/c.h": b'#include "../ring/a.h"\n',
        }
        for name, content in headers.items():
            path = cls.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)

    def test_four_directory_quote_postorder(self):
        a, b, c, d = (str(self.root / name) for name in (
            "A/a.h", "A/B/b.h", "A/B/C/c.h", "A/B/C/D/d.cuh",
        ))
        graph = mod.compute_header_closure(a, strict=True)
        self.assertEqual(graph["order"], [d, c, b, a])
        self.assertEqual(graph["files"], sorted([a, b, c, d]))
        self.assertEqual(graph["file_count"], 4)
        self.assertEqual(graph["missing"], [])
        self.assertEqual(graph["cycle_edges"], [])
        index = {path: i for i, path in enumerate(graph["order"])}
        for parent, child in ((a, b), (b, c), (c, d), (a, d)):
            with self.subTest(parent=parent, child=child):
                self.assertLess(index[child], index[parent])

    def test_self_include_and_three_node_cycle(self):
        a, b, c = (str(self.root / "ring" / name) for name in ("a.h", "b.h", "c.h"))
        graph = mod.compute_header_closure(a, strict=True, max_files=3)
        self.assertEqual(graph["cycle_edges"], [[a, a], [c, a]])
        self.assertEqual(graph["order"], [c, b, a])
        self.assertEqual(graph["file_count"], 3)
        self.assertEqual(graph["missing"], [])

    def test_three_file_limit_on_five_file_closure(self):
        entry = self.root / "entry.cu"
        graph = mod.compute_header_closure(entry, max_files=5)
        self.assertEqual(graph["file_count"], 5)
        self.assertEqual(graph["order"][-1], str(entry))
        with self.assertRaisesRegex(RuntimeError, r"max_files=3\b.*c\.h\b"):
            mod.compute_header_closure(entry, max_files=3)

    def test_macro_line_after_multiline_include_comment(self):
        source = (
            '#include /* available\r\n             by default */ "config.h"\r\n'
            '#include HEADER_MACRO\r\n'
            '#include <later.h>\r\n'
        )
        self.assertEqual(mod.extract_includes(source, strict=False), [
            {"path": "config.h", "kind": "quote", "line": 1},
            {"path": "later.h", "kind": "angle", "line": 4},
        ])
        with self.assertRaisesRegex(ValueError, r"\bline 3\b"):
            mod.extract_includes(source, strict=True)
        self.assertEqual(mod.strip_comments_preserve_lines(source).count("\r\n"), 4)
        combined = (
            "/* prefix\n */ #include \\\n"
            '/* operand\n */ "first.h"\n'
            '#include HEADER_MACRO\n'
        )
        self.assertEqual(mod.extract_includes(combined, strict=False), [
            {"path": "first.h", "kind": "quote", "line": 2},
        ])
        with self.assertRaisesRegex(ValueError, r"\bline 5\b"):
            mod.extract_includes(combined, strict=True)

    def test_repository_compute_cap_header(self):
        header = (Path(__file__).resolve().parents[2] / "include/cuda_a770/compute_cap.h").resolve()
        self.assertLess(header.stat().st_size, 2 * 1024 * 1024)
        graph = mod.compute_header_closure(header, strict=True)
        self.assertGreaterEqual(graph["file_count"], 1)
        self.assertEqual(graph["order"], [str(header)])
        self.assertEqual(graph["cycle_edges"], [])
        self.assertEqual(graph["missing"], [
            {"included_by": str(header), "line": line, "name": name, "kind": "angle"}
            for line, name in ((7, "windows.h"), (10, "cctype"), (11, "string"), (12, "utility"))
        ])


if __name__ == "__main__":
    unittest.main()

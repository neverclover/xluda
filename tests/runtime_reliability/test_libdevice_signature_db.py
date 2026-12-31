"""Offline ABI checks for the NVRTC libdevice signature database."""

import importlib.util
from pathlib import Path
import re
import sys
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "tools/libdevice_sig_db.py"
spec = importlib.util.spec_from_file_location("_runtime_reliability_libdevice_sig_db", TARGET)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


class LibdeviceSignatureDBTests(unittest.TestCase):
    def test_database_schema_and_representative_signatures(self):
        report = mod.validate_db()
        self.assertTrue(report["ok"])
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["count"], len(mod.BUILTIN_SIGNATURES))
        self.assertGreaterEqual(report["count"], 25)
        cases = {
            "__nv_sin": ("f64", ["f64"]),
            "__nv_sinf": ("f32", ["f32"]),
            "__nv_expf": ("f32", ["f32"]),
            "__nv_powf": ("f32", ["f32", "f32"]),
            "__nv_fmaf": ("f32", ["f32", "f32", "f32"]),
            "__nv_ldexp": ("f64", ["f64", "s32"]),
            "__nv_norm4df": ("f32", ["f32"] * 4),
            "__nv_popcll": ("s32", ["u64"]),
            "__nv_vadd2": ("s32", ["s32", "s32"]),
        }
        for name, (ret, args) in cases.items():
            with self.subTest(name=name):
                entry = mod.BUILTIN_SIGNATURES[name]
                self.assertEqual(set(entry), {"ret", "args", "arity", "note"})
                self.assertEqual(entry["ret"], ret)
                self.assertEqual(entry["args"], args)
                self.assertEqual(entry["arity"], len(args))
                self.assertTrue(entry["note"].strip())

    def test_all_signatures_match_embedded_libdevice_declarations(self):
        header = (ROOT / "src/nvrtc/clang_cuda_headers_embed.h").read_text(encoding="utf-8")
        # A raw string fragment can start mid-line, e.g. at __nv_log10.
        prototypes = {
            match[1]: match[0]
            for match in re.finditer(r"__DEVICE__ [\w ]+ (__nv_\w+)\([^()]*\);", header)
        }
        for name in mod.BUILTIN_SIGNATURES:
            with self.subTest(name=name):
                self.assertIn(name, prototypes)
                result = mod.check_decl_matches_db(prototypes[name])
                self.assertTrue(result["matches"], result)

    def test_validation_reports_bad_symbol_types_and_arity(self):
        malformed = {"ret": "ptr", "args": ["f32", "void"], "arity": 1, "note": "bad"}
        with patch.dict(mod.BUILTIN_SIGNATURES, {"bad_name": malformed}, clear=True):
            report = mod.validate_db()
        self.assertFalse(report["ok"])
        self.assertEqual(report["count"], 1)
        self.assertEqual(len(report["errors"]), 4)
        for field in ("symbol", "ret", "args[1]", "arity"):
            self.assertIn(field, "\n".join(report["errors"]))

    def test_lookup_returns_independent_nested_copy(self):
        result = mod.lookup_signature("__nv_sinf")
        result["args"][0] = "f64"
        result["ret"] = "f64"
        again = mod.lookup_signature("__nv_sinf")
        self.assertEqual(again["args"], ["f32"])
        self.assertEqual(again["ret"], "f32")
        self.assertEqual(mod.BUILTIN_SIGNATURES["__nv_sinf"]["args"], ["f32"])
        self.assertIsNone(mod.lookup_signature("__nv_missing"))

    def test_type_normalization(self):
        cases = {
            "float": "f32",
            " float ": "f32",
            "f32": "f32",
            "double": "f64",
            "__half": "f16",
            "nv_bfloat16": "bf16",
            "int": "s32",
            "unsigned": "u32",
            "unsigned int": "u32",
            "long long": "s64",
            "unsigned long long": "u64",
            "  UNSIGNED\t long   long ": "u64",
            "int64_t": "s64",
            "uint64_t": "u64",
            "const float *": "ptr",
            "volatile const double": "f64",
            "  Custom  TYPE ": "custom type",
        }
        for spelling, expected in cases.items():
            with self.subTest(spelling=spelling):
                self.assertEqual(mod.normalize_ctype(spelling), expected)
        with self.assertRaises(TypeError):
            mod.normalize_ctype(32)

    def test_match_call_exact_and_unknown(self):
        exact = mod.match_call("__nv_fmaf", ("float", " f32 ", "FLOAT"))
        self.assertTrue(exact["ok"])
        self.assertEqual(exact["reason"], "exact_signature_match")
        self.assertEqual(exact["ret"], "f32")
        self.assertEqual(exact["arity"], 3)
        self.assertEqual(mod.match_call("__nv_popcll", ["uint64_t"])["ret"], "s32")
        unknown = mod.match_call("__nv_missing", ["double"])
        self.assertFalse(unknown["ok"])
        self.assertEqual(unknown["reason"], "unknown_libdevice_symbol")

    def test_match_call_wrong_arity(self):
        result = mod.match_call("__nv_powf", ["float"])
        self.assertFalse(result["ok"])
        self.assertEqual(result["reason"], "arity_mismatch")
        self.assertEqual(result["expected_arity"], 2)
        self.assertEqual(result["got_arity"], 1)

    def test_match_call_collects_all_precision_mismatches(self):
        for args, positions, normalized in (
            (["double", "float"], [0], ["f64", "f32"]),
            (["double", "double"], [0, 1], ["f64", "f64"]),
            (["f32", " Weird_Type "], [1], ["f32", "weird_type"]),
        ):
            with self.subTest(args=args):
                result = mod.match_call("__nv_powf", args)
                self.assertFalse(result["ok"])
                self.assertEqual(result["reason"], "arg_type_mismatch")
                self.assertEqual(result["mismatched_positions"], positions)
                self.assertEqual(result["expected_args"], ["f32", "f32"])
                self.assertEqual(result["got_args"], normalized)
        wrong_sin = mod.match_call("__nv_sin", ["float"])
        self.assertFalse(wrong_sin["ok"])
        self.assertEqual(wrong_sin["expected_args"], ["f64"])
        self.assertEqual(wrong_sin["got_args"], ["f32"])

    def test_parse_named_and_anonymous_parameters(self):
        sin = mod.parse_prototype_decl('extern "C" __device__ double __nv_test_sin(double x);')
        self.assertEqual(sin["name"], "__nv_test_sin")
        self.assertEqual(sin["ret"], "f64")
        self.assertEqual(sin["arg_types"], ["f64"])
        self.assertFalse(sin["is_variadic"])
        fma = mod.parse_prototype_decl("__device__ float __nv_test_fmaf(float a, float b, float c)")
        self.assertEqual(fma["ret"], "f32")
        self.assertEqual(fma["arg_types"], ["f32", "f32", "f32"])
        anon = mod.parse_prototype_decl("int __nv_test_anon(double, float)")
        self.assertEqual(anon["ret"], "s32")
        self.assertEqual(anon["arg_types"], ["f64", "f32"])

    def test_parse_multiword_types_and_pointers(self):
        wide = mod.parse_prototype_decl(
            "static inline unsigned long long wide(unsigned long long n, "
            "unsigned long long, unsigned int, volatile double x)"
        )
        self.assertEqual(wide["ret"], "u64")
        self.assertEqual(wide["arg_types"], ["u64", "u64", "u32", "f64"])
        ptr = mod.parse_prototype_decl("const float * __nv_test_ptr(const float * src, int n)")
        self.assertEqual(ptr["ret"], "ptr")
        self.assertEqual(ptr["arg_types"], ["ptr", "s32"])
        nested = mod.parse_prototype_decl(
            'void f(const float * ptr, void (*cb)(int, float), const char *s = "a,b")'
        )
        self.assertEqual(nested["arg_types"], ["ptr", "ptr", "ptr"])

    def test_parse_void_empty_and_variadic_parameters(self):
        for decl in ("void f_void(void)", "void f_void()"):
            parsed = mod.parse_prototype_decl(decl)
            self.assertEqual(parsed["arg_types"], [])
            self.assertEqual(parsed["ret"], "void")
            self.assertFalse(parsed["is_variadic"])
        variadic = mod.parse_prototype_decl("int f_var(double x, ...);")
        self.assertTrue(variadic["is_variadic"])
        self.assertEqual(variadic["arg_types"], ["f64"])

    def test_type_keywords_cannot_be_parameter_names(self):
        parsed = mod.parse_prototype_decl("int f(unsigned long, signed short, signed long long)")
        self.assertEqual(parsed["arg_types"], ["unsigned long", "s16", "s64"])
        result = mod.check_decl_matches_db("int __nv_popc(unsigned long)")
        self.assertFalse(result["matches"])
        self.assertEqual(result["mismatches"], ["arg[0]_type"])

    def test_parse_malformed_input(self):
        for decl in (
            "not a prototype",
            "double (double)",
            "const double (float)",
            "unsigned long long (int)",
            "float f(float",
            "float f(float))",
            "float f(float,)",
            "int f(..., int n)",
        ):
            with self.subTest(decl=decl), self.assertRaises(ValueError):
                mod.parse_prototype_decl(decl)
        with self.assertRaises(TypeError):
            mod.parse_prototype_decl(None)
        with self.assertRaises(TypeError):
            mod.match_call("__nv_sin", "double")
        with self.assertRaises(TypeError):
            mod.match_call("__nv_sin", [None])

    def test_check_decl_exact_and_unknown(self):
        result = mod.check_decl_matches_db('extern "C" __device__ double __nv_sin(double x);')
        self.assertEqual(result["name"], "__nv_sin")
        self.assertTrue(result["in_db"])
        self.assertTrue(result["matches"])
        self.assertEqual(result["mismatches"], [])
        unknown = mod.check_decl_matches_db("float __nv_missing(float)")
        self.assertFalse(unknown["in_db"])
        self.assertFalse(unknown["matches"])

    def test_check_decl_reports_ordered_differences(self):
        cases = {
            "float __nv_sin(double x)": ["ret_type"],
            "float __nv_powf(float x, double y)": ["arg[1]_type"],
            "float __nv_powf(float x)": ["arity"],
            "double __nv_sin(double x, ...)": ["arity"],
            "float __nv_ldexp(int n, double x)": ["ret_type", "arg[0]_type", "arg[1]_type"],
        }
        for decl, differences in cases.items():
            with self.subTest(decl=decl):
                result = mod.check_decl_matches_db(decl)
                self.assertTrue(result["in_db"])
                self.assertFalse(result["matches"])
                self.assertEqual(result["mismatches"], differences)

    def test_check_decl_uses_supplied_database(self):
        custom = {"example": {"ret": "u64", "args": ["ptr", "s32"]}}
        result = mod.check_decl_matches_db("uint64_t example(float *p, int n)", custom)
        self.assertTrue(result["in_db"])
        self.assertTrue(result["matches"])
        self.assertFalse(mod.check_decl_matches_db("double __nv_sin(double)", custom)["in_db"])

    def test_malformed_custom_signature_cannot_match_empty_parameters(self):
        with self.assertRaises(TypeError):
            mod.check_decl_matches_db("void f(void)", {"f": {"ret": "void", "args": ""}})
        with self.assertRaises(KeyError):
            mod.check_decl_matches_db("void f(void)", {"f": {"ret": "void"}})

    def test_every_signature_arity_and_argument_positions(self):
        for name, entry in mod.BUILTIN_SIGNATURES.items():
            with self.subTest(name=name):
                args = entry["args"]
                self.assertEqual(entry["arity"], len(args))
                self.assertTrue(mod.match_call(name, args)["ok"])
                extra = mod.match_call(name, args + ["int"])
                self.assertEqual(extra["reason"], "arity_mismatch")
                self.assertEqual(extra["expected_arity"], len(args))
                self.assertEqual(extra["got_arity"], len(args) + 1)
                for i in range(len(args)):
                    changed = args.copy()
                    changed[i] = "const float *"
                    result = mod.match_call(name, changed)
                    self.assertEqual(result["mismatched_positions"], [i])

    def test_multiline_and_repeated_whitespace_in_parameters(self):
        compact = "float __nv_fmaf(float a, float b, float c)"
        spaced = """
            extern "C"   __device__   float   __nv_fmaf (
                const  float   a,
                float \t b  ,
                volatile   float
                    c
            ) ;
        """
        self.assertEqual(mod.parse_prototype_decl(spaced), mod.parse_prototype_decl(compact))
        self.assertTrue(mod.check_decl_matches_db(spaced)["matches"])
        many = ",\n  ".join(f"unsigned  long\tlong  x{i}" for i in range(512))
        parsed = mod.parse_prototype_decl(f"void batch(\n  {many}\n)")
        self.assertEqual(parsed["arg_types"], ["u64"] * 512)

    def test_array_parameters_decay_to_pointers(self):
        decl = "void consume(const float data[N], double[4], int flags[], float m [2][3], int n)"
        parsed = mod.parse_prototype_decl(decl)
        self.assertEqual(parsed["arg_types"], ["ptr", "ptr", "ptr", "ptr", "s32"])
        pointers = "void consume(const float *data, double *, int *flags, float (*m)[3], int n)"
        self.assertEqual(parsed, mod.parse_prototype_decl(pointers))
        db = {"consume": {"ret": "void", "args": ["ptr"] * 4 + ["s32"]}}
        self.assertTrue(mod.check_decl_matches_db(decl, db)["matches"])
        arrays = ["float[N]", "double[4]", "int[]", "float [2] [3]", "int"]
        self.assertTrue(mod.match_call("consume", arrays, db=db)["ok"])
        self.assertEqual(mod.normalize_ctype("float[8]"), "float[8]")
        scalar = mod.check_decl_matches_db("float __nv_sinf(float data[8])")
        self.assertEqual(scalar["mismatches"], ["arg[0]_type"])
        self.assertEqual(mod.match_call("__nv_sinf", ["float[8]"])["got_args"], ["ptr"])

    def test_explicit_databases_isolate_declarations_and_calls(self):
        builtin = "double __nv_sin(double)"
        custom = {"__nv_sin": {"ret": "f32", "args": ["f32"]}}
        self.assertTrue(mod.check_decl_matches_db("float __nv_sin(float)", db=custom)["matches"])
        self.assertFalse(mod.check_decl_matches_db(builtin, db=custom)["matches"])
        self.assertFalse(mod.check_decl_matches_db(builtin, db={})["in_db"])
        self.assertEqual(mod.match_call("__nv_sin", ["float"], db=custom)["ret"], "f32")
        self.assertEqual(mod.match_call("__nv_sin", [], db=custom)["expected_arity"], 1)
        wrong = mod.match_call("__nv_sin", ["double"], db=custom)
        self.assertEqual(wrong["mismatched_positions"], [0])
        wrong["expected_args"][0] = "s32"
        self.assertEqual(custom["__nv_sin"]["args"], ["f32"])
        for db in (custom, {}):
            missing = mod.match_call("__nv_sinf", ["float"], db=db)
            self.assertEqual(missing["reason"], "unknown_libdevice_symbol")
        inconsistent = {"f": {"ret": "f32", "args": ["f32"], "arity": 2}}
        with self.assertRaises(ValueError):
            mod.check_decl_matches_db("float f(float)", db=inconsistent)
        with self.assertRaises(ValueError):
            mod.match_call("f", ["float"], db=inconsistent)
        self.assertTrue(mod.check_decl_matches_db(builtin)["matches"])
        self.assertEqual(mod.match_call("__nv_sin", ["double"])["ret"], "f64")

    def test_real_source_identifiers_and_builtin_names(self):
        suffixes = {".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".inc", ".inl", ".ptx"}
        symbol = re.compile(r"\b__nv_[A-Za-z0-9_]+\b")
        found = set()
        for tree in (ROOT / "src", ROOT / "include"):
            for path in tree.rglob("*"):
                if path.suffix.lower() not in suffixes or path.is_symlink() or not path.is_file():
                    continue
                if any(word in path.name.lower() for word in ("key", "token", "auth")):
                    continue
                source = path.read_text(encoding="utf-8", errors="replace")
                found.update(symbol.findall(source))
        for name in mod.BUILTIN_SIGNATURES:
            self.assertTrue(name.startswith("__nv_"))
            self.assertTrue(name.isascii() and name.isidentifier())
        if found:
            covered = found.intersection(mod.BUILTIN_SIGNATURES)
            self.assertEqual(len(covered), len(mod.BUILTIN_SIGNATURES))


if __name__ == "__main__":
    unittest.main()

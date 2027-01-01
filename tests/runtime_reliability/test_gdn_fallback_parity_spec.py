"""Hand-checked public GDN routing cases. No torch or GPU runtime required."""

import ast
import random
import unittest
from itertools import product
from pathlib import Path

from tools import gdn_fallback_parity_spec as oracle
from tools.gdn_fallback_parity_spec import plan_gdn_routing, validate_gdn_request


def request(**changes):
    return dict(
        device_type="xpu", q_dtype="float32", B=2, T=7, K=32, V=64,
        Hq=4, Hv=4, Hg=4, cu_seqlens_given=False, use_qk_l2norm=False,
        head_first=False, any_input_requires_grad=False,
        initial_state_given=False, initial_state_requires_grad=False,
    ) | changes


class SourceParityTests(unittest.TestCase):
    def test_wrapper_guards_match_documented_esimd_branch(self):
        path = Path(__file__).resolve().parents[2] / "python/cuda_a770/shims/ssm_shim.py"
        source = path.read_text(encoding="utf-8-sig")
        tree = ast.parse(source, filename=str(path))
        wrappers = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                    and node.name == "fused_recurrent_gated_delta_rule"]
        self.assertEqual(len(wrappers), 1)
        calls = [node for node in ast.walk(wrappers[0]) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Attribute)
                 and node.func.attr == "try_gdn_recurrent_f32"]
        self.assertEqual(len(calls), 2)

        # Select the fallback ESIMD branch by its exact qh-based guard, not by
        # assuming there is only one try_gdn_recurrent_f32 call in the wrapper.
        # A matching comment, string or neighboring function cannot satisfy this.
        def is_fallback_inner(node):
            return (
                isinstance(node, ast.If) and isinstance(node.test, ast.BoolOp)
                and isinstance(node.test.op, ast.And)
                and any(ast.get_source_segment(source, v) == 'qh.device.type == "xpu"' for v in node.test.values)
                and any(c in ast.walk(stmt) for c in calls for stmt in node.body)
            )

        outer_candidates = [
            node for node in wrappers[0].body if isinstance(node, ast.If)
            and ast.get_source_segment(source, node.test) == "cu_seqlens is None"
            and sum(1 for stmt in node.body if is_fallback_inner(stmt)) == 1
        ]
        self.assertEqual(len(outer_candidates), 1, "check the wrapper's fallback ESIMD control flow")
        outer = outer_candidates[0]
        inner_list = [stmt for stmt in outer.body if is_fallback_inner(stmt)]
        inner = inner_list[0]
        self.assertIsInstance(inner.test, ast.BoolOp)
        self.assertIsInstance(inner.test.op, ast.And)
        terms = [outer.test, *inner.test.values]
        guards = [ast.get_source_segment(source, term) for term in terms]
        self.assertEqual(guards, [
            "cu_seqlens is None",
            'qh.device.type == "xpu"',
            "1 <= int(qh.shape[-1]) <= 64",
            "1 <= int(vh.shape[-1]) <= 64",
            "not any(t.requires_grad for t in (q, k, v, g, beta, qh, kh, vh, gh, bh))",
            "initial_state is None or not initial_state.requires_grad",
        ])
        documented = [line.strip() for line in oracle.__doc__.splitlines()]
        for guard in guards:
            self.assertIn(guard, documented)

    def test_fused_prep_fast_branch_ast_and_doc_guards(self):
        path = Path(__file__).resolve().parents[2] / "python/cuda_a770/shims/ssm_shim.py"
        source = path.read_text(encoding="utf-8-sig")
        tree = ast.parse(source, filename=str(path))
        wrappers = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                    and node.name == "fused_recurrent_gated_delta_rule"]
        self.assertEqual(len(wrappers), 1)
        wrapper = wrappers[0]

        def calls_named(attr):
            out = []
            for n in ast.walk(wrapper):
                if not isinstance(n, ast.Call):
                    continue
                if isinstance(n.func, ast.Attribute) and n.func.attr == attr:
                    out.append(n)
                elif isinstance(n.func, ast.Name) and n.func.id == attr:
                    out.append(n)
            return out

        prep_calls = calls_named("try_gdn_prep_bthd_f32")
        torch_prep_calls = calls_named("_gdr_prep_inputs")
        recurrent_calls = calls_named("try_gdn_recurrent_f32")
        self.assertEqual(len(prep_calls), 1)
        self.assertEqual(len(torch_prep_calls), 1)
        self.assertEqual(len(recurrent_calls), 2)
        self.assertLess(prep_calls[0].lineno, torch_prep_calls[0].lineno)
        self.assertEqual(
            [ast.unparse(a) for a in prep_calls[0].args],
            ["q", "k", "v", "g", "beta", "scale", "use_qk_l2norm_in_kernel", "head_first"],
        )

        prep_ifs = [node for node in wrapper.body if isinstance(node, ast.If)
                    and any(prep_calls[0] in ast.walk(stmt) for stmt in node.body)]
        self.assertEqual(len(prep_ifs), 1)
        prep_if = prep_ifs[0]
        self.assertIsInstance(prep_if.test, ast.BoolOp)
        self.assertIsInstance(prep_if.test.op, ast.And)
        guards = [ast.get_source_segment(source, v) for v in prep_if.test.values]

        lines = oracle.__doc__.splitlines()
        begin = lines.index("PREP_BRANCH_GUARDS_BEGIN")
        end = lines.index("PREP_BRANCH_GUARDS_END")
        documented_prep = [line.strip() for line in lines[begin + 1:end] if line.strip()]
        self.assertEqual(guards, documented_prep)

        non_none_ifs = [node for node in prep_if.body if isinstance(node, ast.If)
                        and ast.get_source_segment(source, node.test) == "prep5 is not None"]
        self.assertEqual(len(non_none_ifs), 1)
        nn_body_src = ast.get_source_segment(source, non_none_ifs[0])
        self.assertIn("try_gdn_recurrent_f32(", nn_body_src)
        self.assertIn("*prep5", nn_body_src)
        self.assertIn("_recurrent_gdr_single(*prep5, initial_state, output_final_state)", nn_body_src)
        returns_src = [
            ast.get_source_segment(source, n) for n in ast.walk(non_none_ifs[0])
            if isinstance(n, ast.Return)
        ]
        self.assertEqual(len(returns_src), 2)
        for rsrc in returns_src:
            self.assertIn("_from_head_first(", rsrc)

    def test_esimd_prep_spec_manifest_and_dynamic_kill_switches(self):
        root = Path(__file__).resolve().parents[2]
        es_path = root / "python/cuda_a770/shims/esimd_l0.py"
        es_src = es_path.read_text(encoding="utf-8-sig")
        es_tree = ast.parse(es_src, filename=str(es_path))

        spec_assigns = [
            n for n in es_tree.body if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "_KERNEL_SPECS" for t in n.targets)
        ]
        self.assertEqual(len(spec_assigns), 1)
        spec_dict = spec_assigns[0].value
        self.assertIsInstance(spec_dict, ast.Dict)
        matched = [v for k, v in zip(spec_dict.keys, spec_dict.values)
                   if isinstance(k, ast.Constant) and k.value == "gdn_prep_bthd_f32"]
        self.assertEqual(len(matched), 1)
        call = matched[0]
        self.assertIsInstance(call, ast.Call)
        self.assertEqual(len(call.args), 3)
        self.assertEqual(ast.literal_eval(call.args[0]), "gdn_prep_bthd_f32")
        self.assertEqual(ast.literal_eval(call.args[1]), 32)
        sig = ast.literal_eval(call.args[2])
        self.assertEqual(sig, "ppppppppppiiiiiiifi")
        self.assertEqual(len(sig), 19)

        prep_flag_assigns = [
            n for n in es_tree.body if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "_ESIMD_GDN_PREP_ENABLED" for t in n.targets)
        ]
        self.assertEqual(len(prep_flag_assigns), 1)
        self.assertIn('os.environ.get("CUDA_A770_ESIMD_GDN_PREP", "1") != "0"', ast.get_source_segment(es_src, prep_flag_assigns[0]))

        fns = [n for n in es_tree.body if isinstance(n, ast.FunctionDef) and n.name == "try_gdn_prep_bthd_f32"]
        self.assertEqual(len(fns), 1)
        load_names = {n.id for n in ast.walk(fns[0]) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        self.assertTrue({"_ESIMD_GDN_ENABLED", "_ESIMD_GDN_PREP_ENABLED", "_is_enabled"} <= load_names)
        early_if = [n for n in ast.walk(fns[0]) if isinstance(n, ast.If)
                    and isinstance(n.test, ast.BoolOp) and isinstance(n.test.op, ast.Or)]
        self.assertTrue(any(
            "_ESIMD_GDN_PREP_ENABLED" in [v.id for v in ast.walk(n.test) if isinstance(v, ast.Name)]
            and any(isinstance(stmt, ast.Return) and isinstance(stmt.value, ast.Constant) and stmt.value.value is None for stmt in n.body)
            for n in early_if
        ))

        import json
        manifest = json.loads((root / "python/cuda_a770/kernels_dg2/manifest.json").read_text(encoding="utf-8"))
        kernels = manifest["kernels"]
        self.assertEqual(len(kernels), 44)
        entry = kernels["gdn_prep_bthd_f32.zebin"]
        self.assertEqual(entry["num_args"], 19)
        self.assertEqual(entry["entry_name"], "_ZTS20GdnPrepBthdF32Kernel")
        self.assertTrue((root / "python/cuda_a770/kernels_dg2/gdn_prep_bthd_f32.zebin").is_file())


class RequestTests(unittest.TestCase):
    def assertInvalid(self, req, field):
        errors = validate_gdn_request(req)
        self.assertIsInstance(errors, list)
        self.assertTrue(all(isinstance(item, str) for item in errors))
        self.assertTrue(any(field in item for item in errors))
        plan = plan_gdn_routing(req)
        self.assertIn(field, plan["error"])
        self.assertEqual(plan, {
            "use_esimd_recurrent": False, "use_fused_bthd_prep": False,
            "prep_mode": "none", "fallback_reason": None, "error": plan["error"],
        })

    def test_non_dict_and_unknown_field(self):
        for bad in (None, [], "xpu", 1):
            with self.subTest(bad=bad):
                self.assertInvalid(bad, "req")
        self.assertInvalid(request(head_frist=False), "head_frist")

    def test_all_fields_except_switches_required(self):
        self.assertEqual(validate_gdn_request(request()), [])
        for field in request():
            with self.subTest(field=field):
                req = request()
                del req[field]
                self.assertInvalid(req, field)

    def test_device_and_dtype_are_exact_strings(self):
        for field, bad in (("device_type", "XPU"), ("device_type", "mps"),
                           ("device_type", []), ("q_dtype", "float64"),
                           ("q_dtype", "fp32"), ("q_dtype", None)):
            with self.subTest(field=field, bad=bad):
                self.assertInvalid(request(**{field: bad}), field)

    def test_dimensions_require_exact_int(self):
        class IntSubclass(int):
            pass

        for field, bad in product(("B", "T", "K", "V", "Hq", "Hv", "Hg"),
                                  (True, False, 1.0, "1", None, IntSubclass(1))):
            with self.subTest(field=field, bad=bad):
                self.assertInvalid(request(**{field: bad}), field)

    def test_only_time_accepts_zero(self):
        for field in ("B", "K", "V", "Hq", "Hv", "Hg"):
            with self.subTest(field=field):
                self.assertInvalid(request(**{field: 0}), field)
                self.assertInvalid(request(**{field: -1}), field)
        self.assertInvalid(request(T=-1), "T")
        self.assertEqual(validate_gdn_request(request(T=0)), [])

    def test_all_flags_require_exact_bool(self):
        flags = (
            "cu_seqlens_given", "use_qk_l2norm", "head_first",
            "any_input_requires_grad", "initial_state_given", "initial_state_requires_grad",
            "esimd_gdn_env_enabled", "esimd_l0_master_enabled", "gdn_prep_promoted_enabled",
        )
        for field, bad in product(flags, (0, 1, "False", None)):
            with self.subTest(field=field, bad=bad):
                self.assertInvalid(request(**{field: bad}), field)

    def test_collect_errors_before_empty_or_disabled(self):
        req = request(T=0, B=False, K=-1, head_first=0, esimd_gdn_env_enabled=False)
        self.assertEqual(len(validate_gdn_request(req)), 3)
        for field in ("B", "K", "head_first"):
            self.assertInvalid(req, field)

    def test_bool_k_rejected_before_empty_or_promoted_route(self):
        for k, t in product((True, False), (0, 1)):
            with self.subTest(k=k, t=t):
                req = request(K=k, T=t, gdn_prep_promoted_enabled=True)
                self.assertInvalid(req, "K")

    def test_non_string_field_does_not_require_decimal_conversion(self):
        req = request()
        req[10 ** 5000] = False
        self.assertInvalid(req, "field")


class RoutingTests(unittest.TestCase):
    def assertRoute(self, req, esimd, mode, reason=None):
        self.assertEqual(validate_gdn_request(req), [])
        self.assertEqual(plan_gdn_routing(req), {
            "use_esimd_recurrent": esimd,
            "use_fused_bthd_prep": mode == "fused_bthd",
            "prep_mode": mode,
            "fallback_reason": reason,
            "error": None,
        })

    def assertFallback(self, reason, **changes):
        self.assertRoute(request(gdn_prep_promoted_enabled=True, **changes),
                         False, "torch_gdr_prep", reason)

    def assertHeadError(self, label, **changes):
        req = request(gdn_prep_promoted_enabled=True, **changes)
        self.assertEqual(validate_gdn_request(req), [])
        plan = plan_gdn_routing(req)
        self.assertIn(label, plan["error"])
        self.assertEqual(plan["prep_mode"], "none")
        self.assertIs(plan["use_esimd_recurrent"], False)
        self.assertIs(plan["use_fused_bthd_prep"], False)
        self.assertIsNone(plan["fallback_reason"])

    def test_default_switches_preserve_current_wrapper(self):
        # gdn_prep_promoted_enabled=False models try_gdn_prep_bthd_f32 returning None,
        # so the wrapper falls through to _gdr_prep_inputs before ESIMD.
        req = request()
        self.assertRoute(req, True, "torch_gdr_prep")
        self.assertEqual(req, request())
        self.assertRoute(request(gdn_prep_promoted_enabled=True), True, "fused_bthd")

    def test_empty_sequence_prepared_then_returned_by_reference(self):
        # esimd_l0.py:2001 rejects seqlen < 1. ssm_shim.py:1329-1335
        # returns qh.new_empty((bsz, nheads, 0, vdim)) and optionally state.
        for given in (False, True):
            self.assertFallback("empty_sequence", T=0, initial_state_given=given)

    def test_empty_sequence_precedes_every_switch_combination(self):
        flags = (
            "cu_seqlens_given", "use_qk_l2norm", "head_first", "any_input_requires_grad",
            "initial_state_given", "initial_state_requires_grad", "esimd_gdn_env_enabled",
            "esimd_l0_master_enabled", "gdn_prep_promoted_enabled",
        )
        variants = (
            dict(K=1, V=64), dict(K=128, V=65),
            dict(device_type="cpu", q_dtype="float16"),
            dict(device_type="cuda", q_dtype="bfloat16"),
        )
        for bits in product((False, True), repeat=len(flags)):
            for variant in variants:
                req = request(T=0, **variant, **dict(zip(flags, bits)))
                with self.subTest(req=req):
                    self.assertRoute(req, False, "torch_gdr_prep", "empty_sequence")

    def test_either_switch_disables_esimd(self):
        # esimd_l0.py:1990 checks "not _ESIMD_GDN_ENABLED or not _is_enabled()".
        for master, gdn in ((False, True), (True, False), (False, False)):
            with self.subTest(master=master, gdn=gdn):
                self.assertFallback("esimd_disabled", esimd_l0_master_enabled=master,
                                    esimd_gdn_env_enabled=gdn)

    def test_varlen_uses_segmented_reference(self):
        # ssm_shim.py:1375 "if cu_seqlens is None" gates the entire ESIMD path.
        # Lines 1397-1411 slice s:e and pass init_i to _recurrent_gdr_single.
        self.assertFallback("varlen_cu_seqlens", cu_seqlens_given=True,
                            initial_state_given=True)

    def test_non_xpu_devices(self):
        # ssm_shim.py:1377 requires qh.device.type == "xpu".
        for device in ("cpu", "cuda"):
            self.assertFallback("non_xpu_device", device_type=device)

    def test_inclusive_feature_width_limits(self):
        # ssm_shim.py:1378-1379 checks 1 <= int(qh.shape[-1]) <= 64 and likewise vh.
        for k, v in product((1, 64), repeat=2):
            self.assertRoute(request(K=k, V=v, B=1, T=1), True, "torch_gdr_prep")
        for k, v in ((65, 1), (1, 65), (128, 128)):
            self.assertFallback("k_or_v_out_of_range", K=k, V=v)

    def test_input_grad_blocks_both_fast_paths(self):
        # ssm_shim.py:1380 checks (q, k, v, g, beta, qh, kh, vh, gh, bh).
        self.assertFallback("requires_grad_input", any_input_requires_grad=True)

    def test_initial_grad_only_for_present_state(self):
        # ssm_shim.py:1381 "initial_state is None or not initial_state.requires_grad".
        self.assertFallback("requires_grad_initial_state", initial_state_given=True,
                            initial_state_requires_grad=True)
        for given, grad in ((False, True), (True, False), (False, False)):
            self.assertRoute(request(initial_state_given=given, initial_state_requires_grad=grad,
                                     gdn_prep_promoted_enabled=True), True, "fused_bthd")

    def test_first_reason_wins_with_overlapping_guards(self):
        cases = (
            ("empty_sequence", dict(T=0, esimd_l0_master_enabled=False, cu_seqlens_given=True)),
            ("esimd_disabled", dict(esimd_gdn_env_enabled=False, cu_seqlens_given=True)),
            ("varlen_cu_seqlens", dict(cu_seqlens_given=True, device_type="cpu")),
            ("non_xpu_device", dict(device_type="cuda", V=128)),
            ("k_or_v_out_of_range", dict(K=128, any_input_requires_grad=True)),
            ("requires_grad_input", dict(any_input_requires_grad=True, initial_state_given=True,
                                         initial_state_requires_grad=True)),
        )
        for reason, changes in cases:
            with self.subTest(reason=reason):
                self.assertFallback(reason, **changes)

    def test_distinct_divisible_head_groups_and_large_head_counts(self):
        # ssm_shim.py:895-902,1159-1170 squeeze g/beta's trailing 1 and
        # repeat_interleave q/k and g/beta independently to match v heads.
        for hq, hv, hg in ((2, 8, 4), (8, 8, 1), (1, 8, 8), (65, 260, 130)):
            for promoted in (False, True):
                req = request(Hq=hq, Hv=hv, Hg=hg, gdn_prep_promoted_enabled=promoted)
                self.assertRoute(req, True, "fused_bthd" if promoted else "torch_gdr_prep")

    def test_nondivisible_qk_heads(self):
        # ssm_shim.py:897-898 raises ValueError when hv % hq != 0.
        self.assertHeadError("q/k", Hq=3, Hv=8, Hg=4)
        self.assertHeadError("q/k", Hq=8, Hv=4, Hg=4)

    def test_nondivisible_gate_heads(self):
        # ssm_shim.py:1167-1170 uses vh.shape[1] // gh.shape[1]. A short
        # repeat cannot satisfy gh.shape == (bsz, nheads, seqlen) at esimd_l0.py:1999.
        self.assertHeadError("g/beta", Hq=4, Hv=8, Hg=3)
        self.assertHeadError("g/beta", Hq=4, Hv=4, Hg=8)

    def test_large_head_mismatch_reports_error_without_formatting_counts(self):
        # Positive ints are unbounded, including beyond Python's decimal digit limit.
        huge = 10 ** 5000
        self.assertHeadError("q/k", Hq=huge)
        self.assertHeadError("g/beta", Hg=huge)
        self.assertHeadError("q/k", Hv=huge, Hq=3)
        self.assertRoute(request(Hq=huge, Hv=huge, Hg=huge), True, "torch_gdr_prep")

    def test_promotion_dtype_layout_and_l2_matrix(self):
        # ssm_shim.py:885-886,1155-1157,1172-1174 convert layout and dtype,
        # then optionally normalize. Either layout and L2 setting is eligible.
        cases = (
            ("float32", False, "torch_gdr_prep"),
            ("float32", True, "fused_bthd"),
            ("float16", False, "torch_gdr_prep"),
            ("float16", True, "torch_gdr_prep"),
            ("bfloat16", False, "torch_gdr_prep"),
            ("bfloat16", True, "torch_gdr_prep"),
        )
        for (dtype, promoted, mode), head_first, l2 in product(cases, (False, True), (False, True)):
            req = request(q_dtype=dtype, gdn_prep_promoted_enabled=promoted,
                          head_first=head_first, use_qk_l2norm=l2)
            with self.subTest(req=req):
                self.assertRoute(req, True, mode)
                self.assertRoute(dict(req, any_input_requires_grad=True), False,
                                 "torch_gdr_prep", "requires_grad_input")

    def test_seeded_routing_invariants(self):
        rng = random.Random(2027)
        seen = set()
        for i in range(1000):
            req = request(
                device_type=rng.choice(("xpu", "xpu", "xpu", "cpu", "cuda")),
                q_dtype=rng.choice(("float32", "float16", "bfloat16")),
                B=rng.randint(1, 8), T=rng.choice((0, 1, 7, 128, 256)),
                K=rng.choice((1, 16, 64, 65)), V=rng.choice((1, 32, 64, 128)),
                Hq=rng.choice((1, 2, 3, 4)), Hv=rng.choice((4, 8, 12, 128)),
                Hg=rng.choice((1, 2, 3, 4)), cu_seqlens_given=rng.random() < 0.2,
                head_first=rng.choice((True, False)), use_qk_l2norm=rng.choice((True, False)),
                any_input_requires_grad=rng.random() < 0.2,
                initial_state_given=rng.choice((True, False)),
                initial_state_requires_grad=rng.choice((True, False)),
                esimd_gdn_env_enabled=rng.random() < 0.9,
                esimd_l0_master_enabled=rng.random() < 0.9,
                gdn_prep_promoted_enabled=rng.choice((True, False)),
            )
            with self.subTest(i=i, req=req):
                plan = plan_gdn_routing(req)
                mode = plan["prep_mode"]
                esimd = plan["use_esimd_recurrent"]
                seen.add((esimd, mode))
                self.assertIs(plan["use_fused_bthd_prep"], mode == "fused_bthd")
                self.assertIs(esimd, plan["error"] is None and plan["fallback_reason"] is None)
                if plan["error"] is not None:
                    self.assertEqual(mode, "none")
                    self.assertIsNone(plan["fallback_reason"])
                elif esimd and req["gdn_prep_promoted_enabled"] and req["q_dtype"] == "float32":
                    self.assertEqual(mode, "fused_bthd")
                else:
                    self.assertEqual(mode, "torch_gdr_prep")
        self.assertEqual(seen, {
            (False, "none"), (False, "torch_gdr_prep"),
            (True, "torch_gdr_prep"), (True, "fused_bthd"),
        })

    def test_fused_prep_implies_successful_esimd_for_5000_requests(self):
        rng = random.Random(3271)
        # Start with divisible power-of-two heads and random eligible dimensions.
        # Each change below independently rules out fused prep.
        blockers = (
            dict(T=0), dict(K=65), dict(V=128), dict(Hq=3), dict(Hg=3),
            dict(device_type="cpu"), dict(device_type="cuda"), dict(cu_seqlens_given=True),
            dict(any_input_requires_grad=True),
            dict(initial_state_given=True, initial_state_requires_grad=True),
            dict(esimd_gdn_env_enabled=False), dict(esimd_l0_master_enabled=False),
            dict(gdn_prep_promoted_enabled=False), dict(q_dtype="float16"),
            dict(q_dtype="bfloat16"),
        )
        fused_count = 0
        for i in range(5000):
            power = rng.randint(0, 8)
            req = request(
                B=rng.randint(1, 32), T=rng.randint(1, 4096),
                K=rng.randint(1, 64), V=rng.randint(1, 64),
                Hv=2 ** power, Hq=2 ** rng.randint(0, power), Hg=2 ** rng.randint(0, power),
                head_first=rng.choice((False, True)), use_qk_l2norm=rng.choice((False, True)),
                initial_state_given=rng.choice((False, True)), gdn_prep_promoted_enabled=True,
            )
            eligible = rng.choice((True, False))
            if not eligible:
                req.update(rng.choice(blockers))
            with self.subTest(i=i, req=req):
                plan = plan_gdn_routing(req)
                self.assertIs(plan["use_fused_bthd_prep"], eligible)
                if plan["use_fused_bthd_prep"]:
                    fused_count += 1
                    self.assertIs(plan["use_esimd_recurrent"], True)
                    self.assertIsNone(plan["error"])
                    self.assertIsNone(plan["fallback_reason"])
                    self.assertEqual(plan["prep_mode"], "fused_bthd")
        self.assertGreater(fused_count, 0)
        self.assertLess(fused_count, 5000)


if __name__ == "__main__":
    unittest.main()

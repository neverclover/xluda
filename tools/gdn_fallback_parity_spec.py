"""CPU-only routing oracle for fused_recurrent_gated_delta_rule.

The example supplies every required field. The optional bool switches
esimd_l0_master_enabled and esimd_gdn_env_enabled default to True, and
gdn_prep_promoted_enabled defaults to False. No environment or device is read.

    >>> req = dict(device_type="xpu", q_dtype="float32", B=1, T=8, K=64, V=32,
    ...            Hq=2, Hv=8, Hg=4, cu_seqlens_given=False, head_first=False,
    ...            use_qk_l2norm=True, any_input_requires_grad=False,
    ...            initial_state_given=False, initial_state_requires_grad=False)
    >>> validate_gdn_request(req)
    []
    >>> plan_gdn_routing(req)["prep_mode"]
    'torch_gdr_prep'
    >>> plan_gdn_routing(dict(req, gdn_prep_promoted_enabled=True))["prep_mode"]
    'fused_bthd'
    >>> plan_gdn_routing(dict(req, T=0))["fallback_reason"]
    'empty_sequence'

device_type is xpu, cpu or cuda. q_dtype is float32, float16 or bfloat16.
All dimensions are positive ints except T, which may be zero. K and V are
feature widths. Hq counts q/k heads, Hv counts v heads and Hg counts g/beta
heads after squeezing a trailing singleton. Every other field is a bool.
Use only the named string fields. Head counts have no upper bound in this
model, so alignment errors identify the fields without formatting counts.
any_input_requires_grad covers the original and prepared inputs excluding
the optional state. The state grad flag only matters when a state is given.

This models guard eligibility. As in ssm_shim.py, assume compatible tensor
shapes (including state [B,Hv,K,V]), conversion to contiguous FP32 on q's
device and valid sequence offsets. Pointer alignment, kernel availability
and launch success are outside this descriptor.

Invalid fields give error and prep_mode 'none'. For valid fields the first
fallback wins in order of empty T, disabled ESIMD, varlen, device, widths,
input grad, state grad. All use 'torch_gdr_prep'. Even for T=0 the wrapper
prepares inputs. try_gdn_recurrent_f32 rejects seqlen < 1, and the reference
returns empty output and the initial or zero state if requested.

For remaining candidates, Hv must be divisible by both Hq and Hg. Failure
gives error and 'none'. _align_gqa_heads raises ValueError for q/k. For
g/beta the shim uses floor division in repeat_interleave, so the oracle
reports the resulting head mismatch explicitly. On ESIMD routes both
fallback_reason and error are None, even when the original prep is used.
Promoted FP32 prep supports either layout via strides and either L2 setting
via flag bit 0. Other dtypes keep the original FP32 conversion.

The wrapper guards in python/cuda_a770/shims/ssm_shim.py are listed below
in source order. The first condition encloses the conjunction of the rest.
The source parity test parses the actual branch leading to the ESIMD call
without importing the shim. Review the routing rules when a guard changes.

    cu_seqlens is None
    qh.device.type == "xpu"
    1 <= int(qh.shape[-1]) <= 64
    1 <= int(vh.shape[-1]) <= 64
    not any(t.requires_grad for t in (q, k, v, g, beta, qh, kh, vh, gh, bh))
    initial_state is None or not initial_state.requires_grad

The 6 guards above gate the fallback ESIMD attempt after _gdr_prep_inputs.
Ahead of _gdr_prep_inputs, the wrapper also has a single-launch fused BTHD
prep fast path that only runs when the 14 conditions between the markers
below all hold (in exact source order); on a prep hit it calls
try_gdn_recurrent_f32 on the five prepared buffers and returns without
calling _gdr_prep_inputs. gdn_prep_promoted_enabled=False in plan_gdn_routing
models try_gdn_prep_bthd_f32 returning None (helper disabled or guard miss),
not the process default of the CUDA_A770_ESIMD_GDN_PREP switch (which is "1").

PREP_BRANCH_GUARDS_BEGIN
    cu_seqlens is None
    q.dtype == torch.float32
    k.dtype == torch.float32
    v.dtype == torch.float32
    g.dtype == torch.float32
    beta.dtype == torch.float32
    not any(t.requires_grad for t in (q, k, v, g, beta))
    initial_state is None or not initial_state.requires_grad
    q.device.type == "xpu"
    q.ndim == 4
    k.ndim == 4
    v.ndim == 4
    g.ndim == 3 or (g.ndim == 4 and g.shape[-1] == 1)
    beta.ndim == 3 or (beta.ndim == 4 and beta.shape[-1] == 1)
PREP_BRANCH_GUARDS_END

From the repository root, import plan_gdn_routing and validate_gdn_request
from tools.gdn_fallback_parity_spec. Run the CPU tests, including the AST
check and seeded routing cases, with this command.

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_gdn_fallback_parity_spec.py" -v
"""

_CHOICES = {
    "device_type": ("xpu", "cpu", "cuda"),
    "q_dtype": ("float32", "float16", "bfloat16"),
}
_MINIMUM = {"K": 1, "V": 1, "B": 1, "T": 0, "Hq": 1, "Hv": 1, "Hg": 1}
_REQUIRED_FLAGS = (
    "cu_seqlens_given",
    "use_qk_l2norm",
    "head_first",
    "any_input_requires_grad",
    "initial_state_given",
    "initial_state_requires_grad",
)
_DEFAULTS = {
    "esimd_gdn_env_enabled": True,
    "esimd_l0_master_enabled": True,
    "gdn_prep_promoted_enabled": False,
}
_FIELDS = (*_CHOICES, *_MINIMUM, *_REQUIRED_FLAGS, *_DEFAULTS)


def validate_gdn_request(req: dict) -> list[str]:
    """Collect field errors. Width limits and head alignment belong to routing."""
    if not isinstance(req, dict):
        return ["req must be a dict"]

    errors = []
    for name in _FIELDS:
        if name not in req:
            if name not in _DEFAULTS:
                errors.append(f"missing field {name}")
            continue
        value = req[name]
        if name in _CHOICES:
            if type(value) is not str or value not in _CHOICES[name]:
                errors.append(f"{name} must be one of {', '.join(_CHOICES[name])}")
        elif name in _MINIMUM:
            if type(value) is not int or value < _MINIMUM[name]:
                errors.append(f"{name} must be an int >= {_MINIMUM[name]}")
        elif type(value) is not bool:
            errors.append(f"{name} must be a bool")
    for name in req:
        if type(name) is not str:
            errors.append("field names must be strings")
        elif name not in _FIELDS:
            errors.append(f"unexpected field {name!r}")
    return errors


def _result(prep_mode: str, *, reason: str | None = None, error: str | None = None) -> dict:
    return {
        "use_esimd_recurrent": reason is None and error is None,
        "use_fused_bthd_prep": prep_mode == "fused_bthd",
        "prep_mode": prep_mode,
        "fallback_reason": reason,
        "error": error,
    }


def plan_gdn_routing(req: dict) -> dict:
    """Return the first applicable route without mutating the descriptor."""
    errors = validate_gdn_request(req)
    if errors:
        return _result("none", error=", ".join(errors))

    req = _DEFAULTS | req
    if req["T"] == 0:
        return _result("torch_gdr_prep", reason="empty_sequence")
    if not req["esimd_l0_master_enabled"] or not req["esimd_gdn_env_enabled"]:
        return _result("torch_gdr_prep", reason="esimd_disabled")
    if req["cu_seqlens_given"]:
        return _result("torch_gdr_prep", reason="varlen_cu_seqlens")
    if req["device_type"] != "xpu":
        return _result("torch_gdr_prep", reason="non_xpu_device")
    if req["K"] > 64 or req["V"] > 64:
        return _result("torch_gdr_prep", reason="k_or_v_out_of_range")
    if req["any_input_requires_grad"]:
        return _result("torch_gdr_prep", reason="requires_grad_input")
    if req["initial_state_given"] and req["initial_state_requires_grad"]:
        return _result("torch_gdr_prep", reason="requires_grad_initial_state")

    hv, hq, hg = req["Hv"], req["Hq"], req["Hg"]
    if hv % hq:
        return _result("none", error="v heads (Hv) must be divisible by q/k heads (Hq)")
    if hv % hg:
        return _result("none", error="v heads (Hv) must be divisible by g/beta heads (Hg)")

    if req["gdn_prep_promoted_enabled"] and req["q_dtype"] == "float32":
        return _result("fused_bthd")
    return _result("torch_gdr_prep")

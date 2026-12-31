"""Gate ESIMD launches using metadata, with a caller-supplied stock fallback.

ROADMAP.md Principle 2 (three-mode equivalence and clean fallback) and Track
2A (.zebin whitelist). The caller supplies an ESIMD shim and the equivalent
stock PyTorch or oneDNN operation. This module neither loads kernels nor
inspects tensors. For example, with both callables supplied by the caller,

    rule = KernelSpecRule("layernorm", ("fp16", "bf16"), n_multiple_of=8)
    router = KernelRouter([rule], env={"CUDA_A770_ESIMD_L0": "1"})
    result = router.execute("layernorm", shim, stock, x, shape=(4, 64),
                            dtype="float16", contiguous=True, aligned_16=True)

KernelSpecRule(kernel, dtypes, contiguous_required=True, max_m=None,
               max_n=None, n_multiple_of=None, requires_16byte_align=True,
               env_flag="") is immutable. Names are case-sensitive. Dtype
names are lowercased, with fp16 -> float16, bf16 -> bfloat16 and fp32 ->
float32. Rules also accept int8 and int32. Unknown rule dtypes, blank kernel
names, empty dtype tuples and nonpositive limits raise ValueError.

KernelRouter(rules, *, env=None, fallback_on_esimd_error=False) reads only
the supplied switches at construction. Pass os.environ explicitly to opt in.
CUDA_A770_ESIMD_L0 disables all ESIMD for 0, off, false or no (case
insensitive). A nonempty comma-separated CUDA_A770_ESIMD_WHITELIST further
restricts registered names and cannot override the global switch. The same
false values disable individual rules via env_flag. Missing or empty switches
leave rules enabled.

route(kernel, *, shape, dtype, contiguous, aligned_16=True,
      has_noncontig_strides=False) returns a dict with route, reason, kernel
and rule_matched, without launching or counting anything. Wrong types
(including bool dimensions) raise TypeError. An empty tuple/list raises
ValueError. A dimension <= 0 always selects nonpositive_dim_fallback.
Next come esimd_disabled_by_env, kernel_not_whitelisted and
kernel_not_in_env_allowlist, in that order.

Each remaining rule must pass all of the following checks. The first check
that eliminates every remaining candidate gives the fallback reason.

1. non_contiguous_input if a rule requires contiguity and either contiguous
   is false or has_noncontig_strides is true.
2. pointer_alignment_below_16b if required alignment is missing. aligned_16
   means every input and output pointer is 16-byte aligned.
3. dtype_not_supported_by_rule for a dtype outside the rule, including an
   unknown runtime dtype string.
4. shape_outside_rule_limits for exceeding max_m or max_n or failing
   n_multiple_of. M is shape[0] and N is shape[-1], identical for rank one.
5. rule_env_disabled for a disabled per-rule switch.

One surviving rule suffices for route="esimd", reason="whitelisted" and
rule_matched=True. Keep each variant's limits on its own rule. A caller
that detects noncontiguous strides should pass has_noncontig_strides=True
even when contiguous=True. Every fallback has rule_matched=False.

execute(kernel, esimd_fn, fallback_fn, *args, shape, dtype, contiguous,
        aligned_16=True, has_noncontig_strides=False, **kwargs) forwards
only the operation arguments. A missing shim or a None return uses fallback.
Every other shim result, including b"", [], 0 and False, is returned
unchanged and counts as a hit. Shim exceptions propagate by default to
expose launch failures and prevent silent retries of partially completed
work. Opting in catches ordinary Exception from the shim, counts it in
esimd_errors and runs fallback.

get_stats() returns a snapshot. attempts == hits + fallbacks counts only
completed execute calls. Ordinary exceptions escaping execute count in errors
and contribute to neither outcome. esimd_calls_attempted counts actual shim
calls, including failures. esimd_aborted_to_fallback counts None returns.
Threads can share a router. The counter lock is released before invoking
either callback, so a snapshot can include a shim call still in flight.
For batch totals, join the workers before reading get_stats(). Then call
reset_stats() to clear all counts while preserving the rules and switches.

Run the full CPU-only suite from the repository root with
python -B -m unittest discover -s tests/runtime_reliability -p "test_kernel_whitelist.py" -v
Append -k concurrent_execute to isolate the 32-thread accounting test.
"""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from threading import Lock


_DTYPE_ALIASES = {"fp16": "float16", "bf16": "bfloat16", "fp32": "float32"}
_SUPPORTED_DTYPES = frozenset({"float16", "bfloat16", "float32", "int8", "int32"})
_FALSE_VALUES = frozenset({"0", "off", "false", "no"})


def _normalize_dtype(dtype: str) -> str:
    if not isinstance(dtype, str):
        raise TypeError("dtype must be a string")
    name = dtype.lower()
    return _DTYPE_ALIASES.get(name, name)


def _check_bool(name: str, value: bool) -> None:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool")


def _check_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, excluding bool")


def _env_value(env: Mapping[str, str], name: str) -> str:
    value = env.get(name, "")
    if not isinstance(value, str):
        raise TypeError(f"env[{name!r}] must be a string")
    return value.strip()


@dataclass(frozen=True)
class KernelSpecRule:
    """One complete set of preconditions for a kernel variant."""

    kernel: str
    dtypes: tuple[str, ...]
    contiguous_required: bool = True
    max_m: int | None = None
    max_n: int | None = None
    n_multiple_of: int | None = None
    requires_16byte_align: bool = True
    env_flag: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.kernel, str):
            raise TypeError("kernel must be a string")
        if not self.kernel.strip():
            raise ValueError("kernel must not be blank")
        if not isinstance(self.dtypes, tuple):
            raise TypeError("dtypes must be a tuple of strings")
        if not self.dtypes:
            raise ValueError("dtypes must not be empty")
        normalized = tuple(_normalize_dtype(dtype) for dtype in self.dtypes)
        for dtype in normalized:
            if dtype not in _SUPPORTED_DTYPES:
                raise ValueError(f"unsupported rule dtype {dtype!r}")
        object.__setattr__(self, "dtypes", normalized)

        _check_bool("contiguous_required", self.contiguous_required)
        _check_bool("requires_16byte_align", self.requires_16byte_align)
        for name in ("max_m", "max_n", "n_multiple_of"):
            value = getattr(self, name)
            if value is not None:
                _check_int(name, value)
                if value <= 0:
                    raise ValueError(f"{name} must be positive")
        if not isinstance(self.env_flag, str):
            raise TypeError("env_flag must be a string")


class KernelRouter:
    """Select eligible kernel variants and count completed executions."""

    def __init__(
        self,
        rules: Iterable[KernelSpecRule],
        *,
        env: Mapping[str, str] | None = None,
        fallback_on_esimd_error: bool = False,
    ) -> None:
        if env is None:
            env = {}
        if not isinstance(env, Mapping):
            raise TypeError("env must be a mapping of strings")
        _check_bool("fallback_on_esimd_error", fallback_on_esimd_error)
        self.fallback_on_esimd_error = fallback_on_esimd_error
        self.esimd_enabled = _env_value(env, "CUDA_A770_ESIMD_L0").lower() not in _FALSE_VALUES
        names = _env_value(env, "CUDA_A770_ESIMD_WHITELIST")
        self._allowlist = {name.strip() for name in names.split(",") if name.strip()}

        self.rules_by_kernel: dict[str, list[KernelSpecRule]] = {}
        self._disabled_flags: set[str] = set()
        for rule in rules:
            if not isinstance(rule, KernelSpecRule):
                raise TypeError("rules must contain only KernelSpecRule instances")
            self.rules_by_kernel.setdefault(rule.kernel, []).append(rule)
            if rule.env_flag and _env_value(env, rule.env_flag).lower() in _FALSE_VALUES:
                self._disabled_flags.add(rule.env_flag)

        self._stats_lock = Lock()
        self.reset_stats()

    def route(
        self,
        kernel: str,
        *,
        shape: tuple[int, ...] | list[int],
        dtype: str,
        contiguous: bool,
        aligned_16: bool = True,
        has_noncontig_strides: bool = False,
    ) -> dict:
        """Return the eligibility decision without touching execution stats."""
        if not isinstance(kernel, str):
            raise TypeError("kernel must be a string")
        if not isinstance(shape, (tuple, list)):
            raise TypeError("shape must be a tuple or list of integers")
        if not shape:
            raise ValueError("shape must have at least one dimension")
        for dim in shape:
            _check_int("shape dimension", dim)
        dtype = _normalize_dtype(dtype)
        _check_bool("contiguous", contiguous)
        _check_bool("aligned_16", aligned_16)
        _check_bool("has_noncontig_strides", has_noncontig_strides)

        if any(dim <= 0 for dim in shape):
            reason = "nonpositive_dim_fallback"
        elif not self.esimd_enabled:
            reason = "esimd_disabled_by_env"
        elif kernel not in self.rules_by_kernel:
            reason = "kernel_not_whitelisted"
        elif self._allowlist and kernel not in self._allowlist:
            reason = "kernel_not_in_env_allowlist"
        else:
            reason = self._explain_mismatch(
                self.rules_by_kernel[kernel],
                contiguous=contiguous and not has_noncontig_strides,
                aligned_16=aligned_16,
                dtype=dtype,
                m=shape[0],
                n=shape[-1],
            )

        matched = reason is None
        return {
            "route": "esimd" if matched else "fallback",
            "reason": "whitelisted" if matched else reason,
            "kernel": kernel,
            "rule_matched": matched,
        }

    def _explain_mismatch(
        self,
        candidates: list[KernelSpecRule],
        *,
        contiguous: bool,
        aligned_16: bool,
        dtype: str,
        m: int,
        n: int,
    ) -> str | None:
        """Keep surviving rules together so different variants cannot mix."""
        if not contiguous:
            candidates = [rule for rule in candidates if not rule.contiguous_required]
            if not candidates:
                return "non_contiguous_input"
        if not aligned_16:
            candidates = [rule for rule in candidates if not rule.requires_16byte_align]
            if not candidates:
                return "pointer_alignment_below_16b"
        candidates = [rule for rule in candidates if dtype in rule.dtypes]
        if not candidates:
            return "dtype_not_supported_by_rule"
        candidates = [
            rule
            for rule in candidates
            if (rule.max_m is None or m <= rule.max_m)
            and (rule.max_n is None or n <= rule.max_n)
            and (rule.n_multiple_of is None or n % rule.n_multiple_of == 0)
        ]
        if not candidates:
            return "shape_outside_rule_limits"
        if self._disabled_flags:
            candidates = [rule for rule in candidates if rule.env_flag not in self._disabled_flags]
            if not candidates:
                return "rule_env_disabled"
        return None

    def execute(
        self,
        kernel: str,
        esimd_fn: Callable | None,
        fallback_fn: Callable,
        *args,
        shape: tuple[int, ...] | list[int],
        dtype: str,
        contiguous: bool,
        aligned_16: bool = True,
        has_noncontig_strides: bool = False,
        **kwargs,
    ):
        """Run the selected operation and count only its actual outcome."""
        try:
            decision = self.route(
                kernel,
                shape=shape,
                dtype=dtype,
                contiguous=contiguous,
                aligned_16=aligned_16,
                has_noncontig_strides=has_noncontig_strides,
            )
            if not callable(fallback_fn):
                raise TypeError("fallback_fn must be callable")
            if decision["route"] == "esimd" and esimd_fn is not None:
                if not callable(esimd_fn):
                    raise TypeError("esimd_fn must be callable or None")
                self._increment("esimd_calls_attempted")
                try:
                    result = esimd_fn(*args, **kwargs)
                except Exception:
                    if not self.fallback_on_esimd_error:
                        raise
                    self._increment("esimd_errors")
                else:
                    if result is not None:
                        self._increment("hits")
                        return result
                    self._increment("esimd_aborted_to_fallback")

            result = fallback_fn(*args, **kwargs)
        except Exception:
            self._increment("errors")
            raise
        self._increment("fallbacks")
        return result

    def _increment(self, name: str) -> None:
        with self._stats_lock:
            self._stats[name] += 1

    def get_stats(self) -> dict[str, int]:
        """Return a detached snapshot, deriving attempts from completed calls."""
        with self._stats_lock:
            stats = self._stats.copy()
        stats["attempts"] = stats["hits"] + stats["fallbacks"]
        return stats

    def reset_stats(self) -> None:
        """Clear the execution counters without changing routing decisions."""
        with self._stats_lock:
            self._stats = {
                "hits": 0,
                "fallbacks": 0,
                "errors": 0,
                "esimd_calls_attempted": 0,
                "esimd_aborted_to_fallback": 0,
                "esimd_errors": 0,
            }

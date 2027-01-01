"""CPU-only statistics for measurements already collected in matching pairs.

Keep the original pair order. Neither input is sorted in place. For example,
given two series of measured elapsed times, use the following calls.

    import json
    from tools import paired_bench_stats as stats

    baseline_stats = stats.summary_stats(baseline)
    candidate_stats = stats.summary_stats(candidate)
    report = stats.paired_comparison(baseline, candidate, seed=12345)
    encoded = json.dumps(report, allow_nan=False)

Elapsed times should be nonnegative. General measurements can have either
sign, including pairs with negative ratios. For throughput or scores, pass
lower_is_better=False. To check sensitivity to resampling, use
deterministic_seed_sensitivity(baseline, candidate, seeds=(1, 2, 3)).
Results follow the supplied seed order. Undefined statistics use None
and serialize as JSON null.

Samples must be nonempty lists or tuples of finite built-in ints or floats
(no bools). Invalid inputs and unrepresentable differences, ratios or sample
deviations raise ValueError. Means and sample deviations use math.fsum with
a fallback to statistics for intermediate overflow, underflow of the
variance or loss of precision from rounding the mean. A single observation
has no sample standard deviation, so its stdev_sample is None.

Quantiles use Hyndman-Fan type 7. For q in [0, 1], interpolate linearly
between adjacent sorted observations at zero-based position (n - 1) * q.
quantile_sorted assumes ascending order. quantile sorts a copy.
Quantiles are floats. Distinct large integers may have the same float
representation, while min and max retain the original sample values.

paired_comparison returns the following fields.

* n, lower_is_better and seed identify the pair count and settings.
* candidate_win_count counts strict improvements. tie_count counts equal
  pairs. candidate_win_rate divides wins by n. Ties and pairs with zero
  divisors still count toward n.
* mean_diff and median_diff describe baseline minus candidate in either
  direction. Positive differences favor the candidate for elapsed times.
* median_ratio, p10_ratio and p90_ratio describe individual pair ratios.
  Use baseline / candidate for lower_is_better and candidate / baseline
  otherwise. For positive denominators, a ratio > 1 always favors the
  candidate. Negative denominators are allowed and reverse that inequality.
  Wins always use direct comparisons. ratio_skipped_count counts zero
  denominators. All three quantiles are None if no ratios remain.
* ratio_summary groups count (valid ratios), skipped_count and the same
  three ratio quantiles. ratio_of_medians divides the two full-series
  medians in the selected direction, or is None for a zero median divisor.
* bootstrap_samples counts resamples (100 to 100000 inclusive). One local
  random.Random instance initialized with the integer seed draws n indices
  with replacement per resample via randrange(n). Each index selects both
  the difference and the ratio. bootstrap_ok_ratio counts resamples with
  at least one valid ratio and bootstrap_skipped counts those with none.
  Every resample contributes a difference median.
* median_diff_ci95 and median_ratio_ci95 are [2.5%, 97.5%] percentile
  intervals of the respective bootstrap medians. The ratio interval is
  None when no resample produced a ratio.

Run the CPU suite from the repository root with Python 3.13. It includes
5,000 pairs resampled 2,000 times and has no wall-clock threshold.

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_paired_bench_stats.py" -v
"""

import math
import random
import statistics
import sys


def _validate_samples(xs, *, name="samples", allow_empty=False, min_len=1):
    """Allow an empty sequence only by opt-in. Apply min_len to nonempty inputs."""
    if not isinstance(xs, (list, tuple)):
        raise ValueError(f"{name} must be a list or tuple")
    if not xs and allow_empty:
        return
    if not xs or len(xs) < min_len:
        raise ValueError(f"{name} too short")
    for index, value in enumerate(xs):
        if type(value) not in (int, float):
            raise ValueError(f"{name}[{index}] must be an int or float")
        try:
            finite = math.isfinite(value)
        except OverflowError:
            raise ValueError(f"{name}[{index}] outside float range") from None
        if not finite:
            raise ValueError(f"{name}[{index}] non-finite")


def _interpolate(vals, q):
    """Type 7 quantile of already validated, sorted observations."""
    n = len(vals)
    pos = (n - 1) * q
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    if lo == hi:
        return float(vals[lo])
    left, right = float(vals[lo]), float(vals[hi])
    if left == right:
        return left
    frac = pos - lo
    if max(abs(left), abs(right)) <= sys.float_info.min:
        # Interpolate in units of the smallest float so neither product
        # rounds to zero before the two terms are added.
        unit = math.ulp(0.0)
        return ((left / unit) * (1.0 - frac) + (right / unit) * frac) * unit
    return left * (1.0 - frac) + right * frac


def _validate_q(q):
    if type(q) not in (int, float) or not 0.0 <= q <= 1.0:
        raise ValueError("q must be a finite number in [0, 1]")


def quantile_sorted(sorted_vals: list, q: float) -> float:
    """Return a linear quantile assuming sorted_vals is in ascending order."""
    _validate_samples(sorted_vals, name="sorted_vals")
    _validate_q(q)
    return _interpolate(sorted_vals, q)


def quantile(values: list, q: float) -> float:
    """Return a linear quantile without changing the order of values."""
    _validate_samples(values, name="values")
    _validate_q(q)
    return _interpolate(sorted(values), q)


def _mean(vals):
    try:
        return math.fsum(vals) / len(vals)
    except OverflowError:
        # The sum can exceed the float range even when the mean fits.
        return float(statistics.mean(vals))


def _sample_stdev(vals, mean):
    n = len(vals)
    if n < 2:
        return None
    if vals[0] == vals[-1]:  # vals is sorted
        return 0.0
    try:
        variance = math.fsum((x - mean) ** 2 for x in vals) / (n - 1)
        # A rounded mean can shift the variance by the squared rounding
        # error. Use exact accumulation if that could affect its last bit.
        if (
            sys.float_info.min <= variance < math.inf
            and math.ulp(mean) ** 2 <= math.ulp(variance)
        ):
            return math.sqrt(variance)
    except OverflowError:
        pass
    # statistics.stdev takes the square root before converting to float.
    try:
        return statistics.stdev(vals)
    except OverflowError:
        raise ValueError("stdev_sample outside float range") from None


def summary_stats(values: list) -> dict:
    """Summarize one nonempty series using the n - 1 sample variance divisor."""
    _validate_samples(values, name="values")
    vals = sorted(values)
    mean = _mean(vals)
    return {
        "n": len(vals),
        "min": vals[0],
        "max": vals[-1],
        "mean": mean,
        "median": _interpolate(vals, 0.5),
        "p10": _interpolate(vals, 0.10),
        "p25": _interpolate(vals, 0.25),
        "p75": _interpolate(vals, 0.75),
        "p90": _interpolate(vals, 0.90),
        "p95": _interpolate(vals, 0.95),
        "stdev_sample": _sample_stdev(vals, mean),
    }


def _ratio(numerator, divisor, index=None):
    if divisor == 0:
        return None
    ratio = numerator / divisor
    if not math.isfinite(ratio):
        location = "ratio_of_medians" if index is None else f"pair_ratios[{index}]"
        raise ValueError(f"{location} outside float range")
    return ratio


def _ci95(medians):
    if not medians:
        return None
    medians.sort()
    return [_interpolate(medians, 0.025), _interpolate(medians, 0.975)]


def _bootstrap(diffs, pair_ratios, bootstrap_samples, seed):
    """Resample whole pairs, preserving the positions of missing ratios."""
    rng = random.Random(seed)
    n = len(diffs)
    diff_medians = []
    ratio_medians = []
    for _ in range(bootstrap_samples):
        sampled_diffs = []
        sampled_ratios = []
        for _ in range(n):
            index = rng.randrange(n)
            sampled_diffs.append(diffs[index])
            ratio = pair_ratios[index]
            if ratio is not None:
                sampled_ratios.append(ratio)
        sampled_diffs.sort()
        diff_medians.append(_interpolate(sampled_diffs, 0.5))
        if sampled_ratios:
            sampled_ratios.sort()
            ratio_medians.append(_interpolate(sampled_ratios, 0.5))
    return {
        "bootstrap_samples": bootstrap_samples,
        "bootstrap_ok_ratio": len(ratio_medians),
        "bootstrap_skipped": bootstrap_samples - len(ratio_medians),
        "median_diff_ci95": _ci95(diff_medians),
        "median_ratio_ci95": _ci95(ratio_medians),
    }


def paired_comparison(
    baseline,
    candidate,
    *,
    lower_is_better: bool = True,
    bootstrap_samples: int = 1000,
    seed: int = 12345,
) -> dict:
    """Compare equal-length series by index with a paired percentile bootstrap."""
    _validate_samples(baseline, name="baseline")
    _validate_samples(candidate, name="candidate")
    n = len(baseline)
    if n != len(candidate):
        raise ValueError("baseline and candidate lengths differ")
    if type(lower_is_better) is not bool:
        raise ValueError("lower_is_better must be a bool")
    if type(bootstrap_samples) is not int or not 100 <= bootstrap_samples <= 100000:
        raise ValueError("bootstrap_samples must be an integer in [100, 100000]")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")

    diffs = [a - b for a, b in zip(baseline, candidate)]
    _validate_samples(diffs, name="diffs")
    numerators, denominators = (baseline, candidate) if lower_is_better else (candidate, baseline)
    wins = sum(a > b for a, b in zip(numerators, denominators))
    ties = sum(a == b for a, b in zip(baseline, candidate))
    pair_ratios = [_ratio(a, b, i) for i, (a, b) in enumerate(zip(numerators, denominators))]
    ratios = sorted(r for r in pair_ratios if r is not None)
    skipped = n - len(ratios)
    ratio_quantiles = {
        "median_ratio": _interpolate(ratios, 0.5) if ratios else None,
        "p10_ratio": _interpolate(ratios, 0.10) if ratios else None,
        "p90_ratio": _interpolate(ratios, 0.90) if ratios else None,
    }
    ratio_of_medians = _ratio(
        _interpolate(sorted(numerators), 0.5), _interpolate(sorted(denominators), 0.5)
    )
    return {
        "n": n,
        "lower_is_better": lower_is_better,
        "seed": seed,
        "candidate_win_count": wins,
        "tie_count": ties,
        "candidate_win_rate": wins / n,
        "mean_diff": _mean(diffs),
        "median_diff": _interpolate(sorted(diffs), 0.5),
        "ratio_skipped_count": skipped,
        "ratio_summary": {"count": len(ratios), "skipped_count": skipped, **ratio_quantiles},
        "ratio_of_medians": ratio_of_medians,
        **ratio_quantiles,
        **_bootstrap(diffs, pair_ratios, bootstrap_samples, seed),
    }


def deterministic_seed_sensitivity(
    baseline, candidate, *, seeds=(1, 2, 3), bootstrap_samples=500
) -> list[dict]:
    """Return independent comparisons in the caller's seed order."""
    return [
        paired_comparison(baseline, candidate, seed=seed, bootstrap_samples=bootstrap_samples)
        for seed in seeds
    ]

"""CPU reference sampler for a small vocabulary, using only the standard library.

Token IDs are positions in a nonempty vector. Inputs are never mutated. NaN
is invalid, -inf masks a token, and at least one token must be unmasked.
If +inf occurs, only the +inf entries share probability mass, equally.

The optional filter_values mapping supplies raw logit overrides by ID, e.g.
{2: -math.inf} masks ID 2 before processing. The order after that is fixed:

1. Apply the sign-aware repetition penalty once per distinct recent ID.
2. Divide scores by temperature. If division overflows, first subtract the
   largest finite score, a common shift that preserves the distribution.
3. Keep scores >= max_score + log(min_p) when min_p is positive.
4. Keep at most top_k scores when top_k is positive.
5. Recompute probabilities on the survivors. At top_p < 1 keep the shortest
   nonempty prefix whose cumulative probability reaches or exceeds top_p.

Both ranking steps use (-score, ID). Ties enter one at a time in ascending
ID order, including at the nucleus boundary. Every filter preserves a winner.
At temperature zero, filtering stops after step 1 and sampling takes the
first maximum without drawing randomness. Its probability is exactly one.

Pass a shared random.Random(seed) for reproducible draws in token ID order.
Each positive-temperature draw consumes one random number. Intervals are
left-inclusive and right-exclusive. At an exact boundary the next token
with positive mass wins, skipping any masked entries. Both sampling and
top-p normalize compensated sums of weights to avoid rounding each term.

For V logits and R recent IDs, a draw costs O(V + R) time, or O(V log V + R)
with ranking, and O(V) extra space. Batch sampling processes one row at a time.

Example with a rolling history (reuse the same seed and history for replay):
    rng = random.Random(1234)
    cfg = SamplerConfig(temperature=0.8, repetition_penalty=1.2, top_p=0.9)
    history = []
    for row in ([2, 1, 0], [1, 2, 0]):
        history.append(sample(row, cfg, rng=rng, recent_tokens=history[-3:]))

CLI example (prints one token ID, repeat --recent for multiple IDs):
    python -B python/cuda_a770/_sampler.py --seed 1234 --top-k 2 -- 1 2 3
Use -- before the logits to pass negative values such as -inf.

Run the CPU tests from the repository root. Append -k test_extended_ to
run only the five boundary, combined-filter and replay tests.
    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_sampler.py" -v
"""

import argparse
import math
import random
from bisect import bisect_right
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass


def _number(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is outside float range") from exc
    if math.isnan(value):
        raise ValueError(f"{name} cannot be NaN")
    return value


def _check_penalty(penalty: float) -> None:
    value = _number(penalty, "repetition_penalty")
    if not 0 < value < math.inf:
        raise ValueError("repetition_penalty must be finite and positive")


@dataclass(frozen=True)
class SamplerConfig:
    """Zero top_k, unit top_p and zero min_p disable their respective filters."""

    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    min_p: float = 0.0
    repetition_penalty: float = 1.0

    def __post_init__(self) -> None:
        if not 0 <= _number(self.temperature, "temperature") < math.inf:
            raise ValueError("temperature must be finite and nonnegative")
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int) or self.top_k < 0:
            raise ValueError("top_k must be a nonnegative integer")
        if not 0 < _number(self.top_p, "top_p") <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if not 0 <= _number(self.min_p, "min_p") <= 1:
            raise ValueError("min_p must be in [0, 1]")
        _check_penalty(self.repetition_penalty)


def _check_id(token_id: int, size: int) -> None:
    if isinstance(token_id, bool) or not isinstance(token_id, int) or not 0 <= token_id < size:
        raise ValueError(f"token ID must be an integer in [0, {size})")


def _copy_logits(logits: Sequence[float]) -> list[float]:
    scores = [_number(x, "logit") for x in logits]
    if not scores:
        raise ValueError("logits cannot be empty")
    return scores


def _prepare_logits(
    logits: Sequence[float],
    recent_tokens: Iterable[int],
    penalty: float,
    filter_values: dict[int, float] | None = None,
) -> list[float]:
    scores = _copy_logits(logits)
    if filter_values is not None:
        for i, value in filter_values.items():
            _check_id(i, len(scores))
            scores[i] = _number(value, "filter value")

    seen = set()
    for i in recent_tokens:
        _check_id(i, len(scores))
        if penalty != 1.0 and i not in seen:
            seen.add(i)
            scores[i] = scores[i] * penalty if scores[i] < 0 else scores[i] / penalty
    if max(scores) == -math.inf:
        raise ValueError("all logits are masked")
    return scores


def apply_repetition_penalty(
    logits: Sequence[float], recent_tokens: Iterable[int], penalty: float = 1.0
) -> list[float]:
    """Multiply negative scores and divide others, deduplicating IDs with a set.

    Each recent ID is penalized once. Even with penalty 1, all IDs are checked.
    """
    _check_penalty(penalty)
    return _prepare_logits(logits, recent_tokens, penalty)


def _weights(scores: list[float]) -> list[float]:
    """Unnormalized softmax weights, with maximum weight exactly one."""
    peak = max(scores)
    if peak == -math.inf:
        raise ValueError("all logits are masked")
    if peak == math.inf:
        return [1.0 if x == math.inf else 0.0 for x in scores]
    return [math.exp(x - peak) for x in scores]


def _softmax(scores: list[float]) -> list[float]:
    weights = _weights(scores)
    total = math.fsum(weights)
    return [w / total for w in weights]


def softmax_probs(logits: Sequence[float]) -> list[float]:
    """Stable softmax. -inf has zero probability and +inf entries split all mass."""
    return _softmax(_copy_logits(logits))


def _scale(scores: list[float], temperature: float) -> list[float]:
    if temperature == 1.0:
        return scores
    scaled = [x / temperature for x in scores]
    # Tiny temperatures can turn distinct finite scores into tied infinities.
    # A common shift preserves softmax and all subsequent ranking decisions.
    if temperature < 1 and any(
        math.isfinite(x) and math.isinf(y) for x, y in zip(scores, scaled)
    ):
        peak = max(x for x in scores if math.isfinite(x))
        return [(x - peak) / temperature for x in scores]
    return scaled


def _cumulative_probs(scores: list[float]) -> Iterator[float]:
    """Yield each prefix mass divided by the full mass, in input order."""
    weights = _weights(scores)
    total = math.fsum(weights)
    mass = correction = 0.0
    for weight in weights:
        # Neumaier summation also handles an unsorted row where the next
        # weight can exceed the entire prefix accumulated so far.
        updated = mass + weight
        if mass >= weight:
            correction += (mass - updated) + weight
        else:
            correction += (weight - updated) + mass
        mass = updated
        yield (mass + correction) / total


def _nucleus_size(ranked_scores: list[float], top_p: float) -> int:
    for count, cumulative in enumerate(_cumulative_probs(ranked_scores), 1):
        if cumulative >= top_p:
            return count
    return len(ranked_scores)


def filter_logits(
    logits: Sequence[float],
    cfg: SamplerConfig,
    *,
    recent_tokens: Iterable[int] = (),
    filter_values: dict[int, float] | None = None,
) -> list[float]:
    """Return a copy with exclusions set to -inf.

    After optional raw overrides, apply repetition penalty, temperature,
    min-p, top-k, then top-p, in that order. Both rankings prefer lower IDs
    on ties. Nucleus includes the first item reaching the threshold, without
    extending to later ties. Zero temperature returns only penalized scores.
    """
    scores = _prepare_logits(logits, recent_tokens, cfg.repetition_penalty, filter_values)
    if cfg.temperature == 0:
        return scores
    scores = _scale(scores, cfg.temperature)
    if cfg.min_p > 0:
        threshold = max(scores) + math.log(cfg.min_p)
        scores = [x if x >= threshold else -math.inf for x in scores]

    if 0 < cfg.top_k < len(scores) or cfg.top_p < 1:
        ranked = sorted(
            (i for i, x in enumerate(scores) if x != -math.inf),
            key=lambda i: (-scores[i], i),
        )
        keep = min(cfg.top_k, len(ranked)) if cfg.top_k else len(ranked)
        if cfg.top_p < 1:
            keep = _nucleus_size([scores[i] for i in ranked[:keep]], cfg.top_p)
        for i in ranked[keep:]:
            scores[i] = -math.inf
    return scores


def _greedy(logits: Sequence[float], cfg: SamplerConfig, recent_tokens: Iterable[int]) -> int:
    scores = _prepare_logits(logits, recent_tokens, cfg.repetition_penalty)
    return scores.index(max(scores))


def sample(
    logits: Sequence[float],
    cfg: SamplerConfig = SamplerConfig(),
    *,
    rng: random.Random | None = None,
    recent_tokens: Iterable[int] = (),
) -> int:
    """Draw once, or take the first penalized maximum at zero temperature.

    Greedy sampling ignores min-p, top-k and top-p and does not advance rng.
    """
    if cfg.temperature == 0:
        return _greedy(logits, cfg, recent_tokens)
    scores = filter_logits(logits, cfg, recent_tokens=recent_tokens)
    if rng is None:
        rng = random.Random()
    # Right insertion skips zero-width intervals, even when the draw is 0.
    i = bisect_right(list(_cumulative_probs(scores)), rng.random())
    if i < len(scores):
        return i
    # Rounding can leave the last cumulative value just below one.
    probs = _softmax(scores)
    return next(j for j in reversed(range(len(probs))) if probs[j] > 0)


def sample_batch(
    list_of_logits: Iterable[Sequence[float]],
    cfg: SamplerConfig = SamplerConfig(),
    rng: random.Random | None = None,
) -> list[int]:
    """Sample rows sequentially from a single random stream."""
    if rng is None:
        rng = random.Random()
    return [sample(row, cfg, rng=rng) for row in list_of_logits]


def probability_of(
    logits: Sequence[float],
    token_id: int,
    cfg: SamplerConfig = SamplerConfig(),
    *,
    recent_tokens: Iterable[int] = (),
) -> float:
    """Return the sampling probability, including the greedy point mass."""
    _check_id(token_id, len(logits))
    if cfg.temperature == 0:
        return float(token_id == _greedy(logits, cfg, recent_tokens))
    return _softmax(filter_logits(logits, cfg, recent_tokens=recent_tokens))[token_id]


def _main() -> None:
    parser = argparse.ArgumentParser(description="Sample one token ID from logits.")
    parser.add_argument("logits", nargs="+", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--recent", type=int, action="append", default=[])
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    args = parser.parse_args()
    try:
        cfg = SamplerConfig(
            args.temperature, args.top_k, args.top_p, args.min_p, args.repetition_penalty
        )
        print(sample(args.logits, cfg, rng=random.Random(args.seed), recent_tokens=args.recent))
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    _main()

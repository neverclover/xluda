"""Incremental beam search over caller-supplied log probabilities.

Start with one empty path of score 0. Each step consumes one row per active
path, in active order. Rows have equal positive width within a step. Width
may change between steps. A finite int or float adds to the raw path score,
and -inf masks a token. Invalid input or raw score overflow raises ValueError
before any state changes. All active paths have length step_count.

For a child of generated length L, rank its raw sum S by
S / (((5 + L) / 5.0) ** length_penalty). Only the raw sum carries forward.
Select the global num_beams best non-EOS children by ascending
(-penalized_score, parent_index, token_id). Every unmasked EOS completes a
path, including EOS in both the tokens and L. The finished pool retains the
best max(4 * num_beams, 32) paths. Both retention and final ranking use
(-penalized_score, tokens), with lexicographic token tuples breaking ties.

With early_stopping=False stop only on an empty active set or at
max_new_tokens. With early_stopping=True also stop as soon as at least
num_beams paths have finished. Further steps raise RuntimeError. best()
and top(n) merge finished and active paths at any time, including after
early stopping. top() defaults to num_beams. Each result reports token_ids,
raw score, penalized_score, path length, search steps and search-wide done.
If all paths disappear under masking, top() is empty and best() reports an
empty path with both scores -inf. Results contain only generated tokens.
run_beam_search(fn, config, prompt_ids) passes fresh prompt-plus-path lists
to fn, beginning with just [list(prompt_ids)].

For manual decoding, supply the next matrix in the current active order.
An all-masked row contributes no children. Recheck len(state.active) after
each step because the next batch can shrink and later regain its full size.
For example, a single surviving parent can supply both winning paths.

    >>> state = BeamSearchState(BeamSearchConfig(2, 3, eos_token_id=2))
    >>> state.step([[-0.25, -0.5, -1.0]])
    >>> state.step([[float("-inf")] * 3, [-0.25, -0.5, -1.0]])
    >>> [beam.tokens for beam in state.active]
    [(1, 0), (1, 1)]
    >>> state.top(1)[0]["token_ids"]
    [1, 0]

Each call to top(n) returns fresh dictionaries and token lists. With one
beam, zero length penalty and EOS masked until the final step, expansion
follows the greedy argmax, taking the smallest token ID on ties. An unmasked
EOS always competes separately in the finished pool, even with one beam.

With B beams, vocabulary V and new length L, one step costs
O(B*V*log(B+1) + B*L*log(B+1)) time, including worst-case tuple comparisons.
Streaming selection uses O(B) candidate slots. Paths occupy O(B*L) space
excluding caller inputs. Treat the exposed active and finished lists as
read-only. Individual paths are immutable.

CLI from the repository root (one JSON matrix per stdin line, null masks a
token). For example, run

    python -B python/cuda_a770/_beam_search.py --num-beams 2 --max-new-tokens 2 --eos-token-id 2

and supply these two lines

    [[-0.5, -1.0, -3.0]]
    [[-1.0, -0.1], [-0.2, -0.4]]

The CLI prints the best result as JSON. Infinite scores use the strings
"-Infinity" and "Infinity". Optional flags are --length-penalty FLOAT and
--early-stopping.

Run all CPU tests from the repository root with

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_beam_search.py" -v

Append -k BeamSearchBoundaryTests to run just the boundary and stress cases.
"""

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from heapq import nsmallest
import math


def _check_int(name: str, value: int, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _number(value: float, name: str, *, allow_mask: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise ValueError(f"{name} must be a float or int")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds float range") from exc
    if not math.isfinite(value) and not (allow_mask and value == -math.inf):
        raise ValueError(f"invalid non-finite {name}")
    return value


def _scorer(length: int, alpha: float) -> Callable[[float], float]:
    """Share one divisor across all candidates of this length."""
    base = (5 + length) / 5.0
    try:
        divisor = base ** alpha
    except OverflowError:
        divisor = math.inf
    if 0.0 < divisor < math.inf:
        return lambda score: score / divisor

    # Extreme finite exponents can overflow or underflow the divisor even
    # when the quotient is representable. Keep zero exact in either case.
    log_divisor = alpha * math.log(base)

    def scaled(score: float) -> float:
        if score == 0.0:
            return score
        try:
            magnitude = math.exp(math.log(abs(score)) - log_divisor)
        except OverflowError:
            magnitude = math.inf
        return math.copysign(magnitude, score)

    return scaled


@dataclass(frozen=True, slots=True)
class BeamSearchConfig:
    num_beams: int
    max_new_tokens: int
    eos_token_id: int
    length_penalty: float = 1.0
    early_stopping: bool = False

    def __post_init__(self) -> None:
        _check_int("num_beams", self.num_beams, 1)
        _check_int("max_new_tokens", self.max_new_tokens, 1)
        _check_int("eos_token_id", self.eos_token_id, 0)
        _number(self.length_penalty, "length_penalty")
        if not isinstance(self.early_stopping, bool):
            raise ValueError("early_stopping must be a bool")


@dataclass(frozen=True, slots=True)
class _Path:
    tokens: tuple[int, ...]

    @property
    def token_ids(self) -> tuple[int, ...]:
        return self.tokens


@dataclass(frozen=True, slots=True)
class ActiveBeam(_Path):
    cum_logprob: float
    parent_index: int | None = None


@dataclass(frozen=True, slots=True)
class FinishedBeam(_Path):
    score: float
    penalized_score: float


def _rank(beam: FinishedBeam) -> tuple[float, tuple[int, ...]]:
    return -beam.penalized_score, beam.tokens


class BeamSearchState:
    """A single decoding session. Supply log probabilities in active order."""

    def __init__(self, config: BeamSearchConfig) -> None:
        self.config = config
        self.active = [ActiveBeam((), 0.0)]
        self.finished: list[FinishedBeam] = []
        self.step_count = 0
        self.done = False

    def step(self, next_token_logprobs: Sequence[Sequence[float]]) -> None:
        if self.done:
            raise RuntimeError("beam search has already finished")
        rows = next_token_logprobs
        if not isinstance(rows, Sequence) or len(rows) != len(self.active):
            raise ValueError("expected one row per active beam")
        if any(not isinstance(row, Sequence) or isinstance(row, str) for row in rows):
            raise ValueError("each row must be a sequence of log probabilities")
        width = len(rows[0])
        if not width or any(len(row) != width for row in rows):
            raise ValueError("rows must have the same positive width")

        config = self.config
        length = self.step_count + 1
        penalize = _scorer(length, config.length_penalty)
        finished = self.finished.copy()

        def candidates() -> Iterator[tuple[float, int, int, float]]:
            for parent, (beam, row) in enumerate(zip(self.active, rows)):
                for token, value in enumerate(row):
                    lp = _number(value, "log probability", allow_mask=True)
                    if lp == -math.inf:
                        continue
                    score = beam.cum_logprob + lp
                    if not math.isfinite(score):
                        raise ValueError("cumulative log probability exceeds float range")
                    ranked = penalize(score)
                    if token == config.eos_token_id:
                        finished.append(FinishedBeam(beam.tokens + (token,), score, ranked))
                    else:
                        # The first three fields uniquely identify the rank.
                        yield -ranked, parent, token, score

        # Exhaust the stream, including low-ranked EOS and late validation
        # errors, before publishing any part of the next state.
        winners = nsmallest(config.num_beams, candidates())
        active = [
            ActiveBeam(self.active[parent].tokens + (token,), score, parent)
            for _, parent, token, score in winners
        ]
        finished.sort(key=_rank)
        del finished[max(4 * config.num_beams, 32):]
        done = (
            not active
            or length >= config.max_new_tokens
            or (config.early_stopping and len(finished) >= config.num_beams)
        )
        self.active, self.finished = active, finished
        self.step_count, self.done = length, done

    def top(self, n: int | None = None) -> list[dict]:
        """Return up to n ranked results, each with a fresh token list."""
        if n is None:
            n = self.config.num_beams
        _check_int("n", n, 0)
        penalize = _scorer(self.step_count, self.config.length_penalty)
        pool = self.finished + [
            FinishedBeam(beam.tokens, beam.cum_logprob, penalize(beam.cum_logprob))
            for beam in self.active
        ]
        return [
            {
                "token_ids": list(beam.tokens),
                "score": beam.score,
                "penalized_score": beam.penalized_score,
                "length": len(beam.tokens),
                "steps": self.step_count,
                "done": self.done,
            }
            for beam in nsmallest(n, pool, key=_rank)
        ]

    def best(self) -> dict:
        """Return the current winner, or a score of -inf for an empty pool."""
        results = self.top(1)
        if results:
            return results[0]
        return {
            "token_ids": [],
            "score": -math.inf,
            "penalized_score": -math.inf,
            "length": 0,
            "steps": self.step_count,
            "done": self.done,
        }


def run_beam_search(
    logits_fn: Callable[[list[list[int]]], Sequence[Sequence[float]]],
    config: BeamSearchConfig,
    prompt_ids: Sequence[int] = (),
) -> dict:
    """Call logits_fn for log probabilities until the search terminates."""
    state = BeamSearchState(config)
    prompt = list(prompt_ids)
    while not state.done:
        sequences = [prompt + list(beam.tokens) for beam in state.active]
        state.step(logits_fn(sequences))
    return state.best()


def _main() -> None:
    import argparse
    import json
    import sys

    parser = argparse.ArgumentParser(description="Decode one JSON log-probability matrix per line")
    parser.add_argument("--num-beams", type=int, required=True)
    parser.add_argument("--max-new-tokens", type=int, required=True)
    parser.add_argument("--eos-token-id", type=int, required=True)
    parser.add_argument("--length-penalty", type=float, default=1.0)
    parser.add_argument("--early-stopping", action="store_true")
    args = parser.parse_args()
    try:
        state = BeamSearchState(BeamSearchConfig(**vars(args)))
        while not state.done:
            line = sys.stdin.readline()
            if not line:
                raise ValueError(f"missing input for step {state.step_count + 1}")
            rows = json.loads(line)
            if not isinstance(rows, list) or not all(isinstance(row, list) for row in rows):
                raise ValueError("expected a JSON matrix")
            state.step([[-math.inf if lp is None else lp for lp in row] for row in rows])
    except ValueError as exc:
        parser.error(str(exc))
    result = state.best()
    for field in ("score", "penalized_score"):
        if math.isinf(result[field]):
            result[field] = "-Infinity" if result[field] < 0 else "Infinity"
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    _main()

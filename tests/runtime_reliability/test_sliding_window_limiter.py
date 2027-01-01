"""CPU-only boundary, replay and brute-force tests for SlidingWindowLimiter."""

import importlib.util
import random
import sys
import unittest
from copy import deepcopy
from pathlib import Path


TARGET = Path(__file__).resolve().parents[2] / "tools/sliding_window_limiter.py"
spec = importlib.util.spec_from_file_location("runtime_sliding_window_limiter", TARGET)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)
SlidingWindowLimiter = mod.SlidingWindowLimiter


class TestSlidingWindowLimiter(unittest.TestCase):
    def test_half_open_window_at_99_and_100(self):
        limiter = SlidingWindowLimiter(window_ms=100, limit=2)
        self.assertTrue(limiter.allow("k", 1, 0)["allowed"])
        second = limiter.allow("k", 1, 99)
        self.assertTrue(second["allowed"])
        self.assertEqual((second["window_count"], second["used_weight"]), (2, 2))
        self.assertEqual(limiter._states["k"].events, [(0, 1), (99, 1)])
        self.assertEqual(limiter.inspect("k", now_ms=99)["window_count"], 2)
        self.assertEqual(limiter.inspect("k", now_ms=100)["window_count"], 1)
        third = limiter.allow("k", 1, 100)
        self.assertTrue(third["allowed"])
        self.assertEqual((third["window_count"], third["used_weight"]), (2, 2))
        self.assertEqual(limiter._states["k"].events, [(99, 1), (100, 1)])

    def test_weighted_decisions_and_default_cost(self):
        limiter = SlidingWindowLimiter(window_ms=50, limit=5)
        self.assertEqual(
            limiter.allow("k", cost=3, now_ms=10),
            {
                "allowed": True, "key": "k", "cost": 3, "now_ms": 10,
                "used_weight": 3, "remaining_weight": 2,
                "retry_after_ms": 0, "window_count": 1,
            },
        )
        self.assertEqual(limiter.allow("k", now_ms=10)["used_weight"], 4)
        self.assertEqual(
            limiter.allow("k", 2, 11),
            {
                "allowed": False, "key": "k", "cost": 2, "now_ms": 11,
                "used_weight": 4, "remaining_weight": 1,
                "retry_after_ms": 49, "window_count": 2,
            },
        )

    def test_retry_needs_multiple_weights_with_tied_expirations(self):
        limiter = SlidingWindowLimiter(window_ms=100, limit=10)
        for t, cost in [(0, 2), (10, 3), (10, 1), (30, 4)]:
            self.assertTrue(limiter.allow("k", cost, t)["allowed"])
        self.assertEqual(limiter.allow("k", 6, 50)["retry_after_ms"], 60)
        early = limiter.allow("k", 6, 109)
        self.assertFalse(early["allowed"])
        self.assertEqual((early["used_weight"], early["retry_after_ms"]), (8, 1))
        on_time = limiter.allow("k", 6, 110)
        self.assertTrue(on_time["allowed"])
        self.assertEqual((on_time["window_count"], on_time["used_weight"]), (2, 10))

    def test_retry_round_trip_for_100_random_windows(self):
        rng = random.Random(2701)
        possible = 0
        for case in range(100):
            window = rng.randint(30, 300)
            limit = rng.randint(5, 40)
            limiter = SlidingWindowLimiter(window_ms=window, limit=limit)
            with self.subTest(case=case, window=window, limit=limit):
                # All attempts lie in one window. Even unit costs must overflow.
                times = sorted(rng.randrange(window) for _ in range(limit + 1))
                for now in times:
                    cost = rng.randint(1, 15)
                    result = limiter.allow("k", cost, now)
                    if not result["allowed"]:
                        break
                else:
                    self.fail("limit + 1 positive costs fit in a single window")

                delay = result["retry_after_ms"]
                if cost > limit:
                    self.assertIsNone(delay)
                    continue
                possible += 1
                self.assertGreater(delay, 0)
                self.assertLessEqual(delay, window)
                self.assertEqual(limiter.allow("k", cost, now), result)
                early = limiter.allow("k", cost, now + delay - 1)
                self.assertFalse(early["allowed"])
                self.assertEqual(early["retry_after_ms"], 1)
                self.assertTrue(limiter.allow("k", cost, now + delay)["allowed"])
        self.assertGreater(possible, 0)
        self.assertLess(possible, 100)

    def test_500_requests_against_millisecond_search(self):
        rng = random.Random(5147)
        window, limit = 83, 13
        limiter = SlidingWindowLimiter(window_ms=window, limit=limit)
        # The oracle keeps every admission as an absolute expiry and a weight.
        # It never prunes the list or computes a prefix sum.
        history = {key: [] for key in "abcde"}
        clocks = dict.fromkeys(history, 0)
        rejected = 0
        for step in range(500):
            key = rng.choice("abcde")
            clocks[key] += rng.randint(0, 4)
            now = clocks[key]
            cost = rng.randint(1, 6)
            log = history[key]
            with self.subTest(step=step, key=key, now=now, cost=cost):
                for delay in range(4 * window + 1):
                    used = sum(w for expiry, w in log if expiry > now + delay)
                    if used + cost <= limit:
                        break
                else:
                    self.fail("a request within the limit must eventually fit")
                if delay == 0:
                    log.append((now + window, cost))
                else:
                    rejected += 1
                active = [w for expiry, w in log if expiry > now]
                self.assertEqual(
                    limiter.allow(key, cost, now),
                    {
                        "allowed": delay == 0, "key": key, "cost": cost,
                        "now_ms": now, "used_weight": sum(active),
                        "remaining_weight": limit - sum(active),
                        "retry_after_ms": delay, "window_count": len(active),
                    },
                )
        self.assertGreaterEqual(rejected, 200)

    def test_rejection_does_not_commit_pruning_or_advance_time(self):
        limiter = SlidingWindowLimiter(window_ms=100, limit=6)
        limiter.allow("k", 1, 0)
        limiter.allow("k", 4, 80)
        t = 100
        preview = limiter.inspect("k", now_ms=t + 50)
        before = limiter.stats("k")
        log = deepcopy(limiter._states["k"].events)
        denied = limiter.allow("k", 3, t)
        self.assertFalse(denied["allowed"])
        self.assertEqual((denied["used_weight"], denied["window_count"]), (4, 1))
        self.assertEqual(limiter.inspect("k", now_ms=t + 50), preview)
        self.assertEqual(limiter._states["k"].events, log)
        self.assertEqual(limiter.stats("k"), {**before, "rejected_count": 1})
        # A call between the last acceptance and the rejection still sees t=0.
        earlier = limiter.allow("k", 1, 99)
        self.assertTrue(earlier["allowed"])
        self.assertEqual(earlier["used_weight"], 6)

    def test_oversize_request_never_fits_or_sets_the_clock(self):
        limiter = SlidingWindowLimiter(window_ms=20, limit=3)
        for now in (0, 20, 10**18):
            result = limiter.allow("k", 4, now)
            self.assertFalse(result["allowed"])
            self.assertIsNone(result["retry_after_ms"])
            self.assertEqual(result["remaining_weight"], 3)
        self.assertEqual(
            limiter.stats("k"),
            {
                "accepted_count": 0, "rejected_count": 3,
                "window_events_stored": 0, "last_now_ms": None,
            },
        )
        self.assertTrue(limiter.allow("k", 3, 0)["allowed"])
        self.assertIsNone(limiter.allow("k", 4, 0)["retry_after_ms"])

    def test_capacity_and_time_are_independent_per_key(self):
        limiter = SlidingWindowLimiter(window_ms=100, limit=1)
        self.assertTrue(limiter.allow("a", 1, 0)["allowed"])
        self.assertFalse(limiter.allow("a", 1, 0)["allowed"])
        self.assertTrue(limiter.allow("b", 1, 0)["allowed"])
        self.assertTrue(limiter.allow("a", 1, 1000)["allowed"])
        self.assertEqual(limiter.allow("c", 1, 5)["used_weight"], 1)
        self.assertEqual(limiter.allow("b", 1, 5)["retry_after_ms"], 95)
        before = deepcopy(limiter._states)
        with self.assertRaises(ValueError):
            limiter.allow("a", 1, 99)
        self.assertEqual(limiter._states, before)

    def test_inspect_filters_both_endpoints_without_side_effects(self):
        limiter = SlidingWindowLimiter(window_ms=100, limit=7)
        limiter.allow("k", 3, 10)
        limiter.allow("k", 2, 40)
        before = deepcopy(limiter._states)
        stats = deepcopy(limiter.stats())
        for now, used, count in [(140, 0, 0), (110, 2, 1), (40, 5, 2), (10, 3, 1), (9, 0, 0)]:
            self.assertEqual(
                limiter.inspect("k", now_ms=now),
                {
                    "used_weight": used, "remaining_weight": 7 - used,
                    "window_count": count, "limit": 7, "window_ms": 100,
                },
            )
        self.assertEqual(limiter._states, before)
        self.assertEqual(limiter.stats(), stats)
        self.assertTrue(limiter.allow("k", 1, 41)["allowed"])

    def test_unknown_key_reads_and_reset_do_not_register_it(self):
        limiter = SlidingWindowLimiter(window_ms=1, limit=1)
        self.assertEqual(limiter.inspect("missing", now_ms=0)["remaining_weight"], 1)
        self.assertEqual(
            limiter.stats("missing"),
            {
                "accepted_count": 0, "rejected_count": 0,
                "window_events_stored": 0, "last_now_ms": None,
            },
        )
        self.assertIsNone(limiter.reset("missing"))
        self.assertEqual(limiter.stats(), {})

    def test_cumulative_stats_and_decisions_are_detached(self):
        limiter = SlidingWindowLimiter(window_ms=10, limit=5)
        limiter.allow("a", 5, 0)
        limiter.allow("a", 3, 1)
        decision = limiter.allow("a", 4, 10)
        expected = {
            "accepted_count": 2, "rejected_count": 1,
            "window_events_stored": 1, "last_now_ms": 10,
        }
        self.assertEqual(limiter.stats(), {"a": expected})
        limiter.stats()["a"]["accepted_count"] = 0
        limiter.stats("a").clear()
        decision.clear()
        self.assertEqual(limiter.stats("a"), expected)
        self.assertEqual(limiter._states["a"].last_decision["used_weight"], 4)

    def test_reset_forgets_only_one_key(self):
        limiter = SlidingWindowLimiter(window_ms=10, limit=2)
        limiter.allow("a", 2, 100)
        limiter.allow("a", 1, 101)
        limiter.allow("b", 1, 101)
        other = limiter.stats("b")
        self.assertIsNone(limiter.reset("a"))
        self.assertEqual(limiter.stats(), {"b": other})
        self.assertTrue(limiter.allow("a", 2, 0)["allowed"])
        self.assertEqual(limiter.stats("a")["accepted_count"], 1)
        self.assertEqual(limiter.stats("a")["rejected_count"], 0)
        self.assertEqual(limiter.inspect("b", now_ms=101)["used_weight"], 1)

    def test_large_integer_clock_and_weights_remain_exact(self):
        big = 2**80
        limiter = SlidingWindowLimiter(window_ms=2, limit=big)
        self.assertTrue(limiter.allow("a", big, big)["allowed"])
        self.assertEqual(limiter.allow("a", 1, big + 1)["retry_after_ms"], 1)
        self.assertEqual(limiter.allow("a", 1, big + 2)["remaining_weight"], big - 1)

    def test_invalid_constructor_arguments(self):
        for bad in (0, -1, True, False, 1.0, "1", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    SlidingWindowLimiter(window_ms=bad, limit=1)
                with self.assertRaises(ValueError):
                    SlidingWindowLimiter(window_ms=1, limit=bad)

    def test_invalid_keys_on_all_operations(self):
        limiter = SlidingWindowLimiter(window_ms=10, limit=1)
        for key in ("", 0, True, b"k", [], None):
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    limiter.allow(key, now_ms=0)
                with self.assertRaises(ValueError):
                    limiter.inspect(key, now_ms=0)
                with self.assertRaises(ValueError):
                    limiter.reset(key)
                if key is not None:
                    with self.assertRaises(ValueError):
                        limiter.stats(key)
        self.assertEqual(limiter.stats(), {})

    def test_invalid_cost_never_mutates_state(self):
        limiter = SlidingWindowLimiter(window_ms=10, limit=2)
        limiter.allow("k", now_ms=0)
        before = deepcopy(limiter._states)
        for bad in (0, -1, True, False, 1.0, "1", None):
            with self.subTest(cost=bad), self.assertRaises(ValueError):
                limiter.allow("k", bad, 100)
        self.assertEqual(limiter._states, before)

    def test_invalid_or_omitted_timestamp(self):
        limiter = SlidingWindowLimiter(window_ms=10, limit=2)
        for bad in (-1, True, False, 1.0, "1", None):
            with self.subTest(now=bad):
                with self.assertRaises(ValueError):
                    limiter.allow("k", now_ms=bad)
                with self.assertRaises(ValueError):
                    limiter.inspect("k", now_ms=bad)
        with self.assertRaises(ValueError):
            limiter.allow("k")
        self.assertEqual(limiter.stats(), {})


class TestBurstAndStateTransitions(unittest.TestCase):
    def test_2000_bursty_and_sparse_steps_against_millisecond_table(self):
        rng = random.Random(8319)
        window, limit = 23, 17
        limiter = SlidingWindowLimiter(window_ms=window, limit=limit)
        # Each admission contributes to every millisecond it covers. The oracle
        # needs neither an event log nor a rule for pruning its prefix.
        loads = {key: {} for key in "abc"}
        counts = {key: {} for key in "abc"}
        expected_stats = {}
        now = 0
        for step in range(2000):
            if step % 32 == 0:
                now += rng.randint(2 * window, 8 * window)
            else:
                now += rng.choice((0, 0, 1, 2, 3))
            key = rng.choice("abc")
            cost = rng.choice((1, 2, 3, 4, 5, 8, limit, limit + 1))
            load, count = loads[key], counts[key]
            stats = expected_stats.setdefault(key, {
                "accepted_count": 0, "rejected_count": 0,
                "window_events_stored": 0, "last_now_ms": None,
            })
            delay = next(
                (d for d in range(window + 1) if load.get(now + d, 0) + cost <= limit),
                None,
            )
            if delay == 0:
                for ms in range(now, now + window):
                    load[ms] = load.get(ms, 0) + cost
                    count[ms] = count.get(ms, 0) + 1
                stats["accepted_count"] += 1
                stats["window_events_stored"] = count[now]
                stats["last_now_ms"] = now
            else:
                stats["rejected_count"] += 1

            used, active = load.get(now, 0), count.get(now, 0)
            with self.subTest(step=step, key=key, now=now, cost=cost):
                self.assertEqual(
                    limiter.allow(key, cost, now),
                    {
                        "allowed": delay == 0, "key": key, "cost": cost,
                        "now_ms": now, "used_weight": used,
                        "remaining_weight": limit - used,
                        "retry_after_ms": delay, "window_count": active,
                    },
                )
                self.assertEqual(
                    limiter.inspect(key, now_ms=now),
                    {
                        "used_weight": used, "remaining_weight": limit - used,
                        "window_count": active, "limit": limit, "window_ms": window,
                    },
                )
                self.assertEqual(limiter.stats(None), expected_stats)

    def test_same_millisecond_burst_expires_together(self):
        size = 8192
        limiter = SlidingWindowLimiter(window_ms=100, limit=size)
        for n in range(1, size + 1):
            result = limiter.allow("batch", now_ms=42)
            self.assertTrue(result["allowed"])
            self.assertEqual(result["window_count"], n)
            self.assertEqual(result["remaining_weight"], size - n)
        for cost in (1, size // 2, size):
            denied = limiter.allow("batch", cost, 42)
            self.assertFalse(denied["allowed"])
            self.assertEqual(denied["retry_after_ms"], 100)
        self.assertEqual(limiter.stats("batch")["accepted_count"], size)
        self.assertEqual(limiter.stats("batch")["rejected_count"], 3)
        self.assertEqual(limiter.allow("batch", size, 141)["retry_after_ms"], 1)
        fresh = limiter.allow("batch", size, 142)
        self.assertTrue(fresh["allowed"])
        self.assertEqual((fresh["used_weight"], fresh["window_count"]), (size, 1))

    def test_large_cost_waits_for_six_distinct_expirations(self):
        window, limit, now, cost = 64, 100, 39, 69
        events = [(0, 6), (4, 11), (6, 8), (17, 20), (23, 13), (31, 12), (34, 30)]
        limiter = SlidingWindowLimiter(window_ms=window, limit=limit)
        for timestamp, weight in events:
            self.assertTrue(limiter.allow("k", weight, timestamp)["allowed"])
        first_fit = next(
            ms for ms in range(now, now + window + 1)
            if cost + sum(w for t, w in events if ms - t < window) <= limit
        )
        self.assertEqual(first_fit, 31 + window)
        for ms in range(now, first_fit):
            denied = limiter.allow("k", cost, ms)
            self.assertFalse(denied["allowed"])
            self.assertEqual(denied["retry_after_ms"], first_fit - ms)
            self.assertEqual(limiter.stats("k")["window_events_stored"], len(events))
        decision = limiter.allow("k", cost, first_fit)
        self.assertTrue(decision["allowed"])
        self.assertEqual((decision["used_weight"], decision["window_count"]), (99, 2))

    def test_stats_none_includes_rejection_only_and_expired_keys(self):
        limiter = SlidingWindowLimiter(window_ms=10, limit=5)
        for key, cost, now, allowed in [
            ("mixed", 2, 0, True), ("denied", 6, 90, False),
            ("idle", 5, 1, True), ("mixed", 3, 4, True),
            ("mixed", 1, 9, False), ("denied", 8, 0, False),
            ("mixed", 2, 10, True), ("idle", 6, 50, False),
        ]:
            self.assertIs(limiter.allow(key, cost, now)["allowed"], allowed)
        self.assertEqual(limiter.inspect("idle", now_ms=50)["window_count"], 0)
        self.assertEqual(
            limiter.stats(None),
            {
                "mixed": {
                    "accepted_count": 3, "rejected_count": 1,
                    "window_events_stored": 2, "last_now_ms": 10,
                },
                "denied": {
                    "accepted_count": 0, "rejected_count": 2,
                    "window_events_stored": 0, "last_now_ms": None,
                },
                "idle": {
                    "accepted_count": 1, "rejected_count": 1,
                    "window_events_stored": 1, "last_now_ms": 1,
                },
            },
        )

    def test_reset_restarts_full_capacity_without_changing_peers(self):
        limiter = SlidingWindowLimiter(window_ms=40, limit=7)
        for key in ("a", "b", "c"):
            limiter.allow(key, 3, 100)
            limiter.allow(key, 4, 108)
            limiter.allow(key, 1, 109)
        peers = {key: deepcopy(limiter._states[key]) for key in ("b", "c")}
        limiter.reset("a")
        self.assertEqual(limiter._states, peers)
        self.assertEqual(
            limiter.stats("a"),
            {
                "accepted_count": 0, "rejected_count": 0,
                "window_events_stored": 0, "last_now_ms": None,
            },
        )
        self.assertTrue(limiter.allow("a", 7, 0)["allowed"])
        self.assertEqual(
            limiter.stats("a"),
            {
                "accepted_count": 1, "rejected_count": 0,
                "window_events_stored": 1, "last_now_ms": 0,
            },
        )
        for key, previous in peers.items():
            self.assertEqual(limiter._states[key], previous)
            self.assertEqual(limiter.allow(key, 3, 139)["retry_after_ms"], 1)

    def test_future_denial_preserves_weight_for_earlier_attempts(self):
        limiter = SlidingWindowLimiter(window_ms=20, limit=10)
        for now, cost in [(0, 4), (5, 3), (8, 2)]:
            self.assertTrue(limiter.allow("k", cost, now)["allowed"])
        future = limiter.allow("k", 11, 100)
        self.assertIsNone(future["retry_after_ms"])
        self.assertEqual(future["used_weight"], 0)
        self.assertEqual(limiter.allow("k", 8, 20)["retry_after_ms"], 5)
        earlier = limiter.allow("k", 1, 8)
        self.assertTrue(earlier["allowed"])
        self.assertEqual(earlier["used_weight"], 10)
        self.assertEqual(limiter.allow("k", 4, 20)["used_weight"], 10)
        self.assertEqual(limiter.allow("k", 1, 20)["retry_after_ms"], 5)


if __name__ == "__main__":
    unittest.main()

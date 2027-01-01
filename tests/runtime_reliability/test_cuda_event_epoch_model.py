"""CPU-only checks of CUDA event snapshots, FIFO execution and tick boundaries."""

import random
import unittest

from tools.cuda_event_epoch_model import EventEpochScheduler


class EventEpochSchedulerTests(unittest.TestCase):
    def setUp(self):
        self.scheduler = EventEpochScheduler()

    def test_empty_scheduler_and_idle_stream_use_no_run_steps(self):
        s = self.scheduler
        self.assertTrue(s.all_done)
        self.assertEqual(s.pending_counts(), {})
        self.assertEqual(s.event_state("ev"), {"host_last_gen": 0, "device_done_gen": 0})
        s.add_stream("idle")
        self.assertEqual(s.pending_counts(), {"idle": 0})
        self.assertEqual(
            s.run_until_idle(),
            {"done": True, "deadlock": False, "steps_used": 0, "tick": 0},
        )
        self.assertEqual(s.step(), {"tick": 1, "all_done": True, "progressed": False})

    def test_wait_snapshots_host_generation_before_later_record(self):
        s = self.scheduler
        self.assertEqual(s.enqueue_record("s1", "ev"), 1)
        self.assertEqual(s.event_state("ev"), {"host_last_gen": 1, "device_done_gen": 0})
        s.enqueue_wait("s2", "ev")
        s.enqueue_work("s1", "mid", ticks=3)
        self.assertEqual(s.enqueue_record("s1", "ev"), 2)
        s.enqueue_work("s2", "after", ticks=1)
        self.assertEqual(s.event_state("ev"), {"host_last_gen": 2, "device_done_gen": 0})
        self.assertEqual(s.get_history(), [])

        self.assertTrue(s.run_until_idle()["done"])
        first, release, after, mid, second = s.get_history()
        self.assertEqual(first["gen"], 1)
        self.assertEqual(
            release,
            {
                "tick": 0,
                "kind": "wait_release",
                "event": "ev",
                "released_target_gen": 1,
                "device_done_gen_at_release": 1,
                "stream": "s2",
            },
        )
        self.assertEqual(
            after, {"tick": 1, "kind": "work_done", "label": "after", "stream": "s2"}
        )
        self.assertEqual(mid["label"], "mid")
        self.assertEqual(
            second,
            {"tick": 3, "kind": "record_signal", "event": "ev", "gen": 2, "stream": "s1"},
        )
        self.assertLess(after["tick"], second["tick"])

    def test_default_wait_on_unrecorded_event_releases_in_first_step(self):
        s = self.scheduler
        s.enqueue_wait("s", "ev")
        self.assertEqual(s.pending_counts(), {"s": 1})
        self.assertEqual(s.step(), {"tick": 1, "all_done": True, "progressed": True})
        release, = s.get_history()
        self.assertEqual(release["kind"], "wait_release")
        self.assertEqual(release["tick"], 0)
        self.assertEqual(release["released_target_gen"], 0)
        self.assertEqual(release["device_done_gen_at_release"], 0)

    def test_zero_snapshot_survives_record_queued_behind_wait(self):
        s = self.scheduler
        s.enqueue_wait("s", "ev")
        s.enqueue_record("s", "ev")
        self.assertTrue(s.step()["all_done"])
        release, signal = s.get_history()
        self.assertEqual(release["released_target_gen"], 0)
        self.assertEqual(signal["gen"], 1)

    def test_explicit_future_wait_blocks_until_second_device_signal(self):
        s = self.scheduler
        s.enqueue_wait("s2", "ev", target_gen=2)
        s.enqueue_work("s2", "after")
        self.assertEqual(s.event_state("ev"), {"host_last_gen": 0, "device_done_gen": 0})
        for tick in range(1, 4):
            self.assertEqual(
                s.step(), {"tick": tick, "all_done": False, "progressed": False}
            )
            self.assertEqual(s.pending_counts(), {"s2": 2})
            self.assertEqual(s.get_history(), [])

        self.assertEqual(s.enqueue_record("s1", "ev"), 1)
        self.assertTrue(s.step()["progressed"])
        self.assertEqual(s.pending_counts()["s2"], 2)
        self.assertEqual(len(s.get_history()), 1)
        self.assertEqual(s.enqueue_record("s1", "ev"), 2)
        self.assertEqual(s.event_state("ev")["device_done_gen"], 1)
        self.assertFalse(s.step()["all_done"])
        release = s.get_history()[-1]
        self.assertEqual(release["released_target_gen"], 2)
        self.assertEqual(release["device_done_gen_at_release"], 2)
        self.assertEqual(release["tick"], 4)
        self.assertTrue(s.step()["all_done"])
        self.assertEqual(s.get_history()[-1]["tick"], 5)

    def test_two_work_ticks_keep_following_record_pending(self):
        s = self.scheduler
        s.enqueue_work("s1", "before", ticks=2)
        s.enqueue_record("s1", "ev")
        s.add_stream("s1")
        for tick in (1, 2):
            self.assertEqual(
                s.step(), {"tick": tick, "all_done": False, "progressed": True}
            )
            self.assertEqual(s.pending_counts(), {"s1": 2})
            self.assertEqual(s.event_state("ev")["device_done_gen"], 0)
            self.assertEqual(s.get_history(), [])
        self.assertTrue(s.step()["all_done"])
        self.assertEqual(s.event_state("ev")["device_done_gen"], 1)
        self.assertEqual([e["kind"] for e in s.get_history()], ["work_done", "record_signal"])

    def test_parallel_work_and_record_log_pre_increment_tick(self):
        s = self.scheduler
        s.enqueue_work("s1", "long", ticks=3)
        s.enqueue_record("s1", "ev")
        s.enqueue_work("s2", "short")
        for tick in (1, 2, 3):
            self.assertEqual(
                s.step(), {"tick": tick, "all_done": False, "progressed": True}
            )
            self.assertEqual(s.event_state("ev")["device_done_gen"], 0)
        self.assertEqual(s.step(), {"tick": 4, "all_done": True, "progressed": True})
        self.assertEqual(
            s.get_history(),
            [
                {"tick": 1, "kind": "work_done", "label": "short", "stream": "s2"},
                {"tick": 3, "kind": "work_done", "label": "long", "stream": "s1"},
                {"tick": 3, "kind": "record_signal", "event": "ev", "gen": 1, "stream": "s1"},
            ],
        )

    def test_consecutive_work_commands_share_no_execution_tick(self):
        s = self.scheduler
        s.enqueue_work(0, "first")
        s.enqueue_work(0, "second", ticks=2)
        self.assertEqual(s.run_until_idle()["steps_used"], 4)
        self.assertEqual(
            [(e["label"], e["tick"]) for e in s.get_history()], [("first", 1), ("second", 3)]
        )

    def test_reverse_stream_dependency_chain_releases_in_one_tick(self):
        s = self.scheduler
        s.enqueue_record("c", "start")
        s.enqueue_wait("b", "start")
        s.enqueue_record("b", "ready")
        s.enqueue_wait("a", "ready")
        s.enqueue_work("a", "end")
        self.assertEqual(s.step(), {"tick": 1, "all_done": False, "progressed": True})
        self.assertEqual(s.pending_counts(), {"a": 1, "b": 0, "c": 0})
        self.assertEqual(
            [(e["stream"], e["tick"]) for e in s.get_history()],
            [("c", 0), ("b", 0), ("b", 0), ("a", 0)],
        )
        self.assertTrue(s.step()["all_done"])
        self.assertEqual(s.get_history()[-1]["tick"], 1)

    def test_mixed_stream_ids_retire_one_head_per_sorted_round(self):
        s = self.scheduler
        for stream in (2, "11", 10, "2"):
            s.enqueue_record(stream, "ev")
        s.enqueue_record(10, "again")
        self.assertTrue(s.step()["all_done"])
        self.assertEqual(
            [(e["stream"], e["gen"]) for e in s.get_history()],
            [(10, 3), ("11", 2), (2, 1), ("2", 4), (10, 1)],
        )

    def test_late_lower_generation_signal_does_not_regress_completion(self):
        s = self.scheduler
        s.enqueue_work("slow", "delay", ticks=2)
        s.enqueue_record("slow", "ev")
        s.enqueue_wait("waiter", "ev")
        s.enqueue_record("fast", "ev")
        s.step()
        self.assertEqual(s.event_state("ev")["device_done_gen"], 2)
        signal, release = s.get_history()
        self.assertEqual(signal["gen"], 2)
        self.assertEqual(release["released_target_gen"], 1)
        self.assertEqual(release["device_done_gen_at_release"], 2)
        self.assertTrue(s.run_until_idle()["done"])
        self.assertEqual(s.get_history()[-1]["gen"], 1)
        self.assertEqual(s.event_state("ev"), {"host_last_gen": 2, "device_done_gen": 2})

    def test_missing_signal_deadlocks_and_blocks_following_work_and_record(self):
        s = self.scheduler
        s.enqueue_wait("s1", "missing", target_gen=1)
        s.enqueue_work("s1", "blocked")
        s.enqueue_record("s1", "output")
        self.assertEqual(
            s.run_until_idle(),
            {"done": False, "deadlock": True, "steps_used": 1, "tick": 1},
        )
        self.assertEqual(s.pending_counts(), {"s1": 3})
        self.assertEqual(s.get_history(), [])
        s.enqueue_record("s2", "missing")
        self.assertTrue(s.run_until_idle()["done"])
        self.assertEqual(s.get_history()[-1]["tick"], 2)

    def test_mutual_wait_deadlock_keeps_both_records_queued(self):
        s = self.scheduler
        s.enqueue_wait("s1", "b", target_gen=1)
        s.enqueue_record("s1", "a")
        s.enqueue_wait("s2", "a")
        s.enqueue_record("s2", "b")
        self.assertEqual(
            s.run_until_idle(),
            {"done": False, "deadlock": True, "steps_used": 1, "tick": 1},
        )
        self.assertEqual(s.pending_counts(), {"s1": 2, "s2": 2})
        for name in ("a", "b"):
            self.assertEqual(s.event_state(name), {"host_last_gen": 1, "device_done_gen": 0})
        self.assertEqual(s.get_history(), [])

    def test_step_limit_preserves_partial_work_for_next_run(self):
        s = self.scheduler
        s.enqueue_work("s1", "long", ticks=5)
        self.assertEqual(
            s.run_until_idle(max_steps=2),
            {"done": False, "deadlock": False, "steps_used": 2, "tick": 2},
        )
        self.assertEqual(
            s.run_until_idle(max_steps=4),
            {"done": True, "deadlock": False, "steps_used": 4, "tick": 6},
        )
        self.assertEqual(s.get_history()[0]["tick"], 5)

    def test_stall_on_last_permitted_step_is_deadlock(self):
        s = self.scheduler
        s.enqueue_record("s", "first")
        s.enqueue_wait("s", "missing", target_gen=1)
        self.assertEqual(
            s.run_until_idle(max_steps=2),
            {"done": False, "deadlock": True, "steps_used": 2, "tick": 2},
        )

    def test_invalid_work_ticks(self):
        for ticks in (0, -1, True, False, 1.0, "1", None):
            with self.subTest(ticks=ticks), self.assertRaises(ValueError):
                self.scheduler.enqueue_work("s", "load", ticks=ticks)
        self.assertEqual(self.scheduler.pending_counts(), {})

    def test_invalid_work_labels(self):
        for label in ("", None, 1, True, b"job"):
            with self.subTest(label=label), self.assertRaises(ValueError):
                self.scheduler.enqueue_work("s", label)
        self.assertEqual(self.scheduler.pending_counts(), {})

    def test_invalid_explicit_wait_targets(self):
        for target in (0, -2, True, False, 1.0, "1"):
            with self.subTest(target=target), self.assertRaises(ValueError):
                self.scheduler.enqueue_wait("s", "ev", target_gen=target)
        self.assertEqual(self.scheduler.pending_counts(), {})

    def test_invalid_step_limits_even_when_idle(self):
        for limit in (0, -1, True, False, 1.0, "1", None):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                self.scheduler.run_until_idle(max_steps=limit)
        self.assertEqual(self.scheduler.tick, 0)

    def test_history_copy_isolates_both_list_and_entries(self):
        s = self.scheduler
        s.enqueue_record(0, "ev")
        s.step()
        history = s.get_history()
        history[0]["gen"] = 99
        history.clear()
        self.assertEqual(
            s.get_history(),
            [{"tick": 0, "kind": "record_signal", "event": "ev", "gen": 1, "stream": 0}],
        )

    def test_state_and_count_snapshots_are_independent(self):
        s = self.scheduler
        s.enqueue_record("s", "ev")
        s.event_state("ev")["host_last_gen"] = 42
        s.pending_counts().clear()
        self.assertEqual(s.pending_counts(), {"s": 1})
        self.assertEqual(s.enqueue_record("s", "ev"), 2)

    def test_seeded_multistream_waits_match_submission_snapshots(self):
        rng = random.Random(2027)
        streams = (0, "reader", 2, "writer")
        for trial in range(64):
            with self.subTest(trial=trial):
                s = EventEpochScheduler()
                submitted = {}
                expected = {stream: [] for stream in streams}
                for index in range(60):
                    stream = rng.choice(streams)
                    command = rng.randrange(3)
                    if command == 0 or not submitted:
                        event = rng.choice(("a", "b", "c"))
                        submitted[event] = submitted.get(event, 0) + 1
                        self.assertEqual(s.enqueue_record(stream, event), submitted[event])
                    elif command == 1:
                        event = rng.choice(list(submitted))
                        s.enqueue_wait(stream, event)
                        expected[stream].append((event, submitted[event]))
                    else:
                        s.enqueue_work(stream, f"job{index}", ticks=rng.randint(1, 5))

                # Every dependency points to an earlier host submission.
                self.assertTrue(s.run_until_idle()["done"])
                actual = {stream: [] for stream in streams}
                history = s.get_history()
                self.assertEqual(len(history), 60)
                for entry in history:
                    if entry["kind"] == "wait_release":
                        target = entry["released_target_gen"]
                        self.assertGreaterEqual(entry["device_done_gen_at_release"], target)
                        actual[entry["stream"]].append((entry["event"], target))
                self.assertEqual(actual, expected)

    def test_two_waits_between_records_release_in_generation_order(self):
        s = self.scheduler
        self.assertEqual(s.enqueue_record("s1", "ev"), 1)
        s.enqueue_wait("s2", "ev")
        s.enqueue_work("s1", "mid", ticks=2)
        s.enqueue_wait("s2", "ev", target_gen=2)
        self.assertEqual(s.enqueue_record("s1", "ev"), 2)

        for tick in (1, 2):
            self.assertEqual(s.step()["tick"], tick)
            self.assertEqual(s.event_state("ev")["device_done_gen"], 1)
            self.assertEqual(s.pending_counts(), {"s1": 2, "s2": 1})
        self.assertTrue(s.step()["all_done"])
        releases = [e for e in s.get_history() if e["kind"] == "wait_release"]
        self.assertEqual([e["released_target_gen"] for e in releases], [1, 2])
        self.assertEqual([e["device_done_gen_at_release"] for e in releases], [1, 2])
        self.assertEqual([(e["stream"], e["tick"]) for e in releases], [("s2", 0), ("s2", 2)])

    def test_back_to_back_records_signal_both_generations_in_one_step(self):
        s = self.scheduler
        self.assertEqual(s.enqueue_record("s1", "ev"), 1)
        self.assertEqual(s.enqueue_record("s1", "ev"), 2)
        self.assertEqual(s.event_state("ev"), {"host_last_gen": 2, "device_done_gen": 0})
        self.assertEqual(s.step(), {"tick": 1, "all_done": True, "progressed": True})
        self.assertEqual(s.event_state("ev"), {"host_last_gen": 2, "device_done_gen": 2})
        self.assertEqual(
            s.get_history(),
            [
                {"tick": 0, "kind": "record_signal", "event": "ev", "gen": 1, "stream": "s1"},
                {"tick": 0, "kind": "record_signal", "event": "ev", "gen": 2, "stream": "s1"},
            ],
        )

    def test_pending_counts_decrement_only_on_each_retirement(self):
        s = self.scheduler
        s.enqueue_record("s1", "ev")
        s.enqueue_work("s1", "a", ticks=2)
        s.enqueue_work("s1", "b", ticks=2)
        s.enqueue_wait("s2", "ev")
        s.enqueue_work("s2", "x", ticks=3)
        s.enqueue_work("s2", "y", ticks=2)
        self.assertEqual(s.pending_counts(), {"s1": 3, "s2": 3})

        # The record and wait retire together. Next comes a work-only tick,
        # then the four work commands retire on successive ticks.
        for left, right in [(2, 2), (2, 2), (1, 2), (1, 1), (0, 1), (0, 0)]:
            s.step()
            self.assertEqual(s.pending_counts(), {"s1": left, "s2": right})
            self.assertEqual(len(s.get_history()), 6 - left - right)
        self.assertTrue(s.all_done)

    def test_default_wait_after_partial_run_captures_new_pending_record(self):
        s = self.scheduler
        s.enqueue_record("producer", "ev")
        s.enqueue_work("producer", "mid", ticks=2)
        self.assertFalse(s.run_until_idle(max_steps=1)["done"])
        s.enqueue_record("producer", "ev")
        self.assertEqual(s.event_state("ev"), {"host_last_gen": 2, "device_done_gen": 1})
        s.enqueue_wait("consumer", "ev")
        self.assertFalse(s.step()["all_done"])
        self.assertEqual(s.pending_counts()["consumer"], 1)
        self.assertTrue(s.step()["all_done"])
        release = s.get_history()[-1]
        self.assertEqual(release["released_target_gen"], 2)
        self.assertEqual(release["tick"], 2)

    def test_100_random_linear_chains_of_default_waits_never_deadlock(self):
        for seed in range(100):
            with self.subTest(seed=seed):
                rng = random.Random(seed)
                s = EventEpochScheduler()
                stream_count = rng.randint(2, 8)
                producer = rng.randrange(stream_count)
                elapsed = 0
                release_ticks = []
                # Each consumer becomes the next producer. Even when a stream
                # recurs, its wait depends only on an earlier host submission.
                for index in range(rng.randint(48, 160)):
                    consumer = (producer + rng.randrange(1, stream_count)) % stream_count
                    event = f"ready{producer}"
                    ticks = rng.randint(1, 24)
                    s.enqueue_work(producer, f"job{index}", ticks=ticks)
                    s.enqueue_record(producer, event)
                    s.enqueue_wait(consumer, event)
                    elapsed += ticks
                    release_ticks.append(elapsed)
                    producer = consumer

                result = s.run_until_idle(max_steps=5000)
                self.assertTrue(result["done"])
                self.assertFalse(result["deadlock"])
                self.assertEqual(result["steps_used"], elapsed + 1)
                self.assertEqual(
                    [e["tick"] for e in s.get_history() if e["kind"] == "wait_release"],
                    release_ticks,
                )


if __name__ == "__main__":
    unittest.main()

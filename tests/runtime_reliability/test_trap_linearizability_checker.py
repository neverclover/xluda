"""CPU histories for the bounded USM trap linearizability checker."""

import unittest
from copy import deepcopy
from random import Random
from unittest.mock import MagicMock, Mock, patch

from tools.trap_flag_context_model import TrapContextModel
from tools.trap_linearizability_checker import check_preconditions, is_linearizable


def call(identifier, thread, op, start, end, result, **args):
    return dict(id=identifier, thread_id=thread, op=op, args=args,
                start=start, end=end, result=result)


class HistoryTests(unittest.TestCase):
    def assertDecision(self, events, expected, **options):
        verdict = is_linearizable(events, **options)
        self.assertEqual(
            set(verdict), {"ok", "is_linearizable", "witness_order", "checked_states", "error"}
        )
        self.assertIs(verdict["ok"], True)
        self.assertIs(verdict["is_linearizable"], expected)
        self.assertIsNone(verdict["error"])
        self.assertIs(type(verdict["checked_states"]), int)
        self.assertGreater(verdict["checked_states"], 0)
        order = verdict["witness_order"]
        if expected:
            self.assertIsInstance(order, list)
            self.assertCountEqual(order, [e["id"] for e in events])
            for a in events:
                for b in events:
                    if a["end"] < b["start"]:
                        self.assertLess(order.index(a["id"]), order.index(b["id"]))
        else:
            self.assertIsNone(order)
        return verdict

    def test_empty_history_has_one_terminal_state(self):
        self.assertEqual(check_preconditions([]), [])
        verdict = self.assertDecision([], True, max_operations=0)
        self.assertEqual(verdict["witness_order"], [])
        self.assertEqual(verdict["checked_states"], 1)

    def test_two_overlapping_winners_are_impossible(self):
        events = [
            call(81, 1, "trap", 0, 4, True, code=17),
            call(15, 2, "trap", 0, 4, True, code=29),
        ]
        self.assertEqual(check_preconditions(events), [])
        self.assertDecision(events, False)
        events[1]["result"] = False
        verdict = self.assertDecision(events[::-1], True)
        self.assertEqual(verdict["witness_order"], [81, 15])

    def test_equal_cross_thread_endpoints_allow_sync_first(self):
        events = [call(1, 1, "trap", 1, 4, True, code=17), call(2, 2, "sync", 4, 6, 0)]
        self.assertEqual(self.assertDecision(events, True)["witness_order"], [2, 1])

    def test_strict_realtime_order_rules_out_early_sync(self):
        events = [call(2, 2, "sync", 5, 6, 0), call(1, 1, "trap", 1, 4, True, code=17)]
        self.assertDecision(events, False)

    def test_same_thread_peek_must_precede_get_despite_input_order(self):
        events = [
            call(2, 1, "get_last_error", 6, 7, 37),
            call(7, 1, "set_last_error", 0, 1, None, code=37),
            call(9, 1, "peek_last_error", 3, 4, 0),
        ]
        self.assertEqual(check_preconditions(events), [])
        self.assertDecision(events, False)
        events[2]["result"] = 37
        self.assertEqual(self.assertDecision(events, True)["witness_order"], [7, 9, 2])

    def test_losing_trap_sets_slot_and_get_consumes_only_its_own(self):
        events = [
            call(1, 1, "trap", 0, 3, True, code=17),
            call(2, 2, "trap", 0, 3, False, code=29),
            call(3, 2, "get_last_error", 4, 5, 710),
            call(4, 2, "peek_last_error", 6, 7, 0),
            call(5, 1, "get_last_error", 6, 7, 710),
            call(6, 1, "get_last_error", 8, 9, 0),
            call(7, 2, "sync", 10, 11, 710),
            call(8, 1, "sync", 12, 13, 710),
        ]
        self.assertDecision(events, True)
        events[3]["result"] = 710
        self.assertDecision(events, False)

    def test_reset_clears_all_slots_and_flag_but_preserves_sync_count(self):
        events = [
            call(1, 1, "trap", 0, 1, True, code=17),
            call(2, 2, "set_last_error", 0, 1, None, code=45),
            call(3, 3, "sync", 2, 3, 710),
            call(4, 2, "reset_context", 4, 5, None),
            call(5, 1, "get_last_error", 6, 7, 0),
            call(6, 2, "peek_last_error", 6, 7, 0),
            call(7, 3, "sync", 6, 7, 0),
            call(8, 2, "trap", 8, 9, True, code=29),
        ]
        counts = []
        sync = TrapContextModel.sync

        def observe_sync(model, *, thread_id):
            result = sync(model, thread_id=thread_id)
            counts.append(model.sync_calls_count)
            return result

        with patch.object(TrapContextModel, "sync", observe_sync):
            self.assertDecision(events, True)
        self.assertEqual(counts, [1, 2])
        events[5]["result"] = 45
        self.assertDecision(events, False)

    def test_clear_on_sync_reopens_flag_and_preserves_writer_slot(self):
        events = [
            call(1, 1, "trap", 0, 0, True, code=17),
            call(2, 2, "sync", 1, 1, 710),
            call(3, 3, "sync", 2, 2, 0),
            call(4, 1, "peek_last_error", 3, 3, 710),
            call(5, 2, "trap", 4, 4, True, code=29),
        ]
        self.assertDecision(events, True, sticky_policy="clear_on_sync")
        self.assertDecision(events, False)

    def test_negative_codes_times_and_ids(self):
        events = [
            call(-3, -1, "trap", -9, -8, True, code=-17),
            call(0, 5, "sync", -7, -5, -81),
            call(4, -1, "get_last_error", -7, -5, -81),
        ]
        self.assertEqual(check_preconditions(events, trap_return_code=-81), [])
        self.assertDecision(events, True, trap_return_code=-81)
        self.assertDecision(events, False)

    def test_zero_set_clears_only_the_callers_slot(self):
        events = [
            call(1, 1, "set_last_error", 0, 1, None, code=-31),
            call(2, 2, "set_last_error", 0, 1, None, code=56),
            call(3, 1, "set_last_error", 2, 3, None, code=0),
            call(4, 1, "get_last_error", 4, 5, 0),
            call(5, 2, "get_last_error", 4, 5, 56),
        ]
        self.assertDecision(events, True)

    def test_wrong_result_types_are_failed_observations(self):
        for event in (
            call(1, 1, "trap", 0, 1, 1, code=17),
            call(1, 1, "sync", 0, 1, False),
            call(1, 1, "get_last_error", 0, 1, 0.0),
            call(1, 1, "peek_last_error", 0, 1, False),
            call(1, 1, "set_last_error", 0, 1, 0, code=3),
            call(1, 1, "reset_context", 0, 1, 0),
        ):
            with self.subTest(op=event["op"]):
                self.assertEqual(check_preconditions([event]), [])
                self.assertDecision([event], False)

    def test_backtrack_same_operations_with_different_flag(self):
        events = [
            call(1, 1, "trap", 0, 4, True, code=17),
            call(2, 2, "reset_context", 1, 3, None),
            call(3, 3, "sync", 5, 6, 710),
        ]
        original = deepcopy(events)
        self.assertEqual(self.assertDecision(events, True)["witness_order"], [2, 1, 3])
        self.assertEqual(events, original)

    def test_backtrack_same_operations_with_different_slots(self):
        events = [
            call(1, 1, "set_last_error", 0, 4, None, code=37),
            call(2, 2, "reset_context", 1, 3, None),
            call(3, 1, "get_last_error", 5, 6, 37),
        ]
        self.assertEqual(self.assertDecision(events, True)["witness_order"], [2, 1, 3])

    def test_commuting_prefixes_are_visited_once_per_subset(self):
        events = [call(i, i, "sync", 0, 2, 0) for i in range(8)]
        events.append(call(8, 8, "sync", 3, 4, 710))
        verdict = self.assertDecision(events, False)
        self.assertEqual(verdict["checked_states"], 2 ** 8)

    def test_size_limit_skips_search_and_can_be_raised(self):
        events = [call(i, i, "sync", 0, 1, 0) for i in range(10)]
        with patch.object(TrapContextModel, "sync", side_effect=AssertionError("unexpected search")):
            self.assertEqual(is_linearizable(events), {
                "ok": False, "is_linearizable": None, "witness_order": None,
                "checked_states": 0, "error": "history_too_large",
            })
        self.assertDecision(events, True, max_operations=10)

    def test_stale_slot_after_another_thread_resets_the_context(self):
        reset = call(2, 1, "reset_context", 4, 5, None)
        writer = [call(1, 1, "trap", 2, 3, True, code=17), reset]
        reader = [
            call(3, 2, "set_last_error", 0, 1, None, code=37),
            call(4, 2, "get_last_error", 6, 7, 37),
        ]
        self.assertDecision(writer, True)
        self.assertDecision(reader, True)
        # A trap alone leaves thread 2's slot intact. A completed reset clears it.
        self.assertDecision(reader + writer[:1], True)
        events = reader + writer
        self.assertEqual(check_preconditions(events), [])
        verdict = self.assertDecision(events, False)
        self.assertIsNone(verdict["witness_order"])
        # With equal endpoints the get may take effect just before the reset.
        reset["end"] = 6
        self.assertEqual(self.assertDecision(events, True)["witness_order"], [3, 1, 4, 2])

    def test_prior_trap_allows_old_local_error_but_forbids_stale_shared_flag(self):
        writer = [call(1, 1, "trap", 2, 3, True, code=17)]
        reader = [
            call(2, 2, "set_last_error", 0, 1, None, code=29),
            call(3, 2, "get_last_error", 4, 5, 29),
            call(4, 2, "sync", 6, 7, 0),
        ]
        self.assertDecision(writer, True)
        self.assertDecision(reader, True)
        self.assertDecision(reader + writer, False)
        reader[-1]["result"] = 710
        self.assertDecision(reader + writer, True)

    def test_nine_fully_concurrent_calls_exhaust_distinct_states(self):
        events = [call(i, i, "set_last_error", 0, 9, None, code=i + 1) for i in range(7)]
        events += [call(7, 7, "reset_context", 0, 9, None), call(8, 8, "sync", 0, 9, 710)]
        # No trap can explain the sync. Without reset each write is pending or
        # done. With reset each is pending, cleared by reset, or still visible.
        first = self.assertDecision(events, False)
        self.assertEqual(first["checked_states"], 2 ** 7 + 3 ** 7)
        self.assertEqual(is_linearizable(events), first)

    def test_fifty_seeded_histories_have_repeatable_witness_and_state_count(self):
        rng = Random(23017)
        names = (
            "trap", "sync", "peek_last_error", "get_last_error", "set_last_error", "reset_context",
        )
        for case in range(50):
            policy = rng.choice(("context_sticky", "clear_on_sync"))
            model = TrapContextModel(0, trap_return_code=710, sticky_policy=policy)
            ops = list(names) + rng.choices(names, k=rng.randrange(3))
            rng.shuffle(ops)
            events = []
            available = [0, 0, 0]
            start = 0
            for i, op in enumerate(ops):
                thread = rng.randrange(len(available))
                start = max(start, available[thread])
                end = start + rng.randrange(4)
                available[thread] = end + 1
                args = {}
                if op == "trap":
                    args["code"] = rng.choice((-17, 29))
                elif op == "set_last_error":
                    args["code"] = rng.choice((-5, 0, 37))
                if op == "reset_context":
                    result = model.reset_context()
                else:
                    method = model.device_trap if op == "trap" else getattr(model, op)
                    result = method(thread_id=thread, **args)
                events.append(call(i, thread, op, start, end, result, **args))

            # The generation order is a witness until a sync reports an impossible code.
            if case % 2:
                events[ops.index("sync")]["result"] = -1
            rng.shuffle(events)
            with self.subTest(case=case, size=len(events), policy=policy):
                first = self.assertDecision(events, case % 2 == 0, sticky_policy=policy)
                second = self.assertDecision(events, case % 2 == 0, sticky_policy=policy)
                self.assertEqual(first["witness_order"], second["witness_order"])
                self.assertEqual(first["checked_states"], second["checked_states"])

    def test_all_six_model_return_types_reject_isinstance_lookalikes(self):
        model = TrapContextModel(0, trap_return_code=710)
        events = [
            call(1, 0, "trap", 1, 1, model.device_trap(17), code=17),
            call(2, 0, "sync", 2, 2, model.sync()),
            call(3, 0, "peek_last_error", 3, 3, model.peek_last_error()),
            call(4, 0, "get_last_error", 4, 4, model.get_last_error()),
            call(5, 0, "set_last_error", 5, 5, model.set_last_error(37), code=37),
            call(6, 0, "reset_context", 6, 6, model.reset_context()),
        ]
        self.assertDecision(events, True)
        types = (bool, int, int, int, type(None), type(None))
        for i, (event, expected) in enumerate(zip(events, types, strict=True)):
            with self.subTest(op=event["op"]):
                self.assertIs(type(event["result"]), expected)
                imitation = MagicMock(spec=expected)
                imitation.__eq__.return_value = True
                self.assertIsInstance(imitation, expected)
                self.assertEqual(event["result"], imitation)
                altered = events.copy()
                altered[i] = event | {"result": imitation}
                self.assertDecision(altered, False)


class ValidationTests(unittest.TestCase):
    def assertInvalid(self, events):
        errors = check_preconditions(events)
        self.assertIsInstance(errors, list)
        self.assertTrue(errors)
        self.assertTrue(all(isinstance(message, str) and message for message in errors))
        self.assertEqual(is_linearizable(events), {
            "ok": False, "is_linearizable": None, "witness_order": None,
            "checked_states": 0, "error": "invalid_history",
        })

    def test_list_of_complete_dicts_required(self):
        event = call(1, 1, "reset_context", 0, 1, None)
        for bad in (None, {}, (event,), [None], [[]], [event | {"args": []}]):
            with self.subTest(history=bad):
                self.assertInvalid(bad)
        for field in event:
            with self.subTest(missing=field):
                self.assertInvalid([{k: v for k, v in event.items() if k != field}])

    def test_duplicate_id_across_threads(self):
        self.assertInvalid([call(2, 1, "sync", 0, 1, 0), call(2, 2, "sync", 2, 3, 0)])

    def test_boolean_and_non_integer_identity_or_time(self):
        event = call(1, 1, "sync", -1, 2, 0)
        for field in ("id", "thread_id", "start", "end"):
            for value in (True, False, 0.0, "1", None, []):
                with self.subTest(field=field, value=value):
                    self.assertInvalid([event | {field: value}])

    def test_reversed_interval(self):
        self.assertInvalid([call(1, 1, "sync", -2, -3, 0)])

    def test_point_and_adjacent_disjoint_intervals_on_one_thread(self):
        events = [
            call(3, 7, "get_last_error", 1, 2, 19),
            call(2, 7, "peek_last_error", 0, 0, 19),
            call(1, 7, "set_last_error", -2, -1, None, code=19),
        ]
        self.assertEqual(check_preconditions(events), [])
        self.assertEqual(is_linearizable(events)["witness_order"], [1, 2, 3])

    def test_container_lookalikes_are_invalid_history(self):
        fake_list = Mock(spec=list)
        fake_dict = Mock(spec=dict)
        self.assertIsInstance(fake_list, list)
        self.assertIsInstance(fake_dict, dict)
        bad_args = call(1, 1, "sync", 0, 1, 0) | {"args": fake_dict}
        for history in (fake_list, [fake_dict], [bad_args]):
            with self.subTest(history=history):
                self.assertInvalid(history)

    def test_real_container_subclasses_are_accepted(self):
        class History(list):
            pass

        class Fields(dict):
            pass

        event = Fields(call(1, 1, "trap", 0, 1, True), args=Fields(code=17))
        events = History([event])
        self.assertEqual(check_preconditions(events), [])
        self.assertEqual(is_linearizable(events)["witness_order"], [1])

    def test_same_thread_cannot_have_two_calls_in_flight(self):
        for start, end in ((2, 5), (1, 1), (0, 3), (3, 4)):
            with self.subTest(start=start, end=end):
                self.assertInvalid([
                    call(2, 1, "get_last_error", start, end, 0),
                    call(1, 1, "peek_last_error", 0, 3, 0),
                ])

    def test_unknown_operations(self):
        for op in ("device_trap", "snapshot", "SYNC", [], None):
            with self.subTest(op=op):
                self.assertInvalid([call(1, 1, op, 0, 1, 0)])

    def test_code_required_and_zero_trap_forbidden(self):
        for op in ("trap", "set_last_error"):
            self.assertInvalid([call(1, 1, op, 0, 1, None)])
            for code in (True, False, "17", 17.0, None):
                with self.subTest(op=op, code=code):
                    self.assertInvalid([call(1, 1, op, 0, 1, None, code=code)])
        self.assertInvalid([call(1, 1, "trap", 0, 1, True, code=0)])

    def test_bad_configuration_raises_in_both_apis(self):
        for api in (check_preconditions, is_linearizable):
            for policy in ("sticky", "", None, []):
                with self.subTest(api=api.__name__, policy=policy), self.assertRaises(ValueError):
                    api([], sticky_policy=policy)
            for code in (0, False, True, "710", 710.0, None):
                with self.subTest(api=api.__name__, code=code), self.assertRaises(ValueError):
                    api([], trap_return_code=code)


if __name__ == "__main__":
    unittest.main()

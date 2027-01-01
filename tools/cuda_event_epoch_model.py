"""CPU-only discrete-event model of CUDA stream queues and event generations.

Host calls append to a stream FIFO, creating the stream on first use. A record
allocates its generation immediately. Only execution at the head of the FIFO
can signal it. An event tracks the highest submitted and highest signaled
generations separately, both initially zero. A default wait snapshots the
submitted generation at enqueue time, including zero for an unrecorded event.
An explicit positive target can refer to a future submission. A head wait
releases when device_done_gen >= its captured target. Until then every
command behind it stays blocked, while other streams can still advance.

Each step visits streams in ascending str(stream_id) order, with insertion
order breaking ties. Each round retires at most one ready head per stream.
Rounds repeat until none retires, so signals can release waits in the same
tick. Next, each head work command consumes one unit in parallel. Work that
reaches zero retires at the start of the next step. Finally the clock advances.
History uses the pre-increment tick and step() returns the advanced tick.

run_until_idle() distinguishes a step limit from a stalled set of waits.
The host can enqueue more commands and resume after either outcome.
With only default waits, each dependency points to an earlier submission.
The oldest pending command can therefore advance, even when streams wait
on one another at different points in their queues. A finite batch of
such commands always drains given enough steps.

Run this example from the repository root.

>>> from tools.cuda_event_epoch_model import EventEpochScheduler
>>> scheduler = EventEpochScheduler()
>>> scheduler.enqueue_work("producer", "prepare", ticks=2)
>>> scheduler.enqueue_record("producer", "ready")
1
>>> scheduler.enqueue_wait("consumer", "ready")
>>> scheduler.event_state("ready")
{'host_last_gen': 1, 'device_done_gen': 0}
>>> scheduler.pending_counts()
{'producer': 2, 'consumer': 1}
>>> scheduler.run_until_idle()
{'done': True, 'deadlock': False, 'steps_used': 3, 'tick': 3}
>>> scheduler.get_history()[-1]["released_target_gen"]
1

Submitting a second record advances only the host generation. A single
step can retire both the record and its waiting consumer.

>>> scheduler.enqueue_record("producer", "ready")
2
>>> scheduler.enqueue_wait("consumer", "ready")
>>> scheduler.event_state("ready")
{'host_last_gen': 2, 'device_done_gen': 1}
>>> scheduler.step()
{'tick': 4, 'all_done': True, 'progressed': True}
>>> scheduler.event_state("ready")
{'host_last_gen': 2, 'device_done_gen': 2}

Run the examples and full CPU-only model suite from the repository root.
The suite includes 100 seeded cross-stream chains with a 5000-step limit.

    python -B -X utf8 -m doctest tools/cuda_event_epoch_model.py
    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_cuda_event_epoch_model.py" -v
"""

from collections import defaultdict, deque
from copy import deepcopy
from dataclasses import dataclass


@dataclass(slots=True)
class _Event:
    host_last_gen: int = 0
    device_done_gen: int = 0


def _require_positive_int(value: int, name: str) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


class EventEpochScheduler:
    """Simulate host submissions and advance all device streams one tick at a time."""

    def __init__(self) -> None:
        self.tick = 0
        self._streams: dict[int | str, deque] = {}
        self._events = defaultdict(_Event)
        self._history_log = []

    def add_stream(self, stream_id: int | str) -> None:
        """Register a stream, preserving any commands already queued."""
        if stream_id not in self._streams:
            self._streams[stream_id] = deque()

    def enqueue_record(self, stream_id: int | str, event_name: str) -> int:
        self.add_stream(stream_id)
        event = self._events[event_name]
        event.host_last_gen += 1
        gen = event.host_last_gen
        self._streams[stream_id].append(("record_exec", event_name, gen))
        return gen

    def enqueue_wait(
        self, stream_id: int | str, event_name: str, target_gen: int | None = None
    ) -> None:
        if target_gen is None:
            target_gen = self._events[event_name].host_last_gen
        else:
            _require_positive_int(target_gen, "target_gen")
        self.add_stream(stream_id)
        self._streams[stream_id].append(("wait_exec", event_name, target_gen))

    def enqueue_work(self, stream_id: int | str, label: str, ticks: int = 1) -> None:
        _require_positive_int(ticks, "ticks")
        if not isinstance(label, str) or not label:
            raise ValueError("label must be a nonempty string")
        self.add_stream(stream_id)
        self._streams[stream_id].append(["work", label, ticks])

    def _retire_head(self, stream_id: int | str) -> bool:
        """Retire at most one command at the current tick without consuming time."""
        queue = self._streams[stream_id]
        if not queue:
            return False

        match queue[0]:
            case ["work", label, remaining]:
                if remaining > 0:
                    return False
                entry = {"kind": "work_done", "label": label}
            case ("record_exec", name, gen):
                event = self._events[name]
                # Different streams can reach their records out of submission order.
                event.device_done_gen = max(event.device_done_gen, gen)
                entry = {"kind": "record_signal", "event": name, "gen": gen}
            case ("wait_exec", name, target):
                done = self._events[name].device_done_gen
                if done < target:
                    return False
                entry = {
                    "kind": "wait_release",
                    "event": name,
                    "released_target_gen": target,
                    "device_done_gen_at_release": done,
                }
            case _:
                raise AssertionError("unknown stream command")

        queue.popleft()
        self._history_log.append({"tick": self.tick, **entry, "stream": stream_id})
        return True

    def step(self) -> dict:
        ordered = sorted(self._streams, key=str)
        progressed = False

        # Finish the entire round before revisiting a stream with a new head.
        while True:
            retired = False
            for stream_id in ordered:
                if self._retire_head(stream_id):
                    retired = True
            if not retired:
                break
            progressed = True

        for stream_id in ordered:
            queue = self._streams[stream_id]
            if queue and queue[0][0] == "work" and queue[0][2] > 0:
                queue[0][2] -= 1
                progressed = True

        self.tick += 1
        return {"tick": self.tick, "all_done": self.all_done, "progressed": progressed}

    @property
    def all_done(self) -> bool:
        return not any(self._streams.values())

    def run_until_idle(self, max_steps: int = 10000) -> dict:
        _require_positive_int(max_steps, "max_steps")
        steps_used = 0
        done = self.all_done
        deadlock = False
        while not done and steps_used < max_steps:
            result = self.step()
            steps_used += 1
            done = result["all_done"]
            if not done and not result["progressed"]:
                deadlock = True
                break
        return {
            "done": done,
            "deadlock": deadlock,
            "steps_used": steps_used,
            "tick": self.tick,
        }

    def event_state(self, event_name: str) -> dict:
        event = self._events.get(event_name, _Event())
        return {
            "host_last_gen": event.host_last_gen,
            "device_done_gen": event.device_done_gen,
        }

    def pending_counts(self) -> dict:
        return {stream: len(queue) for stream, queue in self._streams.items()}

    def get_history(self) -> list:
        return deepcopy(self._history_log)

"""CPU oracle for CUDA stream capture errors. No driver or GPU is needed.

    >>> streams = CaptureState(["copy"])
    >>> streams.begin_capture("copy")["capture_id"]
    1
    >>> streams.record_work("copy", "H2D")["captured"]
    True
    >>> streams.illegal_sync_call("copy")["error_name"]
    'cudaErrorStreamCaptureUnsupported'
    >>> streams.end_capture("copy")["state"]
    'idle'

The common runtime enum in include/cuda_a770/cuda_types.h defines cudaSuccess
(0) and cudaErrorInvalidValue (1). It currently omits the stream capture
errors. The following values come from the repository's CUDA 12.8 runtime
table in python/cuda_a770/_cuda_error_model.py.

    cudaErrorStreamCaptureUnsupported  900
    cudaErrorStreamCaptureInvalidated  901
    cudaErrorStreamCaptureMerge        902
    cudaErrorStreamCaptureUnmatched    903
    cudaErrorStreamCaptureUnjoined     904
    cudaErrorStreamCaptureIsolation    905
    cudaErrorStreamCaptureImplicit     906
    cudaErrorStreamCaptureWrongThread  908

Each successful begin allocates the next ID across all streams in this model.
Invalid modes and ending an idle stream return cudaErrorInvalidValue (1).
Repeating begin returns Invalidated and preserves the original session's
state, ID, mode, operations and first failure reason.

The first illegal sync returns Unsupported, discards recorded work and marks
only the named stream invalidated, in every mode. Only this transition sets
capture_poisoned. Further syncs and work return Invalidated. An invalidated
session still has is_capturing=True and retains its mode and ID until end.
Ending it returns Invalidated with no graph and restores idle immediately.
All status flags describe the stream after the call, even when end returns
the ID of the finished session. A successful end returns a detached graph.
"""

from copy import deepcopy
from dataclasses import dataclass, field
from enum import IntEnum


class CaptureErrorCodes(IntEnum):
    cudaSuccess = 0
    cudaErrorInvalidValue = 1
    cudaErrorStreamCaptureUnsupported = 900
    cudaErrorStreamCaptureInvalidated = 901
    cudaErrorStreamCaptureMerge = 902
    cudaErrorStreamCaptureUnmatched = 903
    cudaErrorStreamCaptureUnjoined = 904
    cudaErrorStreamCaptureIsolation = 905
    cudaErrorStreamCaptureImplicit = 906
    cudaErrorStreamCaptureWrongThread = 908


def codes_dict() -> dict[str, int]:
    """Return a fresh mapping restricted to cudaErrorStreamCapture* names."""
    return {
        code.name: code.value
        for code in CaptureErrorCodes
        if code.name.startswith("cudaErrorStreamCapture")
    }


@dataclass
class _Session:
    capture_id: int
    mode: str
    ops: list[str] = field(default_factory=list)
    invalidated_reason: str | None = None


def _status(session: _Session | None) -> dict:
    if session is None:
        state = "idle"
    elif session.invalidated_reason is None:
        state = "capturing"
    else:
        state = "invalidated"
    return {
        "state": state,
        "is_capturing": session is not None,
        "invalidated": state == "invalidated",
    }


def _result(
    session: _Session | None,
    error: CaptureErrorCodes = CaptureErrorCodes.cudaSuccess,
    **details,
) -> dict:
    result = {**_status(session), "ok": error.value == 0, "error": error.value, **details}
    if error:
        result["error_name"] = error.name
    return result


class CaptureState:
    """Track one optional capture session per registered stream."""

    def __init__(self, stream_ids: list[str]):
        if not isinstance(stream_ids, list) or not stream_ids:
            raise ValueError("stream_ids must be a nonempty list")
        self._sessions: dict[str, _Session | None] = {}
        for stream in stream_ids:
            if not isinstance(stream, str) or not stream or stream in self._sessions:
                raise ValueError("stream IDs must be distinct nonempty strings")
            self._sessions[stream] = None
        self._next_id = 1

    def _session(self, stream: str) -> _Session | None:
        if not isinstance(stream, str) or stream not in self._sessions:
            raise ValueError("unknown stream")
        return self._sessions[stream]

    def begin_capture(self, stream: str, mode: str = "global") -> dict:
        session = self._session(stream)
        if mode not in ("global", "thread_local", "relaxed"):
            return _result(session, CaptureErrorCodes.cudaErrorInvalidValue)
        if session is not None:
            return _result(session, CaptureErrorCodes.cudaErrorStreamCaptureInvalidated)
        session = _Session(self._next_id, mode)
        self._next_id += 1
        self._sessions[stream] = session
        return _result(session, capture_id=session.capture_id)

    def record_work(self, stream: str, op_desc: str) -> dict:
        session = self._session(stream)
        if not isinstance(op_desc, str) or not op_desc:
            raise ValueError("op_desc must be a nonempty string")
        if session is None:
            return _result(None, captured=False)
        if session.invalidated_reason is not None:
            return _result(
                session, CaptureErrorCodes.cudaErrorStreamCaptureInvalidated, captured=False
            )
        session.ops.append(deepcopy(op_desc))
        return _result(session, captured=True)

    def illegal_sync_call(self, stream: str, api_name: str = "cudaStreamSynchronize") -> dict:
        session = self._session(stream)
        if not isinstance(api_name, str):
            raise ValueError("api_name must be a string")
        if session is None:
            return _result(None, capture_poisoned=False)
        if session.invalidated_reason is not None:
            return _result(
                session,
                CaptureErrorCodes.cudaErrorStreamCaptureInvalidated,
                capture_poisoned=False,
            )
        session.ops.clear()
        session.invalidated_reason = api_name
        return _result(
            session, CaptureErrorCodes.cudaErrorStreamCaptureUnsupported, capture_poisoned=True
        )

    def end_capture(self, stream: str) -> dict:
        session = self._session(stream)
        if session is None:
            return _result(None, CaptureErrorCodes.cudaErrorInvalidValue, graph_ops=None)
        if session.invalidated_reason is None:
            error = CaptureErrorCodes.cudaSuccess
            graph_ops = deepcopy(session.ops)
        else:
            error = CaptureErrorCodes.cudaErrorStreamCaptureInvalidated
            graph_ops = None
        session.ops.clear()
        self._sessions[stream] = None
        return _result(None, error, graph_ops=graph_ops, capture_id=session.capture_id)

    def get_capture_info(self, stream: str) -> dict:
        session = self._session(stream)
        return {
            "stream": stream,
            **_status(session),
            "mode": session.mode if session else None,
            "capture_id": session.capture_id if session else None,
            "invalidated_reason": session.invalidated_reason if session else None,
        }

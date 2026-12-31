r"""CPU reference for CUDA error names, last-error state and code translation.

ROADMAP.md Principle 5, Tier 1 ("error codes match CUDA semantics") and P1.4.
Use this model to check C++ call traces without loading CUDA or a GPU library.
The tables contain the NVIDIA CUDA 12.8 enums from these headers.

    G:\xluda-esimd\runs\cupynvrtc\nvrtc_cuda_root\include\driver_types.h (cudaError_t)
    G:\xluda-esimd\runs\cupynvrtc\nvrtc_cuda_root\include\cuda.h (CUresult)

Importing the model does not require the headers.

name_for_code(code: int, table: dict[int, str]) -> str looks up a symbol in
CUDA_RUNTIME_ERRORS or CUDA_DRIVER_ERRORS, returning "Unknown error {code}"
for an unlisted integer. The decimal text preserves the sign and all digits,
even for integers beyond Python's int-to-string digit limit. All code arguments
accept unknown integers. Booleans and non-integers raise TypeError.

RuntimeLastErrorModel() starts each thread with independent zero-valued
Runtime and Driver slots. Instances do not share state.

    record_cuda_call(status_code: int) -> int returns the API status itself.
        A failure replaces the pending error. A successful call NEVER clears it.
    cuda_peek_at_last_error() -> int reads the pending Runtime code unchanged.
    cuda_get_last_error() -> int returns that code and resets it to cudaSuccess.
    cu_record(status_code: int) -> int follows the same rule in the Driver slot.
    cu_get_last_error() -> int returns and clears the thread's Driver error.

The cuGetLastError operation is a convention of this reference model. The
checked cuda.h does not declare such a Driver entry point. This model tracks
reported statuses only, without simulating asynchronous work or fatal GPU faults.

ErrorTranslator(driver_to_runtime: dict[int, int], default_rt: int = 999)
copies the supplied pairs. translate_d2r(d_code: int) -> int and
translate_r2d(r_code: int) -> int use only those pairs in opposite directions.
Both return default_rt for a missing entry (999 means unknown in both enums).
An empty mapping therefore returns the fallback even for input zero.
Two Driver codes for the same Runtime code raise ValueError at construction.

For example, a successful call leaves cudaErrorNotSupported pending.

    >>> model = RuntimeLastErrorModel()
    >>> model.record_cuda_call(801)
    801
    >>> model.record_cuda_call(0)
    0
    >>> name_for_code(model.cuda_get_last_error(), CUDA_RUNTIME_ERRORS)
    'cudaErrorNotSupported'
    >>> model.cuda_peek_at_last_error()
    0
    >>> model.record_cuda_call(400)
    400
    >>> model.cuda_get_last_error()
    400
    >>> name_for_code(-801, CUDA_DRIVER_ERRORS)
    'Unknown error -801'
    >>> ErrorTranslator({}).translate_d2r(0)
    999

Run the full CPU suite from the repository root. Append "-k ErrorBoundaryTests"
to run just the boundary cases, including 500 rounds of two threads sharing one
model and alternating which thread clears its errors first.

    python -B -m unittest discover -s tests/runtime_reliability -p "test_cuda_error_model.py" -v
"""

from decimal import Decimal
import threading


CUDA_RUNTIME_ERRORS: dict[int, str] = {
    0: "cudaSuccess",
    1: "cudaErrorInvalidValue",
    2: "cudaErrorMemoryAllocation",
    3: "cudaErrorInitializationError",
    4: "cudaErrorCudartUnloading",
    5: "cudaErrorProfilerDisabled",
    6: "cudaErrorProfilerNotInitialized",
    7: "cudaErrorProfilerAlreadyStarted",
    8: "cudaErrorProfilerAlreadyStopped",
    9: "cudaErrorInvalidConfiguration",
    12: "cudaErrorInvalidPitchValue",
    13: "cudaErrorInvalidSymbol",
    16: "cudaErrorInvalidHostPointer",
    17: "cudaErrorInvalidDevicePointer",
    18: "cudaErrorInvalidTexture",
    19: "cudaErrorInvalidTextureBinding",
    20: "cudaErrorInvalidChannelDescriptor",
    21: "cudaErrorInvalidMemcpyDirection",
    22: "cudaErrorAddressOfConstant",
    23: "cudaErrorTextureFetchFailed",
    24: "cudaErrorTextureNotBound",
    25: "cudaErrorSynchronizationError",
    26: "cudaErrorInvalidFilterSetting",
    27: "cudaErrorInvalidNormSetting",
    28: "cudaErrorMixedDeviceExecution",
    31: "cudaErrorNotYetImplemented",
    32: "cudaErrorMemoryValueTooLarge",
    34: "cudaErrorStubLibrary",
    35: "cudaErrorInsufficientDriver",
    36: "cudaErrorCallRequiresNewerDriver",
    37: "cudaErrorInvalidSurface",
    43: "cudaErrorDuplicateVariableName",
    44: "cudaErrorDuplicateTextureName",
    45: "cudaErrorDuplicateSurfaceName",
    46: "cudaErrorDevicesUnavailable",
    49: "cudaErrorIncompatibleDriverContext",
    52: "cudaErrorMissingConfiguration",
    53: "cudaErrorPriorLaunchFailure",
    65: "cudaErrorLaunchMaxDepthExceeded",
    66: "cudaErrorLaunchFileScopedTex",
    67: "cudaErrorLaunchFileScopedSurf",
    68: "cudaErrorSyncDepthExceeded",
    69: "cudaErrorLaunchPendingCountExceeded",
    98: "cudaErrorInvalidDeviceFunction",
    100: "cudaErrorNoDevice",
    101: "cudaErrorInvalidDevice",
    102: "cudaErrorDeviceNotLicensed",
    103: "cudaErrorSoftwareValidityNotEstablished",
    127: "cudaErrorStartupFailure",
    200: "cudaErrorInvalidKernelImage",
    201: "cudaErrorDeviceUninitialized",
    205: "cudaErrorMapBufferObjectFailed",
    206: "cudaErrorUnmapBufferObjectFailed",
    207: "cudaErrorArrayIsMapped",
    208: "cudaErrorAlreadyMapped",
    209: "cudaErrorNoKernelImageForDevice",
    210: "cudaErrorAlreadyAcquired",
    211: "cudaErrorNotMapped",
    212: "cudaErrorNotMappedAsArray",
    213: "cudaErrorNotMappedAsPointer",
    214: "cudaErrorECCUncorrectable",
    215: "cudaErrorUnsupportedLimit",
    216: "cudaErrorDeviceAlreadyInUse",
    217: "cudaErrorPeerAccessUnsupported",
    218: "cudaErrorInvalidPtx",
    219: "cudaErrorInvalidGraphicsContext",
    220: "cudaErrorNvlinkUncorrectable",
    221: "cudaErrorJitCompilerNotFound",
    222: "cudaErrorUnsupportedPtxVersion",
    223: "cudaErrorJitCompilationDisabled",
    224: "cudaErrorUnsupportedExecAffinity",
    225: "cudaErrorUnsupportedDevSideSync",
    226: "cudaErrorContained",
    300: "cudaErrorInvalidSource",
    301: "cudaErrorFileNotFound",
    302: "cudaErrorSharedObjectSymbolNotFound",
    303: "cudaErrorSharedObjectInitFailed",
    304: "cudaErrorOperatingSystem",
    400: "cudaErrorInvalidResourceHandle",
    401: "cudaErrorIllegalState",
    402: "cudaErrorLossyQuery",
    500: "cudaErrorSymbolNotFound",
    600: "cudaErrorNotReady",
    700: "cudaErrorIllegalAddress",
    701: "cudaErrorLaunchOutOfResources",
    702: "cudaErrorLaunchTimeout",
    703: "cudaErrorLaunchIncompatibleTexturing",
    704: "cudaErrorPeerAccessAlreadyEnabled",
    705: "cudaErrorPeerAccessNotEnabled",
    708: "cudaErrorSetOnActiveProcess",
    709: "cudaErrorContextIsDestroyed",
    710: "cudaErrorAssert",
    711: "cudaErrorTooManyPeers",
    712: "cudaErrorHostMemoryAlreadyRegistered",
    713: "cudaErrorHostMemoryNotRegistered",
    714: "cudaErrorHardwareStackError",
    715: "cudaErrorIllegalInstruction",
    716: "cudaErrorMisalignedAddress",
    717: "cudaErrorInvalidAddressSpace",
    718: "cudaErrorInvalidPc",
    719: "cudaErrorLaunchFailure",
    720: "cudaErrorCooperativeLaunchTooLarge",
    721: "cudaErrorTensorMemoryLeak",
    800: "cudaErrorNotPermitted",
    801: "cudaErrorNotSupported",
    802: "cudaErrorSystemNotReady",
    803: "cudaErrorSystemDriverMismatch",
    804: "cudaErrorCompatNotSupportedOnDevice",
    805: "cudaErrorMpsConnectionFailed",
    806: "cudaErrorMpsRpcFailure",
    807: "cudaErrorMpsServerNotReady",
    808: "cudaErrorMpsMaxClientsReached",
    809: "cudaErrorMpsMaxConnectionsReached",
    810: "cudaErrorMpsClientTerminated",
    811: "cudaErrorCdpNotSupported",
    812: "cudaErrorCdpVersionMismatch",
    900: "cudaErrorStreamCaptureUnsupported",
    901: "cudaErrorStreamCaptureInvalidated",
    902: "cudaErrorStreamCaptureMerge",
    903: "cudaErrorStreamCaptureUnmatched",
    904: "cudaErrorStreamCaptureUnjoined",
    905: "cudaErrorStreamCaptureIsolation",
    906: "cudaErrorStreamCaptureImplicit",
    907: "cudaErrorCapturedEvent",
    908: "cudaErrorStreamCaptureWrongThread",
    909: "cudaErrorTimeout",
    910: "cudaErrorGraphExecUpdateFailure",
    911: "cudaErrorExternalDevice",
    912: "cudaErrorInvalidClusterSize",
    913: "cudaErrorFunctionNotLoaded",
    914: "cudaErrorInvalidResourceType",
    915: "cudaErrorInvalidResourceConfiguration",
    999: "cudaErrorUnknown",
    10000: "cudaErrorApiFailureBase",
}

CUDA_DRIVER_ERRORS: dict[int, str] = {
    0: "CUDA_SUCCESS",
    1: "CUDA_ERROR_INVALID_VALUE",
    2: "CUDA_ERROR_OUT_OF_MEMORY",
    3: "CUDA_ERROR_NOT_INITIALIZED",
    4: "CUDA_ERROR_DEINITIALIZED",
    5: "CUDA_ERROR_PROFILER_DISABLED",
    6: "CUDA_ERROR_PROFILER_NOT_INITIALIZED",
    7: "CUDA_ERROR_PROFILER_ALREADY_STARTED",
    8: "CUDA_ERROR_PROFILER_ALREADY_STOPPED",
    34: "CUDA_ERROR_STUB_LIBRARY",
    46: "CUDA_ERROR_DEVICE_UNAVAILABLE",
    100: "CUDA_ERROR_NO_DEVICE",
    101: "CUDA_ERROR_INVALID_DEVICE",
    102: "CUDA_ERROR_DEVICE_NOT_LICENSED",
    200: "CUDA_ERROR_INVALID_IMAGE",
    201: "CUDA_ERROR_INVALID_CONTEXT",
    202: "CUDA_ERROR_CONTEXT_ALREADY_CURRENT",
    205: "CUDA_ERROR_MAP_FAILED",
    206: "CUDA_ERROR_UNMAP_FAILED",
    207: "CUDA_ERROR_ARRAY_IS_MAPPED",
    208: "CUDA_ERROR_ALREADY_MAPPED",
    209: "CUDA_ERROR_NO_BINARY_FOR_GPU",
    210: "CUDA_ERROR_ALREADY_ACQUIRED",
    211: "CUDA_ERROR_NOT_MAPPED",
    212: "CUDA_ERROR_NOT_MAPPED_AS_ARRAY",
    213: "CUDA_ERROR_NOT_MAPPED_AS_POINTER",
    214: "CUDA_ERROR_ECC_UNCORRECTABLE",
    215: "CUDA_ERROR_UNSUPPORTED_LIMIT",
    216: "CUDA_ERROR_CONTEXT_ALREADY_IN_USE",
    217: "CUDA_ERROR_PEER_ACCESS_UNSUPPORTED",
    218: "CUDA_ERROR_INVALID_PTX",
    219: "CUDA_ERROR_INVALID_GRAPHICS_CONTEXT",
    220: "CUDA_ERROR_NVLINK_UNCORRECTABLE",
    221: "CUDA_ERROR_JIT_COMPILER_NOT_FOUND",
    222: "CUDA_ERROR_UNSUPPORTED_PTX_VERSION",
    223: "CUDA_ERROR_JIT_COMPILATION_DISABLED",
    224: "CUDA_ERROR_UNSUPPORTED_EXEC_AFFINITY",
    225: "CUDA_ERROR_UNSUPPORTED_DEVSIDE_SYNC",
    226: "CUDA_ERROR_CONTAINED",
    300: "CUDA_ERROR_INVALID_SOURCE",
    301: "CUDA_ERROR_FILE_NOT_FOUND",
    302: "CUDA_ERROR_SHARED_OBJECT_SYMBOL_NOT_FOUND",
    303: "CUDA_ERROR_SHARED_OBJECT_INIT_FAILED",
    304: "CUDA_ERROR_OPERATING_SYSTEM",
    400: "CUDA_ERROR_INVALID_HANDLE",
    401: "CUDA_ERROR_ILLEGAL_STATE",
    402: "CUDA_ERROR_LOSSY_QUERY",
    500: "CUDA_ERROR_NOT_FOUND",
    600: "CUDA_ERROR_NOT_READY",
    700: "CUDA_ERROR_ILLEGAL_ADDRESS",
    701: "CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES",
    702: "CUDA_ERROR_LAUNCH_TIMEOUT",
    703: "CUDA_ERROR_LAUNCH_INCOMPATIBLE_TEXTURING",
    704: "CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED",
    705: "CUDA_ERROR_PEER_ACCESS_NOT_ENABLED",
    708: "CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE",
    709: "CUDA_ERROR_CONTEXT_IS_DESTROYED",
    710: "CUDA_ERROR_ASSERT",
    711: "CUDA_ERROR_TOO_MANY_PEERS",
    712: "CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED",
    713: "CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED",
    714: "CUDA_ERROR_HARDWARE_STACK_ERROR",
    715: "CUDA_ERROR_ILLEGAL_INSTRUCTION",
    716: "CUDA_ERROR_MISALIGNED_ADDRESS",
    717: "CUDA_ERROR_INVALID_ADDRESS_SPACE",
    718: "CUDA_ERROR_INVALID_PC",
    719: "CUDA_ERROR_LAUNCH_FAILED",
    720: "CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE",
    721: "CUDA_ERROR_TENSOR_MEMORY_LEAK",
    800: "CUDA_ERROR_NOT_PERMITTED",
    801: "CUDA_ERROR_NOT_SUPPORTED",
    802: "CUDA_ERROR_SYSTEM_NOT_READY",
    803: "CUDA_ERROR_SYSTEM_DRIVER_MISMATCH",
    804: "CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE",
    805: "CUDA_ERROR_MPS_CONNECTION_FAILED",
    806: "CUDA_ERROR_MPS_RPC_FAILURE",
    807: "CUDA_ERROR_MPS_SERVER_NOT_READY",
    808: "CUDA_ERROR_MPS_MAX_CLIENTS_REACHED",
    809: "CUDA_ERROR_MPS_MAX_CONNECTIONS_REACHED",
    810: "CUDA_ERROR_MPS_CLIENT_TERMINATED",
    811: "CUDA_ERROR_CDP_NOT_SUPPORTED",
    812: "CUDA_ERROR_CDP_VERSION_MISMATCH",
    900: "CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED",
    901: "CUDA_ERROR_STREAM_CAPTURE_INVALIDATED",
    902: "CUDA_ERROR_STREAM_CAPTURE_MERGE",
    903: "CUDA_ERROR_STREAM_CAPTURE_UNMATCHED",
    904: "CUDA_ERROR_STREAM_CAPTURE_UNJOINED",
    905: "CUDA_ERROR_STREAM_CAPTURE_ISOLATION",
    906: "CUDA_ERROR_STREAM_CAPTURE_IMPLICIT",
    907: "CUDA_ERROR_CAPTURED_EVENT",
    908: "CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD",
    909: "CUDA_ERROR_TIMEOUT",
    910: "CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE",
    911: "CUDA_ERROR_EXTERNAL_DEVICE",
    912: "CUDA_ERROR_INVALID_CLUSTER_SIZE",
    913: "CUDA_ERROR_FUNCTION_NOT_LOADED",
    914: "CUDA_ERROR_INVALID_RESOURCE_TYPE",
    915: "CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION",
    916: "CUDA_ERROR_KEY_ROTATION",
    999: "CUDA_ERROR_UNKNOWN",
}


def _check_code(code: int, argument: str) -> None:
    if isinstance(code, bool) or not isinstance(code, int):
        raise TypeError(f"{argument} must be an int, got {type(code).__name__}")


def _code_text(code: int) -> str:
    # Decimal(int) is exact and leaves the process-wide int digit limit intact.
    return str(Decimal(code))


def name_for_code(code: int, table: dict[int, str]) -> str:
    """Return the exact enum symbol when known, preserving unknown numeric codes."""
    _check_code(code, "code")
    if not isinstance(table, dict):
        raise TypeError("table must be a dictionary of error codes to names")
    if code in table:
        return table[code]
    return f"Unknown error {_code_text(code)}"


class _LastError(threading.local):
    """One slot per thread. threading.local runs __init__ on first access."""

    def __init__(self) -> None:
        self.current_code = 0

    def record(self, status_code: int) -> int:
        _check_code(status_code, "status_code")
        if status_code != 0:
            self.current_code = status_code
        return status_code

    def take(self) -> int:
        previous = self.current_code
        self.current_code = 0
        return previous


class RuntimeLastErrorModel:
    """Independent per-thread Runtime and Driver state for one simulated library."""

    def __init__(self) -> None:
        self._runtime = _LastError()
        self._driver = _LastError()

    def record_cuda_call(self, status_code: int) -> int:
        """Return this call's status. Success leaves any previous error pending."""
        return self._runtime.record(status_code)

    def cuda_peek_at_last_error(self) -> int:
        """Read the calling thread's Runtime error without consuming it."""
        return self._runtime.current_code

    def cuda_get_last_error(self) -> int:
        """Consume the calling thread's Runtime error."""
        return self._runtime.take()

    def cu_record(self, status_code: int) -> int:
        """Return the Driver status and remember it only on failure."""
        return self._driver.record(status_code)

    def cu_get_last_error(self) -> int:
        """Consume the calling thread's simulated Driver error."""
        return self._driver.take()


class ErrorTranslator:
    """Bidirectional lookup over an unambiguous snapshot of explicit pairs."""

    def __init__(
        self, driver_to_runtime: dict[int, int], default_rt: int = 999
    ) -> None:
        if not isinstance(driver_to_runtime, dict):
            raise TypeError("driver_to_runtime must be a dictionary of integer codes")
        _check_code(default_rt, "default_rt")
        self._default_rt = default_rt
        self._d2r = driver_to_runtime.copy()
        self._r2d: dict[int, int] = {}
        for driver, runtime in self._d2r.items():
            _check_code(driver, "driver code")
            _check_code(runtime, "runtime code")
            if runtime in self._r2d:
                previous = self._r2d[runtime]
                raise ValueError(
                    f"Ambiguous runtime code {_code_text(runtime)} maps back to "
                    f"driver codes {_code_text(previous)} and {_code_text(driver)}"
                )
            self._r2d[runtime] = driver

    def translate_d2r(self, d_code: int) -> int:
        """Translate a Driver status to a Runtime status."""
        _check_code(d_code, "d_code")
        return self._d2r.get(d_code, self._default_rt)

    def translate_r2d(self, r_code: int) -> int:
        """Translate a Runtime status to its unique Driver source."""
        _check_code(r_code, "r_code")
        return self._r2d.get(r_code, self._default_rt)

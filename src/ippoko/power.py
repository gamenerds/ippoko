from __future__ import annotations

import ctypes
import functools
import logging
import sys
import threading
from collections.abc import Callable
from enum import Enum

log = logging.getLogger("ippoko.power")


class PowerSource(str, Enum):
    AC = "ac"
    BATTERY = "battery"
    UNKNOWN = "unknown"


_PROVIDERS = {"AC Power": PowerSource.AC, "Battery Power": PowerSource.BATTERY, "UPS Power": PowerSource.BATTERY}


def parse_power_source(raw: str | None) -> PowerSource:
    return _PROVIDERS.get(raw or "", PowerSource.UNKNOWN)


class PowerTransitionTracker:
    """Says when the Mac goes from AC to battery. The first reading is only a baseline; an unknown one changes nothing."""

    def __init__(self) -> None:
        self._last_known: PowerSource | None = None

    @property
    def current(self) -> PowerSource | None:
        return self._last_known

    def observe(self, source: PowerSource) -> bool:
        if source is PowerSource.UNKNOWN:
            return False
        prev, self._last_known = self._last_known, source
        return prev is PowerSource.AC and source is PowerSource.BATTERY


_UTF8 = 0x08000100  # kCFStringEncodingUTF8
_NOTIFY = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
_P = ctypes.c_void_p
_IOKIT_SIGNATURES = {
    "IOPSCopyPowerSourcesInfo": (_P, []),
    "IOPSGetProvidingPowerSourceType": (_P, [_P]),
    "IOPSCreateLimitedPowerNotification": (_P, [_NOTIFY, _P]),
}
_CF_SIGNATURES = {
    "CFStringGetCString": (ctypes.c_bool, [_P, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]),
    "CFRetain": (_P, [_P]),
    "CFRelease": (None, [_P]),
    "CFRunLoopGetCurrent": (_P, []),
    "CFRunLoopAddSource": (None, [_P, _P, _P]),
    "CFRunLoopRemoveSource": (None, [_P, _P, _P]),
    "CFRunLoopSourceInvalidate": (None, [_P]),
    "CFRunLoopRunInMode": (ctypes.c_int32, [_P, ctypes.c_double, ctypes.c_bool]),
    "CFRunLoopStop": (None, [_P]),
}


def _load(path: str, signatures: dict[str, tuple[object, list[object]]]) -> ctypes.CDLL:
    lib = ctypes.CDLL(path)
    for name, (restype, argtypes) in signatures.items():
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = restype, argtypes
    return lib


@functools.cache
def _frameworks() -> tuple[ctypes.CDLL, ctypes.CDLL]:
    iokit = _load("/System/Library/Frameworks/IOKit.framework/IOKit", _IOKIT_SIGNATURES)
    cf = _load("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation", _CF_SIGNATURES)
    return iokit, cf


def read_power_source() -> PowerSource:
    if sys.platform != "darwin":
        return PowerSource.UNKNOWN
    try:
        iokit, cf = _frameworks()
        blob = iokit.IOPSCopyPowerSourcesInfo()
        if not blob:
            return PowerSource.UNKNOWN
        try:
            raw = iokit.IOPSGetProvidingPowerSourceType(blob)
            buf = ctypes.create_string_buffer(64)
            if not raw or not cf.CFStringGetCString(raw, buf, len(buf), _UTF8):
                return PowerSource.UNKNOWN
            return parse_power_source(buf.value.decode("utf-8"))
        finally:
            cf.CFRelease(blob)
    except Exception as exc:
        log.debug("Could not read the power source: %s", exc)
        return PowerSource.UNKNOWN


class PowerMonitor:
    """Calls `on_unplugged` each time the Mac goes from AC to battery. macOS wakes it only when the power source changes."""

    def __init__(self, on_unplugged: Callable[[], None], *, read_source: Callable[[], PowerSource] = read_power_source) -> None:
        self._on_unplugged, self._read_source = on_unplugged, read_source
        self._tracker = PowerTransitionTracker()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._runloop: int | None = None
        self._thread: threading.Thread | None = None
        self._notify = _NOTIFY(lambda _context: self.check_now())  # IOKit holds a raw pointer to it

    def check_now(self) -> bool:
        fired = self._tracker.observe(self._read_source())
        if fired:
            try:
                self._on_unplugged()
            except Exception as exc:
                log.warning("Battery power handler failed: %s", exc)
        return fired

    def start(self) -> PowerMonitor:
        ready, errors = threading.Event(), []
        self._thread = threading.Thread(target=self._run, args=(ready, errors), name="power-watch", daemon=True)
        self._thread.start()
        if not ready.wait(timeout=2.0):
            self.stop()
            raise RuntimeError("power source watch did not start in time")
        if errors:
            raise RuntimeError(f"no power source notifications: {errors[0]}")
        return self

    def stop(self) -> None:
        with self._lock:
            self._stop.set()
            if self._runloop:
                _frameworks()[1].CFRunLoopStop(self._runloop)
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _run(self, ready: threading.Event, errors: list[Exception]) -> None:
        try:
            iokit, cf = _frameworks()
            mode = ctypes.c_void_p.in_dll(cf, "kCFRunLoopDefaultMode").value
            src = iokit.IOPSCreateLimitedPowerNotification(self._notify, None)
            if not src:
                raise OSError("IOPSCreateLimitedPowerNotification gave no run loop source")
        except Exception as exc:
            errors.append(exc)
            ready.set()
            return
        rl = cf.CFRunLoopGetCurrent()
        cf.CFRunLoopAddSource(rl, src, mode)
        try:
            # Registered first, so a change right after this baseline still arrives as a notification.
            self._tracker.observe(self._read_source())
            with self._lock:
                if self._stop.is_set():
                    return
                self._runloop = cf.CFRetain(rl)
            ready.set()
            while not self._stop.is_set():
                cf.CFRunLoopRunInMode(mode, 1.0, False)
        finally:
            with self._lock:
                retained, self._runloop = self._runloop, None
            cf.CFRunLoopRemoveSource(rl, src, mode)
            cf.CFRunLoopSourceInvalidate(src)
            cf.CFRelease(src)
            if retained:
                cf.CFRelease(retained)
            ready.set()

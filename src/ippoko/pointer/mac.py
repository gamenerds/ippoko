# Ported from Steelman Labs' Dexter (Apache-2.0): interfaces/src/vla_client/mac/__init__.py, interfaces/src/vla_client/mac/capture.py, client_mac/src/dexter_client/permissions.py, client_mac/src/dexter_client/session.py, client_mac/src/dexter_client/mouse.py
"""The macOS desktop a play drives: permissions, displays, mouse events, the user's own mouse, and screen frames.

Mouse events are CGEvents posted at the HID tap. The user's mouse is told from ours by an event tap that skips events
our process posted. Frames come from a ScreenCaptureKit stream of one display at 30 fps, scaled to one pixel per
point, cursor drawn in; it runs only while a play does.
"""

from __future__ import annotations

import io
import logging
import math
import os
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import reduce
from typing import Any

import CoreMedia
import Foundation
import libdispatch
import numpy as np
import objc
import Quartz
import ScreenCaptureKit as SCK
from ApplicationServices import AXIsProcessTrusted, AXIsProcessTrustedWithOptions, kAXTrustedCheckOptionPrompt
from PIL import Image

from ippoko.pointer.play import Button
from ippoko.pointer.view import Point, Rect

log = logging.getLogger(__name__)

JPEG_QUALITY = 50
STREAM_FPS = 30
QUEUE_DEPTH = 3
COMPLETION_TIMEOUT_S = 10.0
FIRST_FRAME_TIMEOUT_S = 2.0
TAP_START_TIMEOUT_S = 5.0
TAKEOVER_MOVE_PX = 20.0  # ignore 1-15 px post-orb-click jitter; any real hand move or click still takes over
TAKEOVER_WINDOW_S = 0.5  # reset small sub-threshold jitter after this much quiet time
MAX_DISPLAYS = 16
OWN_BUNDLE = "com.ippoko.assistant.app"

BUTTON_EVENTS = {
    Button.LEFT: (Quartz.kCGEventLeftMouseDown, Quartz.kCGEventLeftMouseUp, Quartz.kCGEventLeftMouseDragged, Quartz.kCGMouseButtonLeft),
    Button.RIGHT: (Quartz.kCGEventRightMouseDown, Quartz.kCGEventRightMouseUp, Quartz.kCGEventRightMouseDragged, Quartz.kCGMouseButtonRight),
}
USER_EVENTS = (
    Quartz.kCGEventMouseMoved,
    Quartz.kCGEventLeftMouseDown,
    Quartz.kCGEventLeftMouseUp,
    Quartz.kCGEventLeftMouseDragged,
    Quartz.kCGEventRightMouseDown,
    Quartz.kCGEventRightMouseUp,
    Quartz.kCGEventRightMouseDragged,
    Quartz.kCGEventOtherMouseDown,
    Quartz.kCGEventOtherMouseUp,
    Quartz.kCGEventOtherMouseDragged,
    Quartz.kCGEventScrollWheel,
)
# Apps a play never sees: system security prompts, password managers, private messengers and wallets. Lowercase names and
# bundle ids; native/Sources/IppokoApp/PrivacyShield.swift has the same list.
PROTECTED_APP_PREFIXES = (
    "com.apple.securityagent",
    "com.apple.localauthentication.uiagent",
    "com.apple.coreservicesuiagent",
    "com.apple.keychainaccess",
    "passwords",
    "com.apple.passwords",
    "icloud passwords",
    "keychain access",
    "1password",
    "1password7",
    "1password8",
    "com.1password",
    "com.agilebits.onepassword",
    "com.agilebits.onepassword4",
    "com.agilebits.onepassword7",
    "bitwarden",
    "com.bitwarden",
    "keepass",
    "keepass2",
    "keepassxc",
    "org.keepassxc",
    "dashlane",
    "com.dashlane",
    "lastpass",
    "com.lastpass",
    "proton pass",
    "protonpass",
    "me.proton.pass",
    "ch.protonmail.pass",
    "enpass",
    "in.sinew.enpass",
    "roboform",
    "com.siber.roboform",
    "nordpass",
    "com.nordpass",
    "com.nordsec.nordpass",
    "keeper",
    "keeperpasswordmanager",
    "com.callpod",
    "com.keepersecurity",
    "authy",
    "com.authy",
    "com.twilio.authy",
    "ente auth",
    "ente_auth",
    "io.ente.auth",
    "yubico authenticator",
    "com.yubico",
    "strongbox",
    "com.strongboxsafe",
    "com.markmcguill.strongbox",
    "macpass",
    "com.hicknhacksoftware.macpass",
    "secrets",
    "com.outercorner.secrets",
    "signal",
    "org.whispersystems.signal-desktop",
    "ledger live",
    "ledger wallet",
    "com.ledger.live",
    "trezor suite",
    "io.trezor.trezorsuite",
    "exodus",
    "com.exodus",
    "io.exodus",
    "phantom",
    "app.phantom",
    "electrum",
    "org.electrum",
)
TAP_DISABLED = (Quartz.kCGEventTapDisabledByTimeout, Quartz.kCGEventTapDisabledByUserInput)


def is_protected_app(app_name: str, bundle_id: str) -> bool:
    names = [name.lower().rstrip("/").rpartition("/")[2].removesuffix(".app").strip() for name in (app_name, bundle_id)]
    return any(
        name == prefix or name.startswith((f"{prefix}.", f"{prefix}-", f"{prefix} ")) for name in names for prefix in PROTECTED_APP_PREFIXES
    )


def point_in_protected_window(
    point: Point,
    windows: list[dict[str, Any]],
    bundle_for_pid: Callable[[int], str] = lambda _pid: "",
) -> bool:
    """Whether the topmost visible window covering `point` belongs to a protected app."""
    for window in windows:
        if int(window.get("kCGWindowLayer", 0)) < 0 or float(window.get("kCGWindowAlpha", 1.0)) <= 0:
            continue
        bounds = window.get("kCGWindowBounds") or {}
        x, y = float(bounds.get("X", 0)), float(bounds.get("Y", 0))
        w, h = float(bounds.get("Width", 0)), float(bounds.get("Height", 0))
        if w <= 0 or h <= 0 or not (x <= point.x < x + w and y <= point.y < y + h):
            continue
        owner = str(window.get("kCGWindowOwnerName") or "")
        pid = int(window.get("kCGWindowOwnerPID", 0))
        bundle = bundle_for_pid(pid) if pid > 0 else ""
        return is_protected_app(owner, bundle)
    return False


def _bundle_for_pid(pid: int) -> str:
    app = Foundation.NSClassFromString("NSRunningApplication").runningApplicationWithProcessIdentifier_(pid)
    return str(app.bundleIdentifier() or "") if app is not None else ""


def front_window_center(
    windows: list[dict[str, Any]],
    *,
    front_pid: int | None = None,
    own_bundle: str = OWN_BUNDLE,
    bundle_for_pid: Callable[[int], str] = lambda _pid: "",
) -> Point | None:
    """Center of the front app's topmost visible normal window, skipping Ippoko itself."""
    front_bundle = bundle_for_pid(front_pid) if front_pid else ""
    wanted_pid = None if not front_pid or front_bundle.lower() == own_bundle else front_pid
    fallback: Point | None = None
    for window in windows:
        if int(window.get("kCGWindowLayer", 0)) != 0 or float(window.get("kCGWindowAlpha", 1.0)) <= 0:
            continue
        bounds = window.get("kCGWindowBounds") or {}
        x, y = float(bounds.get("X", 0)), float(bounds.get("Y", 0))
        w, h = float(bounds.get("Width", 0)), float(bounds.get("Height", 0))
        if w < 100 or h < 100:
            continue
        pid = int(window.get("kCGWindowOwnerPID", 0))
        bundle = bundle_for_pid(pid) if pid > 0 else ""
        if bundle.lower() == own_bundle:
            continue
        center = Point(int(x + w / 2), int(y + h / 2))
        if wanted_pid is not None and pid == wanted_pid:
            return center
        if fallback is None and not is_protected_app(str(window.get("kCGWindowOwnerName") or ""), bundle):
            fallback = center
    return fallback


def _front_window_point() -> Point | None:
    workspace = Foundation.NSClassFromString("NSWorkspace")
    front = workspace.sharedWorkspace().frontmostApplication() if workspace is not None else None
    front_pid = int(front.processIdentifier()) if front is not None else None
    options = Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements
    windows = Quartz.CGWindowListCopyWindowInfo(options, Quartz.kCGNullWindowID) or []
    return front_window_center(list(windows), front_pid=front_pid, bundle_for_pid=_bundle_for_pid)


def _is_protected_at(point: Point) -> bool:
    options = Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements
    windows = Quartz.CGWindowListCopyWindowInfo(options, Quartz.kCGNullWindowID) or []
    return point_in_protected_window(point, list(windows), _bundle_for_pid)


def missing_permissions(*, prompt: bool) -> tuple[str, ...]:
    """The protocol names of what is off; with `prompt`, macOS asks the user for each one."""
    missing = []
    if not Quartz.CGPreflightScreenCaptureAccess():
        missing.append("screen_recording")
        if prompt:
            Quartz.CGRequestScreenCaptureAccess()
    if not AXIsProcessTrusted():
        missing.append("accessibility")
        if prompt:
            AXIsProcessTrustedWithOptions({kAXTrustedCheckOptionPrompt: True})
    return tuple(missing)


def display_rects() -> tuple[Rect, ...]:
    """Every active display in global points, the main one first."""
    error, ids, count = Quartz.CGGetActiveDisplayList(MAX_DISPLAYS, None, None)
    if error:
        raise RuntimeError(f"CGGetActiveDisplayList failed with {error}")
    main = Quartz.CGMainDisplayID()
    ordered = sorted(ids[:count], key=lambda display: display != main)
    return tuple(_rect_of(Quartz.CGDisplayBounds(display)) for display in ordered)


def mouse_event(kind: int, at: Point, button: int, clicks: int = 0) -> Any:
    event = Quartz.CGEventCreateMouseEvent(None, kind, (at.x, at.y), button)
    if clicks:
        Quartz.CGEventSetIntegerValueField(event, Quartz.kCGMouseEventClickState, clicks)
    return event


def scroll_event(at: Point, lines: int) -> Any:
    event = Quartz.CGEventCreateScrollWheelEvent(None, Quartz.kCGScrollEventUnitLine, 1, lines)
    Quartz.CGEventSetLocation(event, (at.x, at.y))
    return event


def post(event: Any) -> None:
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)


class MacDesktop:
    """The `Desktop` a play drives, plus what the worker needs around plays. Use it as a context manager."""

    def __init__(self) -> None:
        self.held: dict[Button, Point] = {}
        self.watch = UserMouseWatch()
        self.stream: ScreenStream | None = None

    def __enter__(self) -> MacDesktop:
        self.watch.start()
        return self

    def __exit__(self, *exc: object) -> None:
        try:
            self.release_all()
        finally:
            self.watch.stop()

    def displays(self) -> tuple[Rect, ...]:
        return display_rects()

    def cursor(self) -> Point:
        location = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
        return Point(int(location.x), int(location.y))

    def focus_point(self) -> Point:
        """Center of the front app's visible window when known, else the cursor."""
        return _front_window_point() or self.cursor()

    def move(self, to: Point, held: Button | None) -> None:
        if held is None:
            post(mouse_event(Quartz.kCGEventMouseMoved, to, Quartz.kCGMouseButtonLeft))
        else:
            _, _, dragged, number = BUTTON_EVENTS[held]
            post(mouse_event(dragged, to, number))

    def press(self, button: Button, at: Point, clicks: int) -> None:
        if _is_protected_at(at):
            raise RuntimeError("a protected app is under the pointer")
        down, _, _, number = BUTTON_EVENTS[button]
        post(mouse_event(down, at, number, clicks))
        self.held[button] = at

    def release(self, button: Button, at: Point, clicks: int) -> None:
        _, up, _, number = BUTTON_EVENTS[button]
        post(mouse_event(up, at, number, clicks))
        self.held.pop(button, None)

    def scroll(self, at: Point, lines: int) -> None:
        if _is_protected_at(at):
            raise RuntimeError("a protected app is under the pointer")
        post(scroll_event(at, lines))

    def user_moved(self) -> bool:
        return self.watch.take()

    def frame(self, rect: Rect) -> bytes:
        if self.stream is None:
            raise RuntimeError("no screen capture is running")
        return self.stream.newest(rect)

    @contextmanager
    def capturing(self, display: Rect) -> Iterator[None]:
        stream = ScreenStream(display)
        stream.start()
        self.stream = stream
        try:
            yield
        finally:
            self.stream = None
            stream.stop()

    def release_all(self) -> None:
        """Lets go of any button a play left down, where the cursor is."""
        for button in list(self.held):
            self.release(button, self.cursor(), 1)


class UserMouseWatch:
    """Notes any mouse event our own process did not post, from an event tap on its own run loop thread."""

    def __init__(self) -> None:
        self.own_pid = os.getpid()
        self.touched = threading.Event()
        self.ready = threading.Event()
        self._lock = threading.Lock()
        self._move_px = 0.0
        self._last_move_t = 0.0
        self.tap: Any = None
        self.loop: Any = None
        self.thread = threading.Thread(target=self._run, name="pointer-user-mouse", daemon=True)

    def start(self) -> None:
        self.thread.start()
        if not self.ready.wait(TAP_START_TIMEOUT_S) or self.tap is None:
            raise RuntimeError("macOS refused the event tap that tells the user's mouse from ours")

    def take(self) -> bool:
        with self._lock:
            touched = self.touched.is_set()
            if touched:
                self.touched.clear()
                self._move_px = 0.0
        return touched

    def record_user_event(self, kind: int, *, dx: float = 0.0, dy: float = 0.0, now: float | None = None) -> bool:
        """Record one external mouse event. Returns True once it counts as a user takeover."""
        at = time.monotonic() if now is None else now
        with self._lock:
            if kind != Quartz.kCGEventMouseMoved:
                self.touched.set()
                return True
            if at - self._last_move_t > TAKEOVER_WINDOW_S:
                self._move_px = 0.0
            self._last_move_t = at
            self._move_px += math.hypot(dx, dy)
            if self._move_px >= TAKEOVER_MOVE_PX:
                self.touched.set()
                return True
            return False

    def stop(self) -> None:
        if self.tap is not None:
            Quartz.CGEventTapEnable(self.tap, False)
            Quartz.CFMachPortInvalidate(self.tap)
            Quartz.CFRunLoopStop(self.loop)
            self.thread.join(TAP_START_TIMEOUT_S)

    def _run(self) -> None:
        mask = reduce(lambda bits, kind: bits | Quartz.CGEventMaskBit(kind), USER_EVENTS, 0)
        tap = Quartz.CGEventTapCreate(
            Quartz.kCGSessionEventTap, Quartz.kCGHeadInsertEventTap, Quartz.kCGEventTapOptionListenOnly, mask, self._seen, None
        )
        if tap is None:
            self.ready.set()
            return
        self.loop = Quartz.CFRunLoopGetCurrent()
        Quartz.CFRunLoopAddSource(self.loop, Quartz.CFMachPortCreateRunLoopSource(None, tap, 0), Quartz.kCFRunLoopCommonModes)
        Quartz.CGEventTapEnable(tap, True)
        self.tap = tap
        self.ready.set()
        Quartz.CFRunLoopRun()

    def _seen(self, proxy: Any, kind: int, event: Any, refcon: Any) -> Any:
        if kind in TAP_DISABLED:
            Quartz.CGEventTapEnable(self.tap, True)
        elif Quartz.CGEventGetIntegerValueField(event, Quartz.kCGEventSourceUnixProcessID) != self.own_pid:
            dx = float(Quartz.CGEventGetDoubleValueField(event, Quartz.kCGEventMouseEventDeltaX)) if kind == Quartz.kCGEventMouseMoved else 0.0
            dy = float(Quartz.CGEventGetDoubleValueField(event, Quartz.kCGEventMouseEventDeltaY)) if kind == Quartz.kCGEventMouseMoved else 0.0
            self.record_user_event(kind, dx=dx, dy=dy)
        return event


class FrameReceiver(Foundation.NSObject, protocols=[objc.protocolNamed("SCStreamOutput")]):
    def stream_didOutputSampleBuffer_ofType_(self, stream: Any, sample: Any, kind: int) -> None:
        if kind != SCK.SCStreamOutputTypeScreen:
            return
        pool = Foundation.NSAutoreleasePool.alloc().init()
        try:
            pixels = _complete_frame(sample)
            if pixels is not None:
                self.owner.put(pixels)
        except Exception as error:  # noqa: BLE001
            self.owner.fail(error)
        finally:
            del pool


class StreamDelegate(Foundation.NSObject, protocols=[objc.protocolNamed("SCStreamDelegate")]):
    def stream_didStopWithError_(self, stream: Any, error: Any) -> None:
        self.owner.fail(RuntimeError(f"macOS stopped the screen capture: {error}"))


class ScreenStream:
    """A ScreenCaptureKit stream of one whole display, one pixel per point, cursor drawn in."""

    def __init__(self, display: Rect) -> None:
        self.display = display
        self.changed = threading.Condition()
        self.pixels: np.ndarray | None = None
        self.error: BaseException | None = None
        self.stream: Any = None

    def put(self, pixels: np.ndarray) -> None:
        with self.changed:
            self.pixels = pixels
            self.changed.notify_all()

    def fail(self, error: BaseException) -> None:
        with self.changed:
            self.error = self.error or error
            self.changed.notify_all()

    def start(self) -> None:
        content = _await(SCK.SCShareableContent.getShareableContentWithCompletionHandler_, "getShareableContent")
        screen = next((d for d in content.displays() if _rect_of(d.frame()) == self.display), None)
        if screen is None:
            raise RuntimeError(f"no ScreenCaptureKit display matches {self.display}")
        config = SCK.SCStreamConfiguration.alloc().init()
        config.setWidth_(self.display.w)
        config.setHeight_(self.display.h)
        config.setMinimumFrameInterval_(CoreMedia.CMTimeMake(1, STREAM_FPS))
        config.setPixelFormat_(Quartz.kCVPixelFormatType_32BGRA)
        config.setQueueDepth_(QUEUE_DEPTH)
        config.setShowsCursor_(True)
        excluded = [
            app for app in content.applications() if is_protected_app(str(app.applicationName() or ""), str(app.bundleIdentifier() or ""))
        ]
        content_filter = SCK.SCContentFilter.alloc().initWithDisplay_excludingApplications_exceptingWindows_(screen, excluded, [])
        self.receiver = FrameReceiver.alloc().init()
        self.receiver.owner = self
        self.delegate = StreamDelegate.alloc().init()
        self.delegate.owner = self
        self.queue = libdispatch.dispatch_queue_create(b"ippoko.pointer.screen", None)
        self.stream = SCK.SCStream.alloc().initWithFilter_configuration_delegate_(content_filter, config, self.delegate)
        added, error = self.stream.addStreamOutput_type_sampleHandlerQueue_error_(self.receiver, SCK.SCStreamOutputTypeScreen, self.queue, None)
        if not added:
            raise RuntimeError(f"addStreamOutput failed: {error}")
        _await(self.stream.startCaptureWithCompletionHandler_, "startCapture")
        with self.changed:
            if not self.changed.wait_for(lambda: self.pixels is not None or self.error is not None, FIRST_FRAME_TIMEOUT_S):
                self.stop()
                raise TimeoutError(f"the screen capture sent no frame within {FIRST_FRAME_TIMEOUT_S:g} s")

    def newest(self, rect: Rect) -> bytes:
        with self.changed:
            if self.error is not None:
                raise RuntimeError(f"the screen capture failed: {self.error}") from self.error
            pixels = self.pixels
        if pixels is None:
            raise RuntimeError("the screen capture has no frame yet")
        left, top = rect.x - self.display.x, rect.y - self.display.y
        bgra = pixels[top : top + rect.h, left : left + rect.w]
        if bgra.shape[:2] != (rect.h, rect.w):
            raise ValueError(f"{rect} is not inside the captured display {self.display}")
        buffer = io.BytesIO()
        Image.fromarray(bgra[:, :, [2, 1, 0]]).save(buffer, format="JPEG", quality=JPEG_QUALITY)
        return buffer.getvalue()

    def stop(self) -> None:
        stream, self.stream = self.stream, None
        if stream is None:
            return
        try:
            _await(stream.stopCaptureWithCompletionHandler_, "stopCapture")
        except Exception:
            log.exception("stopping the screen capture failed")
        finally:
            stream.removeStreamOutput_type_error_(self.receiver, SCK.SCStreamOutputTypeScreen, None)
            libdispatch.dispatch_sync(self.queue, lambda: None)


def _await(call: Callable[[Callable], None], name: str) -> Any:
    """Runs a ScreenCaptureKit call that answers through a completion handler, and returns its result."""
    done = threading.Event()
    box: list = []

    def handler(*results: Any) -> None:
        box.extend(results)
        done.set()

    started = time.monotonic()
    call(handler)
    if not done.wait(COMPLETION_TIMEOUT_S):
        raise TimeoutError(f"{name} did not complete within {COMPLETION_TIMEOUT_S:g} s")
    log.debug("%s took %.0f ms", name, (time.monotonic() - started) * 1000)
    if box[-1] is not None:
        raise RuntimeError(f"{name} failed: {box[-1]}")
    return box[0] if len(box) > 1 else None


def _complete_frame(sample: Any) -> np.ndarray | None:
    attachments = CoreMedia.CMSampleBufferGetSampleAttachmentsArray(sample, False)
    if not attachments or attachments[0][SCK.SCStreamFrameInfoStatus] != SCK.SCFrameStatusComplete:
        return None
    image = CoreMedia.CMSampleBufferGetImageBuffer(sample)
    if image is None:
        return None
    Quartz.CVPixelBufferLockBaseAddress(image, Quartz.kCVPixelBufferLock_ReadOnly)
    try:
        width = Quartz.CVPixelBufferGetWidth(image)
        height = Quartz.CVPixelBufferGetHeight(image)
        row_bytes = Quartz.CVPixelBufferGetBytesPerRow(image)
        base = Quartz.CVPixelBufferGetBaseAddress(image)
        raw = np.frombuffer(base.as_buffer(row_bytes * height), dtype=np.uint8)
        return raw.reshape(height, row_bytes)[:, : width * 4].copy().reshape(height, width, 4)
    finally:
        Quartz.CVPixelBufferUnlockBaseAddress(image, Quartz.kCVPixelBufferLock_ReadOnly)


def _rect_of(frame: Any) -> Rect:
    return Rect(int(frame.origin.x), int(frame.origin.y), int(frame.size.width), int(frame.size.height))

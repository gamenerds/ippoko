from __future__ import annotations

import base64
import contextlib
import json
import logging
import socket
import threading
import time
import uuid
from collections.abc import Iterable
from typing import Any, Callable

import numpy as np

log = logging.getLogger("ippoko.bridge")

FRAME_SAMPLES = 1280
FRAME_BYTES = FRAME_SAMPLES * 4

_ACTIVE_BRIDGE: NativeBridge | None = None


def get_active_bridge() -> NativeBridge | None:
    b = _ACTIVE_BRIDGE
    return b if b is not None and not b._closed.is_set() else None


def _recv_exact(sock: socket.socket, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def _connect_unix(path: str, timeout_sec: float) -> socket.socket:
    deadline, last_exc = time.monotonic() + timeout_sec, None
    while time.monotonic() < deadline:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.connect(path)
            return s
        except OSError as exc:
            last_exc = exc
            s.close()
            time.sleep(0.2)
    raise ConnectionError(f"Could not connect to native bridge socket {path}: {last_exc}")


class NativeBridge:
    def __init__(self, audio_sock: str, ctrl_sock: str) -> None:
        self.audio_sock_path, self.ctrl_sock_path = audio_sock, ctrl_sock
        self._audio: socket.socket | None = None
        self._ctrl: socket.socket | None = None
        self._send_lock = threading.Lock()
        self._closed = threading.Event()
        self._link_up = threading.Event()
        self._done_cv = threading.Condition()
        self._tracked_ids: set[str] = set()  # clips someone will wait for; only their `playback_done` is kept
        self._done_ids: set[str] = set()
        self._route_changes = 0
        self.aec_active, self.mic_name, self.output_name = False, "", ""
        self.output_is_headphones: bool | None = None
        self.frames_received, self.peak_rms = 0, 0.0
        self.on_audio_frame: Callable[[np.ndarray], None] | None = None
        self.on_message: Callable[[dict[str, Any]], None] | None = None
        self.on_disconnect: Callable[[], None] | None = None
        self.on_reconnect: Callable[[], None] | None = None
        self.reconnect_timeout_sec = 30.0

    @property
    def connected(self) -> bool:
        return self._link_up.is_set() and not self._closed.is_set()

    def connect(self, timeout_sec: float = 20.0) -> None:
        global _ACTIVE_BRIDGE
        self._open_sockets(timeout_sec)
        _ACTIVE_BRIDGE = self
        threading.Thread(target=self._ctrl_supervisor, name="bridge-ctrl", daemon=True).start()
        log.info("Connected to native Ippoko.app bridge (%s, %s)", self.audio_sock_path, self.ctrl_sock_path)

    def _open_sockets(self, timeout_sec: float) -> None:
        ctrl = _connect_unix(self.ctrl_sock_path, timeout_sec)
        audio = _connect_unix(self.audio_sock_path, timeout_sec)
        self._ctrl, self._audio = ctrl, audio
        self._link_up.set()
        threading.Thread(target=self._audio_loop, args=(audio,), name="bridge-audio", daemon=True).start()

    def _drop_link(self) -> None:
        self._link_up.clear()
        for s in (self._audio, self._ctrl):
            if s is not None:
                with contextlib.suppress(OSError):
                    s.close()
        with self._done_cv:
            self._done_cv.notify_all()

    def _ctrl_supervisor(self) -> None:
        while not self._closed.is_set():
            self._ctrl_loop()
            if self._closed.is_set():
                break
            self._drop_link()
            log.info("Ippoko.app disconnected; waiting up to %.0fs for it to come back...", self.reconnect_timeout_sec)
            try:
                self._open_sockets(self.reconnect_timeout_sec)
            except ConnectionError:
                log.warning("Ippoko.app did not come back")
                self.close()
                if self.on_disconnect:
                    self.on_disconnect()
                return
            log.info("Reconnected to Ippoko.app")
            try:
                if self.on_reconnect:
                    self.on_reconnect()
            except Exception:
                log.exception("on_reconnect failed")

    def close(self) -> None:
        global _ACTIVE_BRIDGE
        if self._closed.is_set():
            return
        self._closed.set()
        if _ACTIVE_BRIDGE is self:
            _ACTIVE_BRIDGE = None
        self._drop_link()

    def _audio_loop(self, sock: socket.socket) -> None:
        try:
            while not self._closed.is_set() and (raw := _recv_exact(sock, FRAME_BYTES)) is not None:
                # copy: downstream queues and numpy writes must never alias the read-only bytes buffer
                frame = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
                self.frames_received += 1
                self.peak_rms = max(self.peak_rms, float(np.sqrt(np.mean(frame * frame))))
                if (cb := self.on_audio_frame) is not None:
                    cb(frame)
        except OSError:
            pass
        log.info("Native audio socket closed")

    def _ctrl_loop(self) -> None:
        sock, buf = self._ctrl, b""
        assert sock is not None
        try:
            while not self._closed.is_set() and (chunk := sock.recv(65536)):
                buf += chunk
                *lines, buf = buf.split(b"\n")
                for line in lines:
                    try:
                        msg = json.loads(line) if line.strip() else None
                    except json.JSONDecodeError:
                        continue
                    if msg is not None:
                        self._handle(msg)
        except OSError:
            pass
        log.info("Native control socket closed")

    def _handle(self, msg: dict[str, Any]) -> None:
        kind = msg.get("type")
        if kind == "playback_done":
            pid = str(msg.get("id", ""))
            with self._done_cv:
                if pid in self._tracked_ids:
                    self._done_ids.add(pid)
                    self._done_cv.notify_all()
            return
        if kind == "aec_status":
            self.aec_active = bool(msg.get("enabled"))
            self.mic_name = str(msg.get("mic") or self.mic_name)
            if "output" in msg:
                self.output_name = str(msg.get("output") or "")
            if msg.get("output_is_headphones") is not None:
                self.output_is_headphones = bool(msg["output_is_headphones"])
            elif "output" in msg:
                self.output_is_headphones = None
        if kind in ("aec_status", "playback_paused"):
            with self._done_cv:
                self._route_changes += 1
                self._done_cv.notify_all()
        if (cb := self.on_message) is not None:
            try:
                cb(msg)
            except Exception:
                log.exception("Bridge message handler failed for %r", kind)

    def send(self, payload: dict[str, Any]) -> None:
        sock = self._ctrl
        if sock is None or not self.connected:
            return
        with self._send_lock:
            try:
                sock.sendall((json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8"))
            except OSError:
                pass

    def enqueue_pcm(
        self, samples: np.ndarray, sample_rate: int, *, speech: bool = True, text: str = "", reply_id: str = "", track: bool = True,
    ) -> str:
        """
        Queue a clip; `text` is what it says as written, for the orb to show once it is heard, as part of reply `reply_id`.
        With `track`, its `playback_done` is kept until `wait_done` collects it, so the caller must wait or `forget` it.
        """
        pid = uuid.uuid4().hex
        if track:
            with self._done_cv:
                self._tracked_ids.add(pid)
        audio = np.ascontiguousarray(samples, dtype="<f4").reshape(-1)
        b64 = base64.b64encode(audio.tobytes()).decode("ascii")
        payload = {"type": "play_pcm", "id": pid, "sample_rate": int(sample_rate), "b64_f32": b64, "speech": speech}
        if text:
            payload["text"] = text
        if reply_id:
            payload["reply_id"] = reply_id
        self.send(payload)
        return pid

    def wait_done(
        self, pid: str, timeout: float, stop_event: threading.Event | None = None, *, route_changes_at_start: int | None = None
    ) -> bool:
        deadline = time.monotonic() + timeout
        with self._done_cv:
            self._tracked_ids.add(pid)
            try:
                if route_changes_at_start is None:
                    route_changes_at_start = self._route_changes
                while pid not in self._done_ids:
                    recovery_slack = min(18.0, 6.0 * (self._route_changes - route_changes_at_start))
                    remaining = deadline + recovery_slack - time.monotonic()
                    if not self.connected or (stop_event is not None and stop_event.is_set()) or remaining <= 0:
                        return False
                    self._done_cv.wait(timeout=min(remaining, 0.05))
                return True
            finally:
                self._forget_unlocked(pid)

    def forget(self, pids: Iterable[str]) -> None:
        """Stop keeping the `playback_done` of tracked clips nobody will wait for."""
        with self._done_cv:
            for pid in pids:
                self._forget_unlocked(pid)

    def _forget_unlocked(self, pid: str) -> None:
        self._tracked_ids.discard(pid)
        self._done_ids.discard(pid)

    def play(
        self, samples: np.ndarray, sample_rate: int, *, blocking: bool = True, stop_event: threading.Event | None = None, speech: bool = True
    ) -> None:
        self.play_clips([(samples, sample_rate)], blocking=blocking, stop_event=stop_event, speech=speech)

    def play_clips(
        self, clips: Iterable[tuple[np.ndarray, int] | tuple[np.ndarray, int, str]], *, blocking: bool = True,
        stop_event: threading.Event | None = None, speech: bool = True, reply_id: str = "",
    ) -> None:
        """Play `(samples, rate)` or `(samples, rate, text)` clips in order; see `enqueue_pcm`."""
        last_id, ends_at, batch_ids = None, 0.0, []
        with self._done_cv:
            route_changes_at_start = self._route_changes
        try:
            for samples, rate, *text in clips:
                if samples.size == 0:
                    continue
                last_id = self.enqueue_pcm(
                    samples, rate, speech=speech, text=text[0] if text else "", reply_id=reply_id, track=blocking
                )
                batch_ids.append(last_id)
                ends_at = max(ends_at, time.monotonic()) + samples.size / float(rate)  # playback pauses when a clip comes late
            if blocking and last_id is not None:
                completed = self.wait_done(
                    last_id,
                    timeout=max(ends_at - time.monotonic(), 0.0) + 3.0,
                    stop_event=stop_event,
                    route_changes_at_start=route_changes_at_start,
                )
                if not completed and self.connected and (stop_event is None or not stop_event.is_set()):
                    self.stop_playback()
        finally:
            self.forget(batch_ids)

    def stop_playback(self) -> None:
        self.send({"type": "stop_playback"})

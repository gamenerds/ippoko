"""Carries out one spoken pointer instruction through the pointer worker (`python -m ippoko.pointer`).

The worker holds a model of about 0.9 GB, so there is one per process, started on first use and reused while it lives. It
exits by itself after `[computer_use] idle_minutes` with nothing to do; the next instruction starts another. A gesture
answers with one line the chat model can speak from, and raises `NotDone` with such a line when it didn't happen.
"""

from __future__ import annotations

import atexit
import logging
import math
import platform
import queue
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable
from enum import Enum
from pathlib import Path
from typing import IO, Any

from ippoko.cancel import check_cancelled
from ippoko.config import IppokoConfig
from ippoko.pointer.protocol import Act, Blocked, Message, Ready, Result, decode, encode
from ippoko.pointer.types import Outcome
from ippoko.ram import (
    FREE_RAM_HEADROOM_GB,
    SYSTEM_RESERVE_GB,
    SystemMemory,
    read_system_memory,
    speech_ram_mb_for,
    utility_model_ram_gb,
)

log = logging.getLogger("ippoko.computer_use")

WORKER_PEAK_GB = 1.9  # the worker's own peak during a step, measured; it holds about 0.9 GB between steps
MIN_AVAILABLE_GB = WORKER_PEAK_GB + FREE_RAM_HEADROOM_GB  # the same headroom ram.py keeps for a model switch
READY_TIMEOUT_S = 60.0  # process start, model load and one warm-up step take several seconds
RESULT_GRACE_S = 10.0  # past the gesture's own timeout, before the worker counts as hung
STOP_WAIT_S = 3.0

_NOT_STARTED = "Couldn't move the mouse: the pointer model didn't start (see logs/pointer.log)."


def accessibility_name(macos: str) -> str:
    """What System Settings calls the permission to control the Mac. macOS 27 renamed it."""
    return "Device Control and Data Access" if int(macos.split(".")[0] or 0) >= 27 else "Accessibility"


PERMISSION_NAMES = {"screen_recording": "Screen Recording", "accessibility": accessibility_name(platform.mac_ver()[0])}

OUTCOME_LINES: dict[Outcome, str] = {
    Outcome.RELEASED: 'Did "{instruction}" on the screen.',
    Outcome.COMPLETE: 'Did "{instruction}" on the screen, and it looks done.',
    Outcome.IMPOSSIBLE: "Didn't do \"{instruction}\": the pointer model couldn't find that on the screen.",
    Outcome.TIMED_OUT: 'Tried "{instruction}" but gave up after {timeout:g} seconds without finishing.',
    Outcome.TAKEN_OVER: 'Stopped "{instruction}" partway because the user moved the mouse.',
    Outcome.FAILED: 'Tried "{instruction}" but it failed{why}.',
}


class NotDone(Exception):
    """An order that was not carried out. Its text says so, and why, for the chat model to speak from."""


class Silence(Enum):
    QUIET = "quiet"  # no line before the deadline
    CLOSED = "closed"  # its output ended: it exited


def blocked_line(missing: tuple[str, ...]) -> str:
    names = " and ".join(PERMISSION_NAMES.get(p, p) for p in missing or PERMISSION_NAMES)
    return (
        f"Didn't touch the screen: Ippoko needs the {names} permission for that. "
        f"The user can turn it on in System Settings, Privacy & Security, {names}, then ask again."
    )


class PointerWorker:
    """Owns the worker process. `act` calls run one at a time."""

    def __init__(
        self,
        command: list[str] | None = None,
        *,
        memory: Callable[[], SystemMemory] = read_system_memory,
        ready_timeout_s: float = READY_TIMEOUT_S,
    ) -> None:
        self._command = command or [sys.executable, "-m", "ippoko.pointer"]
        self._memory = memory
        self._ready_timeout_s = ready_timeout_s
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._lines: queue.Queue[bytes | None] = queue.Queue()
        self._atexit_registered = False

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def act(self, instruction: str, config: IppokoConfig) -> str:
        settings = config.computer_use
        with self._lock:
            return self._act_locked(instruction, settings, config.logs_dir / "pointer.log")

    def stop(self) -> None:
        with self._lock:
            self._stop_locked()

    def _act_locked(self, instruction: str, settings: Any, log_path: Path) -> str:
        timeout_s = float(settings.timeout_s)
        act = Act(id=uuid.uuid4().hex[:8], instruction=instruction, timeout_s=timeout_s)
        for attempt in range(2):
            if not self.running:
                self._start_locked(log_path, float(settings.idle_minutes) * 60)
            try:
                self._send(act)
                break
            except OSError:  # it exited after the check, so the Act never reached it: a fresh worker can take it
                log.info("Pointer worker had exited; starting another")
                self._stop_locked()
                if attempt:
                    raise NotDone(f"Couldn't do \"{instruction}\": the pointer worker kept exiting (see logs/pointer.log).") from None
        answer = self._next(time.monotonic() + timeout_s + RESULT_GRACE_S)
        if isinstance(answer, Result) and answer.id == act.id:
            why = f" ({answer.detail})" if answer.detail else ""
            line = OUTCOME_LINES[answer.outcome].format(instruction=instruction, timeout=timeout_s, why=why)
            if answer.outcome in (Outcome.RELEASED, Outcome.COMPLETE):
                return line
            raise NotDone(line)
        self._stop_locked()
        if answer is Silence.QUIET:
            log.warning("Pointer worker gave no result in %.0fs; stopped it", timeout_s + RESULT_GRACE_S)
            raise NotDone(
                f"Gave up on \"{instruction}\": the pointer didn't answer in {timeout_s + RESULT_GRACE_S:g} seconds, so it was stopped."
            )
        log.warning("Pointer worker answered a gesture with %s; stopped it", type(answer).__name__)
        raise NotDone(f"Couldn't finish \"{instruction}\": the pointer worker stopped unexpectedly (see logs/pointer.log).")

    def _start_locked(self, log_path: Path, idle_s: float) -> None:
        """Start a worker that exits after `idle_s` idle, and wait until it is ready."""
        available = self._memory().available_gb
        if available is not None and available < MIN_AVAILABLE_GB:
            log.info("Not starting the pointer worker: %.1f GB free, needs %.1f GB", available, MIN_AVAILABLE_GB)
            raise NotDone(
                f"Didn't touch the screen: only {available:.1f} GB of memory is free and the pointer model needs about "
                f"{MIN_AVAILABLE_GB:.0f} GB. Closing some apps would free it up."
            )
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log.info("Starting the pointer worker")
        try:
            with log_path.open("ab") as err:
                self._proc = subprocess.Popen([*self._command, "--idle-s", f"{idle_s:g}"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err)
        except OSError as exc:
            log.warning("Couldn't start the pointer worker: %s", exc)
            raise NotDone(_NOT_STARTED) from exc
        self._lines = queue.Queue()
        threading.Thread(
            target=_read_lines, args=(self._proc.stdout, self._lines), name="pointer-worker-stdout", daemon=True
        ).start()
        if not self._atexit_registered:
            atexit.register(self.stop)
            self._atexit_registered = True
        first = self._next(time.monotonic() + self._ready_timeout_s)
        if isinstance(first, Ready):
            return
        self._stop_locked()
        if isinstance(first, Blocked):
            log.info("Pointer worker is missing permissions: %s", ", ".join(first.missing))
            raise NotDone(blocked_line(first.missing))
        log.warning("Pointer worker didn't start: first message %r", first)
        raise NotDone(_NOT_STARTED)

    def _send(self, message: Message) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        self._proc.stdin.write((encode(message) + "\n").encode())
        self._proc.stdin.flush()

    def _next(self, deadline: float) -> Message | Silence:
        """The worker's next message, or why there is none."""
        while (left := deadline - time.monotonic()) > 0:
            try:
                raw = self._lines.get(timeout=left)
            except queue.Empty:
                return Silence.QUIET
            if raw is None:
                return Silence.CLOSED
            try:
                return decode(raw.decode("utf-8", errors="replace"))
            except ValueError:
                log.debug("Pointer worker printed %r", raw[:200])
        return Silence.QUIET

    def _stop_locked(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        if proc.poll() is None:
            log.info("Stopping the pointer worker (pid %d)", proc.pid)
            try:
                proc.stdin.close()  # type: ignore[union-attr]  # EOF is its signal to exit
                proc.wait(timeout=STOP_WAIT_S)
            except (OSError, subprocess.TimeoutExpired):
                proc.kill()
        proc.wait()


def _read_lines(stream: IO[bytes], into: queue.Queue[bytes | None]) -> None:
    try:
        for raw in stream:
            into.put(raw)
    finally:
        into.put(None)


_worker = PointerWorker()


def min_machine_gb(config: IppokoConfig) -> int:
    """The smallest Mac (total GB) that holds the worker's peak next to the always-on models, speech and everyday apps."""
    speech_gb = speech_ram_mb_for(config.stt.model) / 1000
    return math.ceil(SYSTEM_RESERVE_GB + utility_model_ram_gb() + speech_gb + WORKER_PEAK_GB)


def unavailable_reason(config: IppokoConfig, memory: SystemMemory | None = None) -> str:
    """Why this Mac can never run the pointer model, whatever is open; "" when it can."""
    memory = memory or read_system_memory()
    needed = min_machine_gb(config)
    if memory.total_bytes <= 0 or memory.total_gb >= needed:
        return ""
    return (
        f"Dragging, and clicking things that have neither a name nor words on them, needs a Mac with at least {needed} GB of RAM: "
        f"the pointer model peaks near {WORKER_PEAK_GB:g} GB on top of "
        f"{config.assistant.name.strip() or 'Dopa'}'s own models, macOS and your apps. This Mac has {memory.total_gb:.0f} GB."
    )


def run(instruction: str, config: IppokoConfig) -> str:
    """Do one gesture on screen and say what happened, in one line. Raises `NotDone`."""
    check_cancelled()
    return _worker.act(instruction, config)


def shutdown() -> None:
    _worker.stop()

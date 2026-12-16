"""The Pomodoro timer: focus sprints and breaks, driven by voice and by the menu bar app."""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from enum import Enum
from typing import Any

from ippoko.config import IppokoConfig, set_settings
from ippoko.local_llm import CLASSIFIER_SLOT

log = logging.getLogger("ippoko.pomodoro")

MIN_MINUTES, MAX_MINUTES = 1, 60
DEFAULT_WORK_MINUTES, DEFAULT_BREAK_MINUTES = 15, 5


class PomodoroPhase(str, Enum):
    IDLE = "idle"
    WORK = "work"
    BREAK = "break"


class PomodoroStatus(str, Enum):
    IDLE = "idle"
    RUNNING = "running"
    PAUSED = "paused"


def clamp_minutes(value: Any, fallback: int) -> int:
    try:
        minutes = int(value)
    except (TypeError, ValueError):
        minutes = fallback
    return max(MIN_MINUTES, min(MAX_MINUTES, minutes))


@dataclass(frozen=True)
class PomodoroSnapshot:
    phase: PomodoroPhase
    status: PomodoroStatus
    work_minutes: int
    break_minutes: int
    total_sec: int
    remaining_sec: int
    ends_at: float | None
    completed: int

    def __post_init__(self) -> None:
        timed = self.phase in (PomodoroPhase.WORK, PomodoroPhase.BREAK)
        if self.status is PomodoroStatus.IDLE:
            ok = self.phase is PomodoroPhase.IDLE and self.total_sec == 0 and self.remaining_sec == 0 and self.ends_at is None
        elif self.status is PomodoroStatus.RUNNING:
            ok = timed and self.total_sec > 0 and self.ends_at is not None
        else:
            ok = timed and self.total_sec > 0 and self.remaining_sec > 0 and self.ends_at is None
        if not ok:
            raise ValueError(f"Impossible Pomodoro state: {self!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase": self.phase.value, "status": self.status.value,
            "work_minutes": self.work_minutes, "break_minutes": self.break_minutes,
            "total_sec": self.total_sec, "remaining_sec": self.remaining_sec, "ends_at": self.ends_at,
            "completed": self.completed,
        }


@dataclass(frozen=True)
class _Running:
    phase: PomodoroPhase
    total_sec: int
    deadline: float  # on the monotonic clock


@dataclass(frozen=True)
class _Paused:
    phase: PomodoroPhase
    total_sec: int
    remaining: float


PhaseComplete = Callable[..., None]  # (completed_phase=, next_phase=, snap=) as keywords


class PomodoroTimer:
    """Work runs into a break on its own; a break runs out to idle. Every change calls `on_change`, and a phase that runs
    out also calls `on_phase_complete`, always outside the lock."""

    def __init__(
        self, config: IppokoConfig, *, on_change: Callable[[], None] | None = None, on_phase_complete: PhaseComplete | None = None,
        monotonic: Callable[[], float] = time.monotonic, wall: Callable[[], float] = time.time, today: Callable[[], date] = date.today,
    ) -> None:
        self._config = config
        self._on_change, self._on_phase_complete = on_change, on_phase_complete
        self._monotonic, self._wall, self._today = monotonic, wall, today
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._session: _Running | _Paused | None = None
        self._completed, self._completed_on = 0, today()
        self._watcher: threading.Thread | None = None
        self._watching = False

    @property
    def work_minutes(self) -> int:
        return clamp_minutes(self._config.pomodoro.work_minutes, DEFAULT_WORK_MINUTES)

    @property
    def break_minutes(self) -> int:
        return clamp_minutes(self._config.pomodoro.break_minutes, DEFAULT_BREAK_MINUTES)

    def snapshot(self) -> PomodoroSnapshot:
        with self._lock:
            return self._snapshot()

    def is_working(self) -> bool:
        with self._lock:
            return isinstance(self._session, _Running) and self._session.phase is PomodoroPhase.WORK

    def is_active(self) -> bool:
        with self._lock:
            return self._session is not None

    def start(
        self, phase: PomodoroPhase = PomodoroPhase.WORK, *, minutes: int | None = None,
        work_minutes: int | None = None, break_minutes: int | None = None,
    ) -> PomodoroSnapshot:
        if phase is PomodoroPhase.IDLE:
            raise ValueError("A Pomodoro starts with work or a break")
        if work_minutes is not None or break_minutes is not None:
            self.set_defaults(work_minutes=work_minutes, break_minutes=break_minutes)
        default = self.work_minutes if phase is PomodoroPhase.WORK else self.break_minutes
        seconds = (default if minutes is None else clamp_minutes(minutes, default)) * 60
        return self._change(lambda now: _Running(phase, seconds, now + seconds))

    def pause(self) -> PomodoroSnapshot:
        return self._change(lambda now: _Paused(s.phase, s.total_sec, s.deadline - now) if isinstance(s := self._session, _Running) else s)

    def resume(self) -> PomodoroSnapshot:
        return self._change(lambda now: _Running(s.phase, s.total_sec, now + s.remaining) if isinstance(s := self._session, _Paused) else s)

    def stop(self) -> PomodoroSnapshot:
        return self._change(lambda now: None)

    def skip(self) -> PomodoroSnapshot:
        def skipped(now: float) -> _Running | _Paused | None:
            s = self._session
            if s is None or s.phase is PomodoroPhase.BREAK:
                return None
            return self._break_from(now)

        return self._change(skipped)

    def adjust(self, minutes: int) -> PomodoroSnapshot:
        seconds = clamp_minutes(minutes, self.work_minutes) * 60
        with self._lock:
            idle = self._session is None
        if idle:
            return self.set_defaults(work_minutes=seconds // 60)

        def adjusted(now: float) -> _Running | _Paused | None:
            s = self._session
            if isinstance(s, _Running):
                return _Running(s.phase, seconds, now + seconds)
            return _Paused(s.phase, seconds, seconds) if s is not None else None

        return self._change(adjusted)

    def set_defaults(self, *, work_minutes: int | None = None, break_minutes: int | None = None) -> PomodoroSnapshot:
        changes = [
            ("pomodoro", key, clamp_minutes(value, current))
            for key, value, current in (("work_minutes", work_minutes, self.work_minutes), ("break_minutes", break_minutes, self.break_minutes))
            if value is not None
        ]
        # The config's listeners push state to the app, which reads `snapshot()`: never call them holding our lock
        changed = set_settings(self._config, changes, source="pomodoro")
        if changed:
            self._emit(None)
        return self.snapshot()

    def tick(self) -> PomodoroSnapshot:
        with self._cond:
            finished = self._advance()
            if finished:
                self._cond.notify_all()
            snap = self._snapshot()
        if finished:
            self._emit((finished, snap))
        return snap

    def start_watcher(self) -> None:
        with self._cond:
            if self._watcher is not None and self._watcher.is_alive():
                return
            self._watching = True
            self._watcher = threading.Thread(target=self._watch, name="pomodoro", daemon=True)
            self._watcher.start()

    def stop_watcher(self) -> None:
        with self._cond:
            self._watching = False
            self._cond.notify_all()
            watcher, self._watcher = self._watcher, None
        if watcher is not None and watcher is not threading.current_thread():
            watcher.join(timeout=2.0)

    def _watch(self) -> None:
        while True:
            with self._cond:
                if not self._watching:
                    return
                s = self._session
                left = s.deadline - self._monotonic() if isinstance(s, _Running) else None
                if left is None or left > 0:
                    self._cond.wait(left)
                    continue
            self.tick()

    def _change(self, transition: Callable[[float], _Running | _Paused | None]) -> PomodoroSnapshot:
        with self._cond:
            finished = self._advance()
            before = self._session
            self._session = transition(self._monotonic())
            changed = finished or self._session != before
            if changed:
                self._cond.notify_all()
            snap = self._snapshot()
        if finished:
            self._emit((finished, snap))
        elif changed:
            self._emit(None)
        return snap

    def _break_from(self, now: float) -> _Running:
        seconds = self.break_minutes * 60
        return _Running(PomodoroPhase.BREAK, seconds, now + seconds)

    def _advance(self) -> PomodoroPhase | None:
        """Ends a running phase whose time is up; returns the phase that just finished."""
        s, now = self._session, self._monotonic()
        if not isinstance(s, _Running) or now < s.deadline:
            return None
        if s.phase is PomodoroPhase.WORK:
            self._completed = self._completed_today() + 1
            self._session = self._break_from(now)
        else:
            self._session = None
        return s.phase

    def _completed_today(self) -> int:
        today = self._today()
        if today != self._completed_on:
            self._completed, self._completed_on = 0, today
        return self._completed

    def _snapshot(self) -> PomodoroSnapshot:
        s, now = self._session, self._monotonic()
        common = dict(work_minutes=self.work_minutes, break_minutes=self.break_minutes, completed=self._completed_today())
        if isinstance(s, _Running):
            left = max(0.0, s.deadline - now)
            return PomodoroSnapshot(s.phase, PomodoroStatus.RUNNING, total_sec=s.total_sec, remaining_sec=math.ceil(left),
                                    ends_at=self._wall() + left, **common)
        if isinstance(s, _Paused):
            return PomodoroSnapshot(s.phase, PomodoroStatus.PAUSED, total_sec=s.total_sec, remaining_sec=math.ceil(s.remaining),
                                    ends_at=None, **common)
        return PomodoroSnapshot(PomodoroPhase.IDLE, PomodoroStatus.IDLE, total_sec=0, remaining_sec=0, ends_at=None, **common)

    def _emit(self, finished: tuple[PomodoroPhase, PomodoroSnapshot] | None) -> None:
        _safe(self._on_change)
        if finished is not None and self._on_phase_complete is not None:
            phase, snap = finished
            _safe(self._on_phase_complete, completed_phase=phase, next_phase=snap.phase, snap=snap)


def _safe(callback: Callable[..., object] | None, **kwargs: object) -> None:
    if callback is None:
        return
    try:
        callback(**kwargs)
    except Exception as exc:
        log.warning("Pomodoro callback failed: %s", exc)


# Voice commands: the local 4B model reads the transcript into one JSON command.


class PomodoroAction(str, Enum):
    START = "start"
    PAUSE = "pause"
    RESUME = "resume"
    STOP = "stop"
    SKIP = "skip"
    STATUS = "status"
    ADJUST = "adjust"
    SET_DEFAULTS = "set_defaults"


@dataclass(frozen=True)
class PomodoroCommand:
    action: PomodoroAction
    phase: PomodoroPhase = PomodoroPhase.WORK  # what START starts
    minutes: int | None = None  # START: this phase only; ADJUST: the running phase
    work_minutes: int | None = None  # START and SET_DEFAULTS: the new defaults
    break_minutes: int | None = None
    heard: str = ""


POMODORO_PROMPT = """You turn what a user said to a voice assistant (speech recognition, may be garbled) into a Pomodoro timer command.
The first line says whether a Pomodoro or break timer is running (active=true) or not.

Reply with ONE JSON object and nothing else:
{"action": "start|pause|resume|stop|skip|status|adjust|set_defaults|none", "phase": "work|break", "minutes": null, "work_minutes": null, "break_minutes": null}

action:
start         start a Pomodoro / focus sprint (phase "work") or a break (phase "break")
pause         pause the running timer
resume        resume a paused timer
stop          stop or cancel the timer
skip          skip ahead to the next phase
status        how much time is left, how the timer is going
adjust        change the length of the current timer (needs "minutes")
set_defaults  change the default focus and break lengths (needs "work_minutes" and/or "break_minutes")
none          anything that is not about the Pomodoro / focus / break timer, including music, videos, the clock, chat, questions

Minutes are whole numbers; write words as digits ("forty five" -> 45, "half an hour" -> 30). Leave unknown lengths null.
"timer", "the clock" and "break" alone count as the Pomodoro only when active=true.

Examples:
active=false
User: start a pomodoro -> {"action": "start", "phase": "work", "minutes": null, "work_minutes": null, "break_minutes": null}
active=false
User: start a 45 minute focus sprint -> {"action": "start", "phase": "work", "minutes": null, "work_minutes": 45, "break_minutes": null}
active=false
User: 25 5 pomodoro -> {"action": "start", "phase": "work", "minutes": null, "work_minutes": 25, "break_minutes": 5}
active=false
User: take a 5 minute break -> {"action": "start", "phase": "break", "minutes": 5, "work_minutes": null, "break_minutes": null}
active=true
User: start a break -> {"action": "start", "phase": "break", "minutes": null, "work_minutes": null, "break_minutes": null}
active=true
User: pause the timer -> {"action": "pause", "phase": "work", "minutes": null, "work_minutes": null, "break_minutes": null}
active=true
User: resume the pomodoro -> {"action": "resume", "phase": "work", "minutes": null, "work_minutes": null, "break_minutes": null}
active=true
User: stop the pomodoro -> {"action": "stop", "phase": "work", "minutes": null, "work_minutes": null, "break_minutes": null}
active=true
User: skip to the break -> {"action": "skip", "phase": "work", "minutes": null, "work_minutes": null, "break_minutes": null}
active=true
User: how much time is left -> {"action": "status", "phase": "work", "minutes": null, "work_minutes": null, "break_minutes": null}
active=true
User: make the timer 15 minutes -> {"action": "adjust", "phase": "work", "minutes": 15, "work_minutes": null, "break_minutes": null}
active=false
User: set default pomodoro to 50 and 10 -> {"action": "set_defaults", "phase": "work", "minutes": null, "work_minutes": 50, "break_minutes": 10}
active=false
User: tell me about tomatoes -> {"action": "none", "phase": "work", "minutes": null, "work_minutes": null, "break_minutes": null}
active=true
User: pause the music -> {"action": "none", "phase": "work", "minutes": null, "work_minutes": null, "break_minutes": null}
active=false
User: what time is it -> {"action": "none", "phase": "work", "minutes": null, "work_minutes": null, "break_minutes": null}"""

_TIMED_PHASES = {PomodoroPhase.WORK.value: PomodoroPhase.WORK, PomodoroPhase.BREAK.value: PomodoroPhase.BREAK}


def _minutes(value: Any) -> int | None:
    """Whole minutes, clamped to the timer's range, or None for a missing or nonsense length."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        minutes = int(value)
    except (ValueError, OverflowError):
        return None
    return clamp_minutes(minutes, MIN_MINUTES) if minutes > 0 else None


def _json_object(raw: str) -> dict[str, Any] | None:
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        out = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return None
    return out if isinstance(out, dict) else None


def parse_pomodoro_command(
    text: str, *, assistant_name: str = "Dopa", active: bool = False, brain: Any | None = None
) -> PomodoroCommand | None:
    """The Pomodoro command the local model reads in `text`, or None for anything else or without a model."""
    heard = (text or "").strip()
    if brain is None or not heard:
        return None
    raw = brain.chat(
        [{"role": "system", "content": POMODORO_PROMPT}, {"role": "user", "content": f"active={str(active).lower()}\nUser: {heard}"}],
        max_tokens=64,
        temperature=0.0,
        json_object=True,
        cache_key=POMODORO_PROMPT,
        slot=CLASSIFIER_SLOT,
    )
    out = _json_object(raw) if isinstance(raw, str) else None
    if out is None:
        return None
    try:
        action = PomodoroAction(str(out.get("action", "")).strip().lower())
    except ValueError:
        return None
    phase = _TIMED_PHASES.get(str(out.get("phase") or "").strip().lower(), PomodoroPhase.WORK)
    minutes, work, rest = (_minutes(out.get(k)) for k in ("minutes", "work_minutes", "break_minutes"))
    if action is PomodoroAction.ADJUST:
        minutes = next((m for m in (minutes, work, rest) if m is not None), None)
        return None if minutes is None else PomodoroCommand(action, minutes=minutes, heard=heard)
    if action is PomodoroAction.SET_DEFAULTS:
        if work is None and rest is None:
            return None
        return PomodoroCommand(action, work_minutes=work, break_minutes=rest, heard=heard)
    if action is not PomodoroAction.START:
        return PomodoroCommand(action, heard=heard)
    if phase is PomodoroPhase.BREAK:
        return PomodoroCommand(action, phase, minutes=next((m for m in (minutes, rest) if m is not None), None), heard=heard)
    if rest is None:
        return PomodoroCommand(action, minutes=minutes if work is None else work, heard=heard)  # a one-off length, the defaults stay
    return PomodoroCommand(action, work_minutes=work, break_minutes=rest, heard=heard)


def _plural(n: int, unit: str) -> str:
    return f"{n} {unit}{'' if n == 1 else 's'}"


def say_duration(seconds: int, *, exact: bool = True) -> str:
    """"11 minutes and 20 seconds"; not `exact`, two minutes and up round to whole minutes ("8 minutes")."""
    minutes, secs = divmod(max(0, int(seconds)), 60)
    if not exact and minutes >= 2:
        return _plural((int(seconds) + 30) // 60, "minute")
    if minutes and secs:
        return f"{_plural(minutes, 'minute')} and {_plural(secs, 'second')}"
    return _plural(minutes, "minute") if minutes else _plural(secs, "second")


def _phase_name(phase: PomodoroPhase) -> str:
    return "your break" if phase is PomodoroPhase.BREAK else "your focus sprint"


def _plan(snap: PomodoroSnapshot) -> str:
    return f"{snap.work_minutes} minutes of focus, then a {snap.break_minutes}-minute break"


_NOTHING_RUNNING = "There's no pomodoro running. Say start a pomodoro whenever you're ready."


def _status(snap: PomodoroSnapshot) -> str:
    if snap.status is PomodoroStatus.IDLE:
        done = f" You've done {_plural(snap.completed, 'pomodoro')} today." if snap.completed else ""
        return f"No pomodoro running. The next one is {_plan(snap)}.{done}"
    left = f"{say_duration(snap.remaining_sec, exact=False)} left on {_phase_name(snap.phase)}"
    return f"Paused, with {left}." if snap.status is PomodoroStatus.PAUSED else f"{left[0].upper()}{left[1:]}."


def execute_pomodoro_command(cmd: PomodoroCommand, timer: PomodoroTimer) -> str:
    """Runs `cmd` on `timer`; returns what to say."""
    before = timer.tick()
    if cmd.action is PomodoroAction.START:
        snap = timer.start(cmd.phase, minutes=cmd.minutes, work_minutes=cmd.work_minutes, break_minutes=cmd.break_minutes)
        if snap.phase is PomodoroPhase.BREAK:
            return f"Break started. {snap.total_sec // 60} minutes to recharge."
        return f"Pomodoro started. {snap.total_sec // 60} minutes of focus, then a {snap.break_minutes}-minute break."
    if cmd.action is PomodoroAction.STATUS:
        return _status(before)
    if cmd.action is PomodoroAction.SET_DEFAULTS:
        snap = timer.set_defaults(work_minutes=cmd.work_minutes, break_minutes=cmd.break_minutes)
        return f"Done. Pomodoros are now {_plan(snap)}."
    if before.status is PomodoroStatus.IDLE and cmd.action is not PomodoroAction.ADJUST:
        return _NOTHING_RUNNING
    if cmd.action is PomodoroAction.PAUSE:
        if before.status is PomodoroStatus.PAUSED:
            return f"It's already paused, with {say_duration(before.remaining_sec)} left."
        return f"Paused with {say_duration(timer.pause().remaining_sec)} left."
    if cmd.action is PomodoroAction.RESUME:
        if before.status is PomodoroStatus.RUNNING:
            return f"It's still running. {_status(before)}"
        snap = timer.resume()
        return f"Back to it. {say_duration(snap.remaining_sec)} left on {_phase_name(snap.phase)}."
    if cmd.action is PomodoroAction.STOP:
        timer.stop()
        return "Break's off. Pomodoro stopped." if before.phase is PomodoroPhase.BREAK else "Pomodoro stopped."
    if cmd.action is PomodoroAction.SKIP:
        snap = timer.skip()
        if snap.phase is PomodoroPhase.BREAK:
            return f"Skipping ahead to your {snap.break_minutes}-minute break."
        return "Break skipped. Ready for the next one when you are."
    snap = timer.adjust(cmd.minutes or before.work_minutes)
    if before.status is PomodoroStatus.IDLE:
        return f"Okay, pomodoros are now {_plan(snap)}."
    when = "starting now" if snap.status is PomodoroStatus.RUNNING else "still paused"
    return f"Done. {_plural(snap.total_sec // 60, 'minute')} on {_phase_name(snap.phase)}, {when}."

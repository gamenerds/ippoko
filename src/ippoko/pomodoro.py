"""The Pomodoro timer: focus sprints and breaks, driven by voice and by the menu bar app."""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from enum import Enum
from typing import Any

from ippoko.config import IppokoConfig, set_settings
from ippoko.voice_settings import normalize_command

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


# Voice commands. Zero tokens: a fixed grammar over the transcript, with the usual Whisper mishearings folded in.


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


_UNITS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
    "eighteen nineteen".split())}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60}
_UNIT_WORDS = "|".join(w for w in _UNITS if _UNITS[w] < 10 and w != "zero")
_TEENS_WORDS = "|".join(sorted(_UNITS, key=len, reverse=True))
_MISHEARD = r"(?:pomodoro|pomadoro|pomodora|pomodore|promodoro|tomodoro|pomidoro|pomo)s?"
_FOCUS_NAMES = r"focus (?:timer|session|sprint)s?"


def _canonical(text: str, assistant_name: str) -> str:
    """The transcript in the grammar's words: digits, "minute", and "pomodoro" for every name of the timer."""
    s = normalize_command(text, assistant_name)
    s = re.sub(r"\bone more\b", "another", s)  # not "1 more"
    s = re.sub(r"\bhalf (?:an )?hour\b", "30 minute", s)
    s = re.sub(r"\b(?:an|one) hour\b", "60 minute", s)
    tens = "|".join(_TENS)
    s = re.sub(rf"\b({tens})[- ]({_UNIT_WORDS})\b", lambda m: str(_TENS[m.group(1)] + _UNITS[m.group(2)]), s)
    s = re.sub(rf"\b({tens})\b", lambda m: str(_TENS[m.group(1)]), s)
    s = re.sub(rf"\b({_TEENS_WORDS})\b", lambda m: str(_UNITS[m.group(1)]), s)
    s = re.sub(r"(\d)-(?=[a-z])", r"\1 ", s)
    s = re.sub(r"\b(?:minutes|mins|min)\b", "minute", s)
    s = re.sub(rf"\b(?:{_MISHEARD}|{_FOCUS_NAMES})(?: (?:timer|session|sprint|cycle)s?)?\b", "pomodoro", s)
    return re.sub(r"\s+", " ", s).strip()


_N = r"(\d{1,3})"
_LEAD = r"(?:(?:for|of|at|to|with|and|then|plus|by|a|an|is) )*"
_LABELS = {"work": "work", "working": "work", "focus": "work", "break": "break", "breaks": "break", "rest": "break"}
_LABEL = "(" + "|".join(_LABELS) + ")"
_NUMBER_FIRST = re.compile(rf"{_LEAD}{_N}(?: minute)?(?: of)? {_LABEL}\b")  # "25 minute work", "5 minutes of break"
_LABEL_FIRST = re.compile(rf"\b{_LABEL}(?: (?:time|period|length|duration))?(?: (?:to|for|of|at|is))? {_N}(?: minute)?\b")  # "break to 10"
_PLAIN = re.compile(rf"{_LEAD}{_N}(?: minute)?\b")


@dataclass(frozen=True)
class _Durations:
    work: int | None
    rest: int | None
    plain: tuple[int, ...]

    @property
    def any(self) -> bool:
        return self.work is not None or self.rest is not None or bool(self.plain)

    @property
    def pair(self) -> tuple[int | None, int | None]:
        """(work, break) minutes: labels win, then bare numbers in order ("a 25 5 pomodoro")."""
        bare = iter(self.plain)
        return (self.work if self.work is not None else next(bare, None)), (self.rest if self.rest is not None else next(bare, None))


def _take_durations(s: str) -> tuple[_Durations, str]:
    labelled: dict[str, int] = {}

    def take(m: re.Match[str]) -> str:
        groups = m.groups()
        label, value = (groups[1], groups[0]) if groups[0].isdigit() else (groups[0], groups[1])
        labelled.setdefault(_LABELS[label], int(value))
        return " "

    first_label, first_number = re.search(rf"\b{_LABEL}\b", s), re.search(r"\d", s)
    order = (_LABEL_FIRST, _NUMBER_FIRST) if first_label and first_number and first_label.start() < first_number.start() else (_NUMBER_FIRST, _LABEL_FIRST)
    for pattern in order:
        s = pattern.sub(take, s)
    plain = tuple(int(m.group(1)) for m in _PLAIN.finditer(s))
    s = _PLAIN.sub(" ", s)
    return _Durations(labelled.get("work"), labelled.get("break"), plain), re.sub(r"\s+", " ", s).strip()


_ART = r"(?:(?:a|an|the|my|our|this|that|current|another|new|quick|your|next) )*"
_OBJ = r"(?:pomodoro|timer|break|pomodoro break)"
_TAIL = r"(?: (?:now|again|please|for now|for a bit|for a sec|for a second|for a moment|real quick))?"


def _verb_rule(verbs: str) -> re.Pattern[str]:
    return re.compile(rf"^(?:(?:{verbs}) {_ART}{_OBJ}|{_ART}{_OBJ} (?:{verbs})){_TAIL}$")


_RULES: tuple[tuple[PomodoroAction, re.Pattern[str]], ...] = (
    (PomodoroAction.PAUSE, _verb_rule(r"pause|hold|freeze")),
    (PomodoroAction.RESUME, _verb_rule(r"resume|unpause|un pause|continue|keep going with|carry on with|pick up|go back to|back to")),
    (PomodoroAction.STOP, _verb_rule(r"stop|cancel|end|reset|kill|quit|abort|clear|turn off|scrap|finish")),
    (PomodoroAction.SKIP, _verb_rule(r"skip|skip to|skip ahead to|jump to|go to|move on to")),
    (PomodoroAction.STATUS, re.compile(
        rf"^(?:how much (?:time|longer)(?: is| do i have| have i got| 's)?(?: (?:left|remaining))?"
        rf"|how long(?: is| do i have)?(?: (?:left|remaining))?|how long until {_ART}break|what's left|what is left"
        rf"|time (?:left|remaining)|status|check)(?: (?:on|in|for|of|until) {_ART}{_OBJ})?$"
        rf"|^{_ART}{_OBJ} (?:status|check|time left|time remaining)$"
        rf"|^how(?:'s| is) {_ART}{_OBJ}(?: going| doing)?$"
    )),
    (PomodoroAction.START, re.compile(
        r"^(?:(?:start|begin|kick off|launch|run|do|go|fire up|set up|start up|give me|i want|i'd like|i wanna|i need|time for"
        rf"|start me|go for|restart|let's do|lets do) )?{_ART}pomodoro(?: (?:start|time|go|now|again|please))?$"
    )),
    (PomodoroAction.SET_DEFAULTS, re.compile(
        rf"^(?:set|change|make|update|switch|adjust) {_ART}(?:default )?pomodoro(?: (?:default|defaults|length|lengths|duration|time|times))?$"
    )),
    (PomodoroAction.ADJUST, re.compile(rf"^(?:set|change|make|adjust|reset) {_ART}timer$")),
)
_BREAK_START = re.compile(
    rf"^(?:start|take|begin|have|do|give me|time for)(?: (?:a|an|my|the|our|another))?(?: pomodoro)?(?: {_N}(?: minute)?)?(?: pomodoro)? break"
    rf"(?: (?:for|of) {_N}(?: minute)?)?(?: now)?$"
)
_TIMED = {PomodoroAction.START, PomodoroAction.SET_DEFAULTS, PomodoroAction.ADJUST}
_MAX_WORDS = 16


def parse_pomodoro_command(text: str, *, assistant_name: str = "Dopa", active: bool = False) -> PomodoroCommand | None:
    """A Pomodoro command, or None for anything else. Without the word "pomodoro" (or a mishearing of it) only an explicit
    "take a 5 minute break" counts, unless a Pomodoro is running: then "pause the timer" or "how much time is left" do too."""
    heard = (text or "").strip()
    s = _canonical(heard, assistant_name)
    if not s or len(s.split()) > _MAX_WORDS:
        return None
    if m := _BREAK_START.match(s):
        minutes = next((int(g) for g in m.groups() if g), None)
        if "pomodoro" in s.split() or minutes is not None or active:
            return PomodoroCommand(PomodoroAction.START, PomodoroPhase.BREAK, minutes=minutes, heard=heard)
        return None
    durations, rest = _take_durations(s)
    if "pomodoro" not in rest.split() and not active:
        return None
    action = next((a for a, rule in _RULES if rule.match(rest)), None)
    if action is None or (durations.any and action not in _TIMED) or (not durations.any and action in (PomodoroAction.SET_DEFAULTS, PomodoroAction.ADJUST)):
        return None
    work, rest_minutes = durations.pair
    if action is PomodoroAction.ADJUST:
        return PomodoroCommand(action, minutes=work if work is not None else rest_minutes, heard=heard)
    if action is PomodoroAction.SET_DEFAULTS:
        return PomodoroCommand(action, work_minutes=work, break_minutes=rest_minutes, heard=heard)
    if action is PomodoroAction.START and rest_minutes is None:
        return PomodoroCommand(action, minutes=work, heard=heard)  # a one-off length, the defaults stay
    return PomodoroCommand(action, work_minutes=work, break_minutes=rest_minutes, heard=heard)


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

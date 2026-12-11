# Ported from Steelman Labs' Dexter (Apache-2.0): interfaces/src/vla_client/session.py, interfaces/src/vla_client/screen.py
"""One spoken instruction played as mouse events.

A `Play` is a state machine that `tick` advances at 30 Hz. Each tick, in order: drain a finished model reply into
the chunk queue, apply at most one row of mouse input (plus any missed rows that carry input), read the real cursor,
take the newest frame, append one history row, and ask the model when a call is due. One call runs at a time, on the
caller's single model thread; the reply is played after the chunks already queued, never dropped as stale.

Three departures from upstream, each marked where it lives:
1. A release under the release rule ends the play only after the rest of its chunk, so a double click posts both
   presses, the second marked as a double click for macOS.
2. A scroll, move or hover ends on the model's status (upstream's "status" end rule), and a click-like gesture also
   ends when the model says it is impossible, instead of running to the timeout.
3. The user touching the mouse ends the play at once with every held button released.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import Protocol

from ippoko.pointer.history import CONTROL_HZ, ROW_WIDTH, History, Row
from ippoko.pointer.types import Fire, FireResult, Outcome
from ippoko.pointer.view import Point, Rect

log = logging.getLogger(__name__)

CHUNK_ROWS = 4
ACTION_OFFSET = 2  # a reply's first row is meant for two ticks after the row it read
REQUEST_STRIDE = 4  # ticks between two requests at the least
BUTTON_THRESHOLD = 0.5
SCROLL_THRESHOLD = 0.5
SCROLL_GAIN = 1.0
STATUS_THRESHOLD = 0.9
DOUBLE_CLICK_S = 0.5  # macOS's default double-click interval
DEVICE = "pc"


class Button(IntEnum):
    """A mouse button, valued as its column in a row."""

    LEFT = 2
    RIGHT = 3


class Desktop(Protocol):
    def cursor(self) -> Point: ...

    def move(self, to: Point, held: Button | None) -> None:
        """A drag event while `held` is down, else a plain move."""

    def press(self, button: Button, at: Point, clicks: int) -> None: ...

    def release(self, button: Button, at: Point, clicks: int) -> None: ...

    def scroll(self, at: Point, lines: int) -> None: ...

    def frame(self, rect: Rect) -> bytes:
        """The newest frame of `rect` as a JPEG, one pixel per point, cursor drawn in."""

    def user_moved(self) -> bool:
        """Whether the user touched the mouse since the last call. Our own events never count."""


Ask = Callable[[Fire], Future[FireResult]]


class EndRule(Enum):
    RELEASE = "release"  # click, double click, right click, hold, drag: ends when its button comes up
    STATUS = "status"  # scroll, move, hover: ends when the model says complete or impossible

    @property
    def statuses(self) -> frozenset[Outcome]:
        if self is EndRule.STATUS:
            return frozenset({Outcome.COMPLETE, Outcome.IMPOSSIBLE})
        return frozenset({Outcome.IMPOSSIBLE})  # departure 2: no button comes up on a target that is not there


STATUS_VERBS = frozenset({"scroll", "move", "hover", "point"})


def end_rule_for(instruction: str) -> EndRule:
    words = instruction.strip().split(maxsplit=1)
    verb = words[0].strip(".,:;!\"'").lower() if words else ""
    return EndRule.STATUS if verb in STATUS_VERBS else EndRule.RELEASE


def task_prompt(instruction: str, rect: Rect) -> str:
    return f"Device: {DEVICE}. Screen: {rect.w}x{rect.h}. Task: {instruction.strip()}"


def crossed_status(task_status: tuple[float, float, float]) -> Outcome | None:
    """Order is [in progress, complete, impossible]; complete wins a tie."""
    _, complete, impossible = task_status
    crosses_complete, crosses_impossible = complete >= STATUS_THRESHOLD, impossible >= STATUS_THRESHOLD
    if crosses_complete and (not crosses_impossible or complete >= impossible):
        return Outcome.COMPLETE
    return Outcome.IMPOSSIBLE if crosses_impossible else None


@dataclass(frozen=True)
class Chunk:
    """One reply's rows, played one per tick from frame `start`."""

    start: int
    rows: tuple[Row, ...]
    status: Outcome | None

    @property
    def end(self) -> int:
        return self.start + len(self.rows)

    @property
    def next_request(self) -> int:
        if presses_twice(self.rows):
            return self.end
        return self.start + max(1, len(self.rows) - ACTION_OFFSET)


def presses_twice(rows: tuple[Row, ...]) -> bool:
    for button in Button:
        down = [row[button] >= BUTTON_THRESHOLD for row in rows]
        if sum(now and not before for before, now in zip([False, *down[:-1]], down, strict=True)) >= 2:
            return True
    return False


@dataclass(frozen=True)
class Playing:
    pass


@dataclass(frozen=True)
class Finishing:
    """The play ends once frame `until` is reached: the chunk that carried the end has been played out."""

    outcome: Outcome
    until: int


@dataclass(frozen=True)
class Ended:
    outcome: Outcome
    detail: str = ""


Phase = Playing | Finishing | Ended


@dataclass(frozen=True)
class Release:
    at: Point
    t: float
    clicks: int


class Play:
    def __init__(self, desktop: Desktop, ask: Ask, instruction: str, rect: Rect, timeout_s: float, rule: EndRule | None = None):
        self.desktop = desktop
        self.ask = ask
        self.task = task_prompt(instruction, rect)
        self.rect = rect
        self.timeout_s = timeout_s
        self.rule = end_rule_for(instruction) if rule is None else rule
        self.phase: Phase = Playing()
        self.history = History()
        self.chunks: list[Chunk] = []
        self.call: Future[FireResult] | None = None
        self.last_request: int | None = None
        self.request_after = 0
        self.last_frame = -1
        self.held: dict[Button, int] = {}  # button -> the click count of its press
        self.last_release: dict[Button, Release] = {}
        self.commanded: Point | None = None
        self.scroll_carry = 0.0
        self.unreported_scroll = 0.0
        desktop.user_moved()  # only a touch during the play is a takeover

    @property
    def next_tick_s(self) -> float:
        return (self.last_frame + 1) / CONTROL_HZ

    def tick(self, t: float) -> Ended | None:
        """Advance to `t`, seconds since the play began. Returns how the play ended, once it has."""
        if isinstance(self.phase, Ended):
            return self.phase
        try:
            return self._tick(t)
        except Exception as error:
            log.exception("the play failed")
            return self._end(Outcome.FAILED, f"{type(error).__name__}: {error}")

    def _tick(self, t: float) -> Ended | None:
        if self.desktop.user_moved():
            return self._end(Outcome.TAKEN_OVER, "the user moved the mouse")
        if t >= self.timeout_s:
            return self._end(Outcome.TIMED_OUT, f"no end within {self.timeout_s:g} s")
        frame = math.floor(t * CONTROL_HZ + 1e-6)  # k / 30 * 30 can land a hair under k
        if frame <= self.last_frame:
            return None
        missed = range(self.last_frame + 1, frame)
        self.last_frame = frame
        self._take_reply(frame)
        self._play(missed, frame)
        self._observe(frame, t)
        if isinstance(self.phase, Finishing) and frame + 1 >= self.phase.until:
            return self._end(self.phase.outcome)
        return None

    def _take_reply(self, frame: int) -> None:
        if self.call is None or not self.call.done():
            return
        result, self.call = self.call.result(), None
        if result.actions.shape != (CHUNK_ROWS, ROW_WIDTH):
            raise ValueError(f"the model answered actions of shape {result.actions.shape}")
        chunk = Chunk(max([frame, *(chunk.end for chunk in self.chunks)]), tuple(result.actions.tolist()), crossed_status(result.task_status))
        self.chunks = [kept for kept in self.chunks if kept.end > frame] + [chunk]
        self.request_after = chunk.next_request
        if chunk.status in self.rule.statuses:
            self._finish(chunk.status, chunk.end)

    def _play(self, missed: range, frame: int) -> None:
        """Missed ticks replay only their rows that carry input, as upstream does; the current tick plays its row."""
        for at in (*missed, frame):
            found = self._row_at(at)
            if found is not None and (at == frame or self._has_input(found[1])):
                self._apply(*found, at)
            if isinstance(self.phase, Finishing) and at + 1 >= self.phase.until:
                return

    def _row_at(self, frame: int) -> tuple[Chunk, Row] | None:
        chunk = next((chunk for chunk in self.chunks if chunk.start <= frame < chunk.end), None)
        return None if chunk is None else (chunk, chunk.rows[frame - chunk.start])

    def _has_input(self, row: Row) -> bool:
        wanted = any(row[button] > BUTTON_THRESHOLD for button in Button)
        return bool(self.held) or wanted or _thresholded_scroll(row) != 0.0

    def _apply(self, chunk: Chunk, row: Row, frame: int) -> None:
        t = frame / CONTROL_HZ
        wanted = {button for button in Button if row[button] > BUTTON_THRESHOLD}
        released = [button for button in self.held if button not in wanted]
        scroll = _thresholded_scroll(row)
        self.scroll_carry += scroll * SCROLL_GAIN
        lines = math.trunc(self.scroll_carry)
        self.scroll_carry -= lines
        self.unreported_scroll = max(self.unreported_scroll, scroll, key=abs)
        # A release is posted where the button went down: the row's new point would drag the drop elsewhere.
        point = self._require_commanded() if released else _norm_to_screen(row[0], row[1], self.rect)
        self.desktop.move(point, min(self.held, default=None))  # left drags win, as upstream
        for button in released:
            self._release(button, point, t)
        for button in sorted(wanted - self.held.keys()):
            self._press(button, point, t)
        if lines:
            self.desktop.scroll(point, lines)
        self.commanded = point
        if released and self.rule is EndRule.RELEASE:
            self._finish(Outcome.RELEASED, chunk.end)  # departure 1: the chunk's remaining edges still play

    def _press(self, button: Button, at: Point, t: float) -> None:
        last = self.last_release.get(button)
        follows = last is not None and last.at == at and t - last.t <= DOUBLE_CLICK_S
        clicks = last.clicks + 1 if follows else 1
        self.desktop.press(button, at, clicks)
        self.held[button] = clicks

    def _release(self, button: Button, at: Point, t: float) -> None:
        clicks = self.held.pop(button)
        self.desktop.release(button, at, clicks)
        self.last_release[button] = Release(at, t, clicks)

    def _observe(self, frame: int, t: float) -> None:
        x, y = _screen_to_norm(self.desktop.cursor(), self.rect)
        scroll, self.unreported_scroll = self.unreported_scroll, 0.0
        row = [x, y, float(Button.LEFT in self.held), float(Button.RIGHT in self.held), scroll]
        self.history.append(row, t, self.desktop.frame(self.rect))
        if self._request_due(frame):
            self.last_request = frame
            self.call = self.ask(self.history.fire(self.task))

    def _request_due(self, frame: int) -> bool:
        if self.last_request is None:
            return True
        return self.call is None and frame >= self.request_after and frame - self.last_request >= REQUEST_STRIDE

    def _finish(self, outcome: Outcome, until: int) -> None:
        if isinstance(self.phase, Playing):
            self.phase = Finishing(outcome, until)

    def _end(self, outcome: Outcome, detail: str = "") -> Ended:
        """Let go of every held button: where it went down, or under the user's hand when they took over."""
        self.phase = Ended(outcome, detail)
        if self.held:
            at = self.desktop.cursor() if outcome is Outcome.TAKEN_OVER or self.commanded is None else self.commanded
            for button in list(self.held):
                try:
                    self._release(button, at, self.last_frame / CONTROL_HZ)
                except Exception:
                    log.exception("releasing %s failed", button.name)
                    self.held.pop(button, None)
        return self.phase

    def _require_commanded(self) -> Point:
        if self.commanded is None:
            raise RuntimeError("a release needs a press posted before it")
        return self.commanded


def run_play(play: Play, clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep) -> Ended:
    """Tick `play` on the real 30 Hz clock until it ends."""
    start = clock()
    while (ended := play.tick(clock() - start)) is None:
        sleep(max(0.0, play.next_tick_s - (clock() - start)))
    return ended


def _thresholded_scroll(row: Row) -> float:
    return row[4] if abs(row[4]) >= SCROLL_THRESHOLD else 0.0


def _norm_to_screen(x: float, y: float, rect: Rect) -> Point:
    px = round(rect.x + min(max(x, 0.0), 1.0) * rect.w)
    py = round(rect.y + min(max(y, 0.0), 1.0) * rect.h)
    return Point(min(px, rect.x + rect.w - 1), min(py, rect.y + rect.h - 1))


def _screen_to_norm(point: Point, rect: Rect) -> tuple[float, float]:
    return min(max((point.x - rect.x) / rect.w, 0.0), 1.0), min(max((point.y - rect.y) / rect.h, 0.0), 1.0)

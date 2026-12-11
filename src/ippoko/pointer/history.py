# Ported from Steelman Labs' Dexter (Apache-2.0): server/src/dexter_model/episode.py, server/src/dexter_server/session.py
"""What the model remembers of one play: a row per tick of [x, y, left, right, scroll], its time, and its frame.

A `Fire` reads the newest 60 rows with their button columns rewritten by upstream's click placement, the newest
frame, and the latest frame at least 200 ms older. This is the input the checkpoint was trained on.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from ippoko.pointer.types import Fire

CONTROL_HZ = 30
N_STATES = 60
INPUT_FRAME_STRIDE_MS = 200
CLICK_HOLD_MS = 50
HISTORY_STRIDE = 1
BUTTON_COLUMNS = (2, 3)  # left, right
ROW_WIDTH = 5
TIME_EPS_S = 1e-3
# Frames older than this many rows can never be a fire's earlier frame, so they are dropped.
FRAMES_KEPT = 2 * (math.ceil(INPUT_FRAME_STRIDE_MS * CONTROL_HZ / 1000) + 2 * HISTORY_STRIDE)

Row = list[float]


class History:
    def __init__(self) -> None:
        self._rows: list[Row] = []
        self._times: list[float] = []
        self._frames: list[bytes | None] = []
        self._press_rows: list[int] = []  # rows where a button went down

    def __len__(self) -> int:
        return len(self._rows)

    def append(self, row: Row, t: float, jpeg: bytes) -> None:
        """A row that holds a button at an unchanged x, y replaces the newest one: a still hold is one row."""
        if self._times and t < self._times[-1]:
            raise ValueError(f"a row at t={t} is before the newest one at t={self._times[-1]}")
        if self._rows and _is_still_hold(self._rows[-1], row):
            self._drop_newest()
        if any(_is_down(row, dim) and not (self._rows and _is_down(self._rows[-1], dim)) for dim in BUTTON_COLUMNS):
            self._press_rows.append(len(self._rows))
        self._rows.append(row)
        self._times.append(t)
        self._frames.append(jpeg)
        if len(self._frames) > FRAMES_KEPT:
            self._frames[-FRAMES_KEPT - 1] = None

    def fire(self, task: str) -> Fire:
        """The model's input as of the newest row."""
        if not self._rows:
            raise ValueError("a fire needs a row, and the history is empty")
        end = len(self._rows) - 1
        rows = _window_rows(end)
        start = self._placement_start(rows[0])
        placed = place_history_clicks(
            np.asarray(self._rows[start : end + 1], dtype=np.float32),
            np.asarray(self._times[start : end + 1], dtype=np.float64),
            1.0 / CONTROL_HZ,
            CONTROL_HZ,
            CLICK_HOLD_MS,
            self._times[0],
        ).tolist()
        earlier, newest = find_input_frame_slots([self._times[row] for row in rows], INPUT_FRAME_STRIDE_MS)
        return Fire(
            jpegs=[self._require_frame(rows[earlier]), self._require_frame(rows[newest])],
            states=[placed[row - start] for row in rows],
            times=[self._times[row] for row in rows],
            task=task,
        )

    def _drop_newest(self) -> None:
        for buffer in (self._rows, self._times, self._frames):
            buffer.pop()
        if self._press_rows and self._press_rows[-1] == len(self._rows):
            self._press_rows.pop()

    def _placement_start(self, first_read: int) -> int:
        """Placement must see back to the press of any click the window reads, or it would place it wrong."""
        period_s = 1.0 / CONTROL_HZ
        last_press = bisect_right(self._press_rows, first_read) - 1
        reach_s = self._times[first_read] - (CLICK_HOLD_MS / 1000 + 3 / CONTROL_HZ)
        if last_press >= 0:
            reach_s = min(reach_s, self._times[self._press_rows[last_press]] - period_s)
        start = bisect_right(self._times, reach_s) - 1
        while start > 0 and any(_is_down(self._rows[start], dim) for dim in BUTTON_COLUMNS):
            start = self._press_rows[bisect_right(self._press_rows, start) - 1] - 1
        return max(start, 0)

    def _require_frame(self, row: int) -> bytes:
        frame = self._frames[row]
        if frame is None:
            raise ValueError(f"row {row} has no frame, and the model reads it")
        return frame


def _window_rows(end: int) -> list[int]:
    """The newest N_STATES rows, the oldest repeated while the play is young."""
    offsets = np.arange(-(N_STATES - 1), 1) * HISTORY_STRIDE
    return np.clip(end + offsets, 0, end).tolist()


def _is_down(row: Row, dim: int) -> bool:
    return row[dim] != 0


def _is_still_hold(newest: Row, row: Row) -> bool:
    held = any(newest[dim] != 0 and row[dim] != 0 for dim in BUTTON_COLUMNS)
    return held and newest[0] == row[0] and newest[1] == row[1]


def find_input_frame_slots(times: list[float], stride_ms: int) -> tuple[int, int]:
    """The newest row and the latest row at least `stride_ms` older, or the newest twice when none is."""
    newest = len(times) - 1
    earlier = bisect_right(times, times[newest] - stride_ms / 1000 + TIME_EPS_S) - 1
    return (earlier if earlier >= 0 else newest, newest)


# Click placement: the button columns as the training data saw them, on a regular grid of control steps.


@dataclass(frozen=True)
class RegularFrameTimes:
    start_s: float
    period_s: float
    count: int

    def __len__(self) -> int:
        return self.count


@dataclass(frozen=True)
class PlacedClick:
    button: int
    press_row: int
    release_row: int | None
    first_step: int
    stop_step: int


def place_history_clicks(
    states: np.ndarray,
    times: np.ndarray,
    src_period_s: float,
    control_hz: int,
    click_hold_ms: int,
    origin_s: float | None = None,
) -> np.ndarray:
    placed = states.copy()
    placed[:, BUTTON_COLUMNS] = 0.0
    for click, rows in history_click_rows(states, times, src_period_s, control_hz, click_hold_ms, origin_s):
        placed[rows, click.button] = 1.0
    return placed


def history_click_rows(
    states: np.ndarray,
    times: np.ndarray,
    src_period_s: float,
    control_hz: int,
    click_hold_ms: int,
    origin_s: float | None = None,
) -> Iterator[tuple[PlacedClick, slice]]:
    origin = float(times[0]) if origin_s is None else origin_s
    steps = np.rint((times - origin) * control_hz).astype(np.int64)
    if np.any(np.diff(steps) < 0):
        raise ValueError("history times must not go backward")
    grid = RegularFrameTimes(origin, 1.0 / control_hz, int(steps[-1]) + 1)
    placer = _ClickPlacer(times, grid, src_period_s, click_hold_ms)
    for button in BUTTON_COLUMNS:
        for click in placer.place_button(states[:, button] != 0, button):
            first, stop = np.searchsorted(steps, [click.first_step, click.stop_step])
            yield click, slice(first, stop)


def _press_starts(down: np.ndarray) -> np.ndarray:
    return down & ~np.concatenate(([False], down[:-1]))


class _ClickPlacer:
    def __init__(self, src_times: np.ndarray, grid: RegularFrameTimes, src_period_s: float, click_hold_ms: int) -> None:
        self.src_times = src_times
        self.grid = grid
        self.hold_s = click_hold_ms / 1000
        self.hold_steps = math.floor((self.hold_s + TIME_EPS_S) / grid.period_s)
        if self.hold_steps < 1:
            raise ValueError(f"a {click_hold_ms} ms click is shorter than one grid step")
        self.src_period_s = src_period_s

    def place_button(self, down: np.ndarray, button: int) -> list[PlacedClick]:
        presses = np.flatnonzero(_press_starts(down)).tolist()
        ups = np.flatnonzero(~down)
        after = np.searchsorted(ups, presses)
        releases = [int(ups[index]) if index < len(ups) else None for index in after]
        firsts = [self._find_nearest_step(row) for row in presses]
        for index in range(len(firsts) - 2, -1, -1):
            firsts[index] = min(firsts[index], firsts[index + 1] - 2)
        followers = [*firsts[1:], None]
        return [
            self._place_press(button, row, release, first, following)
            for row, release, first, following in zip(presses, releases, firsts, followers[: len(firsts)], strict=True)
        ]

    def _place_press(self, button: int, row: int, release: int | None, first: int, following: int | None) -> PlacedClick:
        up_s = self.src_times[-1] + self.src_period_s if release is None else self.src_times[release]
        short = up_s - self.src_times[row] < self.hold_s - TIME_EPS_S
        stop = first + self.hold_steps if short else self._find_release_step(release)
        if following is not None:
            stop = min(stop, following - 1)
        return PlacedClick(button, row, release, first, max(stop, first + 1))

    def _find_release_step(self, release: int | None) -> int:
        return len(self.grid) if release is None else self._find_nearest_step(release)

    def _find_nearest_step(self, row: int) -> int:
        grid = self.grid
        step = math.floor((self.src_times[row] - grid.start_s + TIME_EPS_S) / grid.period_s + 0.5)
        first_s = self.src_times[0]
        stop_s = self.src_times[-1] + self.src_period_s
        if grid.start_s + step * grid.period_s >= stop_s - TIME_EPS_S:
            step -= 1
        if grid.start_s + step * grid.period_s < first_s - TIME_EPS_S:
            step += 1
        return max(step, 0)

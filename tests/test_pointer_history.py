"""The model's input as upstream Dexter's server builds it. Expected values come from upstream's tests or from running
upstream's own `ConnectionState` on the same rows."""

from __future__ import annotations

import pytest

from ippoko.pointer.history import History

UP = [0.5, 0.5, 0.0, 0.0, 0.0]
LEFT_DOWN = [0.5, 0.5, 1.0, 0.0, 0.0]


def at(x: float, y: float, left: float) -> list[float]:
    return [x, y, left, 0.0, 0.0]


def filled(rows: list[list[float]], late_from: int | None = None) -> History:
    """One row per 30 Hz tick, framed `f<index>`; from `late_from` on, every tick lands 50 ms late."""
    history = History()
    for index, row in enumerate(rows):
        late = 0.05 if late_from is not None and index >= late_from else 0.0
        history.append(list(row), index / 30 + late, b"f%d" % index)
    return history


def test_a_young_play_repeats_its_one_row_and_frame():
    fire = filled([UP]).fire("Device: pc. Screen: 960x512. Task: Click")
    assert fire.jpegs == [b"f0", b"f0"]
    assert fire.states == [UP] * 60
    assert fire.times == [0.0] * 60
    assert fire.task == "Device: pc. Screen: 960x512. Task: Click"


def test_a_still_hold_keeps_only_its_newest_row():
    moved = [0.6, 0.5, 1.0, 0.0, 0.0]
    history = filled([UP, UP, *[LEFT_DOWN] * 6, moved])
    assert len(history) == 4
    assert sorted(set(history.fire("t").times)) == pytest.approx([0, 1 / 30, 7 / 30, 8 / 30])


@pytest.mark.parametrize(
    ("rows", "late_from", "left_rows", "frames"),
    [
        ([UP] * 5 + [LEFT_DOWN] + [UP] * 4, None, [55], [b"f3", b"f9"]),
        ([UP] * 3 + [LEFT_DOWN, UP, LEFT_DOWN, UP] + [UP] * 3, None, [53, 55], [b"f3", b"f9"]),
        ([UP] * 3 + [LEFT_DOWN, UP, LEFT_DOWN, UP] + [UP] * 3, 4, [53], [b"f3", b"f9"]),
        ([UP] * 2 + [at(0.2, 0.2, 1), at(0.3, 0.3, 1), at(0.3, 0.3, 1), at(0.4, 0.4, 1), at(0.5, 0.5, 1), at(0.5, 0.5, 0), UP], None, [54, 55, 56, 57], [b"f2", b"f8"]),
        ([UP] * 2 + [at(0.2, 0.2, 1), at(0.3, 0.3, 1), at(0.3, 0.3, 1), at(0.4, 0.4, 1), at(0.5, 0.5, 1), at(0.5, 0.5, 0), UP], 4, [54, 55, 56, 57, 58], [b"f2", b"f8"]),
        ([UP] * 2 + [LEFT_DOWN] * 20 + [UP] * 2, None, [57], [b"f1", b"f23"]),
    ],
    ids=["one-tick-click", "double-click", "double-click-late", "drag", "drag-late", "still-hold"],
)
def test_clicks_are_placed_and_frames_picked_as_upstream_does(rows, late_from, left_rows, frames):
    fire = filled(rows, late_from).fire("t")
    assert [index for index, state in enumerate(fire.states) if state[2]] == left_rows
    assert fire.jpegs == frames


def test_the_earlier_frame_is_the_latest_one_at_least_200_ms_older():
    history = History()
    for index, t in enumerate([0.0, 0.05, 0.1, 0.301, 0.302, 0.35]):
        history.append(UP, t, b"f%d" % index)
    assert history.fire("t").jpegs == [b"f2", b"f5"]


def test_a_long_play_still_reads_its_newest_frames():
    history = filled([at(index / 100, 0.5, 0) for index in range(100)])
    assert history.fire("t").jpegs == [b"f93", b"f99"]

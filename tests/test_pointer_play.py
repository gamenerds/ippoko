"""A play driven by a fake desktop, a scripted model and fake time: what the user's mouse does, and how it ends."""

from __future__ import annotations

import math
from concurrent.futures import Future
from dataclasses import dataclass, field

import numpy as np
import pytest

from ippoko.pointer.play import Button, Chunk, Ended, Play, end_rule_for
from ippoko.pointer.types import Fire, FireResult, Outcome
from ippoko.pointer.view import Point, Rect

RECT = Rect(100, 50, 1000, 600)
LATENCY_S = 0.28  # the local model's time per fire
TICK_S = 1 / 30
IN_PROGRESS = (0.98, 0.01, 0.01)
COMPLETE = (0.02, 0.97, 0.01)
IMPOSSIBLE = (0.02, 0.01, 0.97)


def at(x: float, y: float) -> Point:
    """The screen point the model means by x, y of the capture rect."""
    return Point(round(RECT.x + x * RECT.w), round(RECT.y + y * RECT.h))


@dataclass
class Reply:
    rows: list[list[float]]
    status: tuple[float, float, float] = IN_PROGRESS
    latency_s: float = LATENCY_S

    def result(self) -> FireResult:
        return FireResult(np.asarray(self.rows, dtype=np.float32), (self.rows[0][0], self.rows[0][1]), self.status)


def rows(x: float, y: float, left: str = "0000", right: str = "", scroll: float = 0.0) -> list[list[float]]:
    """Rows at one point, the target the cursor jumps to; buttons as one digit per row."""
    return [[x, y, float(lb), float(rb), scroll] for lb, rb in zip(left, right or "0" * len(left), strict=True)]


@dataclass
class FakeDesktop:
    point: Point = Point(500, 300)
    events: list[tuple] = field(default_factory=list)
    frames: int = 0
    touched: bool = False

    def cursor(self) -> Point:
        return self.point

    def move(self, to: Point, held: Button | None) -> None:
        self.point = to
        self.events.append(("drag" if held else "move", to))

    def press(self, button: Button, at: Point, clicks: int) -> None:
        self.events.append(("press", button.name.lower(), at, clicks))

    def release(self, button: Button, at: Point, clicks: int) -> None:
        self.events.append(("release", button.name.lower(), at, clicks))

    def scroll(self, at: Point, lines: int) -> None:
        self.events.append(("scroll", at, lines))

    def frame(self, rect: Rect) -> bytes:
        self.frames += 1
        return b"frame %d" % self.frames

    def user_moved(self) -> bool:
        touched, self.touched = self.touched, False
        return touched

    def buttons(self) -> list[tuple]:
        return [event for event in self.events if event[0] in ("press", "release")]


class Rig:
    """Ticks a play every 1/30 s of fake time. Each fire is answered by the next scripted reply LATENCY_S later;
    once the script runs out, the model repeats its last reply."""

    def __init__(
        self,
        replies: list[Reply | Exception],
        instruction: str = 'Click the "Send" button',
        timeout_s: float = 15.0,
    ):
        self.replies = list(replies)
        self.desktop = FakeDesktop()
        self.fires: list[Fire] = []
        self.pending: list[tuple[float, Future, Reply | Exception]] = []
        self.t = 0.0
        self.play = Play(self.desktop, self.ask, instruction, RECT, timeout_s)

    def ask(self, fire: Fire) -> Future[FireResult]:
        self.fires.append(fire)
        future: Future[FireResult] = Future()
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        self.pending.append((self.t + getattr(reply, "latency_s", LATENCY_S), future, reply))
        return future

    def run(self, seconds: float = 30.0, on_tick=None) -> Ended:
        for tick in range(round(seconds * 30)):
            self.t = tick * TICK_S
            for due, future, reply in [item for item in self.pending if item[0] <= self.t]:
                self.pending.remove((due, future, reply))
                if isinstance(reply, Exception):
                    future.set_exception(reply)
                else:
                    future.set_result(reply.result())
            if on_tick is not None:
                on_tick(self, tick)
            ended = self.play.tick(self.t)
            if ended is not None:
                return ended
        raise AssertionError(f"the play did not end within {seconds} s")


def test_a_click_lands_on_the_target_and_ends_released():
    rig = Rig([Reply(rows(0.5, 0.25)), Reply(rows(0.5, 0.25, left="1000"))])
    ended = rig.run()
    assert ended == Ended(Outcome.RELEASED)
    assert rig.desktop.buttons() == [("press", "left", at(0.5, 0.25), 1), ("release", "left", at(0.5, 0.25), 1)]


def test_a_double_click_posts_two_presses_and_marks_the_second():
    rig = Rig([Reply(rows(0.3, 0.6, left="1010"))], instruction='Double-click the "Report.pdf" file')
    ended = rig.run()
    assert ended.outcome is Outcome.RELEASED
    target = at(0.3, 0.6)
    assert rig.desktop.buttons() == [
        ("press", "left", target, 1),
        ("release", "left", target, 1),
        ("press", "left", target, 2),
        ("release", "left", target, 2),
    ]


def test_two_presses_at_different_points_are_two_single_clicks():
    rig = Rig([Reply(rows(0.3, 0.6, left="1000")[:2] + rows(0.7, 0.6, left="1000")[:2])])
    rig.run()
    assert [event[3] for event in rig.desktop.buttons()] == [1, 1, 1, 1]


def test_a_drag_holds_across_chunks_and_releases_at_the_drop_point():
    """The release is posted where the button was last held, even when its row already points elsewhere."""
    rig = Rig(
        [
            Reply(rows(0.2, 0.2, left="1111")),
            Reply(rows(0.5, 0.5, left="1111")),
            Reply(rows(0.8, 0.7, left="1111")),
            Reply(rows(0.8, 0.7, left="11") + rows(0.95, 0.1, left="00")),
        ],
        instruction='Drag the card "Candle" to the red column',
    )
    ended = rig.run()
    assert ended.outcome is Outcome.RELEASED
    assert rig.desktop.buttons() == [("press", "left", at(0.2, 0.2), 1), ("release", "left", at(0.8, 0.7), 1)]
    pressed = rig.desktop.events.index(("press", "left", at(0.2, 0.2), 1))
    released = rig.desktop.events.index(("release", "left", at(0.8, 0.7), 1))
    between = rig.desktop.events[pressed + 1 : released]
    assert {event[0] for event in between} == {"drag"}
    assert ("drag", at(0.5, 0.5)) in between


def test_a_scroll_ends_when_the_model_says_complete():
    rig = Rig(
        [Reply(rows(0.5, 0.5, scroll=-1.0)), Reply(rows(0.5, 0.5, scroll=-1.0), COMPLETE)],
        instruction='Scroll down until "Nordic cabinet" is visible',
    )
    ended = rig.run()
    assert ended.outcome is Outcome.COMPLETE
    assert [event[2] for event in rig.desktop.events if event[0] == "scroll"] == [-1] * 8
    assert rig.t < 2.0
    assert [state[4] for state in rig.fires[1].states[-4:]] == [0.0, -1.0, -1.0, -1.0]


def test_complete_alone_does_not_end_a_click():
    rig = Rig([Reply(rows(0.5, 0.5), COMPLETE)], timeout_s=3.0)
    assert rig.run().outcome is Outcome.TIMED_OUT


def test_the_end_rule_follows_the_gesture():
    assert [end_rule_for(text).value for text in ('Scroll the "Category" list', "hover over the logo", 'Click "Send"', "Drag the card")] == [
        "status",
        "status",
        "release",
        "release",
    ]


def test_a_play_that_never_ends_times_out_and_lets_go():
    rig = Rig([Reply(rows(0.4, 0.4, left="1111"))], instruction="Hold the record button", timeout_s=2.0)
    ended = rig.run()
    assert ended.outcome is Outcome.TIMED_OUT
    assert abs(rig.t - 2.0) < TICK_S
    assert rig.desktop.buttons() == [("press", "left", at(0.4, 0.4), 1), ("release", "left", at(0.4, 0.4), 1)]


def test_an_impossible_target_ends_impossible():
    rig = Rig([Reply(rows(0.5, 0.5), IMPOSSIBLE)])
    ended = rig.run()
    assert ended.outcome is Outcome.IMPOSSIBLE
    assert rig.desktop.buttons() == []
    assert rig.t < 1.0


def test_the_user_moving_the_mouse_takes_over_and_drops_the_drag_under_their_hand():
    def user_grabs_the_mouse(rig: Rig, tick: int) -> None:
        if tick == 30:
            rig.desktop.point = Point(900, 640)
            rig.desktop.touched = True

    rig = Rig([Reply(rows(0.2, 0.2, left="1111"))] * 5, instruction="Drag the slider to 200")
    ended = rig.run(on_tick=user_grabs_the_mouse)
    assert ended.outcome is Outcome.TAKEN_OVER
    assert rig.t == pytest.approx(1.0)
    assert rig.desktop.buttons() == [("press", "left", at(0.2, 0.2), 1), ("release", "left", Point(900, 640), 1)]
    assert rig.desktop.events[-1] == ("release", "left", Point(900, 640), 1)


def test_a_model_error_fails_the_play_and_releases_the_button():
    rig = Rig([Reply(rows(0.6, 0.3, left="1111")), RuntimeError("Metal ran out of memory")], instruction="Drag the file to the trash")
    ended = rig.run()
    assert ended.outcome is Outcome.FAILED
    assert "Metal ran out of memory" in ended.detail
    assert rig.desktop.buttons() == [("press", "left", at(0.6, 0.3), 1), ("release", "left", at(0.6, 0.3), 1)]


def test_a_reply_of_the_wrong_shape_fails_the_play():
    rig = Rig([Reply([[0.5, 0.5, 0, 0, 0]] * 3)])
    assert rig.run().outcome is Outcome.FAILED


def test_the_model_reads_the_real_cursor_and_the_task_with_the_capture_size():
    rig = Rig([Reply(rows(0.5, 0.25)), Reply(rows(0.5, 0.25, left="1000"))])
    rig.desktop.point = Point(RECT.x + 250, RECT.y + 450)
    rig.run()
    first = rig.fires[0]
    assert first.task == 'Device: pc. Screen: 1000x600. Task: Click the "Send" button'
    assert len(first.states) == len(first.times) == 60
    assert first.states[-1] == pytest.approx([0.25, 0.75, 0.0, 0.0, 0.0])
    assert first.jpegs == [b"frame 1", b"frame 1"]
    assert rig.fires[1].states[-1][:2] == pytest.approx([0.5, 0.25])


def test_a_cursor_off_the_capture_is_clamped_to_its_edge():
    rig = Rig([Reply(rows(0.5, 0.5), IMPOSSIBLE)])
    rig.desktop.point = Point(RECT.x - 80, RECT.y + RECT.h + 300)
    rig.run()
    assert rig.fires[0].states[-1][:2] == [0.0, 1.0]


def test_one_call_at_a_time_and_each_reply_plays_once_its_ticks_come():
    """A fire on the first tick and the next two ticks into the reply's chunk, never while one is out; a reply's
    four rows play on the four ticks from its arrival, and the cursor sits still while the next one is computed."""
    rig = Rig([Reply(rows(0.1, 0.1)), Reply(rows(0.9, 0.9, left="1000"))])
    moves: list[tuple[int, Point]] = []
    seen = 0

    def note_moves(rig: Rig, tick: int) -> None:
        nonlocal seen
        moves.extend((tick - 1, event[1]) for event in rig.desktop.events[seen:] if event[0] == "move")
        seen = len(rig.desktop.events)

    rig.run(on_tick=note_moves)
    landed = math.ceil(LATENCY_S * 30)
    assert [tick for tick, point in moves if point == at(0.1, 0.1)] == [landed + n for n in range(4)]
    assert [round(fire.times[-1] * 30) for fire in rig.fires][:2] == [0, landed + 2]
    second = landed + 2 + landed
    assert [tick for tick, point in moves if point == at(0.9, 0.9)][0] == second


def test_a_reply_that_lands_mid_chunk_plays_right_after_it():
    """When a call comes back quicker than the one before, its reply lands while a chunk still plays: it is queued
    after it, never overlapped or dropped."""
    rig = Rig([Reply(rows(0.1, 0.1)), Reply(rows(0.2, 0.2), latency_s=TICK_S / 2), Reply(rows(0.3, 0.3, left="1000"))])
    moves: list[tuple[int, Point]] = []
    seen = 0

    def note_moves(rig: Rig, tick: int) -> None:
        nonlocal seen
        moves.extend((tick - 1, event[1]) for event in rig.desktop.events[seen:] if event[0] == "move")
        seen = len(rig.desktop.events)

    rig.run(on_tick=note_moves)
    played = [point for _, point in moves]
    assert played[:8] == [at(0.1, 0.1)] * 4 + [at(0.2, 0.2)] * 4
    ticks = [tick for tick, _ in moves[:8]]
    assert ticks == list(range(ticks[0], ticks[0] + 8))


@pytest.mark.parametrize(
    ("left", "next_request"),
    [("0000", 11), ("1000", 11), ("1010", 13)],
    ids=["move", "click", "double-click"],
)
def test_the_next_request_comes_two_ticks_into_a_chunk_or_after_a_double_press(left, next_request):
    """Upstream's test table: a chunk from tick 9 asks again at 11, unless it presses twice."""
    assert Chunk(9, tuple(rows(0.1, 0.5, left=left)), None).next_request == next_request

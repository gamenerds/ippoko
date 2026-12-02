"""Edge values for the time rules: the exact minute a window, limit or hold starts and stops counting."""

from __future__ import annotations

import json
from datetime import datetime, time, timedelta
from types import SimpleNamespace

import pytest

from helpers import DAY, at
from ippoko.nudges import _in_window, current_and_next_block
from ippoko.nudges import parse_hhmm as nudge_hhmm
from ippoko.promises import describe_proactive_schedule, hold_proactive, interpret_hold_answer, resolve_hold_time
from ippoko.scheduler import _in_time_window, find_due_schedule_block, should_pester_morning, user_replied_since_last_pester
from ippoko.wake_schedule import _window_length, set_wake_time, wake_window

# --- promises -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("said", "now", "expected", "ambiguous"),
    [
        ("22:00", at(6), at(22), False),  # the hold limit is exactly sixteen hours
        ("22:01", at(6), None, False),
        ("12:00", at(23), at(0, days=1), True),  # a spoken "twelve" at 11 PM is midnight, not tomorrow noon
        ("01:00", at(12, 30), at(13), True),  # a spoken "one" just after noon is 1 PM
        ("00:00", at(11), at(0, days=1), True),  # 00:00 is already unambiguous: never moved to noon
    ],
)
def test_hold_time_edges(said: str, now: datetime, expected: datetime | None, ambiguous: bool) -> None:
    assert resolve_hold_time(said, now, ambiguous_meridiem=ambiguous) == expected


@pytest.mark.parametrize(
    ("answer", "said", "expected"),
    [
        ("hold=+960", "Fine, I'll leave you alone for 16 hours", at(22)),
        ("hold=+961", "Fine, I'll leave you alone for 961 minutes", None),
        ("hold=+1", "Give me 1 minute", at(6, 1)),
        ("hold=+0", "0 minutes", None),
    ],
)
def test_spoken_minutes_limits(answer: str, said: str, expected: datetime | None) -> None:
    assert interpret_hold_answer(answer, said, at(6)) == expected


def test_hold_must_be_in_the_future_and_within_the_limit(morning_env) -> None:
    cfg, memory, _ = morning_env
    assert hold_proactive(cfg, memory, at(7), now=at(7)) == ""
    assert memory.load_state().snoozed_until is None
    assert hold_proactive(cfg, memory, at(22, 0, 1), now=at(6)) == ""
    assert memory.load_state().snoozed_until is None
    assert hold_proactive(cfg, memory, at(22), now=at(6))
    assert memory.load_state().snoozed_until == at(22).isoformat(timespec="seconds")


@pytest.mark.parametrize(
    ("until", "moves_to"),
    [
        (at(11, 29), None),  # the alarm still has a minute of window left after the hold
        (at(11, 30), "11:30"),  # ends exactly when the window does: without a move the alarm never resumes
        (at(11, 31), "11:31"),
        (at(14, 0), "14:00"),  # the latest a morning wake-up may start
        (at(14, 1), None),
    ],
)
def test_hold_past_the_window_moves_it_only_up_to_the_latest_wake_time(morning_env, until: datetime, moves_to: str | None) -> None:
    cfg, memory, _ = morning_env
    hold_proactive(cfg, memory, until, now=at(6, 40))
    state = memory.load_state()
    assert state.wake_override_time == moves_to
    if moves_to is None:
        assert wake_window(cfg, state, DAY.date()).start == time(6, 30)


def test_alarm_resumes_after_a_hold_that_ends_with_the_window(morning_env) -> None:
    cfg, memory, _ = morning_env
    hold_proactive(cfg, memory, at(11, 30), now=at(6, 40))
    assert should_pester_morning(cfg, memory, at(11, 29, 50))[0] is False, "still held"
    assert should_pester_morning(cfg, memory, at(11, 30, 15))[0] is True, "the next scheduler tick keeps the promise"


def test_schedule_line_still_mentions_the_alarm_at_the_last_minute_of_the_window(morning_env) -> None:
    cfg, memory, _ = morning_env
    assert "fires again" in describe_proactive_schedule(cfg, memory.load_state(), at(11, 30))


# --- scheduler ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("now", "window", "inside"),
    [
        (at(6, 30), (6, 30, 11, 30), True),
        (at(11, 30), (6, 30, 11, 30), True),
        (at(6, 29, 59), (6, 30, 11, 30), False),
        (at(11, 30, 1), (6, 30, 11, 30), False),
        # Across midnight
        (at(22), (22, 0, 2, 0), True),
        (at(2), (22, 0, 2, 0), True),
        (at(21, 59, 59), (22, 0, 2, 0), False),
        (at(2, 0, 1), (22, 0, 2, 0), False),
    ],
)
def test_scheduler_window_includes_both_ends(now: datetime, window: tuple[int, int, int, int], inside: bool) -> None:
    assert _in_time_window(now, *window) is inside


@pytest.mark.parametrize(("now", "due"), [(at(9, 0), True), (at(9, 10), True), (at(9, 10, 1), False), (at(8, 59, 59), False)])
def test_schedule_block_is_due_for_ten_minutes_from_its_start(morning_env, now: datetime, due: bool) -> None:
    cfg, memory, _ = morning_env
    blocks = [{"time": "09:00", "title": "Deep work"}]
    cfg.schedule_path.write_text(json.dumps({"date": DAY.date().isoformat(), "blocks": blocks}), encoding="utf-8")
    assert (find_due_schedule_block(memory, now) is not None) is due


@pytest.mark.parametrize(
    ("user", "pester", "now", "answered"),
    [
        (at(7), at(7), at(7, 30), True),  # same second as the pester: answered
        (at(6, 59, 59), at(7), at(7, 30), False),
        # No pester yet today: a reply within one interval still counts, inclusive
        (at(7), None, at(7, 5), True),
        (at(7), None, at(7), True),
        (at(7), None, at(7, 5, 1), False),
    ],
)
def test_reply_counts_when_it_lands_on_the_pester_or_within_one_interval(
    user: datetime, pester: datetime | None, now: datetime, answered: bool
) -> None:
    state = SimpleNamespace(
        last_user_interaction_at=user.isoformat(),
        last_wake_pester_at=pester.isoformat() if pester else None,
        wake_pester_date=DAY.date().isoformat() if pester else None,
    )
    assert bool(user_replied_since_last_pester(state, SimpleNamespace(interval_minutes=5), now)) is answered


# --- wake schedule ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("end", "length"),
    [(time(6, 30), timedelta(minutes=30)), (time(6, 29), timedelta(hours=5)), (time(18, 0), timedelta(hours=12)),
     (time(18, 1), timedelta(hours=5))],  # out of bounds: the 5-hour default
)
def test_window_length_bounds(end: time, length: timedelta) -> None:
    assert _window_length(time(6, 0), end) == length


@pytest.mark.parametrize(("when", "accepted"), [(time(3, 0), True), (time(2, 59), False), (time(14, 0), True), (time(14, 1), False)])
def test_wake_time_must_be_between_three_am_and_two_pm(morning_env, when: time, accepted: bool) -> None:
    cfg, memory, _ = morning_env
    reply = set_wake_time(cfg, memory, when, every_day=False, now=at(22, days=-1))
    assert ("outside that" not in reply) is accepted
    assert (memory.load_state().wake_override_time is not None) is accepted


# --- nudges -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("said", "parsed"), [("23:59", time(23, 59)), ("0:00", time(0, 0)), ("24:00", time(9, 0)), ("23:60", time(9, 0))]
)
def test_nudge_clock_parsing_edges(said: str, parsed: time) -> None:
    assert nudge_hhmm(said, time(9, 0)) == parsed  # 9:00 is the fallback


@pytest.mark.parametrize(
    ("now", "start", "end", "inside"),
    [
        (time(9, 0), time(9, 0), time(20, 0), True),
        (time(20, 0), time(9, 0), time(20, 0), False),
        (time(9, 0), time(9, 0), time(9, 0), False),  # an empty window is never open
        # Across midnight
        (time(22, 0), time(22, 0), time(6, 0), True),
        (time(6, 0), time(22, 0), time(6, 0), False),
    ],
)
def test_nudge_window_starts_inclusive_and_ends_exclusive(now: time, start: time, end: time, inside: bool) -> None:
    assert bool(_in_window(now, start, end)) is inside


def test_block_is_current_from_its_start_until_its_duration_ends() -> None:
    block = {"time": "09:00", "duration_min": 30, "status": "pending"}
    schedule = {"date": DAY.date().isoformat(), "blocks": [block]}
    assert current_and_next_block(schedule, at(9, 0)) == (block, None)
    assert current_and_next_block(schedule, at(9, 29, 59)) == (block, None)
    assert current_and_next_block(schedule, at(9, 30)) == (None, None)
    assert current_and_next_block(schedule, at(8, 59)) == (None, block)

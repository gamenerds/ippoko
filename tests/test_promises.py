"""The daemon keeps the timing promises the assistant says out loud ("you've got till seven")."""

from __future__ import annotations

from datetime import datetime

import pytest

from helpers import FakeBrain, at
from ippoko.memory import MemoryStore
from ippoko.nudges import should_nudge
from ippoko.promises import describe_proactive_schedule, honor_reply_promises, interpret_hold_answer, resolve_hold_time
from ippoko.scheduler import should_pester_morning
from ippoko.wake_schedule import wake_window

MORNING = datetime(2026, 11, 30, 6, 39, 32)


def _pestered_twice(memory: MemoryStore) -> None:
    with memory.edit_state() as s:
        s.wake_pester_date, s.wake_pester_count, s.last_wake_pester_at = "2026-11-30", 2, "2026-11-30T06:35:20"


def _hhmm(dt: datetime | None) -> str | None:
    return None if dt is None else dt.strftime("%Y-%m-%d %H:%M")


def _pester(cfg, memory, h: int, m: int, s: int = 0):
    return should_pester_morning(cfg, memory, datetime(2026, 11, 30, h, m, s))


def test_this_morning_promise_holds_the_alarm_until_seven(morning_env) -> None:
    """The real 2026-11-30 bug: Mika said "you've got till seven", the alarm fired at 6:40 anyway, louder."""
    cfg, memory, _ = morning_env
    _pestered_twice(memory)
    spoken = "So you're healthy and just cozy in bed. You've got till seven, and then I'm coming for you!"
    until = honor_reply_promises(cfg, memory, spoken=spoken, brain=FakeBrain(hold="hold=07:00"), now=MORNING)
    assert _hhmm(until) == "2026-11-30 07:00"
    assert _pester(cfg, memory, 6, 40, 20) == (False, 0)
    assert _pester(cfg, memory, 6, 59) == (False, 0)
    assert _pester(cfg, memory, 7, 0, 5) == (True, 3), "...and then it really does come for them"


def test_no_promise_changes_nothing(morning_env) -> None:
    cfg, memory, _ = morning_env
    _pestered_twice(memory)
    spoken = "It's only six thirty-six, so rest a bit if you're feeling rough, but I'll come back to bug you."
    assert honor_reply_promises(cfg, memory, spoken=spoken, brain=FakeBrain(), now=MORNING) is None
    assert memory.load_state().snoozed_until is None
    assert _pester(cfg, memory, 6, 40, 20) == (True, 3)


@pytest.mark.parametrize("answer", ["hold=07:00", "hold=+10"])
def test_local_model_may_not_invent_a_time(morning_env, answer: str) -> None:
    cfg, memory, _ = morning_env
    spoken = "Rest a little, I'll come back to bug you soon."
    assert honor_reply_promises(cfg, memory, spoken=spoken, brain=FakeBrain(hold=answer), now=MORNING) is None


@pytest.mark.parametrize(
    ("answer", "said", "now", "expected"),
    [
        ("hold=07:15", "I'll check back at quarter past seven", MORNING, "2026-11-30 07:15"),
        ("hold=+10", "I'll leave you alone for ten more minutes", MORNING, "2026-11-30 06:49"),
        ("hold=+30", "Fine, half an hour, then you're up", MORNING, "2026-11-30 07:09"),
        ("hold=+60", "I'll be quiet for an hour", MORNING, "2026-11-30 07:39"),
        ("none", "You've got till seven", MORNING, None),
        ("hold=+600000", "a long time", MORNING, None),
        # Evening: a spoken "eight" with no am/pm is the nearer 8 PM, whatever the model's 24-hour arithmetic said
        ("hold=08:00", "I'll leave you be until eight", datetime(2026, 11, 30, 19, 30), "2026-11-30 20:00"),
        # Late night: "seven" is tomorrow morning
        ("hold=07:00", "Sleep well, I'll wake you at seven", datetime(2026, 11, 30, 23, 10), "2026-12-01 07:00"),
    ],
)
def test_interpret_hold_answer(answer: str, said: str, now: datetime, expected: str | None) -> None:
    assert _hhmm(interpret_hold_answer(answer, said, now)) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("25:00", None),
        ("garbage", None),
        ("07:00", "2026-11-30 07:00"),
        ("06:00", None),  # already passed: the next one is tomorrow, 23 h away, past the 16 h limit
    ],
)
def test_resolve_hold_time_limits(value: str, expected: str | None) -> None:
    assert _hhmm(resolve_hold_time(value, MORNING)) == expected


def test_hold_past_the_wake_window_moves_it_instead_of_cancelling_the_alarm(morning_env) -> None:
    cfg, memory, _ = morning_env
    cfg.morning_pester.end_hour, cfg.morning_pester.end_minute = 8, 0
    _pestered_twice(memory)
    honor_reply_promises(cfg, memory, spoken="", quiet_until="09:00", now=MORNING)
    assert wake_window(cfg, memory.load_state(), MORNING.date()).start.strftime("%H:%M") == "09:00"
    assert _pester(cfg, memory, 8, 30)[0] is False
    assert _pester(cfg, memory, 9, 0, 30)[0] is True


def test_hold_also_pauses_daytime_check_ins(morning_env) -> None:
    cfg, memory, _ = morning_env
    with memory.edit_state() as s:
        s.awake_confirmed_date = "2026-11-30"
    noon = datetime(2026, 11, 30, 14, 0)
    assert should_nudge(cfg, memory.load_state(), noon).fire
    honor_reply_promises(cfg, memory, spoken="Sure, I'll check back at three.", brain=FakeBrain(hold="hold=15:00"), now=noon)
    assert not should_nudge(cfg, memory.load_state(), datetime(2026, 11, 30, 14, 45)).fire
    assert should_nudge(cfg, memory.load_state(), datetime(2026, 11, 30, 15, 0, 30)).fire


def test_describe_schedule_tells_the_hub_about_the_alarm(morning_env) -> None:
    cfg, memory, _ = morning_env
    _pestered_twice(memory)
    line = describe_proactive_schedule(cfg, memory.load_state(), MORNING)
    assert "6:40 AM" in line and "attempt 3" in line and "quiet_until" in line
    honor_reply_promises(cfg, memory, spoken="", quiet_until="07:00", now=MORNING)
    assert "held until 7:00 AM" in describe_proactive_schedule(cfg, memory.load_state(), MORNING)
    with memory.edit_state() as s:
        s.awake_confirmed_date = "2026-11-30"
    # Awake, before work hours (09:00-20:00 by default)
    assert "resume today at 9:00 AM" in describe_proactive_schedule(cfg, memory.load_state(), MORNING)


def _awake_note(env, now: datetime) -> str:
    cfg, memory, _ = env
    with memory.edit_state() as s:
        s.awake_confirmed_date = now.date().isoformat()
    return describe_proactive_schedule(cfg, memory.load_state(), now)


def test_after_hours_the_hub_knows_why_there_are_no_check_ins(morning_env) -> None:
    """The real 2026-12-02 bug: asked at 11:44 PM why it hadn't checked in, the hub had no idea."""
    line = _awake_note(morning_env, at(23, 44))
    assert "9:00 AM to 8:00 PM" in line and "resume tomorrow at 9:00 AM" in line
    assert "accountability check-in" not in line.lower(), "the local hub would take the turn for a check-in"


def test_after_midnight_the_note_has_both_the_alarm_and_the_check_ins(morning_env) -> None:
    cfg, memory, _ = morning_env
    line = describe_proactive_schedule(cfg, memory.load_state(), at(0, 30))
    assert "alarm starts at 6:30 AM" in line and "resume today at 9:00 AM" in line


def test_check_in_resume_time_respects_days_quiet_hours_and_holds(morning_env) -> None:
    cfg, memory, _ = morning_env
    cfg.nudges.quiet_hours = ["12:30-13:15"]
    assert "resume today at 1:15 PM" in _awake_note(morning_env, at(12, 45))
    cfg.nudges.days = "mon,thu"
    assert "resume Thursday at 9:00 AM" in _awake_note(morning_env, at(21))
    cfg.nudges.days = "mon,tue"
    with memory.edit_state() as s:
        s.nudge_snoozed_until = at(10, 30, days=1).isoformat()
    assert "resume tomorrow at 10:30 AM" in _awake_note(morning_env, at(21))


def test_no_resume_note_during_work_hours_or_with_check_ins_off(morning_env) -> None:
    from ippoko.promises import asks_about_schedule

    cfg, memory, _ = morning_env
    assert "resume" not in _awake_note(morning_env, at(14))
    assert asks_about_schedule("Continue the scenario.") is False
    assert asks_about_schedule("Why haven't you checked in on me?") is True
    with memory.edit_state() as s:
        s.awake_confirmed_date = at(22, 44).date().isoformat()
    assert describe_proactive_schedule(cfg, memory.load_state(), at(22, 44), include_off_hours=False) == ""
    cfg.checkin.enabled = False
    assert _awake_note(morning_env, at(23, 44)) == ""

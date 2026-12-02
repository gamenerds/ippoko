"""Changing the morning wake-up time by voice: understood by the local model, applied on-device (0 cloud tokens)."""

from __future__ import annotations

from datetime import datetime, time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from helpers import FakeBrain, make_host
from ippoko.config import IppokoConfig, load_config
from ippoko.local_llm import LocalBrain
from ippoko.nudges import is_up_today
from ippoko.scheduler import should_pester_morning
from ippoko.voice_settings import SettingCommand, apply_setting, parse_settings
from ippoko.wake_schedule import interpret_wake_answer, set_wake_time, wake_summary, wake_window
from ippoko.watcher import _is_sleep_hours


@pytest.mark.parametrize(
    ("answer", "said", "expected"),
    [
        ("wake=08:00 once", "wake me up at 8 tomorrow", ("08:00", False)),
        ("wake=06:30 once", "can you get me up at half past six", ("06:30", False)),
        ("wake=06:30 once", "wake me up at 630", ("06:30", False)),  # how Whisper writes 6:30
        ("wake=09:30 once", "I'm sleeping in, wake me at 9.30", ("09:30", False)),
        ("wake=06:45 once", "get me up at quarter to seven", ("06:45", False)),
        ("wake=07:15 once", "wake me at seven fifteen", ("07:15", False)),
        ("wake=09:00 once", "can you wake me at like 9ish", ("09:00", False)),
        ("wake=05:45 daily", "change my wake up time to forty five past five", ("05:45", True)),
        # Scope: "every day" / "from now on" always means the usual time, whatever the model said
        ("wake=07:00 once", "set my alarm for 7 every day", ("07:00", True)),
        ("wake=07:00", "from now on wake me up at 7", ("07:00", True)),
        # AM/PM comes from what was said, not the model's arithmetic
        ("wake=19:00 once", "wake me up at 7", ("07:00", False)),
        ("wake=07:00 once", "wake me at 7 pm", ("19:00", False)),
        ("wake=unknown", "change my wake up time", ("?", False)),
        # A time nobody said, or not a wake-up request at all
        ("wake=07:00 once", "wake me up at 8", None),
        ("wake=06:30 once", "wake me up at 7", None),
        ("none", "what time is it", None),
        ("", "wake me up at 8", None),  # local model unavailable
    ],
)
def test_interpret_answer_trusts_only_times_that_were_said(answer: str, said: str, expected: tuple | None) -> None:
    r = interpret_wake_answer(answer, said)
    assert (None if r is None else (r.when.strftime("%H:%M") if r.when else "?", r.every_day)) == expected


def test_parse_settings_asks_the_local_model(morning_env) -> None:
    cfg = morning_env.cfg
    got = parse_settings("Mika, wake me up at 8 tomorrow.", cfg, FakeBrain(wake="wake=08:00 once"))
    assert [(c.setting, c.value) for c in got] == [("wake_once", "08:00")]
    got = parse_settings("I want to get up at 6 from now on", cfg, FakeBrain(wake="wake=06:00 daily"))
    assert [(c.setting, c.value) for c in got] == [("wake_daily", "06:00")]
    # Nothing about waking up or a time: routed as usual without asking the local model
    brain = FakeBrain()
    assert parse_settings("what should I eat for lunch", cfg, brain) == [] and brain.asked["wake"] == 0
    # Named some other setting: the wake question isn't asked
    brain = FakeBrain(wake="wake=08:00 once")
    assert [c.setting for c in parse_settings("switch voice to cozy", cfg, brain)] == ["voice"] and brain.asked["wake"] == 0


def test_one_off_wake_up_only_moves_the_next_morning(morning_env) -> None:
    cfg, memory, cfg_path = morning_env
    reply = set_wake_time(cfg, memory, time(9, 0), every_day=False, now=datetime(2026, 11, 29, 23, 10))
    assert reply == "Okay, I'll wake you up at 9 AM tomorrow. After that it's back to your usual 6:30 AM."
    assert "start_hour = 6" in cfg_path.read_text()  # the everyday time is untouched
    assert should_pester_morning(cfg, memory, datetime(2026, 11, 30, 6, 45)) == (False, 0)
    assert should_pester_morning(cfg, memory, datetime(2026, 11, 30, 9, 1)) == (True, 1)
    assert should_pester_morning(cfg, memory, datetime(2026, 12, 1, 6, 45)) == (True, 1)
    # The window keeps its length (6:30-11:30 -> 9:00-14:00)
    assert wake_window(cfg, memory.load_state(), datetime(2026, 11, 30).date()).end == time(14, 0)
    # Nudges and build announcements stay quiet until the later wake-up too
    state = memory.load_state()
    assert not is_up_today(cfg, state, datetime(2026, 11, 30, 8, 0))
    assert _is_sleep_hours(cfg, datetime(2026, 11, 30, 8, 0), state)
    assert not _is_sleep_hours(cfg, datetime(2026, 12, 1, 8, 0), state)


def test_one_off_after_midnight_rearms_this_morning(morning_env) -> None:
    cfg, memory, _ = morning_env
    memory.confirm_awake(now=datetime(2026, 11, 30, 0, 30))  # "good morning" said at half past midnight
    reply = set_wake_time(cfg, memory, time(8, 0), every_day=False, now=datetime(2026, 11, 30, 1, 0))
    assert reply.startswith("Okay, I'll wake you up at 8 AM this morning.")
    assert memory.load_state().awake_confirmed_date is None
    assert should_pester_morning(cfg, memory, datetime(2026, 11, 30, 8, 0)) == (True, 1)


def test_one_off_works_even_with_morning_wake_ups_off(morning_env) -> None:
    cfg, memory, _ = morning_env
    cfg.morning_pester.enabled = False
    reply = set_wake_time(cfg, memory, time(7, 0), every_day=False, now=datetime(2026, 11, 29, 22, 0))
    assert reply.endswith("Just that once, since morning wake-ups are off.")
    assert should_pester_morning(cfg, memory, datetime(2026, 11, 30, 7, 5)) == (True, 1)
    assert should_pester_morning(cfg, memory, datetime(2026, 12, 1, 7, 5)) == (False, 0)


def test_daily_wake_up_updates_config_toml(morning_env) -> None:
    cfg, memory, cfg_path = morning_env
    cfg.morning_pester.enabled = False
    set_wake_time(cfg, memory, time(9, 0), every_day=False, now=datetime(2026, 11, 29, 22, 0))
    reply = set_wake_time(cfg, memory, time(5, 45), every_day=True, now=datetime(2026, 11, 29, 22, 5))
    assert reply == "Done, I'll wake you up at 5:45 AM every day. Morning wake-ups were off, so I turned them back on."
    saved = load_config(str(cfg_path)).morning_pester
    assert (saved.start_hour, saved.start_minute, saved.end_hour, saved.end_minute, saved.enabled) == (5, 45, 10, 45, True)
    assert memory.load_state().wake_override_date is None  # the new everyday time wins tomorrow too
    assert should_pester_morning(cfg, memory, datetime(2026, 11, 30, 5, 50)) == (True, 1)


def test_out_of_range_and_unknown_times_change_nothing(morning_env) -> None:
    cfg, memory, cfg_path = morning_env
    before = cfg_path.read_text()
    reply = set_wake_time(cfg, memory, time(19, 0), every_day=True, now=datetime(2026, 11, 29, 15, 0))
    assert "between 3 AM and 2 PM" in reply and cfg_path.read_text() == before
    assert "didn't catch the time" in apply_setting(SettingCommand("wake_once", ""), cfg).reply
    assert "already your usual" in set_wake_time(cfg, memory, time(6, 30), every_day=False, now=datetime(2026, 11, 29, 22, 0))
    assert memory.load_state().wake_override_date is None


@pytest.mark.integration
def test_local_qwen3_wake_time_real_model(tmp_path: Path) -> None:
    """The real local model reads wake-up requests (skips cleanly if unavailable)."""
    cfg = IppokoConfig(root_dir=tmp_path)
    brain = LocalBrain(cfg)
    if not brain.warmup():
        pytest.skip("local model unavailable")
    for text, expected in {
        "wake me up at 8 tomorrow": ("wake_once", "08:00"),
        "can you get me up at seven thirty": ("wake_once", "07:30"),
        "I'm sleeping in tomorrow, wake me at 10": ("wake_once", "10:00"),
        "set an alarm for 8": ("wake_once", "08:00"),
        "can you wake me at like 9ish": ("wake_once", "09:00"),
        "set my alarm for 6 am every day": ("wake_daily", "06:00"),
        "change my wake up time to 6:45": ("wake_daily", "06:45"),
        "from now on I want to get up at 7": ("wake_daily", "07:00"),
    }.items():
        got = [(c.setting, c.value) for c in parse_settings(text, cfg, brain)]
        assert got == [expected], (text, got)
    for text in (
        "what time is it",
        "give me ten more minutes",
        "I'm up",
        "what time are you waking me up tomorrow",
        "remind me to call mom at 7",
        "how was your day",
    ):
        assert parse_settings(text, cfg, brain) == [], text


def test_settings_window_reads_and_sets_the_wake_up(morning_env) -> None:
    """Ippoko.app's Settings: the state push carries the wake-up, and its controls change it."""
    cfg, memory, cfg_path = morning_env
    d = MagicMock(memory=memory, live_listen={})
    d.registry.get_focus.return_value = None
    d.registry.list_active_workers.return_value = []
    d.registry.load_usage.return_value = MagicMock(local_turns=0, low_turns=0, high_turns=0)
    d.music.current.return_value = MagicMock(playing=False, label="")
    host = make_host(cfg, d, _last_state=MagicMock(value="listening"))

    wake = host._meta()["wake"]
    assert (wake["enabled"], wake["time"], wake["once_time"]) == (True, "06:30", "")
    host._on_message({"type": "set_wake_time", "time": "07:15"})
    saved = load_config(str(cfg_path)).morning_pester
    assert (saved.start_hour, saved.start_minute, saved.end_hour, saved.end_minute) == (7, 15, 12, 15)
    host._on_message({"type": "set_wake_time", "time": "21:00"})  # outside 3 AM - 2 PM: ignored
    host._on_message({"type": "set_wake_time", "time": "nonsense"})
    assert host._meta()["wake"]["time"] == "07:15"
    host._on_message({"type": "set_wake_enabled", "enabled": False})
    assert load_config(str(cfg_path)).morning_pester.enabled is False and host._meta()["wake"]["enabled"] is False

    # A one-off said by voice shows up until it has passed, and can be cleared from Settings
    set_wake_time(cfg, memory, time(9, 0), every_day=False, now=datetime(2026, 11, 29, 23, 0))
    st = memory.load_state()
    shown = wake_summary(cfg, st, datetime(2026, 11, 29, 23, 5))
    assert (shown["once_time"], shown["once_label"]) == ("09:00", "tomorrow")
    assert wake_summary(cfg, st, datetime(2026, 11, 30, 2, 0))["once_label"] == "this morning"
    assert wake_summary(cfg, st, datetime(2026, 11, 30, 9, 30))["once_time"] == ""
    host._on_message({"type": "set_wake_enabled", "enabled": True})
    host._on_message({"type": "set_wake_time", "time": "06:00"})  # the everyday time; the one-off stays
    assert memory.load_state().wake_override_time == "09:00"
    host._on_message({"type": "clear_wake_once"})
    assert memory.load_state().wake_override_date is None

"""Unplugging the Mac moves always-on listening to standby to save battery. Plugging back in never undoes it."""

from __future__ import annotations

import logging
import sys
import threading
import time
import tomllib
from unittest.mock import MagicMock

import pytest

from helpers import make_host
from ippoko.config import IppokoConfig
from ippoko.daemon import DaemonState
from ippoko.power import PowerMonitor, PowerSource, PowerTransitionTracker, parse_power_source, read_power_source
from ippoko.trace import TraceLog

AC, BATTERY, UNKNOWN = PowerSource.AC, PowerSource.BATTERY, PowerSource.UNKNOWN
SWITCH_LINE = "Switched to battery power — changing listening mode from always-on to standby."


@pytest.mark.parametrize(
    ("raw", "source"),
    [("AC Power", AC), ("Battery Power", BATTERY), ("UPS Power", BATTERY), (None, UNKNOWN), ("", UNKNOWN), ("Solar", UNKNOWN)],
)
def test_iokit_power_source_names_parse_to_a_source(raw: str | None, source: PowerSource) -> None:
    assert parse_power_source(raw) is source


@pytest.mark.parametrize(
    ("readings", "fires"),
    [
        ([AC], [False]),
        ([BATTERY], [False]),
        ([AC, BATTERY, BATTERY], [False, True, False]),
        ([AC, BATTERY, AC, BATTERY], [False, True, False, True]),
        ([AC, UNKNOWN, BATTERY], [False, False, True]),
        ([BATTERY, UNKNOWN, BATTERY], [False, False, False]),
        ([UNKNOWN, BATTERY], [False, False]),
    ],
    ids=["start-on-ac", "start-on-battery", "unplug-once", "replug-then-unplug", "unknown-mid-unplug",
         "unknown-on-battery", "unknown-first"],
)
def test_only_a_change_from_ac_to_battery_counts(readings: list[PowerSource], fires: list[bool]) -> None:
    tracker = PowerTransitionTracker()
    assert [tracker.observe(r) for r in readings] == fires


def _monitor(on_unplugged, start: PowerSource = AC) -> tuple[PowerMonitor, list[PowerSource]]:
    """A monitor whose power source is the last entry of the returned list."""
    power = [start]
    monitor = PowerMonitor(on_unplugged, read_source=lambda: power[-1])
    monitor.check_now()  # the baseline
    return monitor, power


def test_monitor_calls_back_once_per_unplug() -> None:
    unplugged = MagicMock()
    monitor, power = _monitor(unplugged)
    fired = []
    for source in (AC, BATTERY, BATTERY, AC, BATTERY):
        power.append(source)
        fired.append(monitor.check_now())
    assert fired == [False, True, False, False, True]
    assert unplugged.call_count == 2


def test_a_failing_callback_does_not_stop_later_checks(caplog: pytest.LogCaptureFixture) -> None:
    calls = []

    def boom() -> None:
        calls.append(1)
        raise RuntimeError("boom")

    monitor, power = _monitor(boom)
    power.append(BATTERY)
    with caplog.at_level(logging.WARNING, logger="ippoko.power"):
        assert monitor.check_now() is True
    assert "boom" in caplog.text
    power.append(AC)
    monitor.check_now()
    power.append(BATTERY)
    assert monitor.check_now() is True and len(calls) == 2


@pytest.mark.skipif(sys.platform != "darwin", reason="IOKit power sources are macOS only")
def test_real_mac_power_watch_starts_quietly_and_stops_promptly() -> None:
    assert read_power_source() in (AC, BATTERY)
    unplugged = MagicMock()
    monitor = PowerMonitor(unplugged).start()
    assert any(t.name == "power-watch" for t in threading.enumerate())
    time.sleep(0.2)
    t0 = time.monotonic()
    monitor.stop()
    assert time.monotonic() - t0 < 0.5, "stop wakes the run loop instead of waiting out its timeout"
    assert not any(t.name == "power-watch" for t in threading.enumerate())
    monitor.stop()
    unplugged.assert_not_called()


# --- The daemon: what the user sees when they unplug ---


def _toml_mode(cfg: IppokoConfig) -> str:
    return tomllib.loads(cfg.config_file.read_text(encoding="utf-8"))["conversation"]["mode"]


def _wired(daemon_env):
    """The daemon from `daemon_env`, its menu bar host, and a power monitor whose source the test sets."""
    d, cfg, memory, *_ = daemon_env
    d.registry.get_focus.return_value = None
    d.registry.list_active_workers.return_value = []
    d.registry.load_usage.return_value = MagicMock(local_turns=0, low_turns=0, high_turns=0)
    host = make_host(cfg, d)
    d._on_changed = host._push_state
    monitor, power = _monitor(d._on_battery_power)

    def plug(source: PowerSource) -> None:
        power.append(source)
        monitor.check_now()

    return d, cfg, memory, host, plug


def test_unplugging_in_always_on_moves_to_standby_and_tells_the_ui(daemon_env) -> None:
    d, cfg, memory, host, plug = _wired(daemon_env)
    d._in_session = True
    plug(BATTERY)
    assert cfg.conversation.mode == "wake_word" and _toml_mode(cfg) == "wake_word"
    assert d._in_session is False and d.live_listen["live_mode"] == "wake_word"
    sent = host.bridge.send.call_args[0][0]
    assert sent["type"] == "state" and sent["mode"] == "wake_word"
    assert memory.load_state().standby_quiet_until is None, "check-ins keep coming; only the user silences them"

    plug(AC)
    assert cfg.conversation.mode == "wake_word" and _toml_mode(cfg) == "wake_word", "plugging in never turns always-on back on"


def test_the_user_can_go_back_to_always_on_while_unplugged(daemon_env) -> None:
    d, cfg, _, _, plug = _wired(daemon_env)
    plug(BATTERY)
    d.set_mode("always_on", source="app")
    plug(BATTERY)
    assert cfg.conversation.mode == "always_on", "still on battery: the user's choice stands"
    plug(AC)
    plug(BATTERY)
    assert cfg.conversation.mode == "wake_word" and _toml_mode(cfg) == "wake_word"


@pytest.mark.parametrize("mode", ["session", "wake_word"])
def test_unplugging_leaves_other_modes_alone(daemon_env, mode: str) -> None:
    d, cfg, _, host, plug = _wired(daemon_env)
    d.set_mode(mode, source="app")
    toml_before, sends_before = cfg.config_file.read_text(encoding="utf-8"), host.bridge.send.call_count
    plug(BATTERY)
    assert cfg.conversation.mode == mode
    assert cfg.config_file.read_text(encoding="utf-8") == toml_before
    assert host.bridge.send.call_count == sends_before


@pytest.mark.parametrize("busy", [DaemonState.RECORDING, DaemonState.THINKING, DaemonState.SPEAKING])
def test_unplugging_mid_turn_changes_the_mode_but_not_the_turn(daemon_env, busy: DaemonState) -> None:
    d, cfg, _, _, plug = _wired(daemon_env)
    d._state = busy
    plug(BATTERY)
    assert cfg.conversation.mode == "wake_word"
    assert d.state is busy


def test_the_activity_window_files_the_switch_under_listening(daemon_env, caplog: pytest.LogCaptureFixture) -> None:
    d, cfg, _, _, plug = _wired(daemon_env)
    with caplog.at_level(logging.INFO, logger="ippoko.daemon"):
        plug(BATTERY)
    (record,) = [r for r in caplog.records if r.getMessage() == SWITCH_LINE]
    trace = TraceLog(cfg)
    trace.handle(record)
    (ev,) = trace.history()
    assert ev["kind"] == "listen" and ev["text"] == SWITCH_LINE

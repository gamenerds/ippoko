"""The Pomodoro timer: its state machine, voice commands, the daemon's handling of both, check-ins and the menu bar."""

from __future__ import annotations

import queue
import threading
import time
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import ippoko.audio as audio_mod
import ippoko.daemon as daemon_mod
from helpers import at, make_daemon, make_host, make_scheduler, say_turn
from ippoko.config import CODE_ROOT, IppokoConfig, load_config
from ippoko.pomodoro import (
    PomodoroAction,
    PomodoroCommand,
    PomodoroPhase,
    PomodoroSnapshot,
    PomodoroStatus,
    PomodoroTimer,
    execute_pomodoro_command,
    parse_pomodoro_command,
)

WORK, BREAK, IDLE = PomodoroPhase.WORK, PomodoroPhase.BREAK, PomodoroPhase.IDLE
RUNNING, PAUSED = PomodoroStatus.RUNNING, PomodoroStatus.PAUSED


class Clock:
    """Monotonic, wall and calendar time that only move when a test says so."""

    def __init__(self) -> None:
        self.mono, self.epoch, self.day = 500.0, 1_800_000_000.0, date(2026, 12, 7)

    def monotonic(self) -> float:
        return self.mono

    def wall(self) -> float:
        return self.epoch + self.mono

    def today(self) -> date:
        return self.day

    def advance(self, seconds: float) -> None:
        self.mono += seconds


@pytest.fixture()
def clock() -> Clock:
    return Clock()


@pytest.fixture()
def cfg(tmp_path: Path) -> IppokoConfig:
    config = IppokoConfig(root_dir=tmp_path, config_file=tmp_path / "config.toml")
    config.config_file.write_text("[assistant]\nname = \"Mika\"\n", encoding="utf-8")
    return config


class Events:
    def __init__(self) -> None:
        self.changes = 0
        self.completed: list[tuple[PomodoroPhase, PomodoroPhase, PomodoroSnapshot]] = []

    def on_change(self) -> None:
        self.changes += 1

    def on_phase_complete(self, *, completed_phase: PomodoroPhase, next_phase: PomodoroPhase, snap: PomodoroSnapshot) -> None:
        self.completed.append((completed_phase, next_phase, snap))


@pytest.fixture()
def events() -> Events:
    return Events()


@pytest.fixture()
def timer(cfg: IppokoConfig, clock: Clock, events: Events) -> PomodoroTimer:
    return PomodoroTimer(cfg, on_change=events.on_change, on_phase_complete=events.on_phase_complete,
                         monotonic=clock.monotonic, wall=clock.wall, today=clock.today)


def state(snap: PomodoroSnapshot) -> tuple[PomodoroPhase, PomodoroStatus, int, int]:
    return snap.phase, snap.status, snap.total_sec, snap.remaining_sec


# --- Settings ---


def test_defaults_are_15_minutes_of_work_and_a_5_minute_break(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IPPOKO_HOME", str(tmp_path))
    blank = tmp_path / "config.toml"
    blank.write_text("", encoding="utf-8")
    shipped = load_config(CODE_ROOT / "config.example.toml")
    for config in (load_config(blank), shipped, IppokoConfig(root_dir=tmp_path)):
        snap = PomodoroTimer(config).snapshot()
        assert (snap.work_minutes, snap.break_minutes) == (15, 5)
        assert snap.to_dict() == {"phase": "idle", "status": "idle", "work_minutes": 15, "break_minutes": 5,
                                  "total_sec": 0, "remaining_sec": 0, "ends_at": None, "completed": 0}


@pytest.mark.parametrize(("written", "expected"), [("0", 1), ("-3", 1), ("90", 60), ('"soon"', 15), ("25", 25)])
def test_work_minutes_from_config_toml_are_kept_between_1_and_60(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, written: str, expected: int,
) -> None:
    monkeypatch.setenv("IPPOKO_HOME", str(tmp_path))
    path = tmp_path / "config.toml"
    path.write_text(f"[pomodoro]\nwork_minutes = {written}\nbreak_minutes = 75\n", encoding="utf-8")
    snap = PomodoroTimer(load_config(path)).start()
    assert (snap.work_minutes, snap.break_minutes, snap.total_sec) == (expected, 60, expected * 60)


def test_set_defaults_clamps_and_saves_to_config_toml(timer: PomodoroTimer, cfg: IppokoConfig, events: Events) -> None:
    snap = timer.set_defaults(work_minutes=90, break_minutes=0)
    assert (snap.work_minutes, snap.break_minutes) == (60, 1)
    reloaded = load_config(cfg.config_file).pomodoro
    assert (reloaded.work_minutes, reloaded.break_minutes) == (60, 1)
    assert events.changes == 1


def test_a_snapshot_cannot_describe_an_impossible_state() -> None:
    common = dict(work_minutes=15, break_minutes=5, completed=0)
    with pytest.raises(ValueError):
        PomodoroSnapshot(WORK, PomodoroStatus.IDLE, total_sec=0, remaining_sec=0, ends_at=None, **common)
    with pytest.raises(ValueError):
        PomodoroSnapshot(IDLE, RUNNING, total_sec=900, remaining_sec=900, ends_at=1.0, **common)
    with pytest.raises(ValueError):
        PomodoroSnapshot(WORK, RUNNING, total_sec=900, remaining_sec=900, ends_at=None, **common)
    with pytest.raises(ValueError):
        PomodoroSnapshot(BREAK, PAUSED, total_sec=300, remaining_sec=0, ends_at=None, **common)
    with pytest.raises(ValueError):
        PomodoroSnapshot(BREAK, PAUSED, total_sec=300, remaining_sec=10, ends_at=5.0, **common)


# --- The state machine ---


def test_a_full_cycle_runs_work_into_the_break_and_back_to_idle(timer: PomodoroTimer, clock: Clock, events: Events) -> None:
    snap = timer.start()
    assert state(snap) == (WORK, RUNNING, 900, 900) and snap.ends_at == clock.wall() + 900
    assert timer.is_working() and timer.is_active()

    clock.advance(220)
    snap = timer.pause()
    assert state(snap) == (WORK, PAUSED, 900, 680) and snap.ends_at is None
    assert not timer.is_working() and timer.is_active()

    clock.advance(3600)  # paused time does not count
    assert state(timer.tick()) == (WORK, PAUSED, 900, 680) and not events.completed

    snap = timer.resume()
    assert state(snap) == (WORK, RUNNING, 900, 680) and snap.ends_at == clock.wall() + 680

    clock.advance(679)
    assert timer.tick().remaining_sec == 1 and not events.completed
    clock.advance(1)
    snap = timer.tick()
    assert state(snap) == (BREAK, RUNNING, 300, 300) and snap.completed == 1
    assert [(done, nxt) for done, nxt, _ in events.completed] == [(WORK, BREAK)]
    assert events.completed[0][2] == snap
    assert not timer.is_working() and timer.is_active()

    clock.advance(300)
    snap = timer.tick()
    assert state(snap) == (IDLE, PomodoroStatus.IDLE, 0, 0) and snap.ends_at is None and snap.completed == 1
    assert [(done, nxt) for done, nxt, _ in events.completed] == [(WORK, BREAK), (BREAK, IDLE)]
    assert not timer.is_active()


def test_skipping_work_starts_the_break_without_counting_it(timer: PomodoroTimer, clock: Clock, events: Events) -> None:
    timer.start()
    clock.advance(60)
    snap = timer.skip()
    assert state(snap) == (BREAK, RUNNING, 300, 300) and snap.completed == 0
    assert not events.completed, "a skip is not a finished phase: no chime"
    snap = timer.skip()
    assert state(snap) == (IDLE, PomodoroStatus.IDLE, 0, 0)


def test_skipping_a_paused_work_sprint_starts_the_break_running(timer: PomodoroTimer, clock: Clock) -> None:
    timer.start()
    timer.pause()
    assert state(timer.skip()) == (BREAK, RUNNING, 300, 300)


def test_controls_that_do_not_apply_change_nothing(timer: PomodoroTimer, events: Events) -> None:
    idle = timer.snapshot()
    assert timer.skip() == idle and timer.pause() == idle and timer.resume() == idle and timer.stop() == idle
    assert events.changes == 0
    running = timer.start()
    assert timer.resume() == running and events.changes == 1
    paused = timer.pause()
    assert timer.pause() == paused and events.changes == 2


@pytest.mark.parametrize("setup", ["work", "break", "paused work", "paused break"])
def test_stop_returns_to_idle_from_any_active_state(timer: PomodoroTimer, setup: str) -> None:
    timer.start(BREAK if "break" in setup else WORK)
    if "paused" in setup:
        timer.pause()
    snap = timer.stop()
    assert state(snap) == (IDLE, PomodoroStatus.IDLE, 0, 0) and not timer.is_active()


def test_minutes_change_only_the_phase_being_started(timer: PomodoroTimer, cfg: IppokoConfig) -> None:
    snap = timer.start(minutes=25)
    assert state(snap) == (WORK, RUNNING, 1500, 1500) and snap.work_minutes == 15
    assert state(timer.start(BREAK, minutes=99)) == (BREAK, RUNNING, 3600, 3600)
    assert load_config(cfg.config_file).pomodoro.work_minutes == 15


def test_starting_with_new_lengths_saves_them_as_the_defaults(timer: PomodoroTimer, cfg: IppokoConfig, clock: Clock) -> None:
    snap = timer.start(work_minutes=20, break_minutes=10)
    assert state(snap) == (WORK, RUNNING, 1200, 1200) and (snap.work_minutes, snap.break_minutes) == (20, 10)
    saved = load_config(cfg.config_file).pomodoro
    assert (saved.work_minutes, saved.break_minutes) == (20, 10)
    clock.advance(1200)
    assert state(timer.tick()) == (BREAK, RUNNING, 600, 600)


def test_adjust_resets_a_running_phase_to_the_new_length(timer: PomodoroTimer, clock: Clock) -> None:
    timer.start()
    clock.advance(100)
    snap = timer.adjust(10)
    assert state(snap) == (WORK, RUNNING, 600, 600) and snap.ends_at == clock.wall() + 600
    clock.advance(600)
    assert timer.tick().phase is BREAK


def test_adjust_on_a_paused_phase_stays_paused(timer: PomodoroTimer, clock: Clock) -> None:
    timer.start()
    timer.pause()
    assert state(timer.adjust(90)) == (WORK, PAUSED, 3600, 3600)
    clock.advance(4000)
    assert timer.tick().status is PAUSED


def test_adjust_while_idle_changes_the_work_default(timer: PomodoroTimer, cfg: IppokoConfig) -> None:
    snap = timer.adjust(0)
    assert snap.status is PomodoroStatus.IDLE and snap.work_minutes == 1
    assert load_config(cfg.config_file).pomodoro.work_minutes == 1


def test_the_completed_count_starts_over_each_day(timer: PomodoroTimer, clock: Clock) -> None:
    timer.start()
    clock.advance(900)
    assert timer.tick().completed == 1
    timer.stop()
    clock.day += timedelta(days=1)
    assert timer.snapshot().completed == 0
    timer.start()
    clock.advance(900)
    assert timer.tick().completed == 1


def test_a_failing_listener_does_not_break_the_timer(cfg: IppokoConfig, clock: Clock) -> None:
    def boom(**_kw: object) -> None:
        raise RuntimeError("listener bug")

    timer = PomodoroTimer(cfg, on_change=lambda: boom(), on_phase_complete=boom, monotonic=clock.monotonic, wall=clock.wall,
                          today=clock.today)
    timer.start()
    clock.advance(900)
    assert timer.tick().phase is BREAK


def test_the_watcher_finishes_a_phase_once_its_time_is_up(cfg: IppokoConfig, clock: Clock) -> None:
    finished = threading.Event()
    seen: list[tuple[PomodoroPhase, PomodoroPhase]] = []

    def on_complete(*, completed_phase: PomodoroPhase, next_phase: PomodoroPhase, snap: PomodoroSnapshot) -> None:
        seen.append((completed_phase, next_phase))
        finished.set()

    timer = PomodoroTimer(cfg, on_phase_complete=on_complete, monotonic=clock.monotonic, wall=clock.wall, today=clock.today)
    timer.start(minutes=1)
    clock.advance(60)
    timer.start_watcher()
    try:
        assert finished.wait(2.0)
        assert seen == [(WORK, BREAK)] and timer.snapshot().phase is BREAK
    finally:
        timer.stop_watcher()
    assert not any(t.name == "pomodoro" and t.is_alive() for t in threading.enumerate())


def test_the_watcher_sleeps_until_the_deadline_then_wakes_on_its_own(cfg: IppokoConfig) -> None:
    """Real time, shifted so the one-minute sprint has a fifth of a second left when the watcher starts."""
    shift = [0.0]
    finished = threading.Event()
    timer = PomodoroTimer(cfg, on_phase_complete=lambda **_kw: finished.set(), monotonic=lambda: time.monotonic() + shift[0])
    timer.start(minutes=1)
    shift[0] = 59.8
    timer.start_watcher()
    try:
        assert finished.wait(3.0) and timer.snapshot().phase is BREAK
    finally:
        timer.stop_watcher()


# --- Voice commands ---


def cmd(action: PomodoroAction, **kw: object) -> PomodoroCommand:
    return PomodoroCommand(action, **kw)


START = PomodoroAction.START


@pytest.mark.parametrize(("heard", "expected"), [
    ("start a pomodoro", cmd(START)),
    ("Start pomodoro.", cmd(START)),
    ("Let's do a pomodoro", cmd(START)),
    ("Pomodoro.", cmd(START)),
    ("start focus timer", cmd(START)),
    ("Mika, start a pomodoro please", cmd(START)),
    ("one more pomodoro", cmd(START)),
    ("start a 25 minute pomodoro", cmd(START, minutes=25)),
    ("pomodoro for 20 minutes", cmd(START, minutes=20)),
    ("focus session for 30 minutes", cmd(START, minutes=30)),
    ("start a twenty five minute pomodoro", cmd(START, minutes=25)),
    ("start a twenty-five minute pomodoro", cmd(START, minutes=25)),
    ("start a pomodoro for half an hour", cmd(START, minutes=30)),
    ("start a 25 5 pomodoro", cmd(START, work_minutes=25, break_minutes=5)),
    ("pomodoro 20 work 5 break", cmd(START, work_minutes=20, break_minutes=5)),
    ("start a pomodoro, work 20, break ten", cmd(START, work_minutes=20, break_minutes=10)),
    ("start a pomodoro break", cmd(START, phase=BREAK)),
    ("take a 5 minute break", cmd(START, phase=BREAK, minutes=5)),
    ("take a ten-minute break", cmd(START, phase=BREAK, minutes=10)),
    ("set pomodoro to 25 minutes", cmd(PomodoroAction.SET_DEFAULTS, work_minutes=25)),
    ("set pomodoro work to 20 minutes", cmd(PomodoroAction.SET_DEFAULTS, work_minutes=20)),
    ("set pomodoro break to 10 minutes", cmd(PomodoroAction.SET_DEFAULTS, break_minutes=10)),
    ("how much time is left on my pomodoro", cmd(PomodoroAction.STATUS)),
    ("pomodoro status", cmd(PomodoroAction.STATUS)),
    ("pause pomodoro", cmd(PomodoroAction.PAUSE)),
    ("resume the pomodoro", cmd(PomodoroAction.RESUME)),
    ("unpause pomodoro", cmd(PomodoroAction.RESUME)),
    ("continue my pomodoro", cmd(PomodoroAction.RESUME)),
    ("stop the pomodoro", cmd(PomodoroAction.STOP)),
    ("cancel pomodoro", cmd(PomodoroAction.STOP)),
    ("end my pomodoro", cmd(PomodoroAction.STOP)),
    ("reset pomodoro", cmd(PomodoroAction.STOP)),
    ("skip pomodoro", cmd(PomodoroAction.SKIP)),
])
def test_pomodoro_phrases_parse_without_a_running_timer(heard: str, expected: PomodoroCommand) -> None:
    got = parse_pomodoro_command(heard, assistant_name="Mika")
    assert got is not None and (got.action, got.phase, got.minutes, got.work_minutes, got.break_minutes) == (
        expected.action, expected.phase, expected.minutes, expected.work_minutes, expected.break_minutes)


@pytest.mark.parametrize("misheard", ["pomadoro", "pomodora", "pomo", "pomodore", "promodoro", "tomodoro", "focus session"])
def test_whisper_mishearings_of_pomodoro_still_start_one(misheard: str) -> None:
    got = parse_pomodoro_command(f"start a {misheard}")
    assert got is not None and got.action is START and got.phase is WORK


@pytest.mark.parametrize(("heard", "action"), [
    ("pause the timer", PomodoroAction.PAUSE),
    ("resume the timer", PomodoroAction.RESUME),
    ("stop the timer", PomodoroAction.STOP),
    ("skip the break", PomodoroAction.SKIP),
    ("skip to break", PomodoroAction.SKIP),
    ("how much time is left", PomodoroAction.STATUS),
    ("how much time left?", PomodoroAction.STATUS),
    ("take a break", START),
    ("set the timer to 10 minutes", PomodoroAction.ADJUST),
])
def test_short_phrases_count_only_while_a_pomodoro_is_running(heard: str, action: PomodoroAction) -> None:
    assert parse_pomodoro_command(heard, active=False) is None
    got = parse_pomodoro_command(heard, active=True)
    assert got is not None and got.action is action


@pytest.mark.parametrize("heard", [
    "I need a break from debugging",
    "I need a break from this code",
    "I read about the pomodoro technique yesterday and it seemed great",
    "pause",
    "stop",
    "pause the music",
    "what's the weather like",
    "set a timer for my pasta",
    "remind me to take a break",
    "pause pomodoro for 5 minutes",
])
@pytest.mark.parametrize("active", [False, True])
def test_casual_talk_is_never_a_pomodoro_command(heard: str, active: bool) -> None:
    assert parse_pomodoro_command(heard, active=active) is None


def say(timer: PomodoroTimer, heard: str) -> str:
    command = parse_pomodoro_command(heard, active=timer.is_active())
    assert command is not None, heard
    return execute_pomodoro_command(command, timer)


def test_spoken_replies_follow_the_timer(timer: PomodoroTimer, clock: Clock) -> None:
    assert say(timer, "pause the pomodoro") == "There's no pomodoro running. Say start a pomodoro whenever you're ready."
    assert say(timer, "start a pomodoro") == "Pomodoro started. 15 minutes of focus, then a 5-minute break."
    clock.advance(220)
    assert say(timer, "how much time is left") == "11 minutes left on your focus sprint."
    assert say(timer, "pause the timer") == "Paused with 11 minutes and 20 seconds left."
    assert timer.snapshot().status is PAUSED
    assert say(timer, "pause pomodoro") == "It's already paused, with 11 minutes and 20 seconds left."
    assert say(timer, "pomodoro status") == "Paused, with 11 minutes left on your focus sprint."
    assert say(timer, "resume the timer") == "Back to it. 11 minutes and 20 seconds left on your focus sprint."
    clock.advance(620)
    assert say(timer, "how much time left") == "1 minute left on your focus sprint."
    assert say(timer, "skip to break") == "Skipping ahead to your 5-minute break."
    assert timer.snapshot().phase is BREAK
    assert say(timer, "skip the break") == "Break skipped. Ready for the next one when you are."
    assert not timer.is_active()


def test_spoken_start_with_custom_lengths(timer: PomodoroTimer) -> None:
    assert say(timer, "start a 25 minute pomodoro") == "Pomodoro started. 25 minutes of focus, then a 5-minute break."
    assert say(timer, "start a 30 10 pomodoro") == "Pomodoro started. 30 minutes of focus, then a 10-minute break."
    assert say(timer, "take a 7 minute break") == "Break started. 7 minutes to recharge."
    assert state(timer.snapshot()) == (BREAK, RUNNING, 420, 420)


def test_spoken_settings_and_idle_status(timer: PomodoroTimer, clock: Clock, cfg: IppokoConfig) -> None:
    assert say(timer, "set pomodoro work to 25 minutes") == "Done. Pomodoros are now 25 minutes of focus, then a 5-minute break."
    assert say(timer, "set pomodoro break to ten minutes") == "Done. Pomodoros are now 25 minutes of focus, then a 10-minute break."
    assert load_config(cfg.config_file).pomodoro.break_minutes == 10
    timer.start()
    clock.advance(1500)
    timer.tick()
    timer.stop()
    assert say(timer, "pomodoro status") == (
        "No pomodoro running. The next one is 25 minutes of focus, then a 10-minute break. You've done 1 pomodoro today.")


def test_spoken_adjust_and_stop(timer: PomodoroTimer) -> None:
    timer.start()
    assert say(timer, "set the timer to 10 minutes") == "Done. 10 minutes on your focus sprint, starting now."
    assert timer.snapshot().total_sec == 600
    assert say(timer, "stop the timer") == "Pomodoro stopped."
    assert not timer.is_active()


# --- The daemon ---


@pytest.fixture()
def pomodoro_daemon(daemon_env, clock: Clock):  # noqa: ANN201
    """The daemon_env daemon with its Pomodoro on the test clock, wired the way IppokoDaemon.__init__ wires it."""
    d = daemon_env.d
    d.pomodoro = PomodoroTimer(d.config, on_change=d._notify_changed, on_phase_complete=d._on_pomodoro_complete,
                               monotonic=clock.monotonic, wall=clock.wall, today=clock.today)
    d._proactive_queue = queue.Queue()
    return daemon_env


def _hub_calls(d) -> list:  # noqa: ANN001
    return [c for c in d.t3.mock_calls if c[0] != "prewarm_local_hub"]


def test_voice_pomodoro_commands_are_answered_locally(pomodoro_daemon) -> None:
    d = pomodoro_daemon.d
    d._hub_turn = MagicMock()
    say_turn(d, "start a pomodoro")
    assert d.pomodoro.snapshot().status is RUNNING
    d._speak_with_optional_barge_in.assert_called_with(
        "Pomodoro started. 15 minutes of focus, then a 5-minute break.", capture_reply=True)
    say_turn(d, "pause the timer")
    assert d.pomodoro.snapshot().status is PAUSED
    assert not d._hub_turn.called and not _hub_calls(d)
    assert not d.local_brain.mock_calls, "no model call, not even the local one"
    d._on_changed.assert_called()  # the menu bar heard about it


def test_casual_talk_about_breaks_still_goes_to_the_hub(pomodoro_daemon) -> None:
    d = pomodoro_daemon.d
    d._hub_turn = MagicMock(return_value=None)
    say_turn(d, "I need a break from debugging, this is driving me nuts")
    assert d._hub_turn.called and not d.pomodoro.is_active()


def test_finishing_work_chimes_announces_and_notifies_without_opening_the_mic(
    pomodoro_daemon, clock: Clock, monkeypatch: pytest.MonkeyPatch,
) -> None:
    d = pomodoro_daemon.d
    notified: list[tuple[str, str]] = []
    monkeypatch.setattr(daemon_mod, "send_macos_notification", lambda title, message, sound="": notified.append((title, message)))
    d.pomodoro.start()
    clock.advance(900)
    d.pomodoro.tick()
    text, listen_after, chime = d._proactive_queue.get_nowait()
    assert (listen_after, chime) == (False, "pomodoro_work_done")
    assert "1 pomodoro today" in text and "5 minutes" in text
    assert notified == [("Mika — Focus Done", text)]

    d._handle_proactive(text, listen_after=listen_after, chime=chime)
    daemon_mod.play_sound.assert_any_call("pomodoro_work_done", output_device=None, blocking=True)
    d._speak_with_optional_barge_in.assert_called_with(text)
    clock.advance(300)
    d.pomodoro.tick()
    text, listen_after, chime = d._proactive_queue.get_nowait()
    assert (listen_after, chime) == (False, "pomodoro_break_done") and "Break's over" in text
    assert notified[-1] == ("Mika — Break Over", text)


def test_the_two_pomodoro_chimes_are_their_own_sounds() -> None:
    work, rest, fallback = (audio_mod._chime(k) for k in ("pomodoro_work_done", "pomodoro_break_done", "no such chime"))
    alarm = audio_mod._chime("wake_alarm")
    assert len({len(work), len(rest), len(fallback), len(alarm)}) == 4


# --- Check-ins ---


def test_check_ins_hold_during_a_work_sprint_and_resume_on_the_break(checkin_env, cfg: IppokoConfig, clock: Clock) -> None:
    config, memory, t3, _, spoken, hub, _ = checkin_env
    timer = PomodoroTimer(config, monotonic=clock.monotonic, wall=clock.wall, today=clock.today)
    sched = make_scheduler(config, memory, t3, spoken, is_engaged=lambda: hub.engaged, is_in_pomodoro=timer.is_working)
    timer.start()
    sched.tick(at(10))
    assert not spoken
    clock.advance(900)
    timer.tick()  # on the break now
    sched.tick(at(10, 1))
    assert len(spoken) == 1


def test_check_ins_resume_once_the_pomodoro_is_stopped(checkin_env, clock: Clock) -> None:
    config, memory, t3, _, spoken, hub, _ = checkin_env
    timer = PomodoroTimer(config, monotonic=clock.monotonic, wall=clock.wall, today=clock.today)
    sched = make_scheduler(config, memory, t3, spoken, is_engaged=lambda: hub.engaged, is_in_pomodoro=timer.is_working)
    timer.start()
    timer.pause()
    sched.tick(at(10))
    assert len(spoken) == 1, "a paused sprint is not a sprint"


# --- The menu bar app ---


@pytest.fixture()
def host_env(cfg: IppokoConfig, clock: Clock):  # noqa: ANN201
    d = make_daemon(cfg)
    d.registry.load_usage.return_value = MagicMock(local_turns=0, low_turns=0, high_turns=0)
    host = make_host(cfg, d)
    d._on_changed = host._push_state
    d.pomodoro = PomodoroTimer(cfg, on_change=d._notify_changed, monotonic=clock.monotonic, wall=clock.wall, today=clock.today)
    return host, d


def _last_pomodoro(host) -> dict:  # noqa: ANN001
    payload = host.bridge.send.call_args.args[0]
    assert payload["type"] == "state"
    return payload["pomodoro"]


def test_the_app_state_carries_the_pomodoro(host_env, clock: Clock) -> None:
    host, d = host_env
    host._push_state()
    assert _last_pomodoro(host) == d.pomodoro.snapshot().to_dict()
    host._on_message({"type": "pomodoro_start"})
    assert _last_pomodoro(host) == {"phase": "work", "status": "running", "work_minutes": 15, "break_minutes": 5,
                                    "total_sec": 900, "remaining_sec": 900, "ends_at": clock.wall() + 900, "completed": 0}


def test_the_app_controls_the_pomodoro(host_env, clock: Clock, cfg: IppokoConfig) -> None:
    host, d = host_env
    host._on_message({"type": "pomodoro_start", "phase": "break", "minutes": 3})
    assert _last_pomodoro(host)["phase"] == "break" and _last_pomodoro(host)["total_sec"] == 180
    host._on_message({"type": "pomodoro_start", "work_minutes": 30, "break_minutes": "10"})
    assert (_last_pomodoro(host)["total_sec"], _last_pomodoro(host)["break_minutes"]) == (1800, 10)
    clock.advance(60)
    host._on_message({"type": "pomodoro_pause"})
    assert (_last_pomodoro(host)["status"], _last_pomodoro(host)["remaining_sec"]) == ("paused", 1740)
    host._on_message({"type": "pomodoro_resume"})
    assert _last_pomodoro(host)["status"] == "running"
    host._on_message({"type": "pomodoro_set", "minutes": 7})
    assert _last_pomodoro(host)["total_sec"] == 420
    host._on_message({"type": "pomodoro_skip"})
    assert _last_pomodoro(host)["phase"] == "break"
    host._on_message({"type": "pomodoro_stop"})
    assert _last_pomodoro(host)["status"] == "idle"
    host._on_message({"type": "pomodoro_set", "work_minutes": 45, "break_minutes": 15})
    assert (_last_pomodoro(host)["work_minutes"], _last_pomodoro(host)["break_minutes"]) == (45, 15)
    saved = load_config(cfg.config_file).pomodoro
    assert (saved.work_minutes, saved.break_minutes) == (45, 15)


def test_the_app_sending_nonsense_minutes_falls_back_to_the_defaults(host_env) -> None:
    host, _ = host_env
    host._on_message({"type": "pomodoro_start", "minutes": "soon", "work_minutes": None, "break_minutes": True})
    assert (_last_pomodoro(host)["total_sec"], _last_pomodoro(host)["break_minutes"]) == (900, 5)

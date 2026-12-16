"""The Pomodoro timer: its state machine, voice commands, the daemon's handling of both, check-ins and the menu bar."""

from __future__ import annotations

import json
import queue
import threading
import time
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import ippoko.daemon as daemon_mod
from helpers import at, make_daemon, make_host, make_scheduler, say_turn
from ippoko.config import IppokoConfig, load_config
from ippoko.local_llm import CLASSIFIER_SLOT
from ippoko.pomodoro import (
    POMODORO_PROMPT,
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


class PomodoroModel:
    """Stands in for the local 4B model's `chat`: one canned answer, and every request it was sent."""

    def __init__(self, answer: str | None) -> None:
        self.answer = answer
        self.requests: list[tuple[list[dict[str, str]], dict[str, object]]] = []

    def chat(self, messages: list[dict[str, str]], **kw: object) -> str | None:
        self.requests.append((messages, kw))
        return self.answer


def model_says(action: str, **fields: object) -> str:
    return json.dumps({"action": action, "phase": "work", "minutes": None, "work_minutes": None, "break_minutes": None} | fields)


def parsed(answer: str | None, heard: str = "whatever", *, active: bool = False) -> PomodoroCommand | None:
    return parse_pomodoro_command(heard, assistant_name="Mika", active=active, brain=PomodoroModel(answer))


def fields(got: PomodoroCommand | None) -> tuple | None:
    return None if got is None else (got.action, got.phase, got.minutes, got.work_minutes, got.break_minutes)


@pytest.mark.parametrize(("answer", "expected"), [
    (model_says("start"), cmd(START)),
    (model_says("start", minutes=25), cmd(START, minutes=25)),
    (model_says("start", work_minutes=45), cmd(START, minutes=45)),  # a one-off length, the defaults stay
    (model_says("start", work_minutes=25, break_minutes=5), cmd(START, work_minutes=25, break_minutes=5)),
    (model_says("start", phase="break"), cmd(START, phase=BREAK)),
    (model_says("start", phase="break", minutes=5), cmd(START, phase=BREAK, minutes=5)),
    (model_says("start", phase="break", break_minutes=10), cmd(START, phase=BREAK, minutes=10)),
    (model_says("start", phase="lunch"), cmd(START)),
    (model_says("set_defaults", work_minutes=50, break_minutes=10), cmd(PomodoroAction.SET_DEFAULTS, work_minutes=50, break_minutes=10)),
    (model_says("set_defaults", break_minutes=10), cmd(PomodoroAction.SET_DEFAULTS, break_minutes=10)),
    (model_says("adjust", minutes=15), cmd(PomodoroAction.ADJUST, minutes=15)),
    (model_says("adjust", work_minutes=20), cmd(PomodoroAction.ADJUST, minutes=20)),
    (model_says("pause"), cmd(PomodoroAction.PAUSE)),
    (model_says("resume"), cmd(PomodoroAction.RESUME)),
    (model_says("stop"), cmd(PomodoroAction.STOP)),
    (model_says("skip"), cmd(PomodoroAction.SKIP)),
    (model_says(" STATUS "), cmd(PomodoroAction.STATUS)),
    (model_says("start", minutes=90), cmd(START, minutes=60)),  # the timer's longest
    (model_says("start", minutes="20"), cmd(START, minutes=20)),
    (model_says("start", minutes=0), cmd(START)),
    (model_says("start", minutes=True), cmd(START)),
    (model_says("start", minutes="soon"), cmd(START)),
    ("```json\n" + model_says("pause") + "\n```", cmd(PomodoroAction.PAUSE)),
])
def test_the_models_json_becomes_a_command(answer: str, expected: PomodoroCommand) -> None:
    assert fields(parsed(answer)) == fields(expected)


@pytest.mark.parametrize("answer", [
    model_says("none"),
    model_says("snooze"),
    model_says("adjust"),
    model_says("set_defaults"),
    model_says("set_defaults", minutes=25),
    '{"phase": "work"}',
    '["start"]',
    "start",
    '{"action": "start"',
    "",
    None,
])
def test_anything_but_a_whole_command_is_none(answer: str | None) -> None:
    assert parsed(answer) is None


def test_the_model_gets_the_timer_state_and_the_words() -> None:
    model = PomodoroModel(model_says("status"))
    got = parse_pomodoro_command("  how much time is left  ", active=True, brain=model)
    assert got is not None and got.heard == "how much time is left"
    ((messages, kw),) = model.requests
    assert messages == [
        {"role": "system", "content": POMODORO_PROMPT},
        {"role": "user", "content": "active=true\nUser: how much time is left"},
    ]
    assert kw == dict(max_tokens=64, temperature=0.0, json_object=True, cache_key=POMODORO_PROMPT, slot=CLASSIFIER_SLOT)


def test_no_model_or_no_words_is_no_command() -> None:
    model = PomodoroModel(model_says("start"))
    assert parse_pomodoro_command("start a pomodoro") is None
    assert parse_pomodoro_command("   ", brain=model) is None
    assert model.requests == []


def say(timer: PomodoroTimer, heard: str, action: str, **answer: object) -> str:
    """Execute what the model read in `heard` (`action` and the rest of its JSON answer)."""
    command = parse_pomodoro_command(heard, active=timer.is_active(), brain=PomodoroModel(model_says(action, **answer)))
    assert command is not None, heard
    return execute_pomodoro_command(command, timer)


def test_spoken_replies_follow_the_timer(timer: PomodoroTimer, clock: Clock) -> None:
    assert say(timer, "pause the pomodoro", "pause") == "There's no pomodoro running. Say start a pomodoro whenever you're ready."
    assert say(timer, "start a pomodoro", "start") == "Pomodoro started. 15 minutes of focus, then a 5-minute break."
    clock.advance(220)
    assert say(timer, "how much time is left", "status") == "11 minutes left on your focus sprint."
    assert say(timer, "pause the timer", "pause") == "Paused with 11 minutes and 20 seconds left."
    assert timer.snapshot().status is PAUSED
    assert say(timer, "pause pomodoro", "pause") == "It's already paused, with 11 minutes and 20 seconds left."
    assert say(timer, "pomodoro status", "status") == "Paused, with 11 minutes left on your focus sprint."
    assert say(timer, "resume the timer", "resume") == "Back to it. 11 minutes and 20 seconds left on your focus sprint."
    clock.advance(620)
    assert say(timer, "how much time left", "status") == "1 minute left on your focus sprint."
    assert say(timer, "skip to break", "skip") == "Skipping ahead to your 5-minute break."
    assert timer.snapshot().phase is BREAK
    assert say(timer, "skip the break", "skip") == "Break skipped. Ready for the next one when you are."
    assert not timer.is_active()


def test_spoken_start_with_custom_lengths(timer: PomodoroTimer) -> None:
    assert say(timer, "start a 25 minute pomodoro", "start", minutes=25) == "Pomodoro started. 25 minutes of focus, then a 5-minute break."
    assert say(timer, "start a 30 10 pomodoro", "start", work_minutes=30, break_minutes=10) == "Pomodoro started. 30 minutes of focus, then a 10-minute break."
    assert say(timer, "take a 7 minute break", "start", phase="break", minutes=7) == "Break started. 7 minutes to recharge."
    assert state(timer.snapshot()) == (BREAK, RUNNING, 420, 420)


def test_spoken_settings_and_idle_status(timer: PomodoroTimer, clock: Clock, cfg: IppokoConfig) -> None:
    assert say(timer, "set pomodoro work to 25 minutes", "set_defaults", work_minutes=25) == "Done. Pomodoros are now 25 minutes of focus, then a 5-minute break."
    assert say(timer, "set pomodoro break to ten minutes", "set_defaults", break_minutes=10) == "Done. Pomodoros are now 25 minutes of focus, then a 10-minute break."
    assert load_config(cfg.config_file).pomodoro.break_minutes == 10
    timer.start()
    clock.advance(1500)
    timer.tick()
    timer.stop()
    assert say(timer, "pomodoro status", "status") == (
        "No pomodoro running. The next one is 25 minutes of focus, then a 10-minute break. You've done 1 pomodoro today.")


def test_spoken_adjust_and_stop(timer: PomodoroTimer) -> None:
    timer.start()
    assert say(timer, "set the timer to 10 minutes", "adjust", minutes=10) == "Done. 10 minutes on your focus sprint, starting now."
    assert timer.snapshot().total_sec == 600
    assert say(timer, "stop the timer", "stop") == "Pomodoro stopped."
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
    return [c for c in d.t3.mock_calls if c[0] not in ("prewarm_local_hub", "prepare_mac_control")]


def test_voice_pomodoro_commands_are_answered_locally(pomodoro_daemon) -> None:
    d = pomodoro_daemon.d
    d._hub_turn = MagicMock()
    d.local_brain.classify_turn_control.return_value = "pomodoro"
    d.local_brain.chat.return_value = model_says("start")
    say_turn(d, "start a pomodoro")
    assert d.pomodoro.snapshot().status is RUNNING
    d._speak_with_optional_barge_in.assert_called_with(
        "Pomodoro started. 15 minutes of focus, then a 5-minute break.", capture_reply=True)
    d.local_brain.chat.return_value = model_says("pause")
    say_turn(d, "pause the timer")
    assert d.pomodoro.snapshot().status is PAUSED
    assert d.local_brain.chat.call_args.args[0][1]["content"] == "active=true\nUser: pause the timer"
    assert not d._hub_turn.called and not _hub_calls(d)
    d._on_changed.assert_called()  # the menu bar heard about it


def test_casual_talk_about_breaks_still_goes_to_the_hub(pomodoro_daemon) -> None:
    d = pomodoro_daemon.d
    d._hub_turn = MagicMock(return_value=None)
    say_turn(d, "I need a break from debugging, this is driving me nuts")
    assert d._hub_turn.called and not d.pomodoro.is_active()
    d.local_brain.chat.assert_not_called()


def test_a_pomodoro_verdict_the_parser_rejects_goes_to_the_hub(pomodoro_daemon) -> None:
    d = pomodoro_daemon.d
    d._hub_turn = MagicMock(return_value=None)
    d.local_brain.classify_turn_control.return_value = "pomodoro"
    d.local_brain.chat.return_value = model_says("none")
    say_turn(d, "tell me about the pomodoro technique")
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

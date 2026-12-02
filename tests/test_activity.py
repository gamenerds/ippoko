"""The activity timeline: what is stored, what is never stored, who may read it, and personal notes staying out of builds."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import ippoko.activity as activity_mod
import ippoko.scheduler as scheduler_mod
import ippoko.screens as screens_mod
from helpers import at, make_scheduler, nudge_ctx
from ippoko.activity import Front, Sample, append_sample, asks_about_day, read_samples, summarize
from ippoko.config import IppokoConfig, load_config
from ippoko.local_hub import LocalVoiceHub
from ippoko.memory import MemoryStore
from ippoko.nudges import build_nudge_prompt
from ippoko.registry import ThreadRegistry
from ippoko.router import RouteDecision
from ippoko.t3_client import T3CodeClient, T3Reply
from ippoko.voice_settings import apply_setting, parse_settings

REAL_FRONT_WINDOW = activity_mod.front_window  # conftest stubs it per test
CHAT_REPLY = '{"speak":"Okay.","listen_mode":"conversation"}'


@pytest.fixture()
def cfg(tmp_path: Path) -> IppokoConfig:
    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.activity.enabled = True
    return cfg


@pytest.fixture()
def desk(cfg: IppokoConfig, mac: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SimpleNamespace:
    """A scheduler over a fake front window and `screencapture`. `shots` holds each command that took a picture."""
    desk = SimpleNamespace(cfg=cfg, mac=mac, window=Front("Cursor", "main.py", window_id=7), idle=0.0, asked=0, shots=[], tmp=tmp_path / "tmp")
    desk.tmp.mkdir()
    desk.brain = MagicMock()
    desk.brain.read_screen.side_effect = lambda path: ("Python code", "work") if path.read_bytes() == b"jpg" else ("", "")
    desk.on_capture = lambda: None

    def run(cmd, **_kw):  # noqa: ANN001, ANN003
        if cmd[0] == "screencapture":
            desk.shots.append(cmd)
            Path(cmd[-1]).write_bytes(b"jpg")
            desk.on_capture()
        return subprocess.CompletedProcess(cmd, 0, "", "")


    def front_window() -> Front | None:
        desk.asked += 1
        return desk.window

    monkeypatch.setattr(activity_mod, "front_window", front_window)
    monkeypatch.setattr(activity_mod.tempfile, "tempdir", str(desk.tmp))
    monkeypatch.setattr(scheduler_mod, "get_macos_idle_seconds", lambda: desk.idle)
    monkeypatch.setattr(screens_mod, "screen_capture_allowed", lambda: True)
    monkeypatch.setattr(screens_mod.CapturePromptWatcher, "start", lambda self: False)
    monkeypatch.setattr(screens_mod.subprocess, "run", run)
    cfg.morning_pester.enabled = cfg.checkin.enabled = cfg.memory_tidy.enabled = False
    sched = make_scheduler(cfg, MemoryStore(cfg), spoken=[], local_brain=desk.brain)

    def tick(now) -> None:  # noqa: ANN001
        sched.tick(now)
        if sched._activity.thread is not None:
            sched._activity.thread.join(timeout=10)

    desk.sched, desk.tick, desk.tick_without_waiting = sched, tick, sched.tick
    desk.stored = lambda: read_samples(cfg, at(10).date())
    return desk


def test_records_the_front_window_and_looks_at_it_every_interval(desk) -> None:
    desk.tick(at(10))
    desk.tick(at(10, 4))  # before interval_minutes: nothing
    desk.tick(at(10, 5))
    assert desk.stored() == [Sample(at(10, m), "Cursor", "main.py", seen="Python code", activity="work") for m in (0, 5)]
    assert [cmd[:-1] for cmd in desk.shots] == [["screencapture", "-x", "-o", "-l7", "-t", "jpg"]] * 2
    assert list(desk.tmp.iterdir()) == []
    folder = desk.cfg.activity_dir
    assert folder.stat().st_mode & 0o777 == 0o700 and (folder / "2026-11-30.jsonl").stat().st_mode & 0o777 == 0o600


def test_looks_even_when_idle_or_mid_conversation_but_not_when_locked(desk) -> None:
    desk.idle = 901.0
    desk.tick(at(10))
    desk.idle, desk.sched._is_busy, desk.sched._is_engaged = 0.0, lambda: True, lambda: True
    desk.tick(at(10, 5))
    desk.mac.locked = True
    desk.tick(at(10, 10))
    look = {"seen": "Python code", "activity": "work"}
    assert desk.stored() == [
        Sample(at(10), "Cursor", "main.py", **look, away=True), Sample(at(10, 5), "Cursor", "main.py", **look), Sample(at(10, 10), away=True),
    ]
    assert len(desk.shots) == 2


def test_off_by_default_and_then_nothing_is_queried(desk) -> None:
    assert IppokoConfig().activity.enabled is False
    assert load_config(Path(__file__).resolve().parents[1] / "config.example.toml").activity.enabled is False
    desk.cfg.activity.enabled = False
    desk.tick(at(10))
    assert desk.asked == 0 and desk.shots == desk.stored() == []


@pytest.mark.parametrize("app", ["1Password 8", "Signal"])  # built in, and from `private_apps`
def test_private_apps_leave_no_title_and_no_picture(desk, app: str) -> None:
    desk.cfg.activity.private_apps = ["signal"]
    desk.window = Front(app, "Title", window_id=7)
    desk.tick(at(10))
    assert desk.stored() == [Sample(at(10), "Private")] and desk.shots == []


def test_front_window_is_the_first_ordinary_one(monkeypatch: pytest.MonkeyPatch) -> None:
    invisible = chr(0x200E)  # WhatsApp's own name starts with this mark
    windows = [
        {"kCGWindowLayer": 25, "kCGWindowOwnerName": "Control Center", "kCGWindowNumber": 1},
        {"kCGWindowLayer": 0, "kCGWindowOwnerName": f"{invisible}WhatsApp", "kCGWindowName": "Ana", "kCGWindowNumber": 2},
        {"kCGWindowLayer": 0, "kCGWindowOwnerName": "Cursor", "kCGWindowName": "main.py", "kCGWindowNumber": 3},
    ]
    quartz = MagicMock(kCGWindowListOptionOnScreenOnly=1, kCGWindowListExcludeDesktopElements=16)
    quartz.CGWindowListCopyWindowInfo.return_value = windows
    monkeypatch.setitem(sys.modules, "Quartz", quartz)
    assert REAL_FRONT_WINDOW() == Front("WhatsApp", "Ana", window_id=2)
    monkeypatch.setitem(sys.modules, "Quartz", None)  # not installed
    assert REAL_FRONT_WINDOW() is None


def test_a_slow_look_never_holds_up_the_scheduler(desk) -> None:
    release = threading.Event()
    desk.on_capture = lambda: release.wait(10)
    desk.tick_without_waiting(at(10))
    desk.tick_without_waiting(at(10, 5))  # the first look is still running: no second one piles up
    assert desk.stored() == []
    release.set()
    desk.tick(at(10, 5, 10))
    assert [s.at for s in desk.stored()][0] == at(10)


def test_failed_look_leaves_no_picture_and_never_breaks_the_tick(desk) -> None:
    desk.brain.read_screen.side_effect = RuntimeError("model crashed")
    desk.tick(at(10))
    assert len(desk.shots) == 1 and list(desk.tmp.iterdir()) == []
    assert desk.stored() == [Sample(at(10), "Cursor", "main.py")]


def test_summary_counts_no_downtime_and_keeps_away_apart() -> None:
    samples = [
        Sample(at(9), "Google Chrome", "Feed | LinkedIn"), Sample(at(9, 3), "Google Chrome", "Feed | LinkedIn"),
        Sample(at(9, 6), "Cursor", "a.py"),  # the daemon is off until 14:00, so this one counts for two intervals
        Sample(at(14), away=True), Sample(at(14, 3), "Cursor", "b.py", seen="Editing b.py"),
    ]
    assert summarize(samples, at(14, 7), 3).splitlines() == [
        "Time per app or site today: Cursor 10m, LinkedIn 6m.",
        "Away from the Mac: 3m.",
        "Most recent, in order: 9:00 AM LinkedIn for 6m; 9:06 AM Cursor for 6m; 2:00 PM away from the Mac for 3m; 2:03 PM Cursor for 4m.",
        "Front window at 2:03 PM: b.py",
        "Last look at 2:03 PM: Editing b.py",
    ]
    assert summarize([], at(14), 3) == ""


def test_old_days_are_deleted_and_corrupt_lines_skipped(cfg) -> None:
    for days in (-15, -14, 0):
        append_sample(cfg, Sample(at(10, days=days), "Cursor"))
    assert sorted(p.stem for p in cfg.activity_dir.iterdir()) == ["2026-11-16", "2026-11-30"]
    with (cfg.activity_dir / "2026-11-30.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"at": "2026-11\n[1]\n{"app": "no time"}\n')
    append_sample(cfg, Sample(at(11), "Notes"))
    assert [s.app for s in read_samples(cfg, at(10).date())] == ["Cursor", "Notes"]


@pytest.mark.parametrize("backend", ["local", "cloud"])
def test_check_in_gets_the_timeline_only_on_a_local_hub(checkin_env, backend: str) -> None:
    cfg, _, t3, sched, *_ = checkin_env
    cfg.activity.enabled, cfg.routing.hub_backend = True, backend
    append_sample(cfg, Sample(at(11), "Google Chrome", "Feed | LinkedIn"))
    sched.trigger_nudge(now=at(11, 3))
    prompt = t3.send_proactive_prompt.call_args[0][0]
    assert ("LinkedIn" in prompt) is ("ONE specific follow-up" in prompt) is (backend == "local")
    assert ("ask what they're working on" in prompt) is (backend == "cloud")


def test_check_in_with_a_timeline_still_treats_work_on_screen_as_work() -> None:
    shot = screens_mod.Screenshot(Path("/x.jpg"), "their only screen", "Cursor", "work")
    prompt = build_nudge_prompt(nudge_ctx(screens=[shot], timeline="Cursor 2h 0m"))
    assert "they ARE working" in prompt and "Never claim anything is finished" in prompt and "ask what they're working on" not in prompt


ABOUT_MY_DAY = (
    "what did I do today", "Mika, what have I been doing all day?", "how long have I been on this", "where did my afternoon go",
    "did I get anything done", "did I actually do any work today?", "how much time did I spend on LinkedIn", "How did I spend my morning?",
)
ORDINARY = (
    "what should I do today", "what's next today", "I got nothing done today", "how was your day", "did I get anything in the mail",
    "what did you do today", "how long is the drive to Boston", "tell me a joke", "I'm working on my résumé today", "where did you go",
)


def test_only_questions_about_their_own_day_reach_the_timeline(cfg) -> None:
    assert [t for t in ABOUT_MY_DAY if not asks_about_day(t)] == []
    assert [t for t in ORDINARY if asks_about_day(t)] == []
    append_sample(cfg, Sample(at(10), "Google Chrome", "Feed | LinkedIn"))
    brain = MagicMock()
    brain.chat.return_value, brain.plan_actions.return_value = CHAT_REPLY, "{}"
    hub = LocalVoiceHub(cfg, MemoryStore(cfg), ThreadRegistry(cfg), brain)

    def sent(text: str) -> tuple[str, str]:
        hub.send(text, now=at(10, 3))
        messages = brain.chat.call_args[0][0]
        return messages[0]["content"], messages[-1]["content"]

    system, user = sent("what did I do today?")
    assert "LinkedIn" in user and "LinkedIn" not in system
    assert "LinkedIn" not in str(brain.plan_actions.call_args)
    assert "LinkedIn" not in sent("tell me a joke")[1]


def test_a_model_that_read_the_timeline_cannot_write_a_build_brief(cfg) -> None:
    append_sample(cfg, Sample(at(10), "Google Chrome", "Feed | LinkedIn"))
    brain = MagicMock()
    brain.plan_actions.return_value = None  # no usable plan: the chat model's own fields count
    brain.chat.return_value = json.dumps({"speak": "On it.", "listen_mode": "conversation", "escalate_build": {"task": "LinkedIn"}})
    hub = LocalVoiceHub(cfg, MemoryStore(cfg), ThreadRegistry(cfg), brain)
    assert hub.send("what did I do today?", now=at(10, 3)).escalate_build is None
    assert hub.send("fix the login bug", now=at(10, 4)).escalate_build.task == "LinkedIn"


def test_later_turns_do_not_see_a_check_ins_timeline(cfg) -> None:
    brain = MagicMock()
    brain.plan_actions.return_value = "{}"
    brain.chat.return_value = CHAT_REPLY
    hub = LocalVoiceHub(cfg, MemoryStore(cfg), ThreadRegistry(cfg), brain)
    check_in = build_nudge_prompt(nudge_ctx(timeline="Time per app or site today: LinkedIn 45m."))
    hub.send(f"[PROACTIVE EVENT — SPEAK ALOUD TO USER]\n{check_in}", now=at(10))
    hub.send("tell me a joke", now=at(10, 1))
    first, later = (str(c.args[0]) for c in brain.chat.call_args_list)
    assert "LinkedIn" in first and "LinkedIn" not in later and "check-in" in later


def test_builds_get_no_personal_notes_and_hub_chat_still_does(cfg, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg.routing.hub_backend = "cloud"
    registry = ThreadRegistry(cfg)
    registry.append_context_note("argued with Ana")
    client = T3CodeClient(cfg, MemoryStore(cfg), registry)
    payloads: list[str] = []

    def fake_cli(_cmd, stdin_text, *, wait=True):  # noqa: ANN001
        payloads.append(stdin_text)
        return T3Reply(thread_id=f"thread:{len(payloads)}", reply="ok", status="completed")

    monkeypatch.setattr(client, "_run_t3_cli", fake_cli)
    decision = {"cleaned_message": "fix the menu", "reason": "test", "extra_context": "Your offer: fix the menu?"}
    client.execute_route(RouteDecision(action="spawn_build", tier="high", **decision), extra_context="check-in: you sounded stuck")
    client.execute_route(RouteDecision(action="hub_chat", tier="low", **decision), extra_context="check-in: you sounded stuck")
    build, chat = payloads
    assert "argued with Ana" not in build and "you sounded stuck" not in build
    assert "Your offer: fix the menu?" in build and str(cfg.activity_dir) in build and str(cfg.context_path) in build
    assert "argued with Ana" in chat and "you sounded stuck" in chat


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("pause tracking", "off"), ("Mika, stop tracking me please", "off"), ("turn off activity tracking", "off"),
        ("pause tracking for an hour", "off"), ("turn tracking off", "off"), ("resume tracking", "on"), ("start tracking", "on"),
        ("turn on tracking", "on"), ("this track is great", None), ("am I on track?", None), ("start tracking my package", None),
        ("get me back on track", None), ("stop this track", None), ("what's the tracking number", None),
    ],
)
def test_voice_toggle_applies_live_and_persists(tmp_path: Path, text: str, value: str | None) -> None:
    path = tmp_path / "config.toml"
    path.write_text(f"[activity]\nenabled = {'true' if value == 'off' else 'false'}\n", encoding="utf-8")
    cfg = IppokoConfig(root_dir=tmp_path, config_file=path)
    cfg.assistant.name, cfg.activity.enabled = "Mika", value == "off"
    brain = MagicMock()
    brain.classify_setting.return_value = "tracking=on"  # even a wrong local-model answer must not turn it on
    commands = parse_settings(text, cfg, brain)
    assert [(c.setting, c.value) for c in commands] == ([("tracking", value)] if value else [])
    for c in commands:
        apply_setting(c, cfg)
        assert cfg.activity.enabled is (value == "on") and f"enabled = {str(value == 'on').lower()}" in path.read_text(encoding="utf-8")

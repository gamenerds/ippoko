from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import MagicMock

import numpy as np
import pytest

import ippoko.activity as activity_mod
import ippoko.config as config_mod
import ippoko.daemon as daemon_mod
import ippoko.scheduler as scheduler_mod
import ippoko.screens as screens_mod
from helpers import DAY, GOALS, make_daemon, make_scheduler
from ippoko.config import IppokoConfig, load_config, on_setting_change, update_toml_value
from ippoko.daemon import IppokoDaemon
from ippoko.memory import MemoryStore
from ippoko.scheduler import ProactiveScheduler
from ippoko.t3_client import T3Reply
from ippoko.updater import APP_HOME_ENV

_REAL_CONFIG = (load_config(None).root_dir / "config.toml").resolve()


@pytest.fixture(autouse=True)
def _no_real_app_home(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> None:
    """Updates install under a throwaway app home, never the user's ~/Library/Application Support/Ippoko."""
    monkeypatch.setenv(APP_HOME_ENV, str(tmp_path_factory.getbasetemp() / "app home"))


@pytest.fixture(autouse=True)
def _no_real_screenshots(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests never capture the real screens or read real windows; tests that need them patch these themselves."""
    monkeypatch.setattr(screens_mod, "capture_screens", lambda *a, **k: [])
    monkeypatch.setattr(activity_mod, "front_window", lambda: None)


def _disturbs_user(cmd: object) -> bool:
    """
    A command that would make noise, change the volume, tell a music player something, move the mouse, show a notification or
    take a screenshot (speech to a file is fine).
    """
    if not isinstance(cmd, (list, tuple)) or not cmd:
        return False
    exe, args = os.path.basename(str(cmd[0])), [str(a) for a in cmd[1:]]
    if exe in ("afplay", "screencapture") or "ippoko.pointer" in args:
        return True
    if exe == "say":
        return "-o" not in args and not any(a.startswith("--output-file") for a in args)
    if exe == "osascript":
        return any(s in a for a in args for s in ("set volume", "say ", "display notification", " to play", " to pause", " to next ", " to previous "))
    return False


class _SilentPopen(subprocess.Popen):
    def __init__(self, args, *a, **k):  # noqa: ANN001, ANN002, ANN003
        super().__init__(["true"] if _disturbs_user(args) else args, *a, **k)


class _SilentStream:
    def __init__(self, *a, **k) -> None:  # noqa: ANN002, ANN003
        pass

    def __enter__(self) -> _SilentStream:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def start(self) -> None: ...
    def stop(self) -> None: ...
    def close(self) -> None: ...
    def write(self, *a: object) -> None: ...


@pytest.fixture(autouse=True)
def _no_real_sound_or_notifications(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    No test may play sound, change the system volume or show a notification, even when the code under test is
    broken. On 2026-11-30 a mutation run broke the fakes in some tests and the real alarm spoke and raised the
    volume. On 2026-12-03 another one showed the user a test's reminder about 15 times.
    """
    monkeypatch.setattr(subprocess, "Popen", _SilentPopen)  # also covers subprocess.run / call / check_output
    try:
        import sounddevice as sd
    except Exception:
        return
    monkeypatch.setattr(sd, "play", lambda *a, **k: None)
    monkeypatch.setattr(sd, "wait", lambda *a, **k: None)
    monkeypatch.setattr(sd, "OutputStream", _SilentStream)


@pytest.fixture(autouse=True)
def _never_write_the_real_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests write settings to a temp config.toml only; the user's real one is off limits."""

    def guarded(path, section, key, value):  # noqa: ANN001
        if path is not None and path.resolve() == _REAL_CONFIG:
            raise AssertionError(f"a test tried to write {section}.{key} to the real config.toml")
        update_toml_value(path, section, key, value)

    monkeypatch.setattr(config_mod, "update_toml_value", guarded)


@pytest.fixture()
def mac(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """The macOS facts the scheduler reads, as settable fields; notifications go nowhere."""
    state = SimpleNamespace(front="Google Chrome", locked=False)
    monkeypatch.setattr(scheduler_mod, "send_macos_notification", lambda *a, **k: None)
    monkeypatch.setattr(scheduler_mod, "frontmost_app", lambda: state.front)
    monkeypatch.setattr(scheduler_mod, "screen_is_locked", lambda: state.locked)
    return state


class MorningEnv(NamedTuple):
    cfg: IppokoConfig
    memory: MemoryStore
    path: Path


@pytest.fixture()
def morning_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MorningEnv:
    """A config.toml with the morning alarm on from 6:30 to 11:30, every 5 minutes, all under a temp home."""
    monkeypatch.setenv("IPPOKO_HOME", str(tmp_path))  # load_config creates data/ and models/ under the home
    path = tmp_path / "config.toml"
    path.write_text(
        "[morning_pester]\nenabled = true\nstart_hour = 6\nstart_minute = 30\nend_hour = 11\nend_minute = 30\n"
        "interval_minutes = 5\n",
        encoding="utf-8",
    )
    cfg = load_config(str(path))
    assert cfg.root_dir == tmp_path.resolve() and cfg.config_file == path
    return MorningEnv(cfg, MemoryStore(cfg), path)


class DaemonEnv(NamedTuple):
    d: IppokoDaemon
    cfg: IppokoConfig
    memory: MemoryStore
    spoken: list[tuple[str, bool, str | None]]
    mac: SimpleNamespace


@pytest.fixture()
def daemon_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mac: SimpleNamespace) -> DaemonEnv:
    """
    A daemon in always_on mode with a real scheduler and memory and a mocked hub, during work hours. Every reply
    returns barge-in "speech", like someone in the room talking over the sign-off.
    """
    cfg = IppokoConfig(root_dir=tmp_path, config_file=tmp_path / "config.toml")
    cfg.config_file.write_text('[conversation]\nmode = "always_on"\n', encoding="utf-8")
    cfg.assistant.name, cfg.conversation.mode, cfg.morning_pester.enabled = "Mika", "always_on", False
    cfg.nudges.work_start, cfg.nudges.work_end = "00:00", "23:59"
    memory = MemoryStore(cfg)
    cfg.goals_path.write_text("# My Goals\n\n## Today's Top Priorities\n- [ ] Edit my résumé\n", encoding="utf-8")
    cfg.schedule_path.write_text(json.dumps({"date": "", "blocks": []}), encoding="utf-8")
    monkeypatch.setattr(daemon_mod, "play_sound", MagicMock())
    t3 = MagicMock()
    t3.send_proactive_prompt.return_value = T3Reply(thread_id="hub", reply="What are you on right now?", status="completed")
    spoken: list[tuple[str, bool, str | None]] = []
    d = make_daemon(cfg, memory=memory, _on_changed=MagicMock())  # _on_changed: the UI push
    d.scheduler = make_scheduler(cfg, memory, t3, spoken, is_engaged=lambda: d._in_session or d._muted)
    d.local_brain.judge_standby_request.return_value = None  # the local model gives no signal unless a test says so
    on_setting_change(cfg, d._on_setting_changed)
    d._speak_with_optional_barge_in = MagicMock(return_value=np.ones(1600, dtype=np.float32))
    return DaemonEnv(d, cfg, memory, spoken, mac)


class CheckinEnv(NamedTuple):
    cfg: IppokoConfig
    memory: MemoryStore
    t3: MagicMock
    sched: ProactiveScheduler
    spoken: list[tuple[str, bool, str | None]]
    hub: SimpleNamespace
    mac: SimpleNamespace


@pytest.fixture()
def checkin_env(tmp_path: Path, mac: SimpleNamespace) -> CheckinEnv:
    """
    Daytime check-ins on DAY with the user up and the morning alarm off. The hub's reply counts its calls
    ("LLM nudge 2"); set `hub.activity` for its screenshot verdict and `hub.engaged` for "in a conversation".
    """
    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.morning_pester.enabled = False  # keep tick() from pestering; awake gating is tested separately
    memory = MemoryStore(cfg)
    cfg.goals_path.write_text(GOALS, encoding="utf-8")
    cfg.schedule_path.write_text(json.dumps({"date": "", "blocks": []}), encoding="utf-8")
    with memory.edit_state() as st:
        st.awake_confirmed_date = DAY.date().isoformat()
    hub = SimpleNamespace(activity="", engaged=False)
    t3 = MagicMock()
    t3.send_proactive_prompt.side_effect = lambda prompt: T3Reply(
        thread_id="hub", reply=f"LLM nudge {t3.send_proactive_prompt.call_count}", status="completed",
        screen_activity=hub.activity,
    )
    spoken: list[tuple[str, bool, str | None]] = []
    sched = make_scheduler(cfg, memory, t3, spoken, is_engaged=lambda: hub.engaged)
    return CheckinEnv(cfg, memory, t3, sched, spoken, hub, mac)

"""Wake-up alarm loudness: only unanswered pesters get louder, and the user's volume always comes back."""

from __future__ import annotations

import threading
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import ippoko.daemon as daemon_mod
import ippoko.scheduler as scheduler_mod
from helpers import DAY, at, make_daemon, make_scheduler
from ippoko.config import IppokoConfig
from ippoko.memory import MemoryStore
from ippoko.scheduler import restore_wake_volume, wake_volume_level


class FakeMac:
    """System output volume as macOS would report it."""

    def __init__(self, volume: int = 20, muted: bool = False) -> None:
        self.volume, self.muted, self.sets = volume, muted, []

    def set(self, v: int) -> None:
        self.volume, self.muted = v, False
        self.sets.append(v)

    def unmute(self) -> None:
        self.muted = False


@pytest.fixture()
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    cfg = IppokoConfig(root_dir=tmp_path)
    mp = cfg.morning_pester
    mp.min_volume, mp.max_volume, mp.escalate_volume, mp.interval_minutes, mp.use_llm = 40, 80, True, 5, False
    memory = MemoryStore(cfg)
    mac = FakeMac()
    for name, fake in {
        "get_macos_volume": lambda: mac.volume, "set_macos_volume": mac.set, "is_macos_output_muted": lambda: mac.muted,
        "unmute_macos_output": mac.unmute, "send_macos_notification": lambda *a, **k: None,
        "compose_local_wake_pester": lambda *a, **k: "Up you get!",
    }.items():
        monkeypatch.setattr(scheduler_mod, name, fake)
    spoken: list[int] = []  # system volume while each pester is being spoken

    def speak(_text: str, _listen: bool, _chime: str | None) -> None:
        spoken.append(mac.volume)
        restore_wake_volume(memory)  # what the daemon does once the pester has been spoken

    sched = make_scheduler(cfg, memory, on_speak_proactive=speak)
    return SimpleNamespace(cfg=cfg, memory=memory, sched=sched, mac=mac, spoken=spoken)


def test_unanswered_pesters_escalate_and_volume_is_restored_after_each(env) -> None:
    for i in range(6):
        env.sched.trigger_wake_pester(now=at(7, 5 * i))
    levels = [wake_volume_level(env.cfg.morning_pester, s) for s in range(5)]
    assert env.spoken == levels + [levels[4]]
    assert env.spoken == [40, 50, 60, 70, 80, 80]
    assert env.mac.volume == 20, "the user's own volume comes back after every pester"
    assert env.memory.load_state().wake_saved_volume is None


def test_reply_between_pesters_never_raises_the_volume(env) -> None:
    """2026-11-30: user was chatting with Mika between pesters and it still got louder each time."""
    memory, sched, mac, spoken = env.memory, env.sched, env.mac, env.spoken
    sched.trigger_wake_pester(now=at(6, 30))
    sched.trigger_wake_pester(now=at(6, 35))  # unanswered -> one step louder
    assert spoken == [40, 50]

    memory.mark_user_interaction(at(6, 36))  # "I just said good morning, I'm still in bed"
    sched.trigger_wake_pester(now=at(6, 40))
    assert spoken[-1] == 20, "answered: the volume stays where the user has it"
    assert mac.sets.count(40) == 1 and 60 not in mac.sets

    memory.mark_user_interaction(at(6, 41))  # still talking
    sched.trigger_wake_pester(now=at(7, 0))  # after a snooze: last reply came after the last pester
    assert spoken[-1] == 20

    # Then they go quiet: the next unanswered pester starts again from the base level
    sched.trigger_wake_pester(now=at(7, 5))
    assert spoken[-1] == 40
    sched.trigger_wake_pester(now=at(7, 10))
    assert spoken[-1] == 50 and mac.volume == 20


def test_recent_talk_before_first_pester_counts_as_answering(env) -> None:
    env.memory.mark_user_interaction(at(6, 28))  # chatting right before the alarm window opens
    env.sched.trigger_wake_pester(now=at(6, 30))
    assert env.spoken == [20] and env.mac.sets == []
    # Last night's chat doesn't count
    env.memory.mark_user_interaction(DAY - timedelta(hours=8))
    with env.memory.edit_state() as st:
        st.wake_pester_date = None
    env.sched.trigger_wake_pester(now=at(6, 30))
    assert env.spoken[-1] == 40


def test_muted_overnight_is_unmuted_for_the_alarm(env) -> None:
    env.mac.volume, env.mac.muted = 70, True
    env.sched.trigger_wake_pester(now=at(7, 0))
    assert not env.mac.muted and env.mac.sets == []


def test_restore_leaves_a_manual_change_alone(env) -> None:
    env.sched._on_speak_proactive = lambda *a: None  # the daemon hasn't spoken it yet
    env.sched.trigger_wake_pester(now=at(7, 0))
    assert env.mac.volume == 40 and env.memory.load_state().wake_saved_volume == 20
    env.mac.volume = 65  # the user turned it up themselves
    assert not restore_wake_volume(env.memory)
    assert env.mac.volume == 65 and env.memory.load_state().wake_saved_volume is None


def test_unrestored_raise_keeps_the_original_volume(env) -> None:
    """If a pester's raise was never put back (crash), the next one must not save the alarm level as 'original'."""
    env.sched._on_speak_proactive = lambda *a: None
    env.sched.trigger_wake_pester(now=at(7, 0))
    env.sched.trigger_wake_pester(now=at(7, 5))
    assert env.mac.volume == 50 and env.memory.load_state().wake_saved_volume == 20
    assert restore_wake_volume(env.memory) and env.mac.volume == 20


def test_daemon_restores_volume_after_speaking_the_alarm_only(env, monkeypatch: pytest.MonkeyPatch) -> None:
    sched, mac = env.sched, env.mac
    monkeypatch.setattr(daemon_mod, "play_sound", lambda *a, **k: None)
    heard_at: list[int] = []  # system volume while each line is spoken
    d = make_daemon(
        memory=env.memory, _busy_lock=threading.RLock(), _muted=True,  # muted: skip opening a listening session
        _set_idle_state=lambda: None, _speak_with_optional_barge_in=lambda text: heard_at.append(mac.volume),
    )

    # The scheduler hands its alarm (and its own chime) to the daemon, as in the running app
    sched._on_speak_proactive = lambda text, listen, chime: d._handle_proactive(text, listen_after=listen, chime=chime)
    sched.trigger_wake_pester(now=at(7, 0))
    assert heard_at == [40], "the alarm itself is spoken at alarm volume"
    assert mac.volume == 20, "the user's own volume comes back once the alarm is spoken"
    assert env.memory.load_state().wake_saved_volume is None

    sched._on_speak_proactive = lambda *a: None  # next alarm raised but not spoken yet
    sched.trigger_wake_pester(now=at(7, 5))
    assert mac.volume == 50
    d._handle_proactive("Build finished.", listen_after=False, chime="chime")
    assert mac.volume == 50, "normal replies and chimes never touch the volume"

    # Restored even when speaking the alarm blows up mid-way
    def boom(_text: str) -> np.ndarray | None:
        raise RuntimeError("tts died")

    d._speak_with_optional_barge_in = boom
    with pytest.raises(RuntimeError):
        d._handle_proactive("Up!", listen_after=True, chime="wake_alarm")
    assert mac.volume == 20

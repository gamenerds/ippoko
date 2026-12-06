"""Playing speech whose later sentences are still being written."""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

import ippoko.bridge as bridge_mod
import ippoko.tts as tts_mod
from ippoko.bridge import NativeBridge
from ippoko.config import IppokoConfig
from ippoko.tts import SpeechSynthesizer


def test_playback_wait_counts_the_silence_between_late_clips(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(bridge_mod, "time", SimpleNamespace(monotonic=lambda: clock.now))
    bridge = NativeBridge("unused-a", "unused-c")
    waits: list[float] = []
    monkeypatch.setattr(bridge, "wait_done", lambda _pid, timeout, **_kwargs: waits.append(timeout) or True)

    def clips():  # noqa: ANN202
        yield np.zeros(2000, dtype=np.float32), 1000
        clock.now += 20  # the next sentence took longer to write than the first took to say
        yield np.zeros(5000, dtype=np.float32), 1000
        yield np.zeros(1000, dtype=np.float32), 1000

    bridge.play_clips(clips())
    assert waits[0] >= 6.0, "5s and 1s of audio have not been played yet"


@pytest.mark.parametrize(("switches", "completed"), [(1, True), (2, True), (8, False), (0, False)])
def test_route_changes_extend_playback_wait_with_a_limit(monkeypatch: pytest.MonkeyPatch, switches: int, completed: bool) -> None:
    bridge = NativeBridge("unused-a", "unused-c")
    bridge._link_up.set()
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(bridge_mod, "time", SimpleNamespace(monotonic=lambda: clock.now))
    events = 0

    def tick(timeout: float) -> None:
        nonlocal events
        clock.now += timeout
        if events < switches:
            bridge._handle({"type": "aec_status", "enabled": False})
            events += 1
        if completed and clock.now >= 6 * switches:
            bridge._handle({"type": "playback_done", "id": "speech"})

    monkeypatch.setattr(bridge._done_cv, "wait", tick)
    assert bridge.wait_done("speech", timeout=1) is completed
    if not completed:
        assert clock.now == pytest.approx(19 if switches else 1)


def test_interruption_during_clip_generation_extends_wait_before_new_worker_is_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    bridge = NativeBridge("unused-a", "unused-c")
    bridge._link_up.set()
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(bridge_mod, "time", SimpleNamespace(monotonic=lambda: clock.now))

    def clips():
        yield np.ones(100), 1000
        bridge._handle({"type": "playback_paused"})

    def tick(timeout: float) -> None:
        clock.now += timeout
        if clock.now >= 4:
            bridge._handle({"type": "playback_done", "id": "speech"})

    monkeypatch.setattr(bridge, "enqueue_pcm", lambda *args, **kwargs: "speech")
    monkeypatch.setattr(bridge._done_cv, "wait", tick)
    bridge.play_clips(clips())
    assert clock.now >= 4


def test_play_clips_stops_playback_when_wait_times_out(monkeypatch: pytest.MonkeyPatch) -> None:
    bridge = NativeBridge("unused-a", "unused-c")
    bridge._link_up.set()
    stopped: list[bool] = []
    monkeypatch.setattr(bridge, "enqueue_pcm", lambda *args, **kwargs: "speech")
    monkeypatch.setattr(bridge, "wait_done", lambda *args, **kwargs: False)
    monkeypatch.setattr(bridge, "stop_playback", lambda: stopped.append(True))

    bridge.play_clips([(np.ones(100, dtype=np.float32), 1000)])
    assert stopped == [True]

    stop_event = threading.Event()
    stop_event.set()
    bridge.play_clips([(np.ones(100, dtype=np.float32), 1000)], stop_event=stop_event)
    assert stopped == [True]


def test_macos_say_speaks_a_stream_piece_by_piece(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    said: list[str] = []
    monkeypatch.setattr(tts_mod.subprocess, "Popen", lambda cmd, **_kw: said.append(cmd[-1]) or MagicMock(poll=lambda: 0))
    tts = SpeechSynthesizer(IppokoConfig(root_dir=tmp_path))
    tts.config.tts.engine = "say"

    def pieces():  # noqa: ANN202
        yield "Back at 9:05."
        yield ""
        assert said == ["Back at 9 oh 5."]
        yield " Bring 😀 snacks. And water."

    tts.speak(pieces())
    assert said == ["Back at 9 oh 5.", "Bring snacks. And water."]


def test_a_broken_speaker_still_says_the_whole_stream(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    said: list[str] = []
    monkeypatch.setattr(tts_mod.subprocess, "Popen", lambda cmd, **_kw: said.append(cmd[-1]) or MagicMock(poll=lambda: 0))
    tts = SpeechSynthesizer(IppokoConfig(root_dir=tmp_path))
    tts._kokoro, tts.config.tts.engine, tts.config.tts.kokoro_voice = MagicMock(create=lambda _text, **_kw: (np.full(240, 0.1), 24000)), "kokoro", "bm_george"
    monkeypatch.setattr(tts, "_write", MagicMock(side_effect=OSError("device gone")))
    tts.speak(iter(["Hi there.", "", " Bye now."]))
    assert said == ["Hi there. Bye now."]

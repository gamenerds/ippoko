"""Playing speech whose later sentences are still being written."""

from __future__ import annotations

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
    monkeypatch.setattr(bridge, "wait_done", lambda _pid, timeout, stop_event=None: waits.append(timeout) or True)

    def clips():  # noqa: ANN202
        yield np.zeros(2000, dtype=np.float32), 1000
        clock.now += 20  # the next sentence took longer to write than the first took to say
        yield np.zeros(5000, dtype=np.float32), 1000
        yield np.zeros(1000, dtype=np.float32), 1000

    bridge.play_clips(clips())
    assert waits[0] >= 6.0, "5s and 1s of audio have not been played yet"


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

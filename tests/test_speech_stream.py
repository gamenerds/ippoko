"""Playing speech whose later sentences are still being written."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import ippoko.bridge as bridge_mod
from ippoko.bridge import NativeBridge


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

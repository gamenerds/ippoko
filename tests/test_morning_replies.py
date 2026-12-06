"""2026-11-30 06:35 bugs: "good morning" from bed marked the user awake, and spoken replies never reached Mika."""

from __future__ import annotations

import threading
import time
from datetime import datetime

import numpy as np
import pytest

import ippoko.daemon as daemon_mod
from helpers import FakeLocalModel, frame, say_turn
from ippoko.daemon import IppokoDaemon, _echoes_reply
from ippoko.t3_client import REPLY_JSON_SCHEMA, ListenControl, T3Reply, _awake_from_output

SPEECH, SILENCE, SOFT = frame(0.05), frame(0.0), frame(0.012)

# --- Bug 1: only the hub's judgment (or an explicit "I'm up") confirms awake ---


def test_hub_awake_signal_confirms_and_undoes(daemon_env) -> None:
    d, cfg, memory, *_ = daemon_env
    cfg.morning_pester.enabled = True
    for said, awake in (("Okay, I'm out of bed", True), ("Wait, I didn't say I'm up, I'm still in bed", False)):
        d.t3.execute_route.return_value = T3Reply(
            thread_id="hub", reply="Morning!", status="completed",
            listen_control=ListenControl(listen_mode="conversation"), awake_confirmed=awake,
        )
        say_turn(d, said)
        assert memory.is_awake_confirmed() is awake


def test_local_model_judges_awake_only_when_hub_is_down(daemon_env, monkeypatch: pytest.MonkeyPatch) -> None:
    d, cfg, memory, *_ = daemon_env
    monkeypatch.setattr(daemon_mod, "send_macos_notification", lambda *a, **k: None)
    cfg.morning_pester.enabled = True
    d.t3.execute_route.side_effect = RuntimeError("quota reached")
    d.local_brain.judge_awake.return_value = None
    say_turn(d, "good morning")
    assert not memory.is_awake_confirmed()
    d.local_brain.judge_awake.return_value = True
    say_turn(d, "I'm at my desk")
    assert memory.is_awake_confirmed()


@pytest.mark.parametrize(
    ("output", "awake"),
    [({"awake_confirmed": True}, True), ({"awake_confirmed": False}, False), ({}, None), ({"awake_confirmed": "yes"}, None)],
)
def test_reply_schema_carries_awake_field(output: dict, awake: bool | None) -> None:
    assert REPLY_JSON_SCHEMA["properties"]["awake_confirmed"]["type"] == "boolean"
    assert _awake_from_output({"speak": "hi", **output}) is awake


def test_snooze_still_local_but_never_confirms(daemon_env) -> None:
    memory, now = daemon_env.memory, datetime(2026, 11, 30, 6, 40)
    assert memory.detect_snooze_intent("give me 10 more minutes", now=now) == "snoozed:10"
    assert memory.detect_snooze_intent("good morning Mika", now=now) is None
    assert memory.load_state().awake_confirmed_date is None


# --- Bug 2: every reply after Mika speaks is delivered ---

MUSIC = type("NP", (), {"playing": True, "label": "Song", "app": "Spotify"})()


@pytest.mark.parametrize(
    ("model", "text", "in_session", "pause_sec", "now_playing", "action"),
    [
        # Mika just asked "are you actually sick?" and the gate wrongly called the answer background talk
        ("IGNORE", "No, I'm not sick", True, 3.0, None, "SEND"),
        ("IGNORE", "No, I'm not sick", True, 1.5, None, "WAIT"),
        # Outside a conversation, or singing along to music, IGNORE still stands
        ("IGNORE", "No, I'm not sick", False, 3.0, None, "IGNORE"),
        ("IGNORE", "under the bridge", True, 3.0, MUSIC, "IGNORE"),
        # A one- or two-word answer the gate keeps "waiting" on is sent once the user has clearly stopped
        ("WAIT", "Nope.", True, 7.0, None, "SEND"),
        ("WAIT", "Nope.", False, 7.0, None, "WAIT"),
    ],
)
def test_gate_never_drops_an_in_session_reply(model, text, in_session, pause_sec, now_playing, action) -> None:
    turn = FakeLocalModel(model).evaluate_turn(
        text, assistant_name="Mika", listen_mode="conversation", pause_tolerance_sec=2.6,
        in_session=in_session, pause_sec=pause_sec, now_playing=now_playing,
    )
    assert turn.action == action


def _speaking_daemon(d: IppokoDaemon, *, play_sec: float, mic: list[np.ndarray], barge_in: str) -> None:
    """Real `_speak_with_optional_barge_in`; `mic` frames arrive while the reply plays. VAD = "any sound"."""
    d._speak_with_optional_barge_in = IppokoDaemon._speak_with_optional_barge_in.__get__(d)
    d._prefix_overlapped_tts, d._on_spoken, d.config.conversation.barge_in = False, None, barge_in
    d.wake.speech_prob = lambda f: 0.9 if np.abs(f).mean() > 100 else 0.0

    def speak(_text: str, **_kw: object) -> None:
        for chunk in mic:
            d._audio_queue.put(chunk)
            time.sleep(play_sec / max(1, len(mic)))

    d.tts.speak.side_effect = speak


def test_speech_while_mika_thinks_is_queued_not_drained(daemon_env) -> None:
    d = daemon_env.d
    _speaking_daemon(d, play_sec=0.1, mic=[SILENCE], barge_in="off")
    for f in [SILENCE] * 20 + [SPEECH] * 10 + [SILENCE] * 5:  # the user answered during the cloud call
        d._audio_queue.put(f)
    kept = d._speak_with_optional_barge_in("Are you actually sick?")
    assert kept is not None and kept.size >= 10 * len(SPEECH)
    assert d._prefix_overlapped_tts is False


def test_reply_starting_on_the_last_word_is_kept(daemon_env) -> None:
    d = daemon_env.d
    # Too soft for a barge-in (rms 0.012 < 0.020), but speech, and still going when playback ends
    _speaking_daemon(d, play_sec=0.8, mic=[SILENCE] * 8 + [SOFT] * 4, barge_in="always")
    feeder = threading.Thread(target=lambda: [d._audio_queue.put(SOFT) for _ in range(2)])
    feeder.start()
    kept = d._speak_with_optional_barge_in("Are you actually sick?")
    feeder.join()
    assert kept is not None, "the start of the user's answer must carry into the next turn"
    assert d._prefix_overlapped_tts is True


@pytest.mark.parametrize(
    ("heard", "echo"),
    [
        ("was that the speech to text messing with me", True),
        ("No, I'm not sick", False),  # short real answers are never echo-dropped
        ("no it was the speech to text, I said good morning", False),
    ],
)
def test_echo_filter_only_drops_our_own_words(heard: str, echo: bool) -> None:
    assert _echoes_reply(heard, "And are you actually sick, or was that the speech-to-text messing with me?") is echo

"""What the user hears and sees as a turn ends: the orb click that sends it, and the sounds while Ippoko thinks."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

import ippoko.daemon as daemon_mod
from helpers import NO_AUDIO, feed, make_host, say_turn, settings_json, wait_for
from ippoko.audio import AmbientNoiseFloor
from ippoko.daemon import DaemonState
from ippoko.t3_client import T3Reply


@pytest.fixture()
def listening(daemon_env):  # noqa: ANN201
    """A daemon that is "Hearing you...", with a Whisper that hears one sentence."""
    d, cfg, *_ = daemon_env
    d._manual_listen_event, d._prefix_overlapped_tts, d._noise_floor = threading.Event(), False, AmbientNoiseFloor()
    d.whisper = MagicMock()
    d.whisper.transcribe.return_value = "finish this thought"
    d.wake.speech_prob = lambda _f: 0.9
    d.local_brain.evaluate_turn.return_value = SimpleNamespace(action="WAIT", reason="unfinished")
    d._state = DaemonState.RECORDING
    return d


def _listen(d, prefix: np.ndarray = NO_AUDIO) -> tuple[str, str]:  # noqa: ANN001
    return d._listen_with_semantic_gate(prefix_audio=prefix, triggered_by_wake=True)


SPEECH = np.full(16000, 0.05, dtype=np.float32)


def _pause(d, seconds: float) -> threading.Thread:  # noqa: ANN001
    """The mic keeps sending silence, in real time, so the turn gate runs."""

    def run() -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            feed(d, 0.0, 1)
            time.sleep(0.05)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread


def test_click_before_any_detected_speech_still_sends_what_was_recorded(listening) -> None:  # noqa: ANN001
    d = listening
    d.wake.speech_prob = lambda _f: 0.0
    feed(d, 0.002, 5)  # 0.4 s, too quiet to count as speech
    threading.Timer(0.3, d.trigger_manual_listen).start()
    assert _listen(d) == ("finish this thought", "user_sent")
    assert d.whisper.transcribe.call_args.args[0].size == 5 * 1280
    d.local_brain.evaluate_turn.assert_not_called()


def test_click_with_nothing_recorded_ends_the_turn_empty(listening) -> None:  # noqa: ANN001
    d = listening
    feed(d, 0.0, 2)  # 0.16 s
    threading.Timer(0.2, d.trigger_manual_listen).start()
    assert _listen(d) == ("", "empty")
    d.whisper.transcribe.assert_not_called()


@pytest.mark.parametrize(("act", "heard"), [("trigger_manual_listen", ("finish this thought", "user_sent")), ("cancel_turn", ("", "user_cancelled"))])
def test_click_during_transcription_skips_the_turn_gate(listening, act: str, heard: tuple[str, str]) -> None:  # noqa: ANN001
    d = listening

    def transcribe(*_a, **_kw) -> str:  # noqa: ANN002, ANN003
        getattr(d, act)()
        return "finish this thought"

    d.whisper.transcribe.side_effect = transcribe
    _pause(d, 2.5)
    assert _listen(d, SPEECH) == heard
    d.local_brain.evaluate_turn.assert_not_called()
    assert d.whisper.transcribe.call_count == 1, "the same Whisper model is not run twice on the same audio"


@pytest.mark.parametrize("verdict", ["IGNORE", "WAIT"])
@pytest.mark.parametrize(("act", "heard"), [("trigger_manual_listen", ("finish this thought", "user_sent")), ("cancel_turn", ("", "user_cancelled"))])
def test_click_while_the_turn_gate_decides_overrides_it(listening, verdict: str, act: str, heard: tuple[str, str]) -> None:  # noqa: ANN001
    d = listening

    def evaluate(*_a, **_kw) -> SimpleNamespace:  # noqa: ANN002, ANN003
        getattr(d, act)()
        return SimpleNamespace(action=verdict, reason="background chatter")

    d.local_brain.evaluate_turn.side_effect = evaluate
    _pause(d, 2.5)
    assert _listen(d, SPEECH) == heard


def test_words_said_while_the_turn_gate_was_deciding_are_sent_too(listening) -> None:  # noqa: ANN001
    d = listening

    def evaluate(*_a, **_kw) -> SimpleNamespace:  # noqa: ANN002, ANN003
        feed(d, 0.05, 10)
        d.trigger_manual_listen()
        d.whisper.transcribe.return_value = "finish this thought and one more thing"
        return SimpleNamespace(action="WAIT", reason="unfinished")

    d.local_brain.evaluate_turn.side_effect = evaluate
    _pause(d, 2.5)
    assert _listen(d, SPEECH) == ("finish this thought and one more thing", "user_sent")


def test_interrupting_a_reply_still_opens_a_turn(listening) -> None:  # noqa: ANN001
    """README: ⌥Space interrupts a reply and listens. Ippoko.app sends it while Python is still SPEAKING."""
    d = listening
    d._state = DaemonState.SPEAKING
    make_host(d.config, d)._on_message({"type": "interrupt"})
    d.tts.stop.assert_called_once()
    assert d._manual_listen_event.is_set()


def test_orb_shows_thinking_while_settings_are_parsed(daemon_env, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    d = daemon_env.d
    seen: list[DaemonState] = []
    monkeypatch.setattr(daemon_mod, "parse_settings", lambda *_a: seen.append(d._state) or [])
    d.local_brain.classify_turn_control.return_value = "setting"
    d.t3.execute_route.return_value = T3Reply("", "Sure.", "completed")
    d._listen_with_semantic_gate = lambda **_kw: d._set_state(DaemonState.TRANSCRIBING) or ("How is my schedule looking?", "user_sent")
    d._run_conversational_turn(prefix_audio=NO_AUDIO, play_ack=False, triggered_by_wake=False)
    assert seen == [DaemonState.THINKING]


def _sounds() -> list[str]:
    return [c.args[0] for c in daemon_mod.play_sound.call_args_list]


def test_a_thinking_reply_plays_the_thinking_sound_instead_of_the_done_tick(daemon_env) -> None:  # noqa: ANN001
    d = daemon_env.d
    during: list[tuple[list[str], DaemonState]] = []

    def execute(*_a, **_kw) -> T3Reply:  # noqa: ANN002, ANN003
        during.append((_sounds(), d._state))
        return T3Reply("", "Sure.", "completed")

    d.t3.execute_route.side_effect = execute
    say_turn(d, "How is my schedule looking?")
    assert during == [(["thinking"], DaemonState.THINKING)]


def test_settings_keep_the_done_tick_and_questions_go_to_the_hub(daemon_env) -> None:  # noqa: ANN001
    d = daemon_env.d
    d.local_brain.classify_turn_control.side_effect = ["setting", "pass"]
    d.local_brain.chat.return_value = settings_json(("backchannels", "off"))
    say_turn(d, "turn off backchannels")
    assert _sounds() == ["tick"]

    d.t3.execute_route.return_value = T3Reply("", "It's noon.", "completed")
    say_turn(d, "what time is it?")
    assert d.t3.execute_route.call_args.args[0].action == "hub_chat"


@pytest.mark.parametrize("off", ["none", ""])
def test_thinking_sounds_can_be_turned_off(daemon_env, off: str) -> None:  # noqa: ANN001
    d = daemon_env.d
    d.config.audio.thinking_sound = off
    d._state = DaemonState.THINKING
    with d._thinking_feedback(pulse_after=0.01, pulse_every=0.01):
        time.sleep(0.1)
    assert _sounds() == []


def test_long_thinks_pulse_a_few_times_and_stop_with_the_reply(daemon_env) -> None:  # noqa: ANN001
    d = daemon_env.d
    d._state = DaemonState.THINKING
    with d._thinking_feedback(pulse_after=0.01, pulse_every=0.01, max_pulses=3):
        assert wait_for(lambda: len(_sounds()) == 4)
        time.sleep(0.1)
    assert _sounds() == ["thinking"] + ["thinking_pulse"] * 3

    daemon_mod.play_sound.reset_mock()
    with pytest.raises(RuntimeError), d._thinking_feedback(pulse_after=0.1, pulse_every=0.1):
        raise RuntimeError("hub down")
    time.sleep(0.2)
    assert _sounds() == ["thinking"], "no pulse over the reply, even after an error"

    daemon_mod.play_sound.reset_mock()
    with d._thinking_feedback(pulse_after=0.05, pulse_every=0.05):
        d._state = DaemonState.SPEAKING
        time.sleep(0.15)
    assert _sounds() == ["thinking"]


# --- The local model's turn-control verdict decides what a turn is ---


def test_the_turn_classifier_hears_the_words_and_the_state(daemon_env) -> None:  # noqa: ANN001
    d, cfg, *_ = daemon_env
    d.set_mode("wake_word", source="test")
    d.pomodoro.start()
    say_turn(d, "Mika, what's next?", wake=True)
    d.local_brain.classify_turn_control.assert_called_once_with(
        "what's next?", mode="wake_word", in_session=False, push_to_talk=False, pomodoro_active=True
    )


@pytest.mark.parametrize("wake", [False, True])
def test_a_cancel_verdict_drops_the_turn(daemon_env, wake: bool) -> None:  # noqa: ANN001
    d = daemon_env.d
    d.local_brain.classify_turn_control.return_value = "cancel"
    d.t3.drop_mac_question = MagicMock()
    daemon_mod.play_sound.reset_mock()
    assert say_turn(d, "never mind", wake=wake) is None
    d.t3.drop_mac_question.assert_called_once()
    d.t3.execute_route.assert_not_called()
    assert ("dismiss" in _sounds()) is wake and d.state is DaemonState.IDLE


def test_an_ignore_verdict_answers_nothing(daemon_env) -> None:  # noqa: ANN001
    d = daemon_env.d
    d._on_transcript = MagicMock()
    d.local_brain.classify_turn_control.return_value = "ignore"
    assert say_turn(d, "hmm") is None
    d.t3.execute_route.assert_not_called()
    d._on_transcript.assert_not_called()
    assert d.state is DaemonState.IDLE


@pytest.mark.parametrize("verdict", ["pass", "boom"])
def test_an_ordinary_turn_goes_to_the_hub_without_parsing_commands(daemon_env, monkeypatch, verdict: str) -> None:  # noqa: ANN001
    d = daemon_env.d
    parse_pomodoro, parse_settings = MagicMock(), MagicMock()
    monkeypatch.setattr(daemon_mod, "parse_pomodoro_command", parse_pomodoro)
    monkeypatch.setattr(daemon_mod, "parse_settings", parse_settings)
    if verdict == "boom":
        d.local_brain.classify_turn_control.side_effect = RuntimeError("model crashed")
    d.t3.execute_route.return_value = T3Reply("", "It's noon.", "completed")
    say_turn(d, "set a timer for my pasta and turn the volume up")
    parse_pomodoro.assert_not_called()
    parse_settings.assert_not_called()
    d.t3.execute_route.assert_called_once()


def test_a_setting_verdict_with_no_setting_goes_to_the_hub(daemon_env, monkeypatch) -> None:  # noqa: ANN001
    d = daemon_env.d
    monkeypatch.setattr(daemon_mod, "parse_settings", lambda *_a: [])
    d.local_brain.classify_turn_control.return_value = "setting"
    d.t3.execute_route.return_value = T3Reply("", "Sure.", "completed")
    say_turn(d, "what voices do you have?")
    d.t3.execute_route.assert_called_once()

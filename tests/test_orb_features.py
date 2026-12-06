"""The orb shows what has been heard of a reply, takes typed messages, and knows the work hours."""

from __future__ import annotations

import base64
import queue
import threading
import time
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

import ippoko.bridge as bridge_mod
import ippoko.daemon as daemon_mod
import ippoko.tts as tts_mod
from helpers import feed, make_daemon, make_host
from ippoko.audio import AmbientNoiseFloor
from ippoko.bridge import NativeBridge
from ippoko.cancel import run_cancellable
from ippoko.config import IppokoConfig
from ippoko.daemon import DaemonState
from ippoko.pronounce import BUILTIN_WORDS, apply_rules, apply_words
from ippoko.t3_client import T3Reply
from ippoko.tts import SpeechSynthesizer, split_sentences, split_speech_chunks

LONG = "This sentence runs on long enough that it will never, ever be merged with whatever sentence comes after it."


def pronounce(text: str) -> str:
    return apply_words(apply_rules(text, today=date(2026, 12, 6)), BUILTIN_WORDS)


# --- Display and spoken text ----------------------------------------------------------------------


def test_each_chunk_shows_the_text_as_written_and_says_it_as_pronounced() -> None:
    text = f"Back at 9:05 with Qwen 🎉. {LONG} Pick one, e.g. the résumé!"
    chunks = split_speech_chunks(text, pronounce)
    assert chunks == [
        ("Back at 9:05 with Qwen 🎉. ", "Back at 9 oh 5 with [Qwen](/tʃwˈɛn/)."),
        (f"{LONG} ", LONG),
        ("Pick one, e.g. the résumé!", "Pick one, for example the résumé!"),
    ]
    assert [spoken for _, spoken in chunks] == split_sentences(text, pronounce)


def test_short_sentences_are_shown_and_said_together() -> None:
    assert split_speech_chunks("Hi. How are you? Good!") == [("Hi. How are you? Good!", "Hi. How are you? Good!")]


@pytest.mark.parametrize(
    ("text", "displays"),
    [
        (f"{LONG} 🎉\n{LONG}", [f"{LONG} 🎉\n", LONG]),
        (f"🚀 {LONG} {LONG} 😀", [f"🚀 {LONG} ", f"{LONG} 😀"]),
        (f"{LONG} https://example.com/a {LONG}", [f"{LONG} ", f"https://example.com/a {LONG}"]),
    ],
)
def test_text_with_nothing_to_say_is_shown_with_a_neighbor(text: str, displays: list[str]) -> None:
    chunks = split_speech_chunks(text)
    assert [display for display, _ in chunks] == displays
    assert [spoken for _, spoken in chunks] == [LONG, LONG] == split_sentences(text)


def test_text_with_nothing_to_say_at_all_has_no_chunks() -> None:
    assert split_speech_chunks("🎉 😀") == [] == split_sentences("🎉 😀")


# --- The bridge -----------------------------------------------------------------------------------


@pytest.fixture()
def bridge(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """The active bridge to Ippoko.app; `sent` is every message for the app, and every clip plays at once."""
    b = NativeBridge("unused-a", "unused-c")
    sent: list[dict] = []
    monkeypatch.setattr(b, "send", sent.append)
    monkeypatch.setattr(b, "wait_done", lambda *_a, **_kw: True)
    monkeypatch.setattr(bridge_mod, "_ACTIVE_BRIDGE", b)
    return SimpleNamespace(bridge=b, sent=sent, pcm=lambda: [m for m in sent if m["type"] == "play_pcm"])


def test_clips_carry_their_text_and_reply(bridge: SimpleNamespace) -> None:
    samples = np.full(100, 0.25, dtype=np.float32)
    bridge.bridge.play_clips([(samples, 24000, "Hello there. "), (samples, 24000, "")], reply_id="3")
    first, second = bridge.pcm()
    assert (first["text"], first["reply_id"], second["reply_id"]) == ("Hello there. ", "3", "3")
    assert "text" not in second
    assert np.array_equal(np.frombuffer(base64.b64decode(first["b64_f32"]), dtype="<f4"), samples)


def test_clips_without_text_play_as_before(bridge: SimpleNamespace) -> None:
    bridge.bridge.play_clips([(np.zeros(100, dtype=np.float32), 24000)])
    (msg,) = bridge.pcm()
    assert "text" not in msg and "reply_id" not in msg and msg["sample_rate"] == 24000


@pytest.fixture()
def kokoro(tmp_path: Path) -> SimpleNamespace:
    tts = SpeechSynthesizer(IppokoConfig(root_dir=tmp_path))
    said: list[str] = []
    tts._kokoro = MagicMock(create=lambda text, **_kw: said.append(text) or (np.full(240, 0.1, dtype=np.float32), 24000))
    tts.config.tts.engine, tts.config.tts.kokoro_voice = "kokoro", "bm_george"
    return SimpleNamespace(tts=tts, said=said)


def test_each_clip_shows_what_it_says(kokoro: SimpleNamespace, bridge: SimpleNamespace) -> None:
    text = f"Back at 9:05. 🎉 {LONG}"
    kokoro.tts.speak(text, reply_id="7")
    pcm = bridge.pcm()
    assert kokoro.said == ["Back at 9 oh 5.", LONG]
    assert [m["text"] for m in pcm] == ["Back at 9:05. ", f"🎉 {LONG}"]
    assert {m["reply_id"] for m in pcm} == {"7"}


def test_a_reply_still_being_written_shows_each_piece_as_it_is_said(kokoro: SimpleNamespace, bridge: SimpleNamespace) -> None:
    pieces = ["Back at 9:05.", "", " 😀", f" {LONG}"]
    kokoro.tts.speak(iter(pieces), reply_id="2")
    assert [m["text"] for m in bridge.pcm()] == ["Back at 9:05.", f" 😀 {LONG}"]
    assert "".join(m["text"] for m in bridge.pcm()) == "".join(pieces)


def test_macos_say_tells_the_app_what_it_is_saying(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bridge: SimpleNamespace) -> None:
    def popen(cmd: list[str], **_kw: object) -> MagicMock:
        bridge.sent.append({"type": "say", "text": cmd[-1]})
        return MagicMock(poll=lambda: 0)

    monkeypatch.setattr(tts_mod.subprocess, "Popen", popen)
    tts = SpeechSynthesizer(IppokoConfig(root_dir=tmp_path))
    tts.config.tts.engine = "say"
    tts.speak("Back at 9:05. 🎉", reply_id="4")
    assert bridge.sent == [{"type": "audible_chunk", "reply_id": "4", "text": "Back at 9:05. 🎉"}, {"type": "say", "text": "Back at 9 oh 5."}]


# --- Replies the app can tell apart ----------------------------------------------------------------


@pytest.fixture()
def speaking(tmp_path: Path) -> SimpleNamespace:
    """A daemon that says things to a host; `spoke` is what the app is told was said."""
    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.conversation.barge_in = "off"
    d = make_daemon(cfg, _prefix_overlapped_tts=False)
    host = make_host(cfg, d)
    d._on_spoken = host._on_spoken
    spoke = lambda: [c.args[0] for c in host.bridge.send.call_args_list if c.args[0]["type"] == "spoke"]  # noqa: E731
    return SimpleNamespace(d=d, host=host, spoke=spoke)


def test_every_reply_has_its_own_id(speaking: SimpleNamespace) -> None:
    d = speaking.d
    d._speak_with_optional_barge_in("Morning! 😀")
    d._speak_with_optional_barge_in("Still there?")
    assert [(m["text"], m["emoji"], m["reply_id"]) for m in speaking.spoke()] == [("Morning! 😀", "😀", "1"), ("Still there?", "", "2")]
    assert [c.kwargs["reply_id"] for c in d.tts.speak.call_args_list] == ["1", "2"]


def test_the_end_of_a_reply_keeps_its_id_and_the_whole_text(speaking: SimpleNamespace) -> None:
    d = speaking.d
    d._speak_with_optional_barge_in("Lunch is at one.")
    d._speak_with_optional_barge_in("Want me to block an hour?", append_reply=True)
    assert [(m["text"], m["reply_id"]) for m in speaking.spoke()] == [
        ("Lunch is at one.", "1"), ("Lunch is at one. Want me to block an hour?", "1"),
    ]
    assert d.tts.speak.call_args.kwargs["reply_id"] == "1"


# --- Work hours -----------------------------------------------------------------------------------


@pytest.mark.parametrize(("nudges", "checkin", "enabled"), [(True, True, True), (False, True, False), (True, False, False)])
def test_the_app_knows_the_work_hours(tmp_path: Path, nudges: bool, checkin: bool, enabled: bool) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.nudges.work_start, cfg.nudges.work_end, cfg.nudges.enabled, cfg.checkin.enabled = "08:30", "17:45", nudges, checkin
    for d in (None, make_daemon(cfg)):
        assert make_host(cfg, d)._meta()["work_hours"] == {"enabled": enabled, "start": "08:30", "end": "17:45"}


def test_changed_work_hours_reach_the_app(tmp_path: Path) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    host = make_host(cfg, make_daemon(cfg))
    host._push_state()
    cfg.nudges.work_end = "18:00"
    host._push_state()
    assert [c.args[0]["work_hours"]["end"] for c in host.bridge.send.call_args_list] == ["20:00", "18:00"]


# --- Typed messages -------------------------------------------------------------------------------


@pytest.fixture()
def typing(daemon_env) -> SimpleNamespace:  # noqa: ANN001
    """`type(text)` sends a message from the app's text box and runs the turn the main loop would run next."""
    d, cfg = daemon_env.d, daemon_env.cfg
    host = make_host(cfg, d)
    d._speak_with_optional_barge_in = MagicMock(return_value=None)
    d._on_transcript = MagicMock()
    d.t3.execute_route.return_value = T3Reply("hub", "Sure, Tuesday works.", "completed")
    states: list[DaemonState] = []
    d._on_state = lambda state, _detail: states.append(state)

    def type_(text: str) -> object:
        host._on_message({"type": "send_text", "text": text})
        return d._run_text_turn(d._text_queue.get_nowait())

    return SimpleNamespace(d=d, cfg=cfg, host=host, type=type_, states=states)


def test_a_typed_message_is_answered_like_a_spoken_one(typing: SimpleNamespace) -> None:
    d = typing.d
    assert typing.type("  can we move standup to Tuesday?  ") is None
    d._on_transcript.assert_called_once_with("can we move standup to Tuesday?")
    assert d._speak_with_optional_barge_in.call_args.args[0] == "Sure, Tuesday works."
    assert DaemonState.THINKING in typing.states and d.state == DaemonState.SESSION


def test_a_short_typed_word_is_not_dropped_as_filler(typing: SimpleNamespace) -> None:
    typing.type("ok")
    assert typing.d._speak_with_optional_barge_in.call_args.args[0] == "Sure, Tuesday works."


@pytest.mark.parametrize(
    ("setup", "resting"),
    [
        (lambda d: setattr(d, "_muted", True), DaemonState.MUTED),
        (lambda d: setattr(d, "_listening_enabled", False), DaemonState.LISTENING_OFF),
    ],
)
def test_typing_works_with_the_mic_off(typing: SimpleNamespace, setup, resting: DaemonState) -> None:  # noqa: ANN001
    d = typing.d
    setup(d)
    typing.type("what's next on my list?")
    assert d._speak_with_optional_barge_in.call_args.args[0] == "Sure, Tuesday works."
    assert d.state == resting and not d._in_session


def test_typing_in_standby_opens_a_reply_window(typing: SimpleNamespace) -> None:
    d = typing.d
    d.config.conversation.mode = "wake_word"
    typing.type("what's next on my list?")
    assert d._speak_with_optional_barge_in.call_args.args[0] == "Sure, Tuesday works."
    assert d.state == DaemonState.SESSION and d._in_session


def test_whitespace_is_not_a_message(typing: SimpleNamespace) -> None:
    d = typing.d
    typing.host._on_message({"type": "send_text", "text": "  \n "})
    assert d.submit_text("") is False and d._text_queue.empty()


def test_typing_while_a_reply_is_said_cuts_it_short(typing: SimpleNamespace) -> None:
    d = typing.d
    d._state = DaemonState.SPEAKING
    assert d.submit_text("stop, different question") is True
    d.tts.stop.assert_called_once()


def test_right_click_while_thinking_drops_a_typed_message(typing: SimpleNamespace) -> None:
    d = typing.d

    def think(*_a, **_kw) -> T3Reply:  # noqa: ANN002, ANN003
        make_host(d.config, d)._on_message({"type": "cancel_listening"})
        return run_cancellable(lambda: threading.Event().wait(5) or T3Reply("", "Too late.", "completed"))

    d.t3.execute_route.side_effect = think
    assert typing.type("how's my day?") is None
    d._speak_with_optional_barge_in.assert_not_called()
    assert d.state == DaemonState.IDLE and not d._in_session


def test_typing_while_heard_ends_the_listening(daemon_env) -> None:  # noqa: ANN001
    d = daemon_env.d
    d._manual_listen_event, d._prefix_overlapped_tts, d._noise_floor = threading.Event(), False, AmbientNoiseFloor()
    d.whisper = MagicMock()
    d.wake.speech_prob = lambda _f: 0.9
    d.local_brain.evaluate_turn.return_value = SimpleNamespace(action="WAIT", reason="unfinished")
    d._state = DaemonState.RECORDING

    def transcribe(*_a, **_kw) -> str:  # noqa: ANN002, ANN003
        make_host(d.config, d)._on_message({"type": "send_text", "text": "never mind, typing it"})
        return "half a thought"

    def silence() -> None:  # the mic keeps sending silence, in real time, so the turn gate runs
        end = time.monotonic() + 2.5
        while time.monotonic() < end:
            feed(d, 0.0, 1)
            time.sleep(0.05)

    d.whisper.transcribe.side_effect = transcribe
    threading.Thread(target=silence, daemon=True).start()
    speech = np.full(16000, 0.05, dtype=np.float32)
    assert d._listen_with_semantic_gate(prefix_audio=speech, triggered_by_wake=True) == ("", "user_cancelled")
    assert d._text_queue.get_nowait() == "never mind, typing it"


def test_a_typed_message_is_answered_before_a_waiting_check_in(typing: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """The real main loop, with its startup work stubbed out."""
    d = typing.d
    monkeypatch.setattr(daemon_mod, "mark_good", lambda: None)
    d.whisper, d.smart_turn, d.watcher, d.bridge = (MagicMock() for _ in range(4))
    monkeypatch.setattr(d.scheduler, "start", lambda: None)
    monkeypatch.setattr(d.scheduler, "stop", lambda: None)
    d._caffeinate_proc, d._file_watch, d._music_changed, d._manual_listen_event = None, None, threading.Event(), threading.Event()
    d._start_file_watch = lambda: None
    d.config.checkin.prevent_idle_sleep = False
    said: list[str] = []

    def speak(text: str, **_kw: object) -> None:
        said.append(text)
        if len(said) == 2:
            d._stop_event.set()

    d._speak_with_optional_barge_in = speak
    d._proactive_queue = queue.Queue()
    d._proactive_queue.put(("Time for a stretch?", False, None))
    d.submit_text("what's after lunch?")
    worker = threading.Thread(target=d.run_forever, daemon=True)
    worker.start()
    worker.join(5)
    assert not worker.is_alive()
    assert said == ["Sure, Tuesday works.", "Time for a stretch?"]

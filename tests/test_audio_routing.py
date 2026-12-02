"""Headphone output routing, live bridge output status, and unprompted-first wake detection."""

from __future__ import annotations

import pytest

from helpers import frame, make_daemon, wake_detector
from ippoko.audio import is_headphone_name
from ippoko.bridge import NativeBridge
from ippoko.config import IppokoConfig


def test_bridge_tracks_live_output_device_and_updates_barge_in() -> None:
    """PortAudio caches devices at process start; live CoreAudio output from Swift must drive barge-in."""
    bridge = NativeBridge("/tmp/a.sock", "/tmp/c.sock")
    bridge._handle({"type": "aec_status", "enabled": True, "mic": "MacBook Pro Microphone", "output": "MacBook Pro Speakers"})
    assert bridge.output_name == "MacBook Pro Speakers"
    cfg = IppokoConfig()
    cfg.conversation.mode, cfg.conversation.barge_in = "wake_word", "auto"
    d = make_daemon(cfg, bridge=bridge)
    assert d._barge_in_enabled() is False

    # Plug in headphones: Swift pushes updated output device over aec_status
    bridge._handle({"type": "aec_status", "enabled": True, "mic": "External Microphone", "output": "External Headphones"})
    assert bridge.mic_name == "External Microphone" and bridge.output_name == "External Headphones"
    assert d._barge_in_enabled() is True

    # Explicit empty output clears stale headphone state instead of leaving barge-in stuck on
    bridge._handle({"type": "aec_status", "enabled": True, "mic": "External Microphone", "output": ""})
    assert bridge.output_name == ""


@pytest.mark.parametrize("mode", ["always_on", "wake_word"])
def test_core_audio_headphone_status_drives_barge_in_without_aec(mode: str) -> None:
    """Voice Processing is skipped on headsets, and "Razer BlackShark V2 Pro BT" does not look like headphones by name."""
    bridge = NativeBridge("/tmp/a.sock", "/tmp/c.sock")
    cfg = IppokoConfig()
    cfg.conversation.mode, cfg.conversation.barge_in = mode, "auto"
    d = make_daemon(cfg, bridge=bridge)
    razer = {"type": "aec_status", "enabled": False, "mic": "MacBook Pro Microphone", "output": "Razer BlackShark V2 Pro BT"}

    bridge._handle(razer)
    assert bridge.output_is_headphones is None
    assert d._barge_in_enabled() is False, "an app that does not report headphones falls back to the name"

    bridge._handle({**razer, "output_is_headphones": True})
    assert bridge.output_is_headphones is True
    assert d._output_is_headphones() is True and d._barge_in_enabled() is True

    # Core Audio wins over the name in both directions
    bridge._handle({**razer, "output": "Bose SoundLink Speaker", "output_is_headphones": False})
    assert bridge.output_is_headphones is False
    assert d._output_is_headphones() is False and d._barge_in_enabled() is False

    # A new output payload without the flag clears stale headphone state instead of reusing True
    bridge._handle({**razer, "output_is_headphones": True})
    bridge._handle({"type": "aec_status", "enabled": False, "mic": "MacBook Pro Microphone", "output": "MacBook Pro Speakers"})
    assert bridge.output_is_headphones is None
    assert d._output_is_headphones() is False and d._barge_in_enabled() is False


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("External Headphones", True),
        ("AirPods Pro", True),
        ("WH-1000XM5", False),
        ("Sony WH-1000XM5", True),
        ("MacBook Pro Speakers", False),
        ("Background Music", False),
    ],
)
def test_is_headphone_name(name: str, expected: bool) -> None:
    assert is_headphone_name(name) is expected


def test_unprompted_wake_succeeds_even_when_initial_prompt_eats_the_wake_word() -> None:
    """whisper-base/small with initial_prompt='Hey Mika. Mika.' can drop the leading 'Hey Mika' as already said."""
    det, whisper = wake_detector("Can you hear me?", "Hey Mika, can you hear me?")
    event = det._check_speech_buffer(100.0, keep_buffer=True)
    assert event is not None and event.source == "whisper_bare"
    assert event.transcript_hint == "Hey Mika, can you hear me?"
    assert whisper.transcribe.call_count == 1, "direct unprompted hit should wake in one pass"


def test_mid_utterance_wake_check_waits_for_full_wake_phrase_after_preroll() -> None:
    """With 0.64s preroll, checking at 1.15s total only gave 0.51s of speech — slicing 'Hey Mika' mid-word."""
    det, whisper = wake_detector("", "")
    whisper.transcribe.side_effect, whisper.transcribe.return_value = None, ""
    det._vad.predict.return_value = 0.9
    det._in_speech, det._speech_frames, det._utterance = False, [], 0
    # 8 preroll frames (0.64s) of silence, then 7 speech frames (0.56s of speech; 1.20s total buffer)
    for i, mic in enumerate([frame(0.001)] * 8 + [frame(0.04)] * 7):
        det.process_frame(mic, now=100.0 + 0.08 * i)
    assert whisper.transcribe.call_count == 0, "too early for the mid-utterance check"


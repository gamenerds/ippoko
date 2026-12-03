"""Unit tests for Pipecat Smart Turn v3 preprocessing, ONNX wrapper, fallback, and daemon turn-gating."""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

import ippoko.daemon as daemon_mod
from helpers import FakeLocalModel, make_daemon
from ippoko.audio import AmbientNoiseFloor
from ippoko.config import IppokoConfig, load_config
from ippoko.daemon import DaemonState
from ippoko.local_llm import LocalBrain
from ippoko.music import NowPlaying
from ippoko.smart_turn import (
    SMART_TURN_FILENAME,
    WINDOW_SAMPLES,
    SmartTurnDetector,
    SmartTurnPrediction,
    extract_whisper_log_mel,
    has_trailing_incomplete_cue,
    smart_turn_model_path,
    truncate_or_pad_audio,
)
from ippoko.t3_client import ListenControl
from ippoko.wake import FRAME_SAMPLES

SPEECH = np.full(16000, 0.05, dtype=np.float32)
SILENCE_FRAME = np.zeros(FRAME_SAMPLES, dtype=np.float32)


class _FakeClock:
    """Deterministic monotonic clock driven by frame reads inside `_listen_with_semantic_gate`."""

    def __init__(self, start: float = 100.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> float:
        self.t += dt
        return self.t


def _make_gate_daemon(
    monkeypatch: pytest.MonkeyPatch,
    *,
    clock: _FakeClock,
    step_sec: float = 0.1,
    smart_turn: object | None = None,
    in_session: bool = True,
    mode: str = "always_on",
    listen_mode: str = "conversation",
    pause_tolerance_sec: float = 2.6,
    music: NowPlaying | None = None,
    noisy: bool = False,
    transcript: str = "Yeah I am working on the resume right now.",
    frame_script: list[tuple[float, np.ndarray]] | None = None,
    max_steps: int = 700,
) -> daemon_mod.IppokoDaemon:
    cfg = IppokoConfig()
    cfg.conversation.mode = mode
    d = make_daemon(cfg)
    d._in_session = in_session
    d._listen_ctrl = ListenControl(listen_mode=listen_mode, pause_tolerance_sec=pause_tolerance_sec)
    d._manual_listen_event = threading.Event()
    d._prefix_overlapped_tts = False
    d._noise_floor = AmbientNoiseFloor()
    if noisy:
        for _ in range(100):
            d._noise_floor.observe(0.015)
        assert d._is_noisy_environment()
    d.music.current.return_value = music or NowPlaying(playing=False)
    d.whisper = MagicMock()
    d.whisper.transcribe.return_value = transcript
    d.wake.speech_prob = lambda _f: 0.0
    d.local_brain.evaluate_turn.return_value = SimpleNamespace(action="SEND", reason="llm_send", backchannel="right")
    d.smart_turn = smart_turn
    d._state = DaemonState.RECORDING

    monkeypatch.setattr(daemon_mod.time, "monotonic", clock)
    monkeypatch.setattr(daemon_mod.time, "sleep", lambda _s: None)

    script = list(frame_script) if frame_script is not None else None
    steps = {"n": 0}

    def next_frame(_timeout: float) -> np.ndarray | None:
        steps["n"] += 1
        if steps["n"] > max_steps:
            d._stop_event.set()
            return None
        if script is not None:
            if not script:
                d._stop_event.set()
                return None
            dt, fr = script.pop(0)
            clock.advance(dt)
            return fr
        clock.advance(step_sec)
        return SILENCE_FRAME

    d._next_frame = next_frame  # type: ignore[method-assign]
    return d


class _StubSmartTurn:
    def __init__(self, probs: list[float] | float, *, available: bool = True, complete_threshold: float = 0.60) -> None:
        self._probs = [probs] if isinstance(probs, (int, float)) else list(probs)
        self._available = available
        self._threshold = complete_threshold
        self.calls: list[int] = []

    @property
    def available(self) -> bool:
        return self._available

    def predict(self, audio: np.ndarray) -> SmartTurnPrediction | None:
        idx = min(len(self.calls), len(self._probs) - 1)
        self.calls.append(audio.size)
        val = self._probs[idx]
        if val is None:
            return None
        return SmartTurnPrediction(probability=float(val), complete=float(val) >= self._threshold, latency_ms=11.0)


# --- Preprocessing & Trailing-Cue Helpers -----------------------------------------------------------


def test_truncate_or_pad_audio_left_pads_and_keeps_tail() -> None:
    short = np.arange(100, dtype=np.float32) + 1.0
    padded = truncate_or_pad_audio(short, max_samples=WINDOW_SAMPLES)
    assert padded.shape == (WINDOW_SAMPLES,) and padded.dtype == np.float32
    assert np.all(padded[:-100] == 0.0)
    assert np.array_equal(padded[-100:], short)

    long = np.arange(WINDOW_SAMPLES + 5000, dtype=np.float32)
    trimmed = truncate_or_pad_audio(long, max_samples=WINDOW_SAMPLES)
    assert trimmed.shape == (WINDOW_SAMPLES,)
    assert np.array_equal(trimmed, long[-WINDOW_SAMPLES:])


def test_extract_whisper_log_mel_shape_dtype_and_silence_safety() -> None:
    rng = np.random.default_rng(7)
    speech = (rng.standard_normal(32000) * 0.15).astype(np.float32)
    feats = extract_whisper_log_mel(speech)
    assert feats.shape == (80, 800) and feats.dtype == np.float32
    assert np.all(np.isfinite(feats))

    silence = np.zeros(16000, dtype=np.float32)
    sil_feats = extract_whisper_log_mel(silence)
    assert sil_feats.shape == (80, 800) and sil_feats.dtype == np.float32
    assert np.all(np.isfinite(sil_feats))


def test_extract_whisper_log_mel_matches_transformers_reference() -> None:
    transformers = pytest.importorskip("transformers")
    fe = transformers.WhisperFeatureExtractor(chunk_length=8)
    rng = np.random.default_rng(123)
    wav = (rng.standard_normal(48000) * 0.25).astype(np.float32)
    padded = truncate_or_pad_audio(wav)
    ref = fe(
        padded,
        sampling_rate=16000,
        return_tensors="np",
        padding="max_length",
        max_length=WINDOW_SAMPLES,
        truncation=True,
        do_normalize=True,
    ).input_features[0]
    got = extract_whisper_log_mel(wav, do_normalize=True)
    assert got.shape == ref.shape == (80, 800)
    assert float(np.max(np.abs(ref - got))) < 1e-4


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Yeah I am working on the PR right now.", False),
        ("I'm doing well.", False),
        ("What do you think?", False),
        ("Sounds good", False),
        ("um", True),
        ("uhh...", True),
        ("So I was thinking, um", True),
        ("I wanted to tell you that", True),
        ("First I need to check the logs and", True),
        ("I need to finish the report and then", True),
        ("Okay then.", False),
        ("Because", True),
        ("Wait, should we go to?", False),
    ],
)
def test_has_trailing_incomplete_cue(text: str, expected: bool) -> None:
    assert has_trailing_incomplete_cue(text) is expected


# --- SmartTurnDetector Wrapper & Graceful Fallback --------------------------------------------------


def test_config_example_loads_smart_turn_defaults() -> None:
    example = Path(__file__).resolve().parents[1] / "config.example.toml"
    cfg = load_config(example)
    assert cfg.smart_turn.enabled is True
    assert cfg.smart_turn.min_pause_sec == pytest.approx(1.5)
    assert cfg.smart_turn.extended_think_min_pause_sec == pytest.approx(2.0)
    assert cfg.smart_turn.complete_threshold == pytest.approx(0.60)
    assert cfg.smart_turn.incomplete_threshold == pytest.approx(0.30)


def test_detector_with_mocked_onnx_session_runs_inference() -> None:
    cfg = IppokoConfig()
    session = MagicMock()
    session.get_inputs.return_value = [SimpleNamespace(name="input_features")]
    session.run.return_value = [np.array([[0.89]], dtype=np.float32)]

    det = SmartTurnDetector(cfg, session=session)
    assert det.available is True

    pred = det.predict(SPEECH)
    assert pred is not None
    assert pred.probability == pytest.approx(0.89, abs=1e-5)
    assert pred.complete is True
    assert pred.latency_ms >= 0.0

    feed_dict = session.run.call_args.args[1]
    assert "input_features" in feed_dict
    assert feed_dict["input_features"].shape == (1, 80, 800)
    assert feed_dict["input_features"].dtype == np.float32


def test_detector_too_short_disabled_and_error_fallbacks(tmp_path: Path) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)

    # Disabled config never loads or predicts
    cfg.smart_turn.enabled = False
    det_off = SmartTurnDetector(cfg)
    assert det_off.available is False
    assert det_off.warmup(auto_download=False) is False
    assert det_off.predict(SPEECH) is None

    # Missing model with auto_download=False falls back cleanly
    cfg.smart_turn.enabled = True
    det_missing = SmartTurnDetector(cfg)
    assert det_missing.model_path == tmp_path / "models" / SMART_TURN_FILENAME
    assert det_missing.warmup(auto_download=False) is False
    assert det_missing.available is False
    assert det_missing.predict(SPEECH) is None

    # Custom model path is honored and does not auto-download
    cfg.smart_turn.model_path = str(tmp_path / "custom.onnx")
    assert smart_turn_model_path(cfg) == tmp_path / "custom.onnx"
    det_custom = SmartTurnDetector(cfg)
    assert det_custom.ensure_downloaded() is False

    # Too-short audio and session runtime errors return None cleanly
    session = MagicMock()
    session.get_inputs.return_value = [SimpleNamespace(name="input_features")]
    session.run.side_effect = RuntimeError("ort crash")
    det_err = SmartTurnDetector(cfg, session=session)
    assert det_err.predict(np.zeros(1000, dtype=np.float32)) is None
    assert session.run.call_count == 0
    assert det_err.predict(SPEECH) is None
    assert session.run.call_count == 1


# --- `_listen_with_semantic_gate` Integration Branches ----------------------------------------------


def test_gate_judges_each_pause_once_on_speech_plus_a_short_tail(monkeypatch: pytest.MonkeyPatch) -> None:
    """More silence must never turn an unfinished thought into a finished one; only new speech earns a new verdict."""
    clock = _FakeClock()
    speech_frame = np.full(FRAME_SAMPLES, 0.05, dtype=np.float32)
    st = _StubSmartTurn([0.12, 0.91])
    script = [(0.1, SILENCE_FRAME)] * 20 + [(0.1, speech_frame)] * 5 + [(0.1, SILENCE_FRAME)] * 20
    d = _make_gate_daemon(monkeypatch, clock=clock, smart_turn=st, in_session=True, frame_script=script)
    d.wake.speech_prob = lambda f: 0.9 if float(np.max(np.abs(f))) > 0 else 0.0

    text, reason = d._listen_with_semantic_gate(prefix_audio=SPEECH, triggered_by_wake=False)

    assert (text, reason) == ("Yeah I am working on the resume right now.", "smart_turn:0.91")
    tail = 3 * FRAME_SAMPLES
    assert st.calls == [SPEECH.size + tail, SPEECH.size + 25 * FRAME_SAMPLES + tail]
    assert d.whisper.transcribe.call_count == 1
    d.local_brain.evaluate_turn.assert_not_called()


def test_gate_incomplete_verdict_holds_only_for_the_pause_tolerance(monkeypatch: pytest.MonkeyPatch) -> None:
    """A finished sentence Smart Turn misjudged reaches the LLM gate after pause_tolerance_sec, not 6.5s."""
    clock = _FakeClock(start=100.0)
    d = _make_gate_daemon(monkeypatch, clock=clock, smart_turn=_StubSmartTurn(0.05), in_session=True, pause_tolerance_sec=2.6)
    d.local_brain = FakeLocalModel("SEND", config=d.config)

    text, reason = d._listen_with_semantic_gate(prefix_audio=SPEECH, triggered_by_wake=False)

    assert (text, reason) == ("Yeah I am working on the resume right now.", "local_llm: complete turn")
    assert 2.6 <= clock.t - 100.0 < 2.9


def test_gate_confident_in_session_triggers_fast_and_skips_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _FakeClock(start=100.0)
    st = _StubSmartTurn(0.93)
    d = _make_gate_daemon(monkeypatch, clock=clock, step_sec=0.1, smart_turn=st, in_session=True)
    d.config.stt.model = "accurate-whisper"  # verify Whisper still runs only ONCE

    text, reason = d._listen_with_semantic_gate(prefix_audio=SPEECH, triggered_by_wake=False)

    assert text == "Yeah I am working on the resume right now."
    assert reason == "smart_turn:0.93"
    assert 1.5 <= clock.t - 100.0 < 1.8, "sends right after min_pause_sec (1.5s)"
    assert d.whisper.transcribe.call_count == 1
    assert d.whisper.transcribe.call_args.kwargs["fast"] is False
    d.local_brain.evaluate_turn.assert_not_called()


def test_gate_checkin_extended_think_fast_on_complete_and_patient_on_incomplete(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1) Confident reply after a check-in (pause_tolerance_sec=3.0) sends at ~2.0s, not 3.0s
    clock = _FakeClock(start=200.0)
    st = _StubSmartTurn(0.90)
    d = _make_gate_daemon(
        monkeypatch,
        clock=clock,
        step_sec=0.1,
        smart_turn=st,
        in_session=True,
        listen_mode="extended_think",
        pause_tolerance_sec=3.0,
    )
    text, reason = d._listen_with_semantic_gate(prefix_audio=SPEECH, triggered_by_wake=False)
    assert text == "Yeah I am working on the resume right now."
    assert reason == "smart_turn:0.90"
    assert 2.0 <= clock.t - 200.0 < 2.3, "extended_think leaves ~2s to think, still below 3.0s"
    d.local_brain.evaluate_turn.assert_not_called()

    # 2) Hesitant/incomplete prosody stays patiently listening for >2.0s without calling Whisper or LLM
    clock2 = _FakeClock(start=300.0)
    st2 = _StubSmartTurn(0.10)
    # 25 silence steps (2.5s) then stop
    script = [(0.1, SILENCE_FRAME) for _ in range(25)]
    d2 = _make_gate_daemon(
        monkeypatch,
        clock=clock2,
        smart_turn=st2,
        in_session=True,
        listen_mode="extended_think",
        pause_tolerance_sec=3.0,
        frame_script=script,
    )
    d2._listen_with_semantic_gate(prefix_audio=SPEECH, triggered_by_wake=False)
    assert len(st2.calls) == 1
    d2.local_brain.evaluate_turn.assert_not_called()
    # Whisper only runs at loop exit (max_duration fallback), never during the pause checks
    assert d2.whisper.transcribe.call_count <= 1


def test_gate_fast_path_keeps_non_llm_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1) Self-echo dropped
    clock = _FakeClock()
    d = _make_gate_daemon(
        monkeypatch,
        clock=clock,
        smart_turn=_StubSmartTurn(0.95),
        in_session=True,
        transcript="how is the resume going today",
    )
    d._prefix_overlapped_tts = True
    d._last_assistant_line = "How is the resume going today?"
    assert d._listen_with_semantic_gate(prefix_audio=SPEECH, triggered_by_wake=False) == ("", "self_echo")
    d.local_brain.evaluate_turn.assert_not_called()

    # 2) Stop phrase returns stop_phrase
    clock2 = _FakeClock()
    d2 = _make_gate_daemon(
        monkeypatch,
        clock=clock2,
        smart_turn=_StubSmartTurn(0.95),
        in_session=True,
        transcript="send this right now over and out",
    )
    assert d2._listen_with_semantic_gate(prefix_audio=SPEECH, triggered_by_wake=False) == (
        "send this right now over and out",
        "stop_phrase",
    )
    d2.local_brain.evaluate_turn.assert_not_called()

    # 3) Music/noise artifact dropped once pause >= 1.6s
    clock3 = _FakeClock()
    d3 = _make_gate_daemon(
        monkeypatch,
        clock=clock3,
        smart_turn=_StubSmartTurn(0.95),
        in_session=True,
        transcript="[music]",
    )
    assert d3._listen_with_semantic_gate(prefix_audio=SPEECH, triggered_by_wake=False) == ("", "ignored_noise")
    d3.local_brain.evaluate_turn.assert_not_called()

    # 4) Obvious trailing filler suppresses fast-send and defers to evaluate_turn at llm_min_pause
    clock4 = _FakeClock(start=400.0)
    d4 = _make_gate_daemon(
        monkeypatch,
        clock=clock4,
        step_sec=0.1,
        smart_turn=_StubSmartTurn(0.92),
        in_session=True,
        transcript="So I was thinking, um",
    )
    d4.local_brain.evaluate_turn.return_value = SimpleNamespace(action="SEND", reason="llm_decided")
    text4, reason4 = d4._listen_with_semantic_gate(prefix_audio=SPEECH, triggered_by_wake=False)
    assert (text4, reason4) == ("So I was thinking, um", "llm_decided")
    assert clock4.t - 400.0 >= 1.45
    d4.local_brain.evaluate_turn.assert_called_once()
    assert d4.local_brain.evaluate_turn.call_args.kwargs["smart_turn_complete"] is False


def test_gate_ambient_out_of_session_still_invokes_evaluate_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    # Ambient chatter -> Qwen3-VL says IGNORE even though Smart Turn is confident
    clock = _FakeClock(start=500.0)
    d = _make_gate_daemon(
        monkeypatch,
        clock=clock,
        step_sec=0.1,
        smart_turn=_StubSmartTurn(0.95),
        in_session=False,
        mode="always_on",
        transcript="pass the salt please",
    )
    d.local_brain = FakeLocalModel("IGNORE", config=d.config)
    text, reason = d._listen_with_semantic_gate(prefix_audio=SPEECH, triggered_by_wake=False)
    assert text == "" and reason.startswith("ignored:")

    # Direct question in ambient always_on -> Qwen3-VL says SEND and smart_turn_complete avoids 2.6s hold!
    clock2 = _FakeClock(start=600.0)
    d2 = _make_gate_daemon(
        monkeypatch,
        clock=clock2,
        step_sec=0.1,
        smart_turn=_StubSmartTurn(0.95),
        in_session=False,
        mode="always_on",
        transcript="Dopa what is next on my schedule?",
    )
    d2.local_brain = FakeLocalModel("SEND", config=d2.config)
    text2, reason2 = d2._listen_with_semantic_gate(prefix_audio=SPEECH, triggered_by_wake=False)
    assert text2 == "Dopa what is next on my schedule?"
    assert "smart_turn" in reason2
    assert clock2.t - 600.0 < 1.8


def test_gate_music_and_noisy_room_still_invoke_evaluate_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    # Music playing
    clock = _FakeClock()
    d = _make_gate_daemon(
        monkeypatch,
        clock=clock,
        smart_turn=_StubSmartTurn(0.96),
        in_session=True,
        music=NowPlaying(playing=True, app="Spotify", artist="RHCP", track="Under the Bridge"),
        transcript="Under the bridge downtown is where I drew some blood",
    )
    d.local_brain = FakeLocalModel("IGNORE", config=d.config)
    text, reason = d._listen_with_semantic_gate(prefix_audio=SPEECH, triggered_by_wake=False)
    assert text == "" and reason.startswith("ignored:")

    # Noisy room
    clock2 = _FakeClock()
    d2 = _make_gate_daemon(
        monkeypatch,
        clock=clock2,
        smart_turn=_StubSmartTurn(0.96),
        in_session=True,
        noisy=True,
        transcript="Can I get an oat milk latte",
    )
    d2.local_brain = FakeLocalModel("IGNORE", config=d2.config)
    text2, reason2 = d2._listen_with_semantic_gate(prefix_audio=SPEECH, triggered_by_wake=False)
    assert text2 == "" and reason2.startswith("ignored:")


def test_gate_long_monologue_invokes_evaluate_turn_for_backchannel(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _FakeClock(start=700.0)
    # Smart Turn says incomplete during a 16s monologue pause (triggering backchannel at 3s), then complete when finished
    st = _StubSmartTurn([0.15, 0.92])
    speech_frame = np.full(FRAME_SAMPLES, 0.05, dtype=np.float32)
    long_prefix = np.full(16000 * 16, 0.05, dtype=np.float32)  # 16s >= backchannel_min_speech_sec (15s)
    d = _make_gate_daemon(
        monkeypatch,
        clock=clock,
        smart_turn=st,
        in_session=True,
        frame_script=[(0.5, SILENCE_FRAME)] * 7 + [(0.1, speech_frame)] * 5 + [(0.5, SILENCE_FRAME)] * 4,
        transcript="So I spent all morning debugging the cache invalidation layer",
    )
    d.wake.speech_prob = lambda f: 0.9 if float(np.max(np.abs(f))) > 0 else 0.0
    d.local_brain.evaluate_turn.return_value = SimpleNamespace(action="BACKCHANNEL", backchannel="right", reason="brain_dump")

    text, reason = d._listen_with_semantic_gate(prefix_audio=long_prefix, triggered_by_wake=False)

    assert text == "So I spent all morning debugging the cache invalidation layer"
    assert reason == "smart_turn:0.92"
    d.tts.play_backchannel.assert_called_once_with("right", blocking=True)
    d.local_brain.evaluate_turn.assert_called_once()
    assert d.local_brain.evaluate_turn.call_args.kwargs["backchannels_allowed"] is True


def test_gate_mid_confidence_defers_to_evaluate_turn_tie_breaker(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _FakeClock(start=800.0)
    st = _StubSmartTurn(0.45)  # between incomplete (0.30) and complete (0.60)
    d = _make_gate_daemon(monkeypatch, clock=clock, step_sec=0.1, smart_turn=st, in_session=True)
    d.local_brain.evaluate_turn.return_value = SimpleNamespace(action="SEND", reason="llm_tiebreak")

    text, reason = d._listen_with_semantic_gate(prefix_audio=SPEECH, triggered_by_wake=False)

    assert (text, reason) == ("Yeah I am working on the resume right now.", "llm_tiebreak")
    assert clock.t - 800.0 >= 1.45, "mid-confidence waits for normal llm_min_pause before tie-breaking"
    d.local_brain.evaluate_turn.assert_called_once()
    assert d.local_brain.evaluate_turn.call_args.kwargs["smart_turn_complete"] is False


def test_gate_long_pause_flush_overrides_persistent_incomplete(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _FakeClock(start=900.0)
    st = _StubSmartTurn(0.08)  # stays low forever
    d = _make_gate_daemon(
        monkeypatch,
        clock=clock,
        step_sec=0.5,
        smart_turn=st,
        in_session=True,
        pause_tolerance_sec=2.6,
        transcript="Here is my whole update for today",
    )
    d.local_brain.evaluate_turn.return_value = SimpleNamespace(action="WAIT", reason="still_unsure")

    text, reason = d._listen_with_semantic_gate(prefix_audio=SPEECH, triggered_by_wake=False)

    assert text == "Here is my whole update for today"
    assert reason == "long_pause_flush"
    assert clock.t - 900.0 >= 12.0
    assert d.local_brain.evaluate_turn.call_count >= 1


def test_gate_graceful_fallback_when_smart_turn_unavailable_or_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _FakeClock(start=1000.0)
    d = _make_gate_daemon(
        monkeypatch,
        clock=clock,
        step_sec=0.1,
        smart_turn=_StubSmartTurn([None]),
        in_session=True,
    )
    d.local_brain.evaluate_turn.return_value = SimpleNamespace(action="SEND", reason="fallback_llm")

    text, reason = d._listen_with_semantic_gate(prefix_audio=SPEECH, triggered_by_wake=False)
    assert (text, reason) == ("Yeah I am working on the resume right now.", "fallback_llm")
    assert clock.t - 1000.0 >= 1.45
    d.local_brain.evaluate_turn.assert_called_once()


def test_gate_standby_quiet_followup_fast_sends_while_noisy_followup_keeps_llm_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Quiet standby follow-up window (active conversation after wake): fast-sends via Smart Turn instead of waiting 4-6s
    clock = _FakeClock(start=1050.0)
    d = _make_gate_daemon(
        monkeypatch,
        clock=clock,
        step_sec=0.1,
        smart_turn=_StubSmartTurn(0.95),
        in_session=True,
        mode="wake_word",
        transcript="Yeah, what is your favorite anime?",
    )
    text, reason = d._listen_with_semantic_gate(prefix_audio=SPEECH, triggered_by_wake=False)
    assert text == "Yeah, what is your favorite anime?"
    assert reason == "smart_turn:0.95"
    assert clock.t - 1050.0 < 1.8
    d.local_brain.evaluate_turn.assert_not_called()

    # Noisy standby follow-up window: must still run Qwen3-VL so IGNORE is respected
    clock_noisy = _FakeClock()
    d_noisy = _make_gate_daemon(
        monkeypatch,
        clock=clock_noisy,
        smart_turn=_StubSmartTurn(0.95),
        in_session=True,
        mode="wake_word",
        noisy=True,
        transcript="Sorry there they came back where were doing today",
    )
    d_noisy.local_brain = FakeLocalModel("IGNORE", config=d_noisy.config)
    text_n, reason_n = d_noisy._listen_with_semantic_gate(prefix_audio=SPEECH, triggered_by_wake=False)
    assert text_n == "" and reason_n.startswith("ignored:")

    # Explicit wake-word with one-breath request in a quiet room: fast-sends via Smart Turn
    clock2 = _FakeClock(start=1100.0)
    d2 = _make_gate_daemon(
        monkeypatch,
        clock=clock2,
        step_sec=0.1,
        smart_turn=_StubSmartTurn(0.94),
        in_session=False,
        mode="wake_word",
        transcript="Dopa what time is my dentist appointment?",
    )
    text2, reason2 = d2._listen_with_semantic_gate(prefix_audio=SPEECH, triggered_by_wake=True, chime_guard_sec=0.28)
    assert text2 == "Dopa what time is my dentist appointment?"
    assert reason2 == "smart_turn:0.94"
    assert clock2.t - 1100.0 < 1.8
    d2.local_brain.evaluate_turn.assert_not_called()


def test_gate_bare_wake_word_never_cuts_off_and_waits_for_request(monkeypatch: pytest.MonkeyPatch) -> None:
    """Saying 'Hey Dopa' and pausing for the chime must NOT cut off; it waits for the actual request."""
    clock = _FakeClock(start=1200.0)
    speech_frame = np.full(FRAME_SAMPLES, 0.05, dtype=np.float32)
    # 2s silence after 'Hey Dopa' (bare wake word cleared), then 0.5s speech ('how are you doing?'), then silence
    script = (
        [(0.1, SILENCE_FRAME)] * 20
        + [(0.1, speech_frame)] * 5
        + [(0.1, SILENCE_FRAME)] * 20
    )
    d = _make_gate_daemon(
        monkeypatch,
        clock=clock,
        smart_turn=_StubSmartTurn(0.96),
        in_session=False,
        mode="wake_word",
        frame_script=script,
    )
    d.wake.speech_prob = lambda f: 0.9 if float(np.max(np.abs(f))) > 0 else 0.0
    transcripts = iter(["Hey Dopa.", "how are you doing?"])
    d.whisper.transcribe.side_effect = lambda *_a, **_kw: next(transcripts)

    text, reason = d._listen_with_semantic_gate(prefix_audio=SPEECH, triggered_by_wake=True, chime_guard_sec=0.28)

    assert text == "how are you doing?"
    assert reason == "smart_turn:0.96"
    d.local_brain.evaluate_turn.assert_not_called()


@pytest.mark.parametrize(("listen_mode", "thinking_sec"), [("conversation", 1.3), ("extended_think", 1.8)])
def test_gate_leaves_room_to_think_between_finished_sentences(
    monkeypatch: pytest.MonkeyPatch, listen_mode: str, thinking_sec: float
) -> None:
    """2026-12-02 19:57: a check-in reply was sent 0.85s after its first sentence, and the next one after 0.45s."""
    speech_frame = np.full(FRAME_SAMPLES, 0.05, dtype=np.float32)
    script = (
        [(0.1, speech_frame)] * 5 + [(0.1, SILENCE_FRAME)] * round(thinking_sec * 10)
        + [(0.1, speech_frame)] * 5 + [(0.1, SILENCE_FRAME)] * 25
    )
    d = _make_gate_daemon(
        monkeypatch, clock=_FakeClock(), smart_turn=_StubSmartTurn(0.95), listen_mode=listen_mode, frame_script=script
    )
    d.wake.speech_prob = lambda f: 0.9 if float(np.max(np.abs(f))) > 0 else 0.0

    _, reason = d._listen_with_semantic_gate(prefix_audio=SPEECH, triggered_by_wake=False)

    assert reason == "smart_turn:0.95"
    heard = d.whisper.transcribe.call_args.args[0]
    assert d.whisper.transcribe.call_count == 1 and np.count_nonzero(heard) == SPEECH.size + 10 * FRAME_SAMPLES


@pytest.mark.parametrize(("peak", "dip", "noisy"), [(0.05, 0.012, False), (0.012, 0.011, True)])
def test_a_long_turn_never_teaches_the_noise_floor_the_users_own_voice(
    monkeypatch: pytest.MonkeyPatch, peak: float, dip: float, noisy: bool
) -> None:
    """2026-12-02 19:58:10: steady talking read as a noisy room and raised the speech threshold. Distant chatter still counts."""
    talk = [np.full(FRAME_SAMPLES, level, dtype=np.float32) for level in (peak, peak, dip)]
    d = _make_gate_daemon(
        monkeypatch, clock=_FakeClock(), smart_turn=_StubSmartTurn(0.1), frame_script=[(0.08, talk[i % 3]) for i in range(600)]
    )
    d.wake.speech_prob = lambda _f: 0.9
    for _ in range(375):
        d._noise_floor.observe(0.001)
    monkeypatch.setattr(d.config.conversation, "max_utterance_seconds", 46.0)

    d._listen_with_semantic_gate(prefix_audio=SPEECH, triggered_by_wake=False)

    assert d._is_noisy_environment() is noisy


@pytest.mark.parametrize("mode", ["conversation", "extended_think", "confirm"])
def test_standby_reply_window_keeps_the_pacing_the_hub_chose(mode: str) -> None:
    cfg = IppokoConfig()
    cfg.conversation.mode = "wake_word"
    d = make_daemon(cfg)
    d._reply_window(ListenControl(listen_mode=mode, session_timeout_sec=180, pause_tolerance_sec=4.0))
    assert d._in_session and d._listen_ctrl.listen_mode == mode
    assert d._listen_ctrl.session_timeout_sec == cfg.conversation.standby_reply_window_sec


def _long_reply_daemon(
    monkeypatch: pytest.MonkeyPatch, clock: _FakeClock, *, level: float, noisy: bool = False, talk_sec: float = 15.0, **kw: object
) -> daemon_mod.IppokoDaemon:
    """Standby reply window, opened 8s ago, in which someone now talks at `level` for `talk_sec`. Qwen3-VL says IGNORE."""
    talk = [(0.08, np.full(FRAME_SAMPLES, level, dtype=np.float32))] * round(talk_sec / 0.08)
    d = _make_gate_daemon(
        monkeypatch, clock=clock, smart_turn=_StubSmartTurn(0.45), mode="wake_word", noisy=noisy,
        frame_script=talk + [(0.1, SILENCE_FRAME)] * 60, **kw,
    )
    d.wake.speech_prob = lambda f: 0.9 if float(np.max(np.abs(f))) > 0 else 0.0
    d.local_brain = FakeLocalModel("IGNORE", config=d.config)
    d._listen_ctrl.session_timeout_sec = d.config.conversation.standby_reply_window_sec
    d._session_last_activity = clock() - 8.0
    d._respond = MagicMock(return_value=None)
    d._play = MagicMock()
    return d


@pytest.mark.parametrize("noisy", [False, True])
def test_fifteen_seconds_of_clear_talking_is_always_answered(monkeypatch: pytest.MonkeyPatch, noisy: bool) -> None:
    """2026-12-02 18:19:41: a 15s reply was judged background and the window closed in the same instant, without thinking."""
    d = _long_reply_daemon(monkeypatch, _FakeClock(), level=0.06, noisy=noisy)

    d._run_conversational_turn(prefix_audio=SPEECH, play_ack=False, triggered_by_wake=False)

    d._respond.assert_called_once()


def test_distant_chatter_in_standby_is_still_ignored_and_does_not_hold_the_window_open(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _FakeClock()
    d = _long_reply_daemon(monkeypatch, clock, level=0.013)

    d._run_conversational_turn(prefix_audio=SPEECH, play_ack=False, triggered_by_wake=False)
    d._check_session_timeout()

    d._respond.assert_not_called()
    assert not d._in_session


def test_window_restarts_when_the_user_talked_but_no_words_came_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """The silence timer must not run while the user talks: a failed transcription leaves them the window to repeat it."""
    clock = _FakeClock()
    d = _long_reply_daemon(monkeypatch, clock, level=0.06, transcript="")

    d._run_conversational_turn(prefix_audio=SPEECH, play_ack=False, triggered_by_wake=False)
    d._check_session_timeout()
    assert d._in_session, "still listening right after the failed turn"

    clock.advance(d.config.conversation.standby_reply_window_sec + 1)
    d._check_session_timeout()
    assert not d._in_session, "silence after that closes it"


def test_standby_tells_the_gate_how_noisy_the_room_really_is(monkeypatch: pytest.MonkeyPatch) -> None:
    """Claiming every standby room is noisy made Qwen3-VL drop real replies as background chatter."""
    d = _make_gate_daemon(monkeypatch, clock=_FakeClock(), smart_turn=_StubSmartTurn(0.45), in_session=True, mode="wake_word")
    brain = d.local_brain = FakeLocalModel("SEND", config=d.config)

    d._listen_with_semantic_gate(prefix_audio=SPEECH, triggered_by_wake=False)

    assert "noisy_environment=false" in brain.prompts[0][1]


def test_gate_hides_music_and_noise_from_the_model_once_the_name_is_heard() -> None:
    music = NowPlaying(playing=True, app="Spotify", artist="RHCP", track="Under the Bridge")
    for text, mentioned in (("Hey Dopa, skip this song.", False), ("skip this song", True)):
        brain = FakeLocalModel("SEND")
        brain.evaluate_turn(text, assistant_name="Dopa", in_session=False, now_playing=music, noisy_environment=True)
        prompt = brain.prompts[0][1]
        assert ("Under the Bridge" in prompt) is mentioned and ("noisy_environment=true" in prompt) is mentioned


@pytest.mark.integration
def test_real_qwen_gate_tells_finished_replies_from_unfinished_ones() -> None:
    """The gate once answered WAIT to nearly every finished statement, holding each reply for 6.5s."""
    brain = LocalBrain(IppokoConfig())
    assert brain.warmup()
    for text, expected in (
        ("I'm working on the resume right now.", "SEND"),
        ("Well, you know I love chatting with you.", "SEND"),
        ("Yeah, what is your favorite anime?", "SEND"),
        ("So the first thing I need is", "WAIT"),
        ("I was going to the store because I", "WAIT"),
    ):
        got = brain.evaluate_turn(text, assistant_name="Dopa", in_session=True, pause_sec=2.7, last_assistant_line="What have you been up to?")
        assert got.action == expected, (text, got)


@pytest.mark.integration
def test_real_smart_turn_v3_onnx_smoke() -> None:
    from helpers import synth_phrase

    cfg = load_config()
    det = SmartTurnDetector(cfg)
    if not det.model_path.is_file():
        pytest.skip(f"Smart Turn ONNX model not cached at {det.model_path}")
    assert det.warmup(auto_download=False) is True

    complete = det.predict(synth_phrase("Can you remind me at three?", voice="Daniel", pad_sec=0.45))
    incomplete = det.predict(synth_phrase("So I was thinking, um", voice="Daniel", pad_sec=0.45))
    assert complete is not None and incomplete is not None
    assert complete.probability >= cfg.smart_turn.complete_threshold
    assert incomplete.probability < cfg.smart_turn.incomplete_threshold


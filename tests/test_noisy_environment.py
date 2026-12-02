"""2026-12-01 coffee-shop bugs: Whisper repetition loops, high-temp gibberish, false repeat wakes, and noisy-room loops."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from helpers import FakeLocalModel, feed, make_daemon, synth_phrase
from ippoko.audio import AmbientNoiseFloor
from ippoko.config import IppokoConfig
from ippoko.music import looks_like_music_noise
from ippoko.stt import (
    WhisperEngine,
    clean_whisper_result,
    has_repetition_loop,
    is_hallucination,
    judge_wake,
    needs_prompted_wake_check,
)
from ippoko.wake import FRAME_SAMPLES

# --- 1. Repetition loops & Whisper segment quality boundary ---------------------------------------


@pytest.mark.parametrize(
    ("text", "filtered"),
    [
        # 2026-12-01 09:42:58
        ("Yeah that right here like Stacey covers here because she couldn't handle anything else "
         + "she couldn't handle everything else " * 25, True),
        # 2026-12-01 09:54:15 (compression ratio 2.11 < 2.4, still a 5x phrase loop)
        ("Bring some Panthers together for quarterfinals at quarterfinals at quarterfinals at quarterfinals at "
         "quarterfinals at quarter mog", True),
        # 2026-12-01 10:07:51
        ("Assistant servant participant Hello chicken Hello rider Amber confronting " + "Zoo " * 150, True),
        ("We have a big Q1C. " * 20, True),  # 2026-11-30 16:27:33
        # 2026-11-29 10:19:07 & 10:35:21
        ("Ugh. It's d B. D. " + "A. " * 40, True),
        ("that's not had to be any more. It's not. probable. " + "No. " * 40, True),
        ("Ah well say terrific fingers yea yea yea yea yea", True),  # cafe wake gibberish loop
        # Natural human speech with emphasis is never filtered
        ("Go go go. Okay. Okay. Okay. Wait. Wait. Let me think.", False),
        ("No, no, no, stop, wait.", False),
        ("Yeah, yeah, yeah, I know what you mean.", False),
        ("Okay, okay, I'm getting up now.", False),
        ("I'm at a cafe right now for basically most of the day. So you'll hear a lot of noises nearby.", False),
        ("I don't know what you mean. Which repeated word can you be more specific?", False),
    ],
)
def test_repetition_loops_from_real_logs_are_filtered(text: str, filtered: bool) -> None:
    assert has_repetition_loop(text) is filtered
    assert is_hallucination(text) is filtered
    assert looks_like_music_noise(text) is filtered


def _seg(text: str, logprob: float, ratio: float, no_speech: float | None = None) -> dict:
    seg = {"text": text, "avg_logprob": logprob, "compression_ratio": ratio}
    return seg if no_speech is None else {**seg, "no_speech_prob": no_speech}


REAL = "Thanks for checking in. I am comparing different versions of the portfolio site."


@pytest.mark.parametrize(
    ("text", "segments", "kept"),
    [
        # Failed compression ratio fallback (temp=1.0)
        ("Did you see that? " + "It's her name. " * 20,
         [_seg("Did you see that?", -0.83, 7.32), _seg("It's her name.", -0.83, 7.32)], ""),
        # Failed logprob fallback (random word salad at temp=1.0)
        ("Often sizeMI Pow Sang Kas rated", [_seg("Often sizeMI Pow Sang Kas rated", -1.42, 0.79)], ""),
        # fp16 NaN avg_logprob (IEEE-754 nan < -1.0 is False in mlx_whisper)
        ("She was already! She was already!", [_seg("She was already!", math.nan, 1.13)], ""),
        # 2026-11-30 10:46:48: real speech in window 1, trailing "Okay." hallucination loop in window 2
        (REAL + " " + "Okay. " * 25, [_seg(REAL, -0.25, 1.08)] + [_seg("Okay.", -0.5, 5.2)] * 25, REAL),
        # Trailing repeated identical segments even with moderate compression_ratio are stripped
        (REAL + " " + "Okay. " * 6, [_seg(REAL, -0.25, 1.08)] + [_seg("Okay.", -0.5, 1.8)] * 6, REAL),
        # Real whisper-small on reverberant "Hey Mika": a short proper noun survives a low logprob when speech is clear
        ("Tymeika", [_seg("Tymeika", -1.30, 0.47, no_speech=0.09)], "Tymeika"),
        ("Mika", [_seg("Mika", -1.20, 0.4, no_speech=0.78)], ""),  # high no_speech_prob is still dropped
    ],
)
def test_whisper_segment_quality_drops_failed_fallback_and_keeps_real_speech(text: str, segments: list, kept: str) -> None:
    assert clean_whisper_result({"text": text, "segments": segments}) == kept


@pytest.mark.integration
def test_real_whisper_drops_cafe_babble_loop_and_keeps_speech_in_cafe(tmp_path: Path) -> None:
    """Real MLX Whisper: distant cafe babble that previously looped 28x now returns '', while user speech passes."""
    whisper = WhisperEngine(IppokoConfig(root_dir=tmp_path).stt)
    rng = np.random.default_rng(42)
    voices = (
        synth_phrase("Did you see the game last night the panthers are going to the quarterfinals", voice="Daniel"),
        synth_phrase("Can I get an oat milk latte and a croissant please thanks so much", voice="Samantha"),
        synth_phrase("She couldn't handle everything else going on at work this week honestly", voice="Victoria"),
    )
    length = max(len(v) for v in voices) + 16000
    babble = np.zeros(length, dtype=np.float32)
    for i, v in enumerate(voices):
        babble[i * 3500 : i * 3500 + len(v)] += v * 0.12
    murmur = np.convolve(rng.standard_normal(length), np.ones(20) / 20, "same").astype(np.float32) * 0.03
    assert whisper.transcribe(babble * 0.2 + murmur * 0.6, fast=True, initial_prompt="Hey Mika. Mika.") == ""

    # User speaking over cafe background (+12dB SNR) still transcribes cleanly
    user = synth_phrase("I'm working on the resume right now.")
    sig = np.concatenate([np.zeros(8000), user / (float(np.sqrt(np.mean(user**2))) + 1e-9) * 0.08, np.zeros(8000)])
    bed = babble + murmur
    bed = bed / (float(np.sqrt(np.mean(bed**2))) + 1e-9)
    heard = whisper.transcribe((sig + np.resize(bed, len(sig)) * 0.02).astype(np.float32), fast=True, initial_prompt="Hey Mika. Mika.")
    assert "resume" in heard.lower(), f"Expected real speech in cafe noise, got {heard!r}"


# --- 2. Wake near-miss rejects multi-word cafe chatter --------------------------------------------


@pytest.mark.parametrize(
    ("prompted", "unprompted", "name", "method"),
    [
        # Real false wakes from 2026-12-01 wake_log.jsonl
        ("Mika.", "Whether there's space changing decisions happen isn't easy because effort matters moveerkmany", "Mika", None),
        ("Okay Mika.", "Yeah I love these DIY skate239Mil Saturn yea Yah Yah Yah", "Mika", None),
        ("Mika.", "Right nowcl sobbing sounds ah bye", "Mika", None),
        ("Mika.", "Sometimes everyone tomorrow starts entering near finally chimney rides let them captured", "Mika", None),
        ("Okay Mika.", "ding bed 24 deleted piano activation columns background yeaonde PCs yea", "Mika", None),
        ("Okay Mika.", "sponsored from regret Harry Styles marksborn attending troph", "Mika", None),
        # 2026-12-01 14:13:59 & 14:14:13: three-word near misses wake on a repeat
        ("And Mika.", "and meet up.", "Mika", "near_miss"),
        ("Just Mika.", "Just make a", "Mika", "near_miss"),
        ("A.", "hello", "A", None),  # a one-letter assistant name does not crash
    ],
)
def test_wake_judge_near_misses(prompted: str, unprompted: str, name: str, method: str | None) -> None:
    match = judge_wake(prompted, unprompted, name)
    assert (match.method if match else None) == method


def test_one_letter_assistant_name_does_not_crash_the_prompted_check() -> None:
    assert needs_prompted_wake_check("hello", "A") in (True, False)


# --- 3. Adaptive ambient noise floor --------------------------------------------------------------


def test_ambient_noise_floor_adapts_to_cafe_and_recovers_in_quiet_room() -> None:
    nf = AmbientNoiseFloor()

    def observe(*levels: float) -> None:
        for i in range(400):
            nf.observe(levels[i % len(levels)])

    # Before enough samples, quiet defaults apply
    assert not nf.is_noisy and nf.speech_rms_threshold(0.009) == pytest.approx(0.009)
    observe(0.060, *[0.001] * 9)  # quiet home room (~0.001 ambient with occasional loud speech spikes)
    assert not nf.is_noisy and nf.speech_rms_threshold(0.009) == pytest.approx(0.009)
    observe(0.011)  # walk into a noisy cafe (~0.011 ambient chatter)
    assert nf.is_noisy
    thresh = nf.speech_rms_threshold(0.009)
    assert thresh > 0.018, f"Expected raised threshold in cafe, got {thresh}"
    assert thresh < 0.045, "Close-mic user speech must remain well above threshold"
    # Hysteresis: brief cafe lull to 0.004 stays noisy, quiet room (~0.001) resets
    observe(0.004)
    assert nf.is_noisy
    observe(0.001)
    assert not nf.is_noisy and nf.speech_rms_threshold(0.009) == pytest.approx(0.009)


def test_take_queued_speech_ignores_ambient_cafe_chatter_but_keeps_user_voice() -> None:
    d = make_daemon(_noise_floor=AmbientNoiseFloor(), wake=type("W", (), {"speech_prob": staticmethod(lambda _f: 0.9)})())
    d.config.assistant.name = "Mika"
    for _ in range(400):  # a noisy cafe ambient floor (~0.011 RMS)
        d._noise_floor.observe(0.011)
    feed(d, 0.012, 20)  # ambient cafe frames while Mika is thinking: dropped
    assert d._take_queued_speech() is None
    feed(d, 0.055, 10)  # the user speaking close to the mic: kept
    kept = d._take_queued_speech()
    assert kept is not None and kept.size >= 10 * FRAME_SAMPLES


# --- 4. Local turn gate respects IGNORE in noisy environment --------------------------------------


@pytest.mark.parametrize(
    ("text", "noisy", "action"),
    [
        ("No, I'm not sick", False, "SEND"),  # quiet room mid-session: a real reply is never dropped
        ("Often sizeMI Pow Sang Kas rated", True, "IGNORE"),  # noisy cafe mid-session: the model's IGNORE stands
        ("Mika, open my resume", True, "SEND"),  # addressing Mika by name still overrides IGNORE in a noisy cafe
    ],
)
def test_gate_respects_ignore_in_noisy_environment_even_mid_session(text: str, noisy: bool, action: str) -> None:
    turn = FakeLocalModel("IGNORE").evaluate_turn(
        text, in_session=True, noisy_environment=noisy, assistant_name="Mika", listen_mode="conversation",
        pause_sec=3.0, pause_tolerance_sec=2.6,
    )
    assert turn.action == action

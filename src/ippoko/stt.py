from __future__ import annotations

import logging
import math
import re
import sys
import threading
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import groupby
from typing import Any

import numpy as np

from ippoko.config import SttConfig
from ippoko.models import speech_engine_for

log = logging.getLogger("ippoko.stt")

# Whisper hallucinates these on pure silence/noise
HALLUCINATION_PHRASES = {
    "",
    "you",
    "thank you",
    "thank you.",
    "thanks for watching",
    "thanks for watching.",
    "bye",
    "bye.",
    "...",
    ".",
}

_LEAD_IN = r"hey|hi|yo|okay|ok|uh|oh|ay|a"


def _name_pattern(assistant_name: str = "Dopa") -> str:
    clean = (assistant_name or "Dopa").strip()
    return r"dop(?:a|ah)" if clean.lower() == "dopa" else re.escape(clean)


def contains_wake_word(text: str, assistant_name: str = "Dopa") -> bool:
    return bool(
        re.search(rf"\b(?:(?:{_LEAD_IN}|hello|ah)\s+)?{_name_pattern(assistant_name)}\b", text or "", re.IGNORECASE)
    )


def strip_leading_wake_word(text: str, assistant_name: str = "Dopa") -> str:
    pat = re.compile(rf"^\s*(?:(?:{_LEAD_IN})\s+)?{_name_pattern(assistant_name)}\b[\s,.:;!?-]*", re.IGNORECASE)
    cleaned = (text or "").strip()
    for _ in range(4):
        cleaned, before = pat.sub("", cleaned, count=1).strip(), cleaned
        if cleaned == before:
            break
    return cleaned


def split_at_stop_phrase(text: str, stop_phrase: str = "over and out") -> tuple[bool, str]:
    phrase = stop_phrase.strip()
    if phrase.lower() == "over and out":
        pattern = re.compile(r"\bover\s*(?:(?:and|&|n|'n'?)\s*out|now)\b[\s.!?]*$", re.IGNORECASE)
    elif phrase:
        pattern = re.compile(r"\b" + r"\s+".join(map(re.escape, phrase.split())) + r"\b[\s.!?]*", re.IGNORECASE)
    else:
        pattern = re.compile(r"$^")
    m = pattern.search(text or "")
    if not m:
        return False, (text or "").strip()
    return True, text[: m.start()].strip().rstrip(",;:-")


# mlx_whisper's temperature fallbacks; it returns the last one's segments even when every fallback fails
_WHISPER_TEMPERATURES = (0.0, 0.2, 0.4, 0.6)


def has_repetition_loop(text: str) -> bool:
    words = re.findall(r"[a-z0-9']+", (text or "").lower())
    n = len(words)
    if n < 5:
        return False
    if any(sum(1 for _ in run) >= 5 for _, run in groupby(words)):
        return True
    return any(
        words[i : i + k] == words[i + k : i + 2 * k] == words[i + 2 * k : i + 3 * k]
        for k in range(2, min(9, n // 3 + 1))
        for i in range(n - 3 * k + 1)
    )


def _drop_repeated_segments(segments: list[str]) -> list[str]:
    runs = (list(run) for _, run in groupby(segments, key=lambda s: re.sub(r"[^a-z0-9']+", " ", s.lower()).strip()))
    return [seg for run in runs if len(run) < 4 for seg in run]


def _segment_ok(seg: Mapping[str, object]) -> bool:
    text = str(seg.get("text", "")).strip()
    stats = {
        k: v
        for k in ("compression_ratio", "no_speech_prob", "avg_logprob")
        if isinstance(v := seg.get(k), (int, float))
    }
    if not text or not all(math.isfinite(v) for v in stats.values()):
        return False
    # Short proper nouns ("Dopa", "Hey Dopa") score low unprompted; allow -1.45 when speech is clearly present
    short_speech = 1 <= len(re.findall(r"[A-Za-z0-9']+", text)) <= 2 and stats.get("no_speech_prob", 1.0) < 0.5
    return (
        stats.get("compression_ratio", 0.0) <= 2.4
        and stats.get("no_speech_prob", 0.0) < 0.75
        and stats.get("avg_logprob", 0.0) >= (-1.45 if short_speech else -1.0)
        and not has_repetition_loop(text)
    )


def clean_whisper_result(result: Mapping[str, object]) -> str:
    segments = result.get("segments")
    if isinstance(segments, Sequence) and not isinstance(segments, (str, bytes)) and segments:
        kept = [str(seg.get("text", "")).strip() for seg in segments if isinstance(seg, Mapping) and _segment_ok(seg)]
        text = " ".join(_drop_repeated_segments(kept)).strip()
    else:
        text = str(result.get("text", "")).strip()
    return "" if is_hallucination(text) else text


def is_hallucination(text: str) -> bool:
    clean = (text or "").strip().lower()
    return clean in HALLUCINATION_PHRASES or has_repetition_loop(clean)


@dataclass(frozen=True)
class NameMatch:
    token: str
    method: str
    distance: int | None

    @property
    def wakes(self) -> bool:
        return self.method != "near_miss"


def _sound_key(word: str) -> str:
    key = re.sub(r"ck|c|q", "k", word.lower())
    key = re.sub(r"ee|ea|ei|ie|y", "i", key)
    key = re.sub(r"(.)\1+", r"\1", key)
    return key[:-1] if len(key) > 1 and key.endswith("h") else key


def _edit_distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def _name_shape_distance(key: str, target: str) -> int | None:
    best = None
    for glue in range(5):
        rest = key[glue:]
        if not rest or len(rest) < len(target) - 1 or len(key) > len(target) + 4:
            break
        if rest[0] == target[0] or {rest[0], target[0]} == {"m", "n"}:
            d = _edit_distance(rest[: len(target)], target)
            best = d if best is None else min(best, d)
    return best


def needs_prompted_wake_check(plain: str, assistant_name: str = "Dopa") -> bool:
    name = (assistant_name or "Dopa").strip()
    return bool(plain) and " " not in name and judge_wake(name, plain, name) is not None


def judge_wake(prompted: str, plain: str, assistant_name: str = "Dopa") -> NameMatch | None:
    name = (assistant_name or "Dopa").strip()
    exact = re.search(rf"\b{_name_pattern(name)}\b", plain or "", re.IGNORECASE)
    if exact:
        return NameMatch(exact.group(0), "exact", 0)
    if " " in name:
        return None
    target = _sound_key(name)
    words = re.findall(r"[A-Za-z]+", plain or "")
    for word in words:
        key = _sound_key(word)
        if key[:1] == target[:1] and len(key) >= len(target) and (d := _edit_distance(key, target)) <= 1:
            return NameMatch(word, "sounds_like", d)
    if not re.fullmatch(rf"\W*(?:[A-Za-z']{{1,6}}\W+)?{_name_pattern(name)}\W*", prompted or "", re.IGNORECASE):
        return None
    shaped = [(d, w) for w in words if (d := _name_shape_distance(_sound_key(w), target)) is not None]
    if not 1 <= len(words) <= 3 or not shaped:
        return None
    best_d, best_w = min(shaped)
    if best_d > 2:
        return None
    return NameMatch(best_w, "bare_call" if best_d <= 1 else "near_miss", best_d)


def _free_mlx_memory() -> None:
    try:
        import mlx.core as mx

        mx.clear_cache()
    except Exception as exc:
        log.debug("Could not clear the MLX cache: %s", exc)


def _drop_mlx_whisper_model() -> None:
    """mlx_whisper keeps its last model in a class attribute until another Whisper model replaces it."""
    holder = getattr(sys.modules.get("mlx_whisper.transcribe"), "ModelHolder", None)
    if holder is not None:
        holder.model = holder.model_path = None


class WhisperEngine:
    """Speech to text with the configured model, on mlx-audio (Cohere Transcribe) or mlx-whisper (Whisper)."""

    def __init__(self, config: SttConfig) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._warmed = ""
        self._mlx_audio_model: tuple[str, Any] | None = None

    @property
    def supports_initial_prompt(self) -> bool:
        return speech_engine_for(self.config.model) == "mlx_whisper"

    def warmup(self) -> None:
        model = self.config.model
        if self._warmed == model:
            return
        try:
            self.transcribe(np.zeros(16000, dtype=np.float32))
            self._warmed = model
        except Exception as exc:
            log.warning("Speech model warmup warning: %s", exc)

    def transcribe(self, audio_f32: np.ndarray, *, initial_prompt: str | None = None) -> str:
        if audio_f32.size < 1600:
            return ""
        audio = np.asarray(audio_f32, dtype=np.float32).reshape(-1)
        model = self.config.model
        with self._lock:
            if speech_engine_for(model) == "mlx_audio":
                return self._transcribe_mlx_audio(model, audio)
            self._drop_mlx_audio_model()
            return self._transcribe_mlx_whisper(model, audio, initial_prompt)

    def _drop_mlx_audio_model(self) -> None:
        if self._mlx_audio_model is not None:
            self._mlx_audio_model = None
            _free_mlx_memory()

    def _transcribe_mlx_audio(self, model: str, audio: np.ndarray) -> str:
        if self._mlx_audio_model is None or self._mlx_audio_model[0] != model:
            self._mlx_audio_model = None
            _drop_mlx_whisper_model()
            _free_mlx_memory()
            from mlx_audio.stt import load

            self._mlx_audio_model = (model, load(model))
        # Verbatim keeps trailing "uh"/"um" for the turn gate; a fixed language avoids auto-detection errors on short clips.
        result = self._mlx_audio_model[1].generate(audio, language="en", transcript_mode="verbatim", word_timestamps=False)
        text = str(result.text).strip()
        return "" if is_hallucination(text) else text

    def _transcribe_mlx_whisper(self, model: str, audio: np.ndarray, initial_prompt: str | None) -> str:
        kwargs: dict[str, object] = {
            "path_or_hf_repo": model,
            "language": "en",
            "condition_on_previous_text": False,
            "temperature": _WHISPER_TEMPERATURES,
            "fp16": True,
        }
        if initial_prompt:
            kwargs["initial_prompt"] = initial_prompt
        import mlx_whisper

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = mlx_whisper.transcribe(audio, **kwargs)
        return clean_whisper_result(result)

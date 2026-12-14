from __future__ import annotations

import json
import logging
import os
import time
import warnings
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from openwakeword.model import Model as OWWModel
from openwakeword.vad import VAD as SileroVAD

from ippoko.audio import AmbientNoiseFloor, f32_to_i16, rms
from ippoko.config import WakeConfig
from ippoko.stt import WhisperEngine, contains_wake_word, judge_wake, needs_prompted_wake_check
from ippoko.wake_train import builtin_wake_model_path, custom_wake_model_path

log = logging.getLogger("ippoko.wake")

SAMPLE_RATE = 16000
FRAME_SAMPLES = 1280  # 80ms @ 16kHz (native openWakeWord + Silero VAD chunk size)
FRAME_SECONDS = FRAME_SAMPLES / SAMPLE_RATE
REPEAT_WINDOW_SECONDS = 8.0
PREROLL_FRAMES = 8


def wake_prompt(name: str) -> str:
    return f"Hey {name}. {name}."


@dataclass
class WakeEvent:
    source: str
    confidence: float
    captured_audio: np.ndarray
    transcript_hint: str = ""


class WakeLog:
    def __init__(self, path: Path, *, keep: int = 300, context: Callable[[], dict] = dict,
                 clean: Callable[[str], str] = str) -> None:
        self.path, self.keep, self.context, self.clean = path, keep, context, clean

    def record(self, **fields: object) -> None:
        entry = {"ts": datetime.now().isoformat(timespec="seconds"), **self.context(), **fields}
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines() if self.path.exists() else []
            lines = [*lines, self.clean(json.dumps(entry, ensure_ascii=False))][-self.keep :]
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        except OSError as exc:
            log.warning("Could not write the wake log %s: %s", self.path, exc)


class HybridWakeDetector:
    def __init__(
        self, config: WakeConfig, whisper: WhisperEngine, *, assistant_name: str = "Dopa", wake_log: WakeLog | None = None,
        noise_floor: AmbientNoiseFloor | None = None, models_dir: Path | None = None,
    ) -> None:
        self.config, self.whisper, self.wake_log, self.noise_floor = config, whisper, wake_log, noise_floor
        self.assistant_name = (assistant_name or "Dopa").strip()
        self._oww: OWWModel | None = None
        custom = custom_wake_model_path(models_dir, self.assistant_name) if models_dir is not None else None
        oww_model = str(custom) if custom is not None and custom.exists() else builtin_wake_model_path(self.assistant_name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if oww_model:
                self._oww = OWWModel(wakeword_model_paths=[oww_model])
            self._vad = SileroVAD()
        self._last_trigger_ts = 0.0
        self._preroll: deque[np.ndarray] = deque(maxlen=PREROLL_FRAMES)
        self._speech_frames: list[np.ndarray] = []
        self._utterance = 0
        self._near_miss: tuple[int, float] | None = None
        self._clear_speech()

    @property
    def has_oww_model(self) -> bool:
        return self._oww is not None

    def _clear_speech(self) -> None:
        self._in_speech = False
        self._speech_frames.clear()
        self._silence_frames = 0
        self._checked_mid_utterance = False

    def reset(self) -> None:
        if self._oww is not None:
            self._oww.reset()
        self._vad.reset_states()
        self._preroll.clear()
        self._clear_speech()
        self._near_miss = None

    def speech_prob(self, frame_i16: np.ndarray) -> float:
        try:
            return float(self._vad.predict(frame_i16))
        except Exception:
            return min(1.0, rms(frame_i16.astype(np.float32) / 32768.0) * 10.0)

    def _rms_gate(self, base: float, ratio: float, cap: float) -> float:
        nf = getattr(self, "noise_floor", None)
        return nf.speech_rms_threshold(base, ratio=ratio, cap=cap) if nf is not None else base

    def process_frame(self, frame_f32: np.ndarray, *, now: float | None = None) -> WakeEvent | None:
        now = time.monotonic() if now is None else now
        frame_f32 = np.asarray(frame_f32, dtype=np.float32).reshape(-1)
        frame_i16 = f32_to_i16(frame_f32)
        self._preroll.append(frame_f32.copy())

        scores = self._oww.predict(frame_i16) if self._oww is not None else {}
        if now - self._last_trigger_ts < self.config.cooldown_seconds:
            return None
        if self._oww is not None:
            best_score = max((float(v) for v in scores.values()), default=0.0)
            if best_score >= self.config.oww_threshold:
                self._last_trigger_ts = now
                self.reset()
                log.info("Wake detected via openWakeWord (score=%.2f)", best_score)
                self._record(source="openwakeword", accepted=True, score=round(best_score, 3))
                return WakeEvent(source="openwakeword", confidence=best_score, captured_audio=np.zeros(0, dtype=np.float32))
            if not self.config.detect_bare_ippoko:
                return None

        if not self._in_speech and rms(frame_f32) < self._rms_gate(0.0045, 1.6, 0.030):
            return None

        if self.speech_prob(frame_i16) >= self.config.vad_threshold:
            if not self._in_speech:
                self._clear_speech()
                self._in_speech = True
                self._utterance += 1
                self._speech_frames = list(self._preroll)
            else:
                self._speech_frames.append(frame_f32.copy())
                self._silence_frames = 0
            speech_dur = len(self._speech_frames) * FRAME_SECONDS
            if not self._checked_mid_utterance and speech_dur >= 1.65:
                self._checked_mid_utterance = True
                event = self._check_speech_buffer(now)
                if event is not None:
                    return event
            if speech_dur >= 4.0:
                self._clear_speech()
                self._near_miss = None
        elif self._in_speech:
            self._speech_frames.append(frame_f32.copy())
            self._silence_frames += 1
            if self._silence_frames >= 4:
                event = self._check_speech_buffer(now)
                self._clear_speech()
                return event
        return None

    def _check_speech_buffer(self, now: float, *, keep_buffer: bool = True) -> WakeEvent | None:  # noqa: ARG002
        if len(self._speech_frames) < 5:
            return None
        audio = np.concatenate(self._speech_frames)
        level = rms(audio)
        if level < self._rms_gate(0.008, 1.8, 0.035):
            return None
        name = self.assistant_name
        speech_sec = audio.size / SAMPLE_RATE
        # Unprompted FIRST: initial_prompt can eat a leading "Hey Dopa" as already said, and plain chatter or
        # silence then never pays for a second pass.
        plain = self.whisper.transcribe(audio)
        if not plain:
            if level >= 0.015:
                log.debug("Standby heard '' (rms=%.4f, %.2fs; no wake)", level, speech_sec)
            return None
        prompted = ""
        match = judge_wake("", plain, name)
        if not (match is not None and match.wakes and match.distance == 0):
            # An engine that ignores initial_prompt would only hear `plain` again: no second pass, no wake.
            if getattr(self.whisper, "supports_initial_prompt", True) and needs_prompted_wake_check(plain, name):
                prompted = self._transcribe_prompted(audio, name)
            if not prompted or not contains_wake_word(prompted, name):
                self._near_miss = None
                if level >= 0.015 and len(plain.split()) <= 4:
                    log.info("Standby heard %r / prompted %r (rms=%.4f, %.2fs; no wake)", plain[:60], prompted[:60], level, speech_sec)
                return None
            match = judge_wake(prompted, plain, name)

        source = "whisper_bare" if match is not None and match.wakes else None
        if match is None:
            self._near_miss = None
        elif not match.wakes:
            last = self._near_miss
            if last is not None and last[0] != self._utterance and now - last[1] <= REPEAT_WINDOW_SECONDS:
                source = "whisper_repeat"
            else:
                self._near_miss = (self._utterance, now)
        self._record(
            source=source or "whisper_bare", accepted=source is not None, prompted_transcript=prompted, unprompted_transcript=plain,
            matched_token=match.token if match else None, match_method=match.method if match else None,
            match_distance=match.distance if match else None, speech_sec=round(speech_sec, 2), rms=round(level, 4),
        )
        hint = prompted or plain
        if source is None:
            why = f"a near miss; saying the name again within {REPEAT_WINDOW_SECONDS:.0f} s wakes" if match else f"no {name}"
            log.info("Ignored wake word %r: unprompted Whisper heard %r (%s).", hint[:80], plain[:80], why)
            return None
        self._last_trigger_ts = now
        self.reset()
        how = match.method if source == "whisper_bare" else "said twice"
        log.info("Wake detected via local Whisper (%r; unprompted %r; %s)", hint[:80], plain[:80], how)
        return WakeEvent(source=source, confidence=1.0, captured_audio=audio, transcript_hint=hint)

    def _transcribe_prompted(self, audio: np.ndarray, name: str) -> str:
        try:
            return self.whisper.transcribe(audio, initial_prompt=wake_prompt(name))
        except Exception as exc:
            log.warning("Prompted wake confirmation failed (%s); not waking", exc)
            return ""

    def _record(self, **fields: object) -> None:
        if self.wake_log is not None:
            self.wake_log.record(**fields)

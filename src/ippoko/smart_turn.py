"""Acoustic end-of-turn detection using Pipecat Smart Turn v3 (int8 ONNX, BSD 2-Clause).

Computes Whisper-style 80-bin log-mel spectrograms in pure NumPy (no PyTorch or transformers
required at runtime) over the trailing 8 seconds of 16 kHz mono audio and runs the ~8.7 MB
`smart-turn-v3.2-cpu.onnx` classifier via `onnxruntime`.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ippoko.config import IppokoConfig

log = logging.getLogger("ippoko.smart_turn")

SMART_TURN_REPO = "pipecat-ai/smart-turn-v3"
SMART_TURN_FILENAME = "smart-turn-v3.2-cpu.onnx"
SMART_TURN_MODEL_URL = f"https://huggingface.co/{SMART_TURN_REPO}/resolve/main/{SMART_TURN_FILENAME}"
SMART_TURN_EST_GB = 0.01

SAMPLE_RATE = 16000
WINDOW_SECONDS = 8
WINDOW_SAMPLES = SAMPLE_RATE * WINDOW_SECONDS
# The model only judges speech followed by a short silence (~0.2s in training). Its score drifts at random as more silence is added.
SMART_TURN_TAIL_FRAMES = 3  # 80 ms mic frames kept after the last speech
_N_FFT = 400
_HOP_LENGTH = 160
_N_MELS = 80
_MEL_FLOOR = 1e-10
_NORM_VARIANCE_EPS = 1e-7
_MIN_AUDIO_SAMPLES = int(SAMPLE_RATE * 0.25)

_PURE_HESITATION_RE = re.compile(
    r"^\s*(?:u+m+|u+h+|e+r+m?|h+m+|mm+)\s*[,.:;-]*\s*$",
    re.IGNORECASE,
)
_TRAILING_INCOMPLETE_RE = re.compile(
    r"\b(?:and\s+then|u+m+|u+h+|e+r+m?|and|but|or|so|because|since|while|if|when|that|which|"
    r"to|of|for|with|about|into|from|like)\s*[,.:;-]*\s*$",
    re.IGNORECASE,
)


def has_trailing_incomplete_cue(transcript: str) -> bool:
    """Catch obvious mid-thought fillers or dangling connectives before fast-sending without the LLM gate."""
    clean = (transcript or "").strip()
    if not clean or clean.endswith("?"):
        return False
    return bool(_PURE_HESITATION_RE.match(clean) or _TRAILING_INCOMPLETE_RE.search(clean))


def _hertz_to_mel_slaney(freq: np.ndarray) -> np.ndarray:
    min_log_hertz, min_log_mel = 1000.0, 15.0
    logstep = 27.0 / np.log(6.4)
    freq = np.atleast_1d(np.asarray(freq, dtype=np.float64))
    mels = 3.0 * freq / 200.0
    log_region = freq >= min_log_hertz
    mels[log_region] = min_log_mel + np.log(freq[log_region] / min_log_hertz) * logstep
    return mels


def _mel_to_hertz_slaney(mels: np.ndarray) -> np.ndarray:
    min_log_hertz, min_log_mel = 1000.0, 15.0
    logstep = np.log(6.4) / 27.0
    mels = np.atleast_1d(np.asarray(mels, dtype=np.float64))
    freq = 200.0 * mels / 3.0
    log_region = mels >= min_log_mel
    freq[log_region] = min_log_hertz * np.exp(logstep * (mels[log_region] - min_log_mel))
    return freq


def _build_mel_filterbank(
    num_frequency_bins: int = _N_FFT // 2 + 1,
    num_mel_filters: int = _N_MELS,
    min_frequency: float = 0.0,
    max_frequency: float = SAMPLE_RATE / 2.0,
    sampling_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Slaney-normalized triangular mel filterbank matching WhisperFeatureExtractor."""
    mel_min = float(_hertz_to_mel_slaney(np.array([min_frequency], dtype=np.float64))[0])
    mel_max = float(_hertz_to_mel_slaney(np.array([max_frequency], dtype=np.float64))[0])
    mel_freqs = np.linspace(mel_min, mel_max, num_mel_filters + 2)
    filter_freqs = _mel_to_hertz_slaney(mel_freqs)
    fft_freqs = np.linspace(0, sampling_rate // 2, num_frequency_bins)

    filter_diff = np.diff(filter_freqs)
    slopes = np.expand_dims(filter_freqs, 0) - np.expand_dims(fft_freqs, 1)
    down_slopes = -slopes[:, :-2] / filter_diff[:-1]
    up_slopes = slopes[:, 2:] / filter_diff[1:]
    mel_filters = np.maximum(0.0, np.minimum(down_slopes, up_slopes))

    enorm = 2.0 / (filter_freqs[2 : num_mel_filters + 2] - filter_freqs[:num_mel_filters])
    mel_filters *= np.expand_dims(enorm, 0)
    return mel_filters


_HANN_WINDOW = np.hanning(_N_FFT + 1)[:-1].astype(np.float64)
_MEL_FILTERS = _build_mel_filterbank()


def truncate_or_pad_audio(audio: np.ndarray, *, max_samples: int = WINDOW_SAMPLES) -> np.ndarray:
    """Keep the trailing `max_samples` of 1-D float32 audio, or left-pad with zeros so speech sits at the end."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size > max_samples:
        return np.ascontiguousarray(x[-max_samples:])
    if x.size < max_samples:
        return np.pad(x, (max_samples - x.size, 0), mode="constant", constant_values=0.0)
    return np.ascontiguousarray(x)


def extract_whisper_log_mel(audio: np.ndarray, *, do_normalize: bool = True) -> np.ndarray:
    """Compute `(80, 800)` float32 Whisper log-mel features over the last 8 seconds of 16 kHz audio."""
    x = truncate_or_pad_audio(audio, max_samples=WINDOW_SAMPLES)
    if do_normalize:
        x = (x - x.mean()) / np.sqrt(x.var() + np.float32(_NORM_VARIANCE_EPS))

    pad = _N_FFT // 2
    padded = np.pad(x.astype(np.float64), (pad, pad), mode="reflect")
    frames = sliding_window_view(padded, _N_FFT)[::_HOP_LENGTH]
    spectrum = np.fft.rfft(frames * _HANN_WINDOW, axis=-1)
    power = (spectrum.real * spectrum.real + spectrum.imag * spectrum.imag).T  # (201, 801)

    mel_spec = np.maximum(_MEL_FLOOR, _MEL_FILTERS.T @ power[:, :-1])  # (80, 800)
    log_spec = np.log10(mel_spec)
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return np.ascontiguousarray(log_spec, dtype=np.float32)


def smart_turn_model_path(config: IppokoConfig) -> Path:
    custom = str(getattr(config.smart_turn, "model_path", "") or "").strip()
    if custom:
        return Path(custom).expanduser()
    return config.models_dir / SMART_TURN_FILENAME


def download_smart_turn_model(dest: Path, *, url: str = SMART_TURN_MODEL_URL) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dest)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return dest


@dataclass(frozen=True)
class SmartTurnPrediction:
    probability: float
    complete: bool
    latency_ms: float


class SmartTurnDetector:
    """Thread-safe ONNX Runtime wrapper for Pipecat Smart Turn v3 with graceful fallback."""

    def __init__(self, config: IppokoConfig, *, session: Any | None = None) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._session: Any = session
        self._input_name: str = "input_features"
        self._load_failed = False
        self._load_attempted = session is not None
        if session is not None:
            self._input_name = self._detect_input_name(session)

    @staticmethod
    def _detect_input_name(session: Any) -> str:
        try:
            inputs = session.get_inputs()
            if inputs and getattr(inputs[0], "name", None):
                return str(inputs[0].name)
        except Exception:
            pass
        return "input_features"

    @property
    def model_path(self) -> Path:
        return smart_turn_model_path(self.config)

    @property
    def available(self) -> bool:
        return bool(self.config.smart_turn.enabled) and self._session is not None

    def ensure_downloaded(self) -> bool:
        if not self.config.smart_turn.enabled:
            return False
        path = self.model_path
        if path.is_file() and path.stat().st_size > 0:
            return True
        if str(getattr(self.config.smart_turn, "model_path", "") or "").strip():
            log.warning("Configured Smart Turn model path does not exist: %s", path)
            return False
        try:
            log.info("Downloading Smart Turn v3 ONNX (~8.7 MB) to %s...", path)
            download_smart_turn_model(path)
            return True
        except Exception as exc:
            log.warning("Could not download Smart Turn v3 model (%s); falling back to LLM turn gate.", exc)
            return False

    def _load_unlocked(self, *, auto_download: bool) -> bool:
        if not self.config.smart_turn.enabled:
            return False
        if self._session is not None:
            return True
        if self._load_failed:
            return False
        self._load_attempted = True
        path = self.model_path
        if not (path.is_file() and path.stat().st_size > 0):
            if not auto_download or not self.ensure_downloaded():
                return False
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            opts.inter_op_num_threads = 1
            opts.intra_op_num_threads = min(4, os.cpu_count() or 1)
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
            self._input_name = self._detect_input_name(session)
            self._session = session
            return True
        except Exception as exc:
            self._load_failed = True
            log.warning("Failed to load Smart Turn v3 ONNX (%s); falling back to LLM turn gate.", exc)
            return False

    def warmup(self, *, auto_download: bool = True) -> bool:
        if not self.config.smart_turn.enabled:
            return False
        with self._lock:
            if not self._load_unlocked(auto_download=auto_download):
                return False
            try:
                t0 = time.monotonic()
                dummy = np.zeros((1, _N_MELS, WINDOW_SAMPLES // _HOP_LENGTH), dtype=np.float32)
                self._session.run(None, {self._input_name: dummy})
                ms = (time.monotonic() - t0) * 1000.0
                log.info("Smart Turn v3 ready (%s, warmup %.0f ms)", self.model_path.name, ms)
                return True
            except Exception as exc:
                self._session = None
                self._load_failed = True
                log.warning("Smart Turn v3 warmup failed (%s); falling back to LLM turn gate.", exc)
                return False

    def predict(self, audio_f32: np.ndarray) -> SmartTurnPrediction | None:
        if not self.config.smart_turn.enabled:
            return None
        audio = np.asarray(audio_f32, dtype=np.float32).reshape(-1)
        if audio.size < _MIN_AUDIO_SAMPLES:
            return None
        with self._lock:
            if self._session is None:
                if self._load_attempted or not self._load_unlocked(auto_download=False):
                    return None
            session = self._session
            input_name = self._input_name
            try:
                t0 = time.monotonic()
                features = np.expand_dims(extract_whisper_log_mel(audio, do_normalize=True), axis=0)
                outputs = session.run(None, {input_name: features})
                raw_prob = float(np.asarray(outputs[0]).reshape(-1)[0])
                if not np.isfinite(raw_prob):
                    return None
                prob = max(0.0, min(1.0, raw_prob))
                latency_ms = (time.monotonic() - t0) * 1000.0
                threshold = float(self.config.smart_turn.complete_threshold)
                return SmartTurnPrediction(probability=prob, complete=prob >= threshold, latency_ms=latency_ms)
            except Exception as exc:
                log.warning("Smart Turn v3 inference failed (%s); falling back to LLM turn gate.", exc)
                return None

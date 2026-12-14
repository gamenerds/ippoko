"""Trains a fast on-device "Hey <name>" openWakeWord model for any assistant name.

Positives and hard negatives are spoken by Kokoro and the built-in macOS voices, augmented, embedded with openWakeWord's
own feature extractor, and fed to a small MLX MLP alongside hours of real speech and music features. The result is an
ONNX file openWakeWord loads like its pretrained models, written to `models/wake/hey_<slug>.onnx`.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import warnings
import wave
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Literal
from urllib.request import Request, urlopen

import numpy as np

WakeTrainTier = Literal["basic", "full"]
WakeTrainStage = Literal["downloading", "synthesizing", "extracting", "training", "evaluating"]
ProgressFn = Callable[[WakeTrainStage, str, float], None]  # stage, detail, progress within the stage (0..1)

SAMPLE_RATE = 16000
CLIP_SAMPLES = 32000  # 2.0 s: openWakeWord embeds this into exactly WINDOW frames
WINDOW, EMBED_DIM = 16, 96
FRAME_SECONDS = 0.08
HIDDEN = 64
HOLDOUT_THRESHOLD = 0.45  # WakeConfig.oww_threshold's default
REFRACTORY_FRAMES = 25  # one wake per 2 s, like the detector's cooldown
MINE_THRESHOLD = 0.20
MINE_SAMPLE = 150_000  # windows scored for hard-negative mining; caps RAM on the 2,000 hr set

VALIDATION_FEATURES = "validation_set_features.npy"
ACAV_FEATURES = "openwakeword_features_ACAV100M_2000_hrs_16bit.npy"
FEATURES_URL = "https://huggingface.co/datasets/davidscripka/openwakeword_features/resolve/main/{}"
KOKORO_FILES = ("kokoro-v1.0.onnx", "voices-v1.0.bin")
KOKORO_ENGLISH = ("af_", "am_", "bf_", "bm_")
NEGATIVE_KOKORO_VOICES, NEGATIVE_SAY_VOICES = 6, 4
NOVELTY_SAY_VOICES = frozenset({
    "Albert", "Bad News", "Bahh", "Bells", "Boing", "Bubbles", "Cellos", "Good News", "Jester", "Kathy", "Organ", "Ralph",
    "Superstar", "Trinoids", "Whisper", "Wobble", "Zarvox",
})


@dataclass(frozen=True)
class WakeTrainTierSpec:
    id: WakeTrainTier
    label: str
    summary: str
    download_mb: int
    est_minutes: str
    feature_files: tuple[str, ...]
    steps: tuple[int, int]  # plain training steps, then steps after hard-negative mining


WAKE_TRAIN_TIERS: dict[WakeTrainTier, WakeTrainTierSpec] = {
    "basic": WakeTrainTierSpec(
        "basic", "Basic", "Trained against ~11 hrs of real speech & music; fast to try", 185, "2–3 min",
        (VALIDATION_FEATURES,), (900, 700),
    ),
    "full": WakeTrainTierSpec(
        "full", "Full", "Trained against 2,000 hrs of background audio; fewest false wakes around TV & chatter", 17465,
        "6–12 min + download", (VALIDATION_FEATURES, ACAV_FEATURES), (2500, 1500),
    ),
}


class TrainingCancelled(Exception):
    """The caller's cancel event fired; nothing was written."""


@dataclass(frozen=True)
class WakeModelMeta:
    name: str
    tier: str
    trained_at: str
    holdout_fp_per_hr: float
    onnx_bytes: int


# --- Paths & status ----------------------------------------------------------------------------------------------------


def wake_slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_") or "dopa"


def wake_models_dir(models_dir: Path) -> Path:
    return models_dir / "wake"


def features_dir(models_dir: Path) -> Path:
    return wake_models_dir(models_dir) / "features"


def custom_wake_model_path(models_dir: Path, name: str) -> Path:
    return wake_models_dir(models_dir) / f"hey_{wake_slug(name)}.onnx"


def _meta_path(models_dir: Path, name: str) -> Path:
    return custom_wake_model_path(models_dir, name).with_suffix(".json")


def builtin_wake_model_path(name: str) -> str | None:
    """openWakeWord's pretrained model for "Hey <name>" (e.g. hey_jarvis_v0.1.onnx), if it ships one."""
    import openwakeword

    key = f"hey_{wake_slug(name)}"
    return next((p for p in openwakeword.get_pretrained_model_paths() if re.fullmatch(rf"{key}(_v[\d.]+)?", Path(p).stem)), None)


def _feature_files(models_dir: Path) -> list[Path]:
    fdir = features_dir(models_dir)
    return [f for f in fdir.iterdir() if f.is_file()] if fdir.is_dir() else []


def training_data_bytes(models_dir: Path) -> int:
    return sum(f.stat().st_size for f in _feature_files(models_dir))


def delete_training_data(models_dir: Path) -> int:
    """Frees the downloaded training features; trained `hey_*.onnx` models sit one level up and stay. Returns bytes freed."""
    freed = 0
    for f in _feature_files(models_dir):
        freed += f.stat().st_size
        f.unlink(missing_ok=True)
    try:
        features_dir(models_dir).rmdir()
    except OSError:
        pass
    return freed


def tier_cached(models_dir: Path, tier: WakeTrainTier) -> bool:
    return all((features_dir(models_dir) / f).exists() for f in WAKE_TRAIN_TIERS[tier].feature_files)


def wake_model_status(models_dir: Path, name: str, *, active_training: dict | None = None) -> dict:
    clean = name.strip() or "Dopa"
    onnx = custom_wake_model_path(models_dir, clean)
    meta: dict = {}
    if onnx.exists():
        status = "custom"
        try:
            meta = json.loads(_meta_path(models_dir, clean).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {}
    else:
        status = "builtin" if builtin_wake_model_path(clean) else "none"
    fp = meta.get("holdout_fp_per_hr")
    return {
        "name": clean,
        "status": status,
        "tier": str(meta.get("tier", "")),
        "trained_at": str(meta.get("trained_at", "")),
        "holdout_fp_per_hr": float(fp) if isinstance(fp, (int, float)) else None,
        "size_kb": onnx.stat().st_size // 1024 if status == "custom" else 0,
        "tiers": [
            {"id": t.id, "label": t.label, "summary": t.summary, "download_mb": t.download_mb,
             "cached": tier_cached(models_dir, t.id), "est_minutes": t.est_minutes}
            for t in WAKE_TRAIN_TIERS.values()
        ],
        "training_data_bytes": training_data_bytes(models_dir),
        "training": dict(active_training) if active_training else None,
    }


def delete_wake_model(models_dir: Path, name: str) -> bool:
    """Removes the trained model and its metadata; downloaded features stay so a retrain skips the download."""
    onnx = custom_wake_model_path(models_dir, name)
    existed = onnx.exists()
    onnx.unlink(missing_ok=True)
    _meta_path(models_dir, name).unlink(missing_ok=True)
    return existed


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


# --- ONNX opset-17 export (protobuf wire format by hand; no onnx package needed) -------------------------------------


def _varint(v: int) -> bytes:
    out = bytearray()
    while True:
        b, v = v & 0x7F, v >> 7
        out.append(b | 0x80 if v else b)
        if not v:
            return bytes(out)


def _tag(field: int, wire: int) -> bytes:
    return _varint((field << 3) | wire)


def _bytes_field(field: int, data: bytes) -> bytes:
    return _tag(field, 2) + _varint(len(data)) + data


def _str_field(field: int, s: str) -> bytes:
    return _bytes_field(field, s.encode("utf-8"))


def _int_field(field: int, v: int) -> bytes:
    return _tag(field, 0) + _varint(v & 0xFFFFFFFFFFFFFFFF)


def _tensor(name: str, arr: np.ndarray) -> bytes:
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    dims = b"".join(_int_field(1, d) for d in arr.shape)
    return dims + _int_field(2, 1) + _str_field(8, name) + _bytes_field(9, arr.tobytes())  # data_type FLOAT, raw_data


def _value_info(name: str, shape: list[int]) -> bytes:
    dims = b"".join(_bytes_field(1, _int_field(1, d)) for d in shape)
    tensor_type = _int_field(1, 1) + _bytes_field(2, dims)
    return _str_field(1, name) + _bytes_field(2, _bytes_field(1, tensor_type))


def _attr_int(name: str, v: int) -> bytes:
    return _str_field(1, name) + _int_field(3, v) + _int_field(20, 2)


def _attr_float(name: str, v: float) -> bytes:
    return _str_field(1, name) + _tag(2, 5) + struct.pack("<f", v) + _int_field(20, 1)


def _node(op: str, inputs: list[str], outputs: list[str], *attrs: bytes) -> bytes:
    fields = [_str_field(1, i) for i in inputs] + [_str_field(2, o) for o in outputs] + [_str_field(4, op)]
    return b"".join(fields) + b"".join(_bytes_field(5, a) for a in attrs)


WEIGHT_NAMES = ("w1", "b1", "ln1_w", "ln1_b", "w2", "b2", "ln2_w", "ln2_b", "w3", "b3")


def export_wake_mlp_onnx(weights: dict[str, np.ndarray], path: Path) -> None:
    """Flatten -> Gemm -> LayerNorm -> Relu -> Gemm -> LayerNorm -> Relu -> Gemm -> Sigmoid, input [1,16,96], output [1,1]."""
    ln = (_attr_int("axis", -1), _attr_float("epsilon", 1e-5))
    nodes = [
        _node("Flatten", ["input"], ["flat"], _attr_int("axis", 1)),
        _node("Gemm", ["flat", "w1", "b1"], ["g1"], _attr_int("transB", 1)),
        _node("LayerNormalization", ["g1", "ln1_w", "ln1_b"], ["n1"], *ln),
        _node("Relu", ["n1"], ["r1"]),
        _node("Gemm", ["r1", "w2", "b2"], ["g2"], _attr_int("transB", 1)),
        _node("LayerNormalization", ["g2", "ln2_w", "ln2_b"], ["n2"], *ln),
        _node("Relu", ["n2"], ["r2"]),
        _node("Gemm", ["r2", "w3", "b3"], ["g3"], _attr_int("transB", 1)),
        _node("Sigmoid", ["g3"], ["output"]),
    ]
    graph = b"".join(_bytes_field(1, n) for n in nodes) + _str_field(2, "ippoko_wake_mlp")
    graph += b"".join(_bytes_field(5, _tensor(k, weights[k])) for k in WEIGHT_NAMES)
    graph += _bytes_field(11, _value_info("input", [1, WINDOW, EMBED_DIM])) + _bytes_field(12, _value_info("output", [1, 1]))
    opset = _str_field(1, "") + _int_field(2, 17)
    _write_atomic(path, _int_field(1, 8) + _bytes_field(7, graph) + _bytes_field(8, opset))  # ir_version 8


# --- Model -------------------------------------------------------------------------------------------------------------


def new_wake_mlp(hidden: int = HIDDEN):
    import mlx.nn as nn

    class WakeMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l1 = nn.Linear(WINDOW * EMBED_DIM, hidden)
            self.ln1 = nn.LayerNorm(hidden, eps=1e-5)
            self.l2 = nn.Linear(hidden, hidden)
            self.ln2 = nn.LayerNorm(hidden, eps=1e-5)
            self.l3 = nn.Linear(hidden, 1)
            self.drop = nn.Dropout(0.25)

        def __call__(self, x):
            x = x.reshape(x.shape[0], -1)
            x = self.drop(nn.relu(self.ln1(self.l1(x))))
            x = self.drop(nn.relu(self.ln2(self.l2(x))))
            return self.l3(x)  # logits

    return WakeMLP()


def mlp_weights(model) -> dict[str, np.ndarray]:
    layers = {"w1": model.l1.weight, "b1": model.l1.bias, "ln1_w": model.ln1.weight, "ln1_b": model.ln1.bias,
              "w2": model.l2.weight, "b2": model.l2.bias, "ln2_w": model.ln2.weight, "ln2_b": model.ln2.bias,
              "w3": model.l3.weight, "b3": model.l3.bias}
    return {k: np.array(v, dtype=np.float32) for k, v in layers.items()}


# --- Negative features -------------------------------------------------------------------------------------------------


def feature_windows(arr: np.ndarray) -> np.ndarray:
    """(N, 16, 96) windows: a zero-copy sliding view over (T, 96) frames, or the array itself when already windowed."""
    if arr.ndim == 3 and arr.shape[1:] == (WINDOW, EMBED_DIM):
        return arr
    if arr.ndim == 2 and arr.shape[1] == EMBED_DIM and len(arr) >= WINDOW:
        return np.lib.stride_tricks.sliding_window_view(arr, (WINDOW, EMBED_DIM))[:, 0]
    raise ValueError(f"Expected openWakeWord features shaped (T, 96) or (N, 16, 96), got {arr.shape}")


def _take(windows: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return np.asarray(windows[np.sort(idx)], dtype=np.float32)


def _negative_sets(models_dir: Path, tier: WakeTrainTier) -> tuple[np.ndarray, np.ndarray]:
    """(training negatives, holdout negatives). Basic splits the validation set 80/20; Full trains on ACAV100M and holds
    out the whole validation set."""
    fdir = features_dir(models_dir)
    validation = feature_windows(np.load(fdir / VALIDATION_FEATURES, mmap_mode="r"))
    if tier == "full":
        return feature_windows(np.load(fdir / ACAV_FEATURES, mmap_mode="r")), validation
    split = int(len(validation) * 0.8)
    return validation[:split], validation[split + WINDOW :]


# --- Download ----------------------------------------------------------------------------------------------------------


def download_features(models_dir: Path, filename: str, *, cancel: threading.Event, report: ProgressFn) -> Path:
    dest = features_dir(models_dir) / filename
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    req = Request(FEATURES_URL.format(filename), headers={"User-Agent": "ippoko"})
    try:
        with urlopen(req, timeout=60) as resp, part.open("wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            if total and shutil.disk_usage(dest.parent).free < total + 512 * 1024 * 1024:
                raise RuntimeError(f"Not enough free disk space for {filename} ({total / 1e9:.1f} GB)")
            done, last = 0, 0.0
            while chunk := resp.read(1 << 20):
                if cancel.is_set():
                    raise TrainingCancelled
                out.write(chunk)
                done += len(chunk)
                if time.monotonic() - last >= 0.5:
                    last = time.monotonic()
                    size = f"{done / 1e6:.0f} / {total / 1e6:.0f} MB" if total else f"{done / 1e6:.0f} MB"
                    report("downloading", f"Downloading {filename} ({size})", done / total if total else 0.0)
        if total and done != total:
            raise RuntimeError(f"Download of {filename} stopped early ({done} of {total} bytes)")
        os.replace(part, dest)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return dest


# --- Speech ------------------------------------------------------------------------------------------------------------


COMMON_NEGATIVES = (
    "Hey there", "Hey everyone", "Hey dude", "Hey friend", "Hey you", "Hey what", "Hey wait",
    "Hey open", "Hey stop", "Hey check", "Hey play", "Hey start",
    "Okay then", "Okay cool", "Okay done", "Okay go", "Okay stop", "Okay sure", "Okay wait",
    "Can you check my schedule for tomorrow morning?",
    "I am working on the project right now.",
    "Turn the volume up a little bit please.",
    "What is the weather like outside today?",
    "Remind me to send that email after lunch.",
    "Never mind, I was not talking to you.",
    "Good morning, how did you sleep last night?",
    "Play something quiet while I finish this.",
)


def generic_hard_negatives(name: str) -> list[str]:
    """Phrases that sound like a wake word but are not "Hey/Okay <name>": other greetings, everyday sentences, and
    near-miss spellings of the name."""
    words = re.findall(r"[a-z0-9']+", name.lower())
    cands = list(COMMON_NEGATIVES)
    if words and len(words[-1]) >= 3:
        head, last = " ".join(words[:-1] + [""]), words[-1]
        for tail in ("er", "ing", "ed", "s", "y", "an", "on"):
            cands += [f"Hey {head}{last[:-1]}{tail}", f"That {head}{last[:-1]}{tail} is fine"]
        cands += [f"Hey {head}{last[1:]}", f"The {last[:2]} part"]

    def says_name(phrase: str) -> bool:
        toks = re.findall(r"[a-z0-9']+", phrase.lower())
        return bool(words) and any(toks[i : i + len(words)] == words for i in range(len(toks)))

    return [c for c in dict.fromkeys(cands) if not says_name(c)]


def positive_phrases(name: str) -> list[str]:
    return [f"Hey {name}", f"Hey {name}!", f"Okay {name}"]


def say_english_voices() -> list[str]:
    """Installed macOS `say` English voices, without the novelty ones (Bells, Zarvox, Whisper, ...)."""
    try:
        out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, timeout=15, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    voices = []
    for line in out.splitlines():
        m = re.match(r"^(.+?)\s+(en_[A-Z]+)\s+#", line)
        if m and m.group(1).split(" (")[0] not in NOVELTY_SAY_VOICES:
            voices.append(m.group(1).strip())
    return list(dict.fromkeys(voices))


def _say(phrase: str, voice: str) -> np.ndarray | None:
    with tempfile.TemporaryDirectory() as tmp:
        wav_path = Path(tmp) / "say.wav"
        try:
            subprocess.run(["say", "-v", voice, "-o", str(wav_path), "--data-format=LEI16@16000", phrase],
                           check=True, capture_output=True, timeout=30)
            with wave.open(str(wav_path), "rb") as wf:
                pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        except (OSError, subprocess.SubprocessError, wave.Error):
            return None
    return trim_silence(pcm) if pcm.size else None


def resample_16k(wav: np.ndarray, sr: int) -> np.ndarray:
    from scipy.signal import resample_poly

    if sr == SAMPLE_RATE:
        return wav.astype(np.float32)
    g = math.gcd(sr, SAMPLE_RATE)
    return resample_poly(wav, SAMPLE_RATE // g, sr // g).astype(np.float32)


def trim_silence(wav: np.ndarray, thresh: float = 0.01) -> np.ndarray:
    idx = np.flatnonzero(np.abs(wav) > thresh)
    if idx.size == 0:
        return wav
    return wav[max(0, int(idx[0]) - 800) : min(len(wav), int(idx[-1]) + 1600)]


def synthesize(models_dir: Path, positives: list[str], negatives: list[str], *, cancel: threading.Event,
               report: ProgressFn) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Positives in every English Kokoro and `say` voice; negatives in a few of each, so the classifier cannot tell the
    two apart by TTS timbre."""
    from kokoro_onnx import Kokoro

    kokoro = Kokoro(*(str(models_dir / f) for f in KOKORO_FILES))
    k_voices = [v for v in sorted(kokoro.get_voices()) if v.startswith(KOKORO_ENGLISH)]
    s_voices = say_english_voices()
    jobs = [(p, v, True) for p in positives for v in k_voices] + [(p, v, False) for p in positives for v in s_voices]
    jobs += [(p, v, True) for p in negatives for v in k_voices[:NEGATIVE_KOKORO_VOICES]]
    # `say` renders near-misses like "Hey dopy" almost exactly like "Hey Dopa", which teaches the model to reject the name
    # itself in those voices; only Kokoro speaks them.
    jobs += [(p, v, False) for p in negatives if p in COMMON_NEGATIVES for v in s_voices[:NEGATIVE_SAY_VOICES]]
    n_pos = len(positives) * (len(k_voices) + len(s_voices))
    clips: list[np.ndarray | None] = [None] * len(jobs)

    def tick(i: int) -> None:
        if cancel.is_set():
            raise TrainingCancelled
        if i % 10 == 0:
            report("synthesizing", f"Speaking sample phrases ({i}/{len(jobs)})", i / len(jobs))

    with ThreadPoolExecutor(max_workers=6) as pool:
        say_futures = {i: pool.submit(_say, p, v) for i, (p, v, is_kokoro) in enumerate(jobs) if not is_kokoro}
        try:
            done = 0
            for i, (p, v, is_kokoro) in enumerate(jobs):
                if is_kokoro:
                    tick(done)
                    wav, sr = kokoro.create(p, voice=v, speed=1.0, lang="en-us")
                    clips[i] = trim_silence(resample_16k(np.asarray(wav, dtype=np.float32), sr))
                    done += 1
            for i, fut in say_futures.items():
                tick(done)
                clips[i] = fut.result()
                done += 1
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    pos = [c for c in clips[:n_pos] if c is not None and c.size]
    neg = [c for c in clips[n_pos:] if c is not None and c.size]
    return pos, neg


# --- Augmentation ------------------------------------------------------------------------------------------------------


def frame_end_aligned(wav: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Speech ending 80–280 ms before the end of a 2.0 s clip, the way openWakeWord's sliding window sees a wake word."""
    out = np.zeros(CLIP_SAMPLES, dtype=np.float32)
    end = CLIP_SAMPLES - int(rng.integers(80, 280) * SAMPLE_RATE / 1000)
    wav = wav[-end:]
    out[end - len(wav) : end] = wav
    return out


def frame_random(wav: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if len(wav) >= CLIP_SAMPLES:
        off = int(rng.integers(0, len(wav) - CLIP_SAMPLES + 1))
        return wav[off : off + CLIP_SAMPLES].copy()
    out = np.zeros(CLIP_SAMPLES, dtype=np.float32)
    off = int(rng.integers(0, CLIP_SAMPLES - len(wav) + 1))
    out[off : off + len(wav)] = wav
    return out


def augment(clip: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Speed/pitch jitter (0.88–1.14x), room reverb, gain from far-field to close mic, and pink or white noise."""
    x = clip.astype(np.float32)
    rate = float(rng.uniform(0.88, 1.14))
    if abs(rate - 1.0) > 0.01:
        n_new = max(1600, int(len(x) / rate))
        x = np.interp(np.linspace(0.0, 1.0, n_new), np.linspace(0.0, 1.0, len(x)), x).astype(np.float32)
    if rng.random() < 0.5:
        ir_len = int(rng.integers(400, 2000))
        ir = rng.standard_normal(ir_len).astype(np.float32) * np.exp(-np.linspace(0.0, 1.0, ir_len) * rng.uniform(5.0, 12.0))
        ir[0] = 1.0
        ir /= np.sqrt(np.sum(ir**2)) + 1e-8
        wet = float(rng.uniform(0.15, 0.45))
        x = (1.0 - wet) * x + wet * np.convolve(x, ir, mode="full")[: len(x)]
    x = x / (float(np.max(np.abs(x))) + 1e-8) * float(rng.uniform(0.12, 0.95))
    if rng.random() < 0.65:
        n = rng.standard_normal(len(x)).astype(np.float32)
        if rng.random() < 0.7:
            freqs = np.fft.rfftfreq(len(x), 1.0 / SAMPLE_RATE)
            n = np.fft.irfft(np.fft.rfft(n) / np.maximum(freqs, 30.0) ** 0.5, n=len(x)).astype(np.float32)
        n /= float(np.sqrt(np.mean(n**2))) + 1e-8
        signal_rms = float(np.sqrt(np.mean(x**2))) + 1e-8
        x = x + n * (signal_rms * 10.0 ** (-float(rng.uniform(4.0, 26.0)) / 20.0))
    return np.clip(x, -1.0, 1.0).astype(np.float32)


def _embed(raw: list[np.ndarray], copies: int, frame: Callable, rng: np.random.Generator, *, label: str,
           cancel: threading.Event, report: ProgressFn) -> np.ndarray:
    from openwakeword.utils import AudioFeatures

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # it asks onnxruntime for CUDA first
        features = AudioFeatures()
    jobs = [w for w in raw for _ in range(copies)]
    out = []
    for start in range(0, len(jobs), 256):
        if cancel.is_set():
            raise TrainingCancelled
        report("extracting", f"Extracting {label} features ({start}/{len(jobs)})", start / len(jobs))
        batch = np.stack([(frame(augment(w, rng), rng) * 32767.0).astype(np.int16) for w in jobs[start : start + 256]])
        out.append(features.embed_clips(batch, batch_size=128, ncpu=4)[:, -WINDOW:, :].astype(np.float32))
    return np.concatenate(out)


# --- Training ----------------------------------------------------------------------------------------------------------


def _scores(model, windows: np.ndarray, idx: np.ndarray | None = None, *, cancel: threading.Event) -> np.ndarray:
    import mlx.core as mx

    n = len(windows) if idx is None else len(idx)
    out = []
    for start in range(0, n, 4096):
        if cancel.is_set():
            raise TrainingCancelled
        batch = windows[start : start + 4096] if idx is None else windows[idx[start : start + 4096]]
        out.append(np.array(mx.sigmoid(model(mx.array(np.asarray(batch, dtype=np.float32))).squeeze(-1))))
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def count_wakes(scores: np.ndarray, threshold: float = HOLDOUT_THRESHOLD) -> int:
    hits, last = 0, -REFRACTORY_FRAMES
    for i in np.flatnonzero(scores >= threshold):
        if i - last >= REFRACTORY_FRAMES:
            hits, last = hits + 1, int(i)
    return hits


def _fit(model, pos: np.ndarray, hard: np.ndarray, real: np.ndarray, *, steps: int, lr: float, neg_weight: tuple[float, float],
         mined: np.ndarray | None, rng: np.random.Generator, step0: int, total: int, cancel: threading.Event,
         report: ProgressFn) -> None:
    """Batches of 64 positives, 128 synthesized hard negatives and 320 real windows (96 of them mined hard ones when
    given), with the negatives' weight ramping up so false wakes cost more as training settles."""
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    model.train()
    opt = optim.AdamW(learning_rate=optim.cosine_decay(lr, steps, lr * 0.05), weight_decay=1e-2)

    def loss_fn(m, x, y, w):
        return mx.mean(nn.losses.binary_cross_entropy(m(x).squeeze(-1), y, with_logits=True, reduction="none") * w)

    grad = nn.value_and_grad(model, loss_fn)
    pos_mx, hard_mx = mx.array(pos), mx.array(hard)
    labels = mx.array(np.concatenate([np.ones(64, np.float32), np.zeros(128 + 320, np.float32)]))
    for step in range(steps):
        if step % 25 == 0:
            if cancel.is_set():
                raise TrainingCancelled
            report("training", f"Training ({step0 + step}/{total} steps)", (step0 + step) / total)
        ri = rng.integers(0, len(real), size=320)
        if mined is not None and len(mined):
            ri = np.concatenate([ri[:224], rng.choice(mined, size=96)])
        nw = neg_weight[0] + (neg_weight[1] - neg_weight[0]) * step / steps
        weights = np.concatenate([np.ones(64, np.float32), np.full(128, nw * 1.2, np.float32), np.full(320, nw, np.float32)])
        x = mx.concatenate([pos_mx[mx.array(rng.integers(0, len(pos), size=64))],
                            hard_mx[mx.array(rng.integers(0, len(hard), size=128))], mx.array(_take(real, ri))])
        _, grads = grad(model, x, labels, mx.array(weights))
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state)
    model.eval()


def train_wake_model(
    models_dir: Path, name: str, tier: WakeTrainTier = "basic", *, cancel: threading.Event | None = None,
    on_progress: ProgressFn | None = None, steps: tuple[int, int] | None = None, seed: int = 11,
) -> WakeModelMeta:
    """Trains "Hey <name>" and writes models/wake/hey_<slug>.onnx plus its .json; raises TrainingCancelled (writing
    nothing) when `cancel` fires."""
    clean = name.strip() or "Dopa"
    spec = WAKE_TRAIN_TIERS[tier]
    cancel = cancel or threading.Event()
    report: ProgressFn = on_progress or (lambda *_: None)
    missing = [f for f in KOKORO_FILES if not (models_dir / f).exists()]
    if missing:
        raise RuntimeError(f"Kokoro voice files are missing from {models_dir} ({', '.join(missing)}); run `uv run ippoko setup` first")
    for filename in spec.feature_files:
        download_features(models_dir, filename, cancel=cancel, report=report)

    real, holdout = _negative_sets(models_dir, tier)
    rng = np.random.default_rng(seed)
    report("synthesizing", "Speaking sample phrases", 0.0)
    pos_raw, neg_raw = synthesize(models_dir, positive_phrases(clean), generic_hard_negatives(clean), cancel=cancel, report=report)
    if not pos_raw or not neg_raw:
        raise RuntimeError("No voices could speak the training phrases")
    pos = _embed(pos_raw, 12, frame_end_aligned, rng, label="wake word", cancel=cancel, report=report)
    hard = _embed(neg_raw, 6, frame_random, rng, label="look-alike", cancel=cancel, report=report)

    import mlx.core as mx

    mx.random.seed(seed)
    model = new_wake_mlp()
    s1, s2 = steps or spec.steps
    common = dict(rng=rng, total=s1 + s2, cancel=cancel, report=report)
    _fit(model, pos, hard, real, steps=s1, lr=1e-3, neg_weight=(1.5, 4.0), mined=None, step0=0, **common)
    report("training", "Finding the hardest real-audio windows", s1 / (s1 + s2))
    sample = np.arange(len(real)) if len(real) <= MINE_SAMPLE else np.sort(rng.choice(len(real), MINE_SAMPLE, replace=False))
    mined = sample[_scores(model, real, sample, cancel=cancel) > MINE_THRESHOLD]
    _fit(model, pos, hard, real, steps=s2, lr=4e-4, neg_weight=(2.5, 5.5), mined=mined, step0=s1, **common)

    report("evaluating", "Counting false wakes on held-out audio", 0.0)
    hours = len(holdout) * FRAME_SECONDS / 3600.0
    fp_per_hr = round(count_wakes(_scores(model, holdout, cancel=cancel)) / hours, 2) if hours else 0.0
    if cancel.is_set():
        raise TrainingCancelled
    onnx = custom_wake_model_path(models_dir, clean)
    export_wake_mlp_onnx(mlp_weights(model), onnx)
    meta = WakeModelMeta(clean, tier, datetime.now().isoformat(timespec="seconds"), fp_per_hr, onnx.stat().st_size)
    _write_atomic(_meta_path(models_dir, clean), json.dumps(asdict(meta), indent=2).encode("utf-8"))
    report("evaluating", f"Done: {fp_per_hr:.2f} false wakes/hr on {hours:.1f} hrs of held-out audio", 1.0)
    return meta

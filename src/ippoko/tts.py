from __future__ import annotations

import logging
import queue
import re
import subprocess
import threading
import urllib.request
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, suppress
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import sounddevice as sd

from ippoko.audio import resample_audio
from ippoko.bridge import get_active_bridge
from ippoko.config import DEFAULT_VOICE_PRESET, IppokoConfig
from ippoko.pronounce import Pronouncer, has_phonemes, plain_text, to_phonemes

log = logging.getLogger("ippoko.tts")
logging.getLogger("phonemizer").setLevel(logging.ERROR)

_KOKORO_RELEASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
KOKORO_MODEL_URL = f"{_KOKORO_RELEASE}/kokoro-v1.0.onnx"
KOKORO_VOICES_URL = f"{_KOKORO_RELEASE}/voices-v1.0.bin"
_PEAK = 0.92
_BLOCK = 2048


@dataclass(frozen=True)
class VoicePreset:
    name: str
    description: str
    voice_spec: str
    speed: float
    lang: str


VOICE_PRESETS: dict[str, VoicePreset] = {
    p.name: p
    for p in (
        VoicePreset("ippoko", "Warm, sharp British gentleman/friend (bm_george)", "bm_george", 1.06, "en-gb"),
        VoicePreset("anime", "Bright, energetic, playful cute anime girl (af_sky + jf_nezumi blend)", "af_sky:0.65+jf_nezumi:0.35", 1.12, "en-us"),
        VoicePreset("anime_warm", "Warm, expressive, affectionate anime bestie (af_heart + jf_alpha blend)", "af_heart:0.65+jf_alpha:0.35", 1.08, "en-us"),
        VoicePreset("anime_soft", "Soft, sweet, gentle anime vibe (bf_lily + jf_gongitsune blend)", "bf_lily:0.60+jf_gongitsune:0.40", 1.06, "en-gb"),
        VoicePreset("cozy", "Warm, natural American best friend (af_heart)", "af_heart", 1.04, "en-us"),
        VoicePreset("playful", "Lively, teasing American friend (af_bella)", "af_bella", 1.08, "en-us"),
        VoicePreset("bro", "Chill, direct American guy friend (am_michael)", "am_michael", 1.06, "en-us"),
    )
}

BACKCHANNEL_PHRASES: dict[str, str] = {"right": "Right...", "go_on": "Go on.", "yeah": "Yeah?"}

# Emoji sequences: flags, keycaps, and pictographs with variation selectors / skin tones / ZWJ joins.
# The TTS phonemizer would otherwise read them aloud by name ("smirking face").
_EMOJI_PICTO = "[\U0001f000-\U0001faff☀-➿⬀-⯿⌀-⏿" "←-⇿⤴⤵〰〽㊗㊙‼⁉™ℹⓂ©®]"
_EMOJI_MOD = "[︎️\U0001f3fb-\U0001f3ff\U000e0020-\U000e007f]*"
EMOJI_RE = re.compile(
    "[\U0001f1e6-\U0001f1ff]{2}"
    "|[#*0-9]️?⃣"
    f"|{_EMOJI_PICTO}{_EMOJI_MOD}(?:‍{_EMOJI_PICTO}{_EMOJI_MOD})*"
)
_DISPLAY_EMOJI_RE = re.compile(
    "[\U0001f1e6-\U0001f1ff\U0001f300-\U0001faff]|[←-⯿]️|⃣"
    "|[⌚⌛⏩-⏬⏰⏳◽◾☔☕♈-♓♿⚓"
    "⚡⚪⚫⚽⚾⛄⛅⛎⛔⛪⛲⛳⛵⛺⛽"
    "✅✊✋✨❌❎❓-❕❗➕-➗➰➿"
    "⬛⬜⭐⭕]"
)
_SPACE_BEFORE_PUNCT = (r"\s+([,.!?;:])", r"\1")
_SPEECH_REWRITES = [
    (re.compile(pattern), repl)
    for pattern, repl in (
        (r"```[\s\S]*?```", " I put the code in your T3 Code thread. "),
        (r"\[([^\]]+)\]\([^)]+\)", r"\1"),
        (r"https?://\S+", ""),
        (r"`([^`]+)`", r"\1"),
        (r"[*_~#>]+", ""),
        (r"(?<=\d)\s?–\s?(?=\d)", " to "),
        (r"[—–]", ", "),
        (r"(?m)^\s*[-•]\s+", ""),
        (r"(?m)^\s*\d+\.\s+", ""),
        (r"\n{2,}", ". "),
        (r"\n", " "),
        (r"\s{2,}", " "),
        _SPACE_BEFORE_PUNCT,
        (r"([,.!?;:])(?:\s*,)+", r"\1"),
    )
]


def extract_emojis(text: str) -> list[str]:
    return [m.group(0) for m in EMOJI_RE.finditer(text or "") if _DISPLAY_EMOJI_RE.search(m.group(0))]


def strip_emojis(text: str) -> str:
    s = re.sub(r"\s*(?:→|->|⟶)\s*", " to ", text or "")
    s = re.sub(*_SPACE_BEFORE_PUNCT, EMOJI_RE.sub(" ", s))
    return re.sub(r"[ \t]{2,}", " ", s).strip()


def sanitize_for_speech(text: str) -> str:
    s = strip_emojis(text) if text else ""
    for pattern, repl in _SPEECH_REWRITES:
        s = pattern.sub(repl, s)
    return s.strip()


def split_sentences(text: str, pronounce: Callable[[str], str] | None = None) -> list[str]:
    cleaned = sanitize_for_speech(text)
    if cleaned and pronounce is not None:
        cleaned = pronounce(cleaned)
    merged: list[str] = []
    for part in filter(None, (p.strip() for p in re.split(r"(?<=[.!?])\s+", cleaned))):
        if merged and len(merged[-1]) + len(part) < 120:
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return merged


def resolve_voice_settings(config: IppokoConfig) -> tuple[str, float, str]:
    preset = VOICE_PRESETS.get((config.tts.voice_preset or "").lower().strip(), VOICE_PRESETS[DEFAULT_VOICE_PRESET])
    custom = config.tts.kokoro_voice.strip()
    speed = float(config.tts.kokoro_speed) if config.tts.kokoro_speed > 0 else preset.speed
    if not custom:
        return preset.voice_spec, speed, preset.lang
    british = custom.split("+", 1)[0].split(":", 1)[0].strip().startswith(("bf_", "bm_"))
    return custom, speed, "en-gb" if british else "en-us"


def soften_backchannel(samples: np.ndarray, sr: int, volume: float = 0.9, semitones: float = -1.5) -> np.ndarray:
    from scipy.signal import butter, sosfilt

    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        return audio
    if abs(semitones) > 0.01:
        audio = resample_audio(audio, 100, int(round(2.0 ** (-semitones / 12.0) * 100)))
    audio = sosfilt(butter(2, 3200.0, btype="lowpass", fs=sr, output="sos"), audio).astype(np.float32, copy=False)
    audio = audio * max(0.05, min(volume, 1.0))
    n = min(int(sr * 0.06), audio.size // 2)
    if n > 1:
        audio[:n] *= np.linspace(0.0, 1.0, n, dtype=np.float32) ** 2
    return np.ascontiguousarray(audio, dtype=np.float32)


def _limit_peak(audio: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(audio)))
    return audio * (_PEAK / peak) if peak > _PEAK else audio


class SpeechSynthesizer:
    def __init__(self, config: IppokoConfig, output_device: int | None = None) -> None:
        self.config = config
        self.output_device = output_device
        self._kokoro: Any = None
        self._stop_event = threading.Event()
        self._on_stop: Callable[[], None] | None = None
        self._say_proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self._backchannel_cache: dict[str, tuple[np.ndarray, int]] = {}
        self._cached_voice_sig = ""
        self.pronouncer = Pronouncer(config.pronunciations_path)

    def _resolve_kokoro_voice_param(self, voice_spec: str) -> Any:
        if "+" not in voice_spec:
            return voice_spec.split(":", 1)[0].strip()
        parts = [p.strip().partition(":") for p in voice_spec.split("+") if p.strip()]
        if not parts:
            return "bm_george"
        weights = [float(w) if sep else 1.0 for _, sep, w in parts]
        blended = sum(self._kokoro.get_voice_style(name.strip()) * w for (name, _, _), w in zip(parts, weights))
        return blended / max(sum(weights), 1e-6)

    def ensure_kokoro_loaded(self, *, auto_download: bool = True) -> bool:
        if self.config.tts.engine != "kokoro":
            return False
        if self._kokoro is not None:
            return True
        models_dir = self.config.models_dir
        model_path, voices_path = models_dir / "kokoro-v1.0.onnx", models_dir / "voices-v1.0.bin"
        downloads = [(model_path, KOKORO_MODEL_URL, "model (~310MB)"), (voices_path, KOKORO_VOICES_URL, "voices (~27MB)")]
        try:
            for path, url, what in downloads:
                if auto_download and not path.exists():
                    log.info("Downloading Kokoro TTS %s to %s...", what, path)
                    urllib.request.urlretrieve(url, path)
        except Exception as exc:
            log.warning("Could not download Kokoro models (%s); falling back to macOS say.", exc)
            return False
        if not (model_path.exists() and voices_path.exists()):
            return False
        try:
            from kokoro_onnx import Kokoro

            self._kokoro = Kokoro(str(model_path), str(voices_path))
            spec, speed, _ = resolve_voice_settings(self.config)
            log.info("Loaded local Kokoro TTS (preset=%s, voice=%s, speed=%.2f)", self.config.tts.voice_preset, spec, speed)
            return True
        except Exception as exc:
            log.warning("Failed to load Kokoro TTS (%s); falling back to macOS say.", exc)
            return False

    def warmup_backchannels(self) -> None:
        if not self.ensure_kokoro_loaded(auto_download=True):
            return
        spec, speed, lang = resolve_voice_settings(self.config)
        conv = self.config.conversation
        vol, semis = float(conv.backchannel_volume), float(conv.backchannel_pitch_semitones)
        sig = f"{spec}|{speed}|{lang}|{vol}|{semis}"
        if sig == self._cached_voice_sig and self._backchannel_cache:
            return
        try:
            voice = self._resolve_kokoro_voice_param(spec)
            cache: dict[str, tuple[np.ndarray, int]] = {}
            for key, phrase in BACKCHANNEL_PHRASES.items():
                samples, sr = self._kokoro.create(phrase, voice=voice, speed=speed * 0.95, lang=lang)
                cache[key] = (soften_backchannel(np.asarray(samples, dtype=np.float32), int(sr), vol, semis), int(sr))
            self._backchannel_cache, self._cached_voice_sig = cache, sig
            log.info("Pre-cached %d instant backchannel clips for voice=%s", len(cache), spec)
        except Exception as exc:
            log.debug("Backchannel warmup skipped: %s", exc)

    def _resolve_output_samplerate(self, fallback_sr: int) -> int:
        with suppress(Exception):
            sr = int(round(float(sd.query_devices(self.output_device, "output").get("default_samplerate", 0))))
            if sr >= 16000:
                return sr
        return int(fallback_sr)

    def _prepare_audio(
        self, samples: np.ndarray, src_sr: int, *, target_sr: int | None = None, tail_sec: float = 0.06
    ) -> tuple[np.ndarray, int]:
        audio = np.asarray(samples, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            return audio, int(target_sr or src_sr)
        audio = _limit_peak(audio - float(np.mean(audio)))
        out_sr = int(target_sr or self._resolve_output_samplerate(src_sr))
        if out_sr != int(src_sr):
            audio = _limit_peak(resample_audio(audio, int(src_sr), out_sr))
        fade_len = min(int(out_sr * 0.010), audio.size // 2)
        if fade_len > 1:
            ramp = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
            audio = audio.copy()
            audio[:fade_len] *= ramp
            audio[-fade_len:] *= ramp[::-1]
        audio = np.concatenate([audio, np.zeros(int(out_sr * max(tail_sec, 0.0)), dtype=np.float32)])
        return np.ascontiguousarray(audio, dtype=np.float32), out_sr

    def _output_stream(self, samplerate: int) -> sd.OutputStream:
        return sd.OutputStream(
            samplerate=samplerate, channels=1, dtype="float32", device=self.output_device, latency="high", blocksize=_BLOCK
        )

    def _write(self, stream: sd.OutputStream, audio: np.ndarray) -> None:
        for pos in range(0, audio.size, _BLOCK):
            if self._stop_event.is_set():
                return
            stream.write(audio[pos : pos + _BLOCK].reshape(-1, 1))

    def _play_audio(self, samples: np.ndarray, sr: int, *, blocking: bool = True) -> None:
        bridge = get_active_bridge()
        if bridge is not None:
            audio, out_sr = self._prepare_audio(samples, sr, target_sr=int(sr))
            bridge.play(audio, out_sr, blocking=blocking, stop_event=self._stop_event)
            return
        audio, out_sr = self._prepare_audio(samples, sr)
        if audio.size == 0:
            return
        if not blocking:
            sd.play(audio, samplerate=out_sr, device=self.output_device, blocking=False, latency="high", blocksize=_BLOCK)
            return
        with self._output_stream(out_sr) as stream:
            self._write(stream, audio)

    def play_backchannel(self, kind: str = "right", *, blocking: bool = True) -> None:
        self.warmup_backchannels()
        clip = self._backchannel_cache.get(kind) or self._backchannel_cache.get("right")
        if clip is None:
            return
        try:
            self._play_audio(*clip, blocking=blocking)
        except Exception as exc:
            log.debug("Backchannel playback error: %s", exc)

    def stop(self) -> None:
        self._stop_event.set()
        if (on_stop := self._on_stop) is not None:
            on_stop()
        bridge = get_active_bridge()
        if bridge is not None:
            bridge.stop_playback()
        with suppress(Exception):
            sd.stop()
        proc = self._say_proc
        if proc is not None and proc.poll() is None:
            with suppress(Exception):
                proc.terminate()

    def speak(self, text: str | Iterable[str], *, on_stop: Callable[[], None] | None = None) -> None:
        """
        Say `text`, or the pieces of a text still being written: each piece is said as it comes, "" means "wait".
        `stop()` calls `on_stop` at once, while `speak` may first have to finish the sentence it is synthesizing.
        """
        sentences: Iterable[str] = split_sentences(text, self._pronounce) if isinstance(text, str) else self._sentences(text)
        if not sentences:
            return
        with self._lock:
            self._stop_event.clear()
            self._on_stop = on_stop
            if self.ensure_kokoro_loaded(auto_download=True):
                self._speak_kokoro(sentences)
                return
            for line in [" ".join(sentences)] if isinstance(text, str) else sentences:
                self._speak_macos_say(plain_text(line))

    def _sentences(self, pieces: Iterable[str]) -> Iterator[str]:
        for piece in pieces:
            if self._stop_event.is_set():
                return
            yield from split_sentences(piece.strip(), self._pronounce)

    def _pronounce(self, text: str) -> str:
        try:
            return self.pronouncer.apply(text)
        except Exception as exc:
            log.warning("Pronunciation pass failed (%s); speaking the text as written.", exc)
            return text

    def _kokoro_create(self, sentence: str, voice_param: Any, speed: float, lang: str) -> tuple[Any, int]:
        if has_phonemes(sentence):
            tokenizer = getattr(self._kokoro, "tokenizer", None)
            if tokenizer is not None:
                try:
                    phonemes = to_phonemes(sentence, lambda piece: tokenizer.phonemize(piece, lang))
                    return self._kokoro.create(phonemes, voice=voice_param, speed=speed, lang=lang, is_phonemes=True)
                except Exception as exc:
                    log.warning("Phoneme override failed (%s); reading %r as written.", exc, sentence[:40])
            sentence = plain_text(sentence)
        return self._kokoro.create(sentence, voice=voice_param, speed=speed, lang=lang)

    def _synth(self, sentence: str, voice: tuple[Any, float, str], target_sr: int | None) -> tuple[np.ndarray, int] | None:
        if self._stop_event.is_set():
            return None
        samples, sr = self._kokoro_create(sentence, *voice)
        if self._stop_event.is_set():
            return None
        return self._prepare_audio(samples, int(sr), target_sr=target_sr or int(sr), tail_sec=0.08)

    def _clips(
        self, sentences: Iterable[str], voice: tuple[Any, float, str], target_sr: int | None, on_error: Callable[[Exception, str], None]
    ) -> Iterator[tuple[np.ndarray, int]]:
        made: queue.SimpleQueue[tuple[str, tuple[np.ndarray, int] | Exception | None] | None] = queue.SimpleQueue()

        def synth_ahead() -> None:
            try:
                for sentence in sentences:
                    try:
                        clip = self._synth(sentence, voice, target_sr)
                    except Exception as exc:
                        clip = exc
                    made.put((sentence, clip))
                    if clip is None:
                        return
            finally:
                made.put(None)

        with ThreadPoolExecutor(max_workers=1) as pool:
            job = pool.submit(synth_ahead)
            for sentence, clip in iter(made.get, None):
                if isinstance(clip, Exception):
                    on_error(clip, sentence)
                elif clip is not None:
                    yield clip
            job.result()

    def _speak_kokoro(self, sentences: Iterable[str]) -> None:
        spec, speed, lang = resolve_voice_settings(self.config)
        voice = (self._resolve_kokoro_voice_param(spec), speed, lang)
        bridge = get_active_bridge()
        if bridge is not None:
            def skip(exc: Exception, sentence: str) -> None:
                log.warning("Kokoro synthesis failed (%s) for %r; skipping sentence.", exc, sentence[:40])

            bridge.play_clips(self._clips(sentences, voice, None, skip), stop_event=self._stop_event)
            return

        def say_instead(exc: Exception, sentence: str) -> None:
            log.warning("Kokoro synthesis failed (%s); falling back to macOS say.", exc)
            self._speak_macos_say(plain_text(sentence))

        out_sr = self._resolve_output_samplerate(24000)
        taken: list[str] = []
        noted = (taken.append(s) or s for s in sentences)
        try:
            with self._output_stream(out_sr) as stream, closing(self._clips(noted, voice, out_sr, say_instead)) as clips:
                for audio, _ in clips:
                    self._write(stream, audio)
                if self._stop_event.is_set():
                    with suppress(Exception):
                        stream.abort()
        except Exception as exc:
            log.warning("Kokoro playback failed (%s); falling back to macOS say.", exc)
            self._speak_macos_say(plain_text(" ".join([*taken, *noted])))

    def _speak_macos_say(self, text: str) -> None:
        if self._stop_event.is_set():
            return
        try:
            self._say_proc = subprocess.Popen(["say", "-v", self.config.tts.macos_voice, "-r", str(self.config.tts.macos_rate), text])
            self._say_proc.wait()
        finally:
            self._say_proc = None

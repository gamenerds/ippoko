from __future__ import annotations

import logging
import re
import subprocess
import threading
from collections import deque
from functools import cache
from itertools import chain
from math import gcd
from pathlib import Path
from typing import Any

import numpy as np
import sounddevice as sd
from scipy.signal import resample_poly

from ippoko.bridge import get_active_bridge

log = logging.getLogger("ippoko.audio")

DEFAULT_VOLUME_STEP = 15

VIRTUAL_AUDIO_PATTERNS = (
    "background music", "blackhole", "loom", "juststream", "zoomaudiodevice", "microsoft teams",
    "soundflower", "loopback", "vb-cable", "virtual", "immersed", "krisp",
)
_MIC_PRIORITY = ("airpods", "headset", "headphone", "external", "usb", "yeti", "shure", "rode", "macbook", "built-in")
_HEADPHONE_KEYWORDS = ("airpods", "headphone", "headset", "earbud", "beats", "bose", "sony wh", "wf-", "buds", "external headphones")


def is_virtual_device(name: str) -> bool:
    lower = name.lower()
    return any(pattern in lower for pattern in VIRTUAL_AUDIO_PATTERNS)


def rms(frame: np.ndarray) -> float:
    return float(np.sqrt(np.mean(frame * frame)))


def f32_to_i16(audio: np.ndarray) -> np.ndarray:
    return np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)


class AmbientNoiseFloor:
    def __init__(
        self, *, window_frames: int = 375, min_samples: int = 25, percentile: float = 0.35, noisy_enter: float = 0.005, noisy_exit: float = 0.0025
    ) -> None:
        self._samples: deque[float] = deque(maxlen=window_frames)
        self._min_samples, self._percentile = min_samples, percentile
        self._noisy_enter, self._noisy_exit = noisy_enter, noisy_exit
        self.floor, self.is_noisy = 0.0, False

    def observe(self, rms: float) -> float:
        self._samples.append(max(0.0, float(rms)))
        if len(self._samples) < self._min_samples:
            self.floor, self.is_noisy = 0.0, False
            return 0.0
        ordered = sorted(self._samples)
        self.floor = ordered[min(len(ordered) - 1, int(len(ordered) * self._percentile))]
        if self.is_noisy and self.floor <= self._noisy_exit:
            self.is_noisy = False
        elif not self.is_noisy and self.floor >= self._noisy_enter:
            self.is_noisy = True
        return self.floor

    def speech_rms_threshold(self, base: float = 0.009, *, ratio: float = 2.2, cap: float = 0.045) -> float:
        return min(cap, max(base, self.floor * ratio))


def list_devices(direction: str) -> list[dict[str, Any]]:
    channels = f"max_{direction}_channels"
    return [
        {
            "index": idx,
            "name": str(dev["name"]),
            "channels": int(dev[channels]),
            "samplerate": float(dev["default_samplerate"]),
            "virtual": is_virtual_device(str(dev["name"])),
        }
        for idx, dev in enumerate(sd.query_devices())
        if dev[channels] > 0
    ]


def _find_device(devices: list[dict[str, Any]], preference: str) -> dict[str, Any] | None:
    if preference.isdigit():
        by_index = next((d for d in devices if d["index"] == int(preference)), None)
        if by_index is not None:
            return by_index
    return next((d for d in devices if preference.lower() in d["name"].lower()), None)


def select_input_device(preference: str = "") -> tuple[int, str, float]:
    inputs = list_devices("input")
    if not inputs:
        raise RuntimeError("No audio input devices found on this Mac.")
    preference = preference.strip()
    chosen = _find_device(inputs, preference) if preference else None
    if chosen is None:
        if preference:
            log.warning("Preferred input device %r not found; falling back to auto-select.", preference)
        try:
            default_index = sd.default.device[0]
        except Exception:
            default_index = None
        physical = [d for d in inputs if not d["virtual"]]
        candidates = chain(
            (d for d in physical if d["index"] == default_index),
            (d for keyword in _MIC_PRIORITY for d in physical if keyword in d["name"].lower()),
            physical,
            inputs,
        )
        chosen = next(candidates)
    return chosen["index"], chosen["name"], chosen["samplerate"]


def select_output_device(preference: str = "") -> int | None:
    preference = preference.strip()
    chosen = _find_device(list_devices("output"), preference) if preference else None
    return chosen["index"] if chosen else None


def is_headphone_name(name: str) -> bool:
    lower = (name or "").lower()
    return any(keyword in lower for keyword in _HEADPHONE_KEYWORDS)


def is_headphone_output(output_device: int | None = None) -> bool:
    try:
        idx = output_device if output_device is not None else sd.default.device[1]
        if idx is None or idx < 0:
            return False
        return is_headphone_name(str(sd.query_devices(idx).get("name", "")))
    except Exception:
        return False


def resample_audio(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr:
        return audio.astype(np.float32, copy=False)
    g = gcd(int(src_sr), int(dst_sr))
    return resample_poly(audio, int(dst_sr) // g, int(src_sr) // g).astype(np.float32, copy=False)


_CHIME_RATE = 24000
_CHIMES: dict[str, tuple[list[tuple[float, float]], float]] = {
    "chime": ([(783.99, 0.095), (1046.50, 0.16)], 0.22),
    "tick": ([(1318.51, 0.08)], 0.14),
    "dismiss": ([(783.99, 0.08), (587.33, 0.13)], 0.16),
    "thinking": ([(523.25, 0.09), (659.25, 0.14)], 0.17),
    "thinking_pulse": ([(523.25, 0.10)], 0.09),
    "wake_alarm": ([(523.25, 0.11), (659.25, 0.11), (783.99, 0.11), (1046.50, 0.24)], 0.28),
    # A major, slower and softer than the wake alarm's C major run, so the two never sound alike
    "pomodoro_work_done": ([(440.00, 0.15), (554.37, 0.15), (659.25, 0.15), (880.00, 0.45)], 0.22),
    "pomodoro_break_done": ([(783.99, 0.10), (987.77, 0.24)], 0.20),
}
_FALLBACK_CHIME = ([(880.0, 0.12)], 0.18)
_HARMONICS = ((1.0, 0.78), (2.0, 0.16), (3.0, 0.06))


@cache
def _chime(kind: str) -> np.ndarray:
    notes, gain = _CHIMES.get(kind, _FALLBACK_CHIME)
    chunks = []
    for freq, dur in notes:
        t = np.linspace(0.0, dur, int(_CHIME_RATE * dur), endpoint=False, dtype=np.float32)
        wave = sum(weight * np.sin(2 * np.pi * freq * harmonic * t) for harmonic, weight in _HARMONICS)
        env = np.exp(-t * (6.5 / max(dur, 0.05)))
        attack, tail = max(1, int(_CHIME_RATE * 0.012)), max(1, int(_CHIME_RATE * 0.015))
        env[:attack] *= np.linspace(0.0, 1.0, attack, dtype=np.float32)
        env[-tail:] *= np.linspace(1.0, 0.0, tail, dtype=np.float32)
        chunks.append((wave * env * gain).astype(np.float32))
    return np.concatenate(chunks)


def play_sound(sound_name: str, *, output_device: int | None = None, blocking: bool = False) -> None:
    if not sound_name or sound_name == "none":
        return
    system_sound = Path(f"/System/Library/Sounds/{sound_name}.aiff")
    if system_sound.exists():
        if blocking:
            subprocess.run(["afplay", str(system_sound)], check=False)
        else:
            subprocess.Popen(["afplay", str(system_sound)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return
    wav = _chime(sound_name)
    bridge = get_active_bridge()
    if bridge is not None:
        bridge.play(wav, _CHIME_RATE, blocking=blocking, speech=False)  # a chime must not move the avatar's mouth
        return

    def _play() -> None:
        try:
            sd.play(wav, samplerate=_CHIME_RATE, device=output_device, blocking=True)
        except Exception as exc:
            log.debug("Audio playback error (%s): %s", sound_name, exc)

    if blocking:
        _play()
    else:
        threading.Thread(target=_play, daemon=True).start()


def run_osascript(script: str, *, timeout: float = 5.0) -> str | None:
    try:
        result = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=timeout, check=False)
    except Exception:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def get_macos_volume() -> int | None:
    out = run_osascript("output volume of (get volume settings)", timeout=3.0)
    return int(out) if out and out.isdigit() else None


def set_macos_volume(level: int) -> None:
    run_osascript(f"set volume output volume {max(0, min(100, int(level)))} without output muted", timeout=3.0)


_FACTOR_RE = re.compile(r"\*(?P<a>{n})|(?P<b>{n})x|x(?P<c>{n})".format(n=r"[0-9]+(?:\.[0-9]+)?"))
_LEVEL_RE = re.compile(r"(?P<sign>[+-]?)(?P<n>[0-9]{1,3})(?P<percent> ?%)?")


def parse_volume_spec(raw: Any, *, default_step: int = DEFAULT_VOLUME_STEP) -> tuple[str, float] | None:
    """
    ("mul", factor) for "*2", "2x" or "+50%" (relative to the current volume), ("delta", points) for "up", "down" or
    "+N", ("set", level) for "max" or "N"; None when it is none of those.
    """
    if isinstance(raw, bool) or not isinstance(raw, (int, str)) or (isinstance(raw, int) and raw < 0):
        return None
    text = str(raw).strip().lower()
    if text in ("up", "down"):
        return "delta", default_step if text == "up" else -default_step
    if text in ("max", "full"):
        return "set", 100
    if m := _FACTOR_RE.fullmatch(text):
        factor = float(m["a"] or m["b"] or m["c"])
        return ("mul", factor) if 0.05 <= factor <= 10.0 and factor != 1.0 else None
    m = _LEVEL_RE.fullmatch(text)
    if not m:
        return None
    sign, n = m["sign"], int(m["n"])
    if not sign:
        return ("set", n) if n <= 100 else None
    if n == 0 or n > (500 if m["percent"] and sign == "+" else 100):
        return None
    change = n if sign == "+" else -n
    return ("mul", 1.0 + change / 100.0) if m["percent"] else ("delta", change)


def canonical_volume_spec(raw: Any) -> str:
    parsed = parse_volume_spec(raw)
    if parsed is None:
        return ""
    text = str(raw).strip().lower()
    if text in ("up", "down", "max", "full"):
        return "max" if text == "full" else text
    kind, amount = parsed
    if kind == "mul":
        return f"*{round(amount, 4):g}" if amount >= 0.05 else "0"  # "-96%" and beyond: silence, and "*0" is not a valid spec
    return f"{amount:+d}" if kind == "delta" else str(amount)


def _scaled_volume(cur: int, factor: float) -> int:
    target = max(0, min(100, round((cur or 10) * factor))) if factor > 1.0 else round(cur * factor)
    if factor > 1.0 and cur < 100 and target <= cur:
        return min(100, cur + 6)
    if factor < 1.0 and cur > 0 and target >= cur:
        return max(0, cur - 6)
    return target


def adjust_macos_volume(spec: Any, *, default_step: int = DEFAULT_VOLUME_STEP) -> tuple[int, int] | None:
    """Change the Mac's output volume; (old, new), or None when the spec is invalid or macOS reports no volume."""
    parsed = parse_volume_spec(spec, default_step=default_step)
    cur = get_macos_volume() if parsed is not None else None
    if parsed is None or cur is None:
        return None
    kind, amount = parsed
    target = _scaled_volume(cur, amount) if kind == "mul" else max(0, min(100, int(cur + amount if kind == "delta" else amount)))
    set_macos_volume(target)
    actual = get_macos_volume()
    # Some outputs only have 16 notches (19 -> 21 stays 19), so a small relative change needs a push to the next one.
    if kind != "set" and actual is not None:
        push = None
        if target > cur and actual <= cur:
            push = min(100, max(target + 5, cur + 7))
        elif target < cur and actual >= cur:
            push = max(0, min(target - 5, cur - 7))
        if push is not None:
            set_macos_volume(push)
            actual = get_macos_volume()
    return cur, target if actual is None else actual


def is_macos_output_muted() -> bool | None:
    out = run_osascript("output muted of (get volume settings)", timeout=3.0)
    return {"true": True, "false": False}.get((out or "").lower())


def unmute_macos_output() -> None:
    run_osascript("set volume without output muted", timeout=3.0)


def send_macos_notification(title: str, message: str, sound: str = "") -> None:
    safe_title = title.replace("\\", "\\\\").replace('"', '\\"')
    safe_msg = message.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")[:220]
    script = f'display notification "{safe_msg}" with title "{safe_title}"'
    if sound:
        script += f' sound name "{sound}"'
    run_osascript(script)


def get_macos_idle_seconds() -> float | None:
    try:
        out = subprocess.check_output(["ioreg", "-c", "IOHIDSystem"], text=True, timeout=3)
    except Exception:
        return None
    for line in out.splitlines():
        if "HIDIdleTime" in line and "=" in line:
            value = line.split("=")[-1].strip()
            if value.isdigit():
                return int(value) / 1_000_000_000.0
    return None

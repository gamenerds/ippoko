"""Shared builders and fakes for the test suite. Fixtures live in conftest.py."""

from __future__ import annotations

import json
import queue
import subprocess
import tempfile
import threading
import time
import wave
from collections import Counter, deque
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from ippoko.config import IppokoConfig, WakeConfig
from ippoko.daemon import DaemonState, IppokoDaemon
from ippoko.local_llm import TURN_CONTROL_PROMPT, LocalBrain
from ippoko.mac.link import App, Apps, Box, ClickKind, Control, MacError, MacLinkError, Screen, Text
from ippoko.native_host import NativeHost
from ippoko.nudges import NudgeContext
from ippoko.pomodoro import PomodoroTimer
from ippoko.promises import HOLD_PROMISE_PROMPT
from ippoko.ram import BYTES_PER_GIB, SystemMemory
from ippoko.scheduler import ProactiveScheduler
from ippoko.t3_client import ListenControl
from ippoko.updater import Updater
from ippoko.voice_settings import SETTINGS_PARSE_PROMPT
from ippoko.wake import FRAME_SAMPLES, HybridWakeDetector

DAY = datetime(2026, 11, 30)  # a Monday
GOALS = """# My Goals

## This Week
- Ship the portfolio

## Today's Top Priorities
- [ ] Keep improving Ippoko / Mika (2026-11-30)
- [ ] Edit and improve my résumé (CV) for job applications (2026-11-30)
- [x] Reply to recruiter email
"""
NO_AUDIO = np.zeros(0, dtype=np.float32)


def at(h: int, m: int = 0, s: int = 0, days: int = 0) -> datetime:
    return DAY.replace(hour=h, minute=m, second=s) + timedelta(days=days)


def wait_for(check, seconds: float = 3.0) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if check():
            return True
        time.sleep(0.01)
    return check()


def frame(level: float) -> np.ndarray:
    """One 80 ms mic frame of constant loudness `level`."""
    return np.full(FRAME_SAMPLES, level, dtype=np.float32)


def feed(d: IppokoDaemon, level: float, n: int) -> None:
    """Queue `n` mic frames of loudness `level` for the daemon, as the audio callback would."""
    for _ in range(n):
        d._audio_queue.put(frame(level))


def synth_phrase(phrase: str, voice: str = "Samantha", pad_sec: float = 0.0) -> np.ndarray:
    """16 kHz speech from macOS `say`, written to a file (never played), with `pad_sec` of silence on each side."""
    with tempfile.TemporaryDirectory() as tmp:
        wav_path = Path(tmp) / "say.wav"
        subprocess.run(["say", "-v", voice, "-o", str(wav_path), "--data-format=LEI16@16000", phrase], check=True)
        with wave.open(str(wav_path), "rb") as wf:
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    pad = np.zeros(int(16000 * pad_sec), dtype=np.float32)
    return np.concatenate([pad, pcm, pad])


def nudge_ctx(**kw) -> NudgeContext:
    base = dict(now=at(11, 30), count=4, no_progress_streak=0, unanswered_streak=0, tone=0,
                priorities=["Keep improving Ippoko / Mika"], current_block=None, next_block=None)
    return NudgeContext(**{**base, **kw})


# --- Local model fakes ----------------------------------------------------------------------------

PROMPTS = {
    "settings": SETTINGS_PARSE_PROMPT,
    "hold": HOLD_PROMISE_PROMPT,
    "turn": TURN_CONTROL_PROMPT,
}


def settings_json(*commands: tuple[str, str] | tuple[str, str, str]) -> str:
    """The settings model's JSON answer listing `(setting, value[, heard])` commands."""
    return json.dumps({"changes_settings": bool(commands), "commands": [dict(zip(("setting", "value", "heard"), c)) for c in commands]})


class FakeBrain:
    """Stands in for Qwen3-4B: a canned answer per prompt ('none' to the rest), counting each question."""

    def __init__(self, **answers: str) -> None:
        self.answers = answers
        self.asked: Counter[str] = Counter()

    def classify_setting(self, system: str, _text: str, **_kw: object) -> str:
        question = {prompt: name for name, prompt in PROMPTS.items()}[system]
        self.asked[question] += 1
        return self.answers.get(question, "none")

    def chat(self, messages: list[dict[str, str]], **_kw: object) -> str:
        return self.classify_setting(messages[0]["content"], messages[-1]["content"])

    classify_turn_control = LocalBrain.classify_turn_control  # the real parse over the canned "turn" answer


class FakeLocalModel(LocalBrain):
    """The real LocalBrain prompt and parse logic over a canned MLX model: `answers` by the user's words, else `default`."""

    def __init__(self, default: str, answers: dict[str, str] | None = None, config: IppokoConfig | None = None) -> None:
        super().__init__(config or IppokoConfig())
        self._model = object()
        self.default, self.answers = default, answers or {}
        self.prompts: list[tuple[str, str]] = []

    def warmup(self) -> bool:
        return True

    def _generate_unlocked(self, system_prompt, user_prompt, *, max_tokens=24, cache_prefix=False):  # type: ignore[override]
        self.prompts.append((system_prompt, user_prompt))
        return self.answers.get(user_prompt.rsplit("User: ", 1)[-1], self.default)


# --- Half-built app objects (no audio devices, models or sockets) ----------------------------------


def make_daemon(config: IppokoConfig | None = None, **attrs) -> IppokoDaemon:
    """A IppokoDaemon with the state the turn, session and speech code reads; mocks for every subsystem."""
    d = IppokoDaemon.__new__(IppokoDaemon)
    d.config = config or IppokoConfig()
    d._audio_queue = queue.Queue()
    d._busy_lock, d._ptt_held, d._ptt_requested, d._stop_event = (
        threading.Lock(), threading.Event(), threading.Event(), threading.Event(),
    )
    d._speech_lock, d._speech_wanted, d._speech_downloading, d._speech_download_gen = threading.Lock(), "", set(), 0
    d._local_downloading = set()
    d._local_reload_gen = 0
    d._wake_lock, d._wake_confirm_seq, d._wake_alarm_session, d._wake_alarm_pending_seq, d._active_wake_cancel = (
        threading.Lock(), 0, False, None, None
    )
    d._wake_train_lock, d._wake_train_cancel, d._wake_train_state = threading.Lock(), None, None
    d._muted, d._listening_enabled, d._in_session, d._session_checkin_sent = False, True, False, False
    d._session_last_activity = time.monotonic()
    d._heard_user_voice = False
    d._turn_cancel = threading.Event()
    d._text_queue, d._reply_seq, d._current_reply_id = queue.Queue(), 0, ""
    d._state, d._on_state, d._on_reply, d._on_transcript = DaemonState.IDLE, None, None, None
    d.bridge, d._input_name, d._output_idx, d._last_assistant_line = None, "Mic", None, ""
    d._listen_ctrl = ListenControl(listen_mode="conversation")
    d.wake, d.tts, d.registry, d.music, d.t3, d.local_brain = (MagicMock() for _ in range(6))
    d.smart_turn = None
    d.music.current.return_value = MagicMock(playing=False, label="")
    d.local_brain.classify_setting.return_value = "none"
    d.local_brain.classify_turn_control.return_value = "pass"  # an ordinary turn unless a test says otherwise
    d.registry.get_focus.return_value = None  # no thread has the user's voice
    d.pomodoro = PomodoroTimer(d.config)
    for name, value in attrs.items():
        setattr(d, name, value)
    return d


def say_turn(d: IppokoDaemon, text: str, reason: str = "test", *, wake: bool = False, play_ack: bool = False):
    """One conversational turn in which the listener heard `text`."""
    d._listen_with_semantic_gate = MagicMock(return_value=(text, reason))
    return d._run_conversational_turn(prefix_audio=NO_AUDIO, play_ack=play_ack, triggered_by_wake=wake)


def make_host(config: IppokoConfig, daemon, **attrs) -> NativeHost:
    """A NativeHost wired to `daemon` without opening the Swift app's sockets."""
    host = NativeHost.__new__(NativeHost)
    host.config, host.daemon, host.bridge = config, daemon, MagicMock()
    host._pending_lock, host._pending, host._push_lock, host._last_payload = threading.Lock(), [], threading.RLock(), None
    host._last_state, host._last_detail = DaemonState.IDLE, ""
    host.updater = Updater()
    host._system_memory = SystemMemory(64 * BYTES_PER_GIB)  # every model fits, whatever Mac or CI runner runs the tests
    for name, value in attrs.items():
        setattr(host, name, value)
    return host


def hears(prompted: str, unprompted: str):
    """A Whisper `transcribe` that hears `prompted` with the 'Hey Mika. Mika.' prompt and `unprompted` without."""
    return lambda audio, initial_prompt=None: prompted if initial_prompt else unprompted


def wake_detector(prompted: str, unprompted: str) -> tuple[HybridWakeDetector, MagicMock]:
    """A wake detector mid-utterance (1.1 s of speech buffered) over a fake Whisper; see `hears`."""
    whisper = MagicMock()
    whisper.transcribe.side_effect = hears(prompted, unprompted)
    det = HybridWakeDetector.__new__(HybridWakeDetector)
    det.config, det.whisper, det.assistant_name, det._oww, det.wake_log = WakeConfig(), whisper, "Mika", None, None
    det._vad = MagicMock()
    det._last_trigger_ts, det._preroll = 0.0, deque(maxlen=8)
    det._in_speech, det._silence_frames, det._checked_mid_utterance = True, 0, False
    det._utterance, det._near_miss = 1, None
    rng = np.random.default_rng(0)
    det._speech_frames = [(0.02 * rng.standard_normal(FRAME_SAMPLES)).astype(np.float32) for _ in range(14)]
    return det, whisper


def make_scheduler(cfg: IppokoConfig, memory, t3=None, spoken: list | None = None, **kw) -> ProactiveScheduler:
    """A ProactiveScheduler whose spoken lines land in `spoken` as (text, listen_after, chime)."""
    kw.setdefault("on_speak_proactive", lambda text, listen, chime: spoken.append((text, listen, chime)))
    return ProactiveScheduler(cfg, memory, t3 or MagicMock(), registry=MagicMock(), is_busy=lambda: False, **kw)


# --- The Mac as Ippoko.app shows it ---------------------------------------------------------------

INSTALLED = tuple(App(name, f"test.{name}") for name in ("Calendar", "Discord", "Figma", "Finder", "Google Chrome", "Mail", "Maps",
                                                         "Notes", "Safari", "Slack", "Spotify", "Visual Studio Code"))


def make_screen(*names: str, app: str = "Mail", window: str = "Inbox", snapshot: int = 1, texts: tuple[Text, ...] = ()) -> Screen:
    """A window with one button per name, one below the other."""
    controls = tuple(Control(i, "button", name, Box(100, 100 + 40 * i, 80, 24)) for i, name in enumerate(names))
    return Screen(snapshot, app, f"test.{app}", window, any(names), controls, texts)


class FakeLink:
    """Ippoko.app on a pretend Mac: shows `screen`, notes what it was told to do, and answers an op in `errors` with that error."""

    def __init__(self, screen: Screen | None = None, *, running: tuple[str, ...] = ("Mail", "Spotify"), **errors: MacError | MacLinkError) -> None:
        self.screen = screen or make_screen("Reply", "Send", "Delete")
        self.running = [app for app in INSTALLED if app.name in running]
        self.errors = errors
        self.did: list[tuple[object, ...]] = []
        self.ocr_texts: list[str] = []  # what can be read in the picture of the screen
        self._ocr_screen: Screen | None = None
        self.settles: list[int] = []

    def _answer(self, op: str) -> None:
        if op in self.errors:
            error = self.errors[op]
            raise error if isinstance(error, MacLinkError) else MacLinkError(error)

    def _do(self, op: str, *what: object) -> None:
        self._answer(op)
        self.did.append((op, *what))

    def read_screen(self) -> Screen:
        self._answer("read_screen")
        return self.screen

    def apps(self) -> Apps:
        self._answer("apps")
        return Apps(self.screen.app, tuple(self.running), INSTALLED)

    def click(self, snapshot: int, control: int, kind: ClickKind) -> None:
        if self._ocr_screen is not None and snapshot == self._ocr_screen.snapshot:
            self._answer("click")
            self._do("ocr_click", self._ocr_screen.controls[control].name, kind.value)
            return
        assert snapshot == self.screen.snapshot
        self._do("click", self.screen.controls[control].name, kind.value)

    def open_app(self, bundle: str) -> None:
        self._do("open_app", bundle)
        self.screen = make_screen("New", app=bundle.removeprefix("test."), window="", snapshot=self.screen.snapshot + 1)

    def quit_app(self, bundle: str) -> None:
        self._do("quit_app", bundle)

    def scroll(self, direction: str) -> None:
        self._do("scroll", direction)

    def press_keys(self, combo: str) -> None:
        self._do("press_keys", combo)

    def type_text(self, text: str) -> None:
        self._do("type_text", text)

    def open_url(self, url: str, *, reuse_only: bool = False) -> None:
        if reuse_only:
            self._answer("open_url_reuse")
        self._do("open_url", url)

    def media(self, action: str) -> None:
        self._do("media", action)

    def menu(self, item: str) -> str:
        self._do("menu", item)
        return f"File > {item}"

    def read_ocr(self) -> Screen:
        self._answer("read_ocr")
        controls = tuple(Control(i, "label", text, Box(40, 100 + 40 * i, 80, 24)) for i, text in enumerate(self.ocr_texts))
        texts = tuple(Text(text, Box(40, 100 + 40 * i, 80, 24)) for i, text in enumerate(self.ocr_texts))
        self._ocr_screen = Screen(
            self.screen.snapshot + 1000, self.screen.app, self.screen.bundle, self.screen.window, bool(controls), controls, texts
        )
        return self._ocr_screen

    def wait_settle(self, max_ms: int) -> None:
        self._answer("wait_settle")
        self.settles.append(max_ms)

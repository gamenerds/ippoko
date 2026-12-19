from __future__ import annotations

import contextlib
import logging
import queue
import re
import subprocess
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np
import sounddevice as sd

from ippoko import computer_use
from ippoko.audio import (
    AmbientNoiseFloor,
    adjust_macos_volume,
    f32_to_i16,
    is_headphone_name,
    is_headphone_output,
    play_sound,
    resample_audio,
    rms,
    select_input_device,
    select_output_device,
    send_macos_notification,
)
from ippoko.bridge import NativeBridge
from ippoko.cancel import TurnCancelled, cancellable, check_cancelled
from ippoko.config import IppokoConfig, ensure_macos, hide_name, on_setting_change, set_setting, sync_from_disk
from ippoko.file_watch import FileWatcher
from ippoko.local_llm import LocalBrain, is_local_model_cached
from ippoko.memory import MemoryStore
from ippoko.models import (
    UTILITY_MODEL,
    LocalModelChoice,
    SpeechModelChoice,
    current_local_model,
    download_speech_model,
    is_quota_error,
    set_local_model,
)
from ippoko.models import current as current_model
from ippoko.music import MusicMonitor, get_now_playing, looks_like_music_noise
from ippoko.pomodoro import PomodoroPhase, PomodoroSnapshot, PomodoroTimer, execute_pomodoro_command, parse_pomodoro_command
from ippoko.power import PowerMonitor
from ippoko.promises import describe_proactive_schedule, honor_reply_promises
from ippoko.registry import ThreadRegistry
from ippoko.reply_stream import ReplyStream
from ippoko.router import RouteDecision, route_utterance
from ippoko.scheduler import STANDBY_MODE_NOTE, ProactiveScheduler, restore_wake_volume
from ippoko.smart_turn import SMART_TURN_TAIL_FRAMES, SmartTurnDetector, has_trailing_incomplete_cue
from ippoko.stt import (
    WhisperEngine,
    contains_wake_word,
    split_at_stop_phrase,
    strip_leading_wake_word,
)
from ippoko.t3_client import ListenControl, T3CodeClient
from ippoko.tts import SpeechSynthesizer
from ippoko.updater import mark_good
from ippoko.voice_settings import MODES, SettingCommand, apply_setting, parse_settings, switch_model
from ippoko.wake import FRAME_SAMPLES, FRAME_SECONDS, PREROLL_FRAMES, SAMPLE_RATE, HybridWakeDetector, WakeLog, wake_prompt
from ippoko.wake_schedule import count_late_start_as_awake, wake_active
from ippoko.wake_train import (
    TrainingCancelled,
    WakeTrainStage,
    WakeTrainTier,
    delete_training_data,
    delete_wake_model,
    train_wake_model,
    wake_model_status,
)
from ippoko.watcher import ThreadWatcher, _is_sleep_hours

log = logging.getLogger("ippoko.daemon")

LIVE_LISTEN_KEYS = (
    "muted", "off", "conversation", "extended_think", "confirm", "always_on", "session", "wake_word",
)
CLEAR_VOICE_HOLD_FRAMES = 12  # ~1s: the dips between words are still the user talking, not the room
# How many clear-voice frames in one turn make it the user talking: ~0.4s, or ~3s where a nearby stranger is likely
USER_VOICE_FRAMES, USER_VOICE_FRAMES_NOISY = 5, 38

_SESSION_LABELS = {
    "conversation": "In conversation — just talk",
    "extended_think": "Take your time — still listening",
    "confirm": "Waiting for your yes / no",
}
_EMPTY = np.zeros(0, dtype=np.float32)


def _echoes_reply(transcript: str, reply: str) -> bool:
    heard = re.findall(r"[a-z']+", transcript.lower())
    said = set(re.findall(r"[a-z']+", reply.lower()))
    if len(heard) < 5 or not said:
        return False
    return sum(w in said for w in heard) / len(heard) >= 0.9


def describe_listening(
    *, mode: str, in_session: bool, session_mode: str, muted: bool, listening_enabled: bool, name: str
) -> tuple[str, str, bool]:
    if muted:
        return "muted", "Muted", False
    if not listening_enabled:
        return "off", "Listening off — hold push-to-talk", False
    if in_session:
        key = session_mode if session_mode in _SESSION_LABELS else "conversation"
        label = _SESSION_LABELS[key]
        return key, f"{label} (then back to standby)" if mode == "wake_word" else label, True
    if mode == "always_on":
        return "always_on", "Always-on — just talk", True
    if mode == "session":
        return "session", f"Session — say '{name}' to start talking", False
    return "wake_word", f"Standby — say '{name}' to talk", False


def _join(*parts: np.ndarray | None) -> np.ndarray | None:
    present = [p for p in parts if p is not None]
    return np.concatenate(present) if present else None


def _safe_call(callback: Callable[..., object] | None, *args: object) -> None:
    if callback is not None:
        try:
            callback(*args)
        except Exception as exc:
            log.debug("Callback %r failed: %s", callback, exc)


class DaemonState(str, Enum):
    DOWNLOADING = "downloading"
    STARTING = "starting"
    IDLE = "listening"
    SESSION = "in_conversation"
    RECORDING = "hearing_you"
    TRANSCRIBING = "transcribing"
    THINKING = "thinking"
    SPEAKING = "speaking"
    MUTED = "muted"
    LISTENING_OFF = "listening_off"
    STOPPED = "stopped"


_BOOTING = frozenset({DaemonState.STARTING, DaemonState.DOWNLOADING})
_RESTING = frozenset({DaemonState.IDLE, DaemonState.SESSION, DaemonState.LISTENING_OFF, *_BOOTING})
_LOCAL_MODEL_FALLBACK = "local model failed to load"


class IppokoDaemon:
    _listen_source = "the app"  # what asked for the next manual listen, for the log
    _local_reload_gen = 0
    _wake_confirm_seq = 0
    _wake_alarm_session = False
    _wake_alarm_pending_seq: int | None = None
    _active_wake_cancel: threading.Event | None = None
    def __init__(
        self,
        config: IppokoConfig,
        *,
        on_state: Callable[[DaemonState, str], None] | None = None,
        on_transcript: Callable[[str], None] | None = None,
        on_reply: Callable[[str, str], None] | None = None,
        on_changed: Callable[[], None] | None = None,
        on_spoken: Callable[[str], None] | None = None,
        bridge: NativeBridge | None = None,
    ) -> None:
        ensure_macos()
        self.config, self.bridge = config, bridge
        self.memory = MemoryStore(config)
        self.registry = ThreadRegistry(config)
        self.local_brain = LocalBrain(config)
        self.t3 = T3CodeClient(
            config, self.memory, self.registry, local_brain=self.local_brain,
            on_status=lambda detail: self._set_state(DaemonState.THINKING, detail),
        )
        self.whisper = WhisperEngine(config.stt)
        self.smart_turn = SmartTurnDetector(config)
        self._noise_floor = AmbientNoiseFloor()
        self.wake = self._wake_detector(config.assistant.name)
        self.music = MusicMonitor(settings=config.music)
        self.music.on_change(self._on_music_changed)
        self._input_idx, self._input_name, self._input_native_sr = select_input_device(config.audio.input_device)
        self._output_idx = select_output_device(config.audio.output_device)
        self.tts = SpeechSynthesizer(config, output_device=self._output_idx)
        self._on_state, self._on_transcript, self._on_reply = on_state, on_transcript, on_reply
        self._on_changed, self._on_spoken = on_changed, on_spoken

        self._state = DaemonState.STARTING
        self._muted = False
        self._listening_enabled = True
        self._ptt_held, self._ptt_requested, self._stop_event = threading.Event(), threading.Event(), threading.Event()
        self._manual_listen_event = threading.Event()
        self._music_changed = threading.Event()
        self._busy_lock = threading.Lock()
        self._speech_lock = threading.Lock()
        self._speech_wanted = ""
        self._speech_downloading: set[str] = set()
        self._speech_download_gen = 0
        self._local_downloading: set[str] = set()
        self._local_reload_gen = 0
        self._wake_lock = threading.Lock()
        self._wake_confirm_seq = 0
        self._wake_alarm_session = False
        self._wake_alarm_pending_seq: int | None = None
        self._active_wake_cancel: threading.Event | None = None
        self._wake_train_lock = threading.Lock()
        self._wake_train_cancel: threading.Event | None = None
        self._wake_train_state: dict[str, Any] | None = None
        self._audio_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=1500)
        self._turn_end_request: str | None = None
        self._proactive_queue: queue.Queue[tuple[str, bool, str | None]] = queue.Queue()
        self._text_queue: queue.Queue[str] = queue.Queue()
        self._reply_seq, self._current_reply_id = 0, ""
        self._in_session = self._session_checkin_sent = False
        self._session_last_activity = 0.0
        self._turn_cancel = threading.Event()
        self._heard_user_voice = False
        self._listen_ctrl = self._default_ctrl()
        self._last_assistant_line = ""
        self._file_watch: FileWatcher | None = None
        self._power_monitor: PowerMonitor | None = None
        self._prefix_overlapped_tts = False
        self._caffeinate_proc: subprocess.Popen[bytes] | None = None

        def is_busy() -> bool:
            return self._state not in (DaemonState.IDLE, DaemonState.SESSION)

        def enqueue(text: str, listen_after: bool, chime: str | None) -> None:
            self._proactive_queue.put((text, listen_after, chime))

        self.pomodoro = PomodoroTimer(config, on_change=self._notify_changed, on_phase_complete=self._on_pomodoro_complete)
        self.scheduler = ProactiveScheduler(
            config, self.memory, self.t3, registry=self.registry, on_speak_proactive=enqueue, is_busy=is_busy,
            is_engaged=lambda: self._in_session or self._muted, local_brain=self.local_brain,
            is_in_pomodoro=self.pomodoro.is_working,
        )
        on_setting_change(config, self._on_setting_changed)
        self.watcher = ThreadWatcher(config, self.registry, self.t3, on_announce=enqueue, is_busy=is_busy)
        if bridge is not None:
            self.music.update(get_now_playing())

    @property
    def assistant_name(self) -> str:
        return self.config.assistant.name.strip() or "Dopa"

    @property
    def input_device_name(self) -> str:
        if self.bridge is not None and self.bridge.mic_name:
            return self.bridge.mic_name
        return self._input_name

    @property
    def state(self) -> DaemonState:
        return self._state

    @property
    def current_reply_id(self) -> str:
        """Names the reply being said, so the app can match what it shows to what it plays."""
        return self._current_reply_id

    @property
    def listening_enabled(self) -> bool:
        return self._listening_enabled

    @property
    def muted(self) -> bool:
        return self._muted

    @property
    def live_listen(self) -> dict[str, object]:
        key, label, open_mic = describe_listening(
            mode=self.config.conversation.mode, in_session=self._in_session, session_mode=self._listen_ctrl.listen_mode,
            muted=self._muted, listening_enabled=self._listening_enabled, name=self.assistant_name,
        )
        return {"live_mode": key, "live_label": label, "open_mic": open_mic}

    def set_mode(self, mode: str, *, source: str) -> bool:
        if mode not in MODES:
            raise ValueError(f"Unknown listening mode {mode!r}")
        return set_setting(self.config, "conversation", "mode", mode, source=source)

    def set_muted(self, muted: bool) -> None:
        self._muted = muted
        if muted:
            self.tts.stop()
            self._in_session = self._wake_alarm_session = False
            self._set_state(DaemonState.MUTED, "Microphone muted")
        else:
            self._reset_mic()
            self._set_idle_state()

    def set_listening(self, enabled: bool) -> None:
        self._listening_enabled = bool(enabled)
        if not enabled:
            self._in_session = self._session_checkin_sent = self._wake_alarm_session = False
        self._reset_mic()
        if self._state in _RESTING:
            self._set_idle_state()
        else:
            self._notify_changed()

    def trigger_manual_listen(self, source: str = "the app") -> None:
        if self._state == DaemonState.RECORDING:
            self._turn_end_request = "send"
        elif self._state in (DaemonState.IDLE, DaemonState.SESSION, DaemonState.LISTENING_OFF):
            self._listen_source = source
            self._manual_listen_event.set()

    def interrupt(self, source: str = "the app") -> None:
        """Stop talking and listen instead."""
        if self._state == DaemonState.SPEAKING:
            self._listen_source = f"{source}, cutting the reply short"
            self._manual_listen_event.set()
        else:
            self.trigger_manual_listen(source)
        self.tts.stop()

    def cancel_turn(self) -> None:
        """Right-click on the orb: forget what is being said, or stop thinking about what was just said."""
        if self._state == DaemonState.RECORDING:
            self._turn_end_request = "cancel"
        elif self._state in (DaemonState.TRANSCRIBING, DaemonState.THINKING) and not self._turn_cancel.is_set():
            self._turn_cancel.set()
            self._play(self.config.audio.cancel_sound)  # now: a model still reading its prompt takes a moment to stop

    def submit_text(self, text: str) -> bool:
        """A message typed in the app: answered like a spoken one, cutting short whatever is being said or heard."""
        cleaned = text.strip()
        if not cleaned:
            return False
        self._text_queue.put(cleaned)
        if self._state == DaemonState.SPEAKING:
            self.tts.stop()
        elif self._state == DaemonState.RECORDING:
            self._turn_end_request = "cancel"
        return True

    def ptt_start(self) -> None:
        if not self._muted:
            self._ptt_held.set()
            self._ptt_requested.set()
            self.tts.stop()

    def ptt_end(self) -> None:
        self._ptt_held.clear()

    def switch_model(self, choice: Any) -> bool:
        return switch_model(self.config, choice, self.t3.reset_thread)

    def switch_local_model(self, choice: LocalModelChoice) -> bool:
        return set_local_model(self.config, choice, source="app")

    def download_local_model(
        self, choice: LocalModelChoice, *, on_done: Callable[[LocalModelChoice], None] | None = None
    ) -> None:
        """Download a local chat model in the background without switching away from the active one."""
        with self._speech_lock:
            if choice.id in self._local_downloading:
                return
            self._local_downloading.add(choice.id)

        def run() -> None:
            try:
                self.local_brain.download_model(choice)
            except Exception as exc:
                log.error("Could not download local model %s: %s", choice.label, exc)
                send_macos_notification(f"{self.assistant_name} — Model Download Error", f"Couldn't download {choice.label}. See ippoko.log.")
                return
            finally:
                with self._speech_lock:
                    self._local_downloading.discard(choice.id)
            if on_done is not None:
                on_done(choice)

        threading.Thread(target=run, name="local-model-download", daemon=True).start()

    def download_speech_model_only(
        self, choice: SpeechModelChoice, *, on_done: Callable[[SpeechModelChoice], None] | None = None
    ) -> None:
        """Download a speech model without switching away from the current one; notify via `on_done` when ready."""
        with self._speech_lock:
            if choice.id in self._speech_downloading:
                return
            self._speech_downloading.add(choice.id)
        self._notify_changed()

        def run() -> None:
            downloaded = False
            try:
                download_speech_model(choice.id)
                downloaded = True
            except Exception as exc:
                log.error("Could not download speech model %s: %s", choice.label, exc)
                send_macos_notification(f"{self.assistant_name} — Speech Model Error", f"Couldn't download {choice.label}. See ippoko.log.")
                return
            finally:
                with self._speech_lock:
                    self._speech_downloading.discard(choice.id)
                    if downloaded:
                        self._speech_download_gen += 1
                    still_wanted = self._speech_wanted == choice.id
                if not (downloaded and still_wanted):
                    self._notify_changed()
            if still_wanted:
                set_setting(self.config, "stt", "model", choice.id, source="app")
            elif on_done is not None:
                on_done(choice)

        threading.Thread(target=run, name="speech-model-download", daemon=True).start()

    def switch_speech_model(self, choice: SpeechModelChoice) -> None:
        """Download the model first, so the current one keeps transcribing until the new one is ready."""
        with self._speech_lock:
            self._speech_wanted = choice.id
            if choice.id in self._speech_downloading:
                return
            self._speech_downloading.add(choice.id)
        self._notify_changed()

        def run() -> None:
            downloaded = False
            try:
                download_speech_model(choice.id)
                downloaded = True
            except Exception as exc:
                log.error("Could not download speech model %s: %s", choice.label, exc)
                send_macos_notification(f"{self.assistant_name} — Speech Model Error", f"Couldn't download {choice.label}. See ippoko.log.")
                return
            finally:
                with self._speech_lock:
                    self._speech_downloading.discard(choice.id)
                    if downloaded:
                        self._speech_download_gen += 1
                    still_wanted = self._speech_wanted == choice.id
            if still_wanted:
                set_setting(self.config, "stt", "model", choice.id, source="app")
            else:
                self._notify_changed()

        threading.Thread(target=run, name="speech-model-switch", daemon=True).start()

    def _local_model_phase(self, choice: LocalModelChoice) -> Callable[[str], None]:
        short = choice.label

        def report(phase: str) -> None:
            if phase == "downloading":
                self._set_state(DaemonState.DOWNLOADING, f"Downloading {short}...")
            else:
                self._set_state(DaemonState.STARTING, f"Warming up {short}...")

        return report

    def _revert_failed_local_model(self, failed_id: str) -> None:
        if self.local_brain._loaded and failed_id != UTILITY_MODEL:
            set_setting(self.config, "local_llm", "model", UTILITY_MODEL, source=_LOCAL_MODEL_FALLBACK, expected=failed_id)

    def _reload_local_brain(self) -> None:
        choice = current_local_model(self.config)
        self.t3.reset_thread()
        report_phase = self._local_model_phase(choice)
        report_phase("warming" if is_local_model_cached(choice) else "downloading")
        self._local_reload_gen += 1
        gen = self._local_reload_gen

        def run() -> None:
            if gen != self._local_reload_gen:
                return
            self.t3.invalidate_local_hub_cache()
            loaded = self.local_brain.reload(on_phase=report_phase)
            if gen != self._local_reload_gen:
                return
            if loaded:
                log.info("Local model switched to %s", choice.label)
                self.t3.prewarm_local_hub(background=True)
            elif self.config.local_llm.enabled:
                self._revert_failed_local_model(choice.id)
                send_macos_notification(
                    f"{self.assistant_name} — Local Model Error",
                    f"Couldn't load {choice.label}. See logs/ippoko.log.",
                )
            if gen == self._local_reload_gen and self._state in _BOOTING:
                self._set_idle_state()

        threading.Thread(target=run, name="local-model-reload", daemon=True).start()

    def set_music_comments(self, enabled: bool, *, source: str = "app") -> None:
        set_setting(self.config, "music", "occasional_comments", bool(enabled), source=source)

    def stop(self) -> None:
        self._stop_event.set()
        if self._file_watch is not None:
            self._file_watch.stop()
            self._file_watch = None
        monitor, self._power_monitor = getattr(self, "_power_monitor", None), None
        if monitor is not None:
            monitor.stop()
        self.tts.stop()
        self.pomodoro.stop_watcher()
        self.scheduler.stop()
        self.watcher.stop()
        self.local_brain.close()
        computer_use.shutdown()
        proc, self._caffeinate_proc = self._caffeinate_proc, None
        if proc and proc.poll() is None:
            with contextlib.suppress(Exception):
                proc.terminate()
        self._set_state(DaemonState.STOPPED, "Stopped")

    def _on_setting_changed(self, changes: list[tuple[str, str, object, object]], source: str) -> None:
        for section, key, old, new in changes:
            if (section, key) == ("conversation", "mode"):
                if new == "wake_word":
                    self._in_session = self._session_checkin_sent = self._wake_alarm_session = False
                elif old == "wake_word" and getattr(self, "scheduler", None) is not None:
                    with contextlib.suppress(Exception):
                        self.scheduler.clear_standby_quiet()
                if self._state in _RESTING:
                    self._set_idle_state()
            elif (section, key) == ("assistant", "name") and str(new).strip():
                self.config.assistant.name = str(new).strip()
                self.wake = self._wake_detector(self.config.assistant.name)
                if self._state in _RESTING - _BOOTING:
                    self._set_idle_state()
            elif (section, key) == ("local_llm", "model") and source != _LOCAL_MODEL_FALLBACK:
                self._reload_local_brain()
            elif (section, key) == ("stt", "model"):
                threading.Thread(target=self.whisper.warmup, name="whisper-warmup", daemon=True).start()
            elif (section, key) in (("assistant", "personality"), ("assistant", "custom_persona")):
                self.t3.reset_thread()
                self.t3.invalidate_local_hub_cache()
                self.t3.prewarm_local_hub(background=True)
        self._notify_changed()

    def _set_state(self, state: DaemonState, detail: str = "") -> None:
        self._state = state
        _safe_call(self._on_state, state, detail)

    def _set_idle_state(self) -> None:
        live = self.live_listen
        key, label = live["live_mode"], str(live["live_label"])
        if key == "muted":
            self._set_state(DaemonState.MUTED, "Microphone muted")
        elif key == "off":
            self._set_state(DaemonState.LISTENING_OFF, "Listening off — hold your push-to-talk key")
        elif self._in_session:
            self._set_state(DaemonState.SESSION, label)
        else:
            self._set_state(DaemonState.IDLE, f"{label} · {self.input_device_name}")

    def _notify_changed(self) -> None:
        _safe_call(self._on_changed)

    def _on_pomodoro_complete(self, *, completed_phase: PomodoroPhase, next_phase: PomodoroPhase, snap: PomodoroSnapshot) -> None:
        if completed_phase is PomodoroPhase.WORK:
            title, chime = f"{self.assistant_name} — Focus Done", "pomodoro_work_done"
            done = "That's 1 pomodoro today." if snap.completed == 1 else f"That's {snap.completed} pomodoros today."
            text = f"Focus sprint done, nice work! {done} Take {snap.break_minutes} minutes off."
        else:
            title, chime = f"{self.assistant_name} — Break Over", "pomodoro_break_done"
            text = "Break's over. Say start a pomodoro when you're ready for the next one."
        log.info("Pomodoro: %s finished, now %s (%d today)", completed_phase.value, next_phase.value, snap.completed)
        send_macos_notification(title, text)
        # No listening afterwards: the user may well have walked away for the break
        self._proactive_queue.put((text, False, chime))

    def _on_music_changed(self, _info: object) -> None:
        self._music_changed.set()
        self._notify_changed()

    def _start_file_watch(self) -> None:
        cf = self.config.config_file
        files = [self.config.state_path, self.config.threads_path, self.config.usage_path] + ([cf] if cf else [])
        for f in files:
            f.parent.mkdir(parents=True, exist_ok=True)

        def changed(path: Path) -> None:
            if cf is not None and path == cf.resolve():
                sync_from_disk(self.config)
            else:
                self._notify_changed()

        try:
            self._file_watch = FileWatcher(files, changed).start()
        except Exception as exc:
            log.warning("File watching unavailable (%s); outside edits apply after a restart", exc)

    def _start_power_monitor(self) -> None:
        try:
            self._power_monitor = PowerMonitor(self._on_battery_power).start()
        except Exception as exc:
            log.warning("Power source watching unavailable (%s); always-on stays on when unplugged", exc)

    def _on_battery_power(self) -> None:
        if self.config.conversation.mode != "always_on":
            return
        log.info("Switched to battery power — changing listening mode from always-on to standby.")
        self.set_mode("wake_word", source="battery power")

    def _wake_detector(self, name: str) -> HybridWakeDetector:
        tracker = getattr(self, "_noise_floor", None)
        wake_log = WakeLog(self.config.data_dir / "wake_log.jsonl", clean=lambda line: hide_name(self.config, line), context=lambda: {
            "listen_mode": self.config.conversation.mode,
            "followup_window": self._in_session,
            "ambient_rms": round(tracker.floor, 4) if tracker is not None else 0.0,
        })
        return HybridWakeDetector(self.config.wake, self.whisper, assistant_name=name, wake_log=wake_log, noise_floor=tracker,
                                  models_dir=self.config.models_dir)

    def wake_model_info(self) -> dict[str, Any]:
        with self._wake_train_lock:
            training = dict(self._wake_train_state) if self._wake_train_state else None
        return wake_model_status(self.config.models_dir, self.assistant_name, active_training=training)

    def start_wake_training(self, tier: WakeTrainTier = "basic", *, on_done: Callable[[bool], None] | None = None) -> bool:
        """Trains "Hey <name>" in the background, then switches the wake detector to it; False when a run is already going.
        `on_done` gets whether a model was written."""
        name = self.assistant_name
        with self._wake_train_lock:
            if self._wake_train_state is not None:
                return False
            cancel = self._wake_train_cancel = threading.Event()
            self._wake_train_state = {"tier": tier, "name": name, "stage": "downloading", "detail": "Starting...", "progress": 0.0}
        self._notify_changed()
        pushed: list[tuple[str, float]] = [("", -1.0)]

        def progress(stage: WakeTrainStage, detail: str, fraction: float) -> None:
            with self._wake_train_lock:
                if self._wake_train_state is not None:
                    self._wake_train_state.update(stage=stage, detail=detail, progress=round(fraction, 3))
            last_stage, last_fraction = pushed[0]
            if stage != last_stage or abs(fraction - last_fraction) >= 0.02:
                pushed[0] = (stage, fraction)
                self._notify_changed()

        def run() -> None:
            trained = False
            try:
                meta = train_wake_model(self.config.models_dir, name, tier, cancel=cancel, on_progress=progress)
                trained = True
                log.info("Trained fast wake word 'Hey %s' (%s, %.2f false wakes/hr on held-out audio)", name, tier, meta.holdout_fp_per_hr)
                send_macos_notification(f"{name} — Fast Wake Word Ready",
                                        f"“Hey {name}” now wakes me instantly ({meta.holdout_fp_per_hr:.1f} false wakes/hr in testing).")
            except TrainingCancelled:
                log.info("Fast wake word training for 'Hey %s' cancelled", name)
            except Exception as exc:
                log.error("Fast wake word training for 'Hey %s' failed: %s", name, exc)
                send_macos_notification(f"{name} — Fast Wake Word Error", f"Training failed: {exc}")
            finally:
                if trained:
                    self.wake = self._wake_detector(self.assistant_name)
                with self._wake_train_lock:
                    self._wake_train_state = self._wake_train_cancel = None
                self._notify_changed()
            if on_done is not None:
                on_done(trained)

        threading.Thread(target=run, name="wake-train", daemon=True).start()
        return True

    def cancel_wake_training(self) -> bool:
        with self._wake_train_lock:
            if self._wake_train_cancel is None or self._wake_train_cancel.is_set():
                return False
            self._wake_train_cancel.set()
            if self._wake_train_state is not None:
                self._wake_train_state["detail"] = "Cancelling..."
        self._notify_changed()
        return True

    def delete_wake_model(self) -> bool:
        removed = delete_wake_model(self.config.models_dir, self.assistant_name)
        if removed:
            log.info("Deleted the fast wake word for 'Hey %s'", self.assistant_name)
            self.wake = self._wake_detector(self.assistant_name)
        self._notify_changed()
        return removed

    def delete_wake_training_data(self) -> int:
        """Frees the cached training features; refuses (0) while a run reads them. Holding the lock keeps a run from starting."""
        with self._wake_train_lock:
            if self._wake_train_state is not None:
                return 0
            freed = delete_training_data(self.config.models_dir)
        if freed:
            log.info("Deleted %.1f MB of cached wake word training data", freed / 1e6)
        self._notify_changed()
        return freed

    def confirm_awake(self) -> None:
        close_session = False
        with self._wake_lock:
            self.memory.confirm_awake()
            self._wake_confirm_seq += 1
            cancel = self._active_wake_cancel
            if cancel is not None:
                cancel.set()
            if self._wake_alarm_session:
                self._wake_alarm_session = False
                if self._state in _RESTING:
                    self._in_session = self._session_checkin_sent = False
                    close_session = True
        if cancel is not None:
            self.tts.stop()
        if close_session and self._state in _RESTING:
            self._set_idle_state()
        self._restore_wake_volume()

    def _restore_wake_volume(self) -> None:
        try:
            restore_wake_volume(self.memory)
        except Exception as exc:
            log.warning("Could not restore system volume after the wake alarm: %s", exc)

    def _clear_saved_wake_volume(self) -> None:
        self.memory.clear_saved_wake_volume()

    def _apply_hub_volume(self, spec: str) -> bool:
        changed = adjust_macos_volume(spec)
        if changed is None:
            log.warning("Hub asked for Mac volume %r, but macOS volume control is unavailable.", spec)
            return False
        log.info("Mac volume (hub, %s): %d -> %d", spec, *changed)
        self._clear_saved_wake_volume()
        return True

    def _play(self, sound: str, *, blocking: bool = False) -> None:
        play_sound(sound, output_device=self._output_idx, blocking=blocking)

    @contextlib.contextmanager
    def _thinking_feedback(self, *, pulse_after: float = 3.0, pulse_every: float = 3.5, max_pulses: int = 4) -> Iterator[None]:
        """Play the thinking sound, then a quiet pulse now and then until the block ends."""
        sound = self.config.audio.thinking_sound
        if not sound or sound == "none":
            yield
            return
        done = threading.Event()

        def pulse() -> None:
            wait = pulse_after
            for _ in range(max_pulses):
                if done.wait(wait) or self._stop_event.is_set() or self._turn_cancel.is_set() or self._state != DaemonState.THINKING:
                    return
                self._play("thinking_pulse")
                wait = pulse_every

        self._play(sound)
        threading.Thread(target=pulse, name="thinking-pulse", daemon=True).start()
        try:
            yield
        finally:
            done.set()

    def _ask_local(self, judge: str, text: str) -> bool | None:
        try:
            return getattr(self.local_brain, judge)(text)
        except Exception as exc:
            log.debug("Local %s failed: %s", judge, exc)
            return None


    def _enqueue_frame(self, frame: np.ndarray) -> None:
        try:
            self._audio_queue.put_nowait(frame)
        except queue.Full:
            with contextlib.suppress(queue.Empty, queue.Full):
                self._audio_queue.get_nowait()
                self._audio_queue.put_nowait(frame)

    def _next_frame(self, timeout: float) -> np.ndarray | None:
        try:
            return self._audio_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def _frames_for(self, seconds: float) -> list[np.ndarray]:
        until, frames = time.monotonic() + seconds, []
        while time.monotonic() < until:
            if (frame := self._next_frame(0.05)) is not None:
                frames.append(frame)
        return frames

    def _drain_audio(self) -> list[np.ndarray]:
        frames: list[np.ndarray] = []
        while True:
            try:
                frames.append(self._audio_queue.get_nowait())
            except queue.Empty:
                return frames

    def _reset_mic(self) -> None:
        self._drain_audio()
        self.wake.reset()

    def _open_mic(self) -> tuple[contextlib.AbstractContextManager, int]:
        if self.bridge is not None:
            self.bridge.on_audio_frame = self._enqueue_frame
            return contextlib.nullcontext(), SAMPLE_RATE
        stream_sr = SAMPLE_RATE
        try:
            sd.check_input_settings(device=self._input_idx, samplerate=SAMPLE_RATE, channels=1)
        except Exception:
            stream_sr = int(self._input_native_sr)
            log.info("Using native mic rate %d Hz (resampling to 16kHz)", stream_sr)
        residual = _EMPTY

        def callback(indata: np.ndarray, _frames: int, _time_info: Any, status: Any) -> None:
            nonlocal residual
            if status:
                log.debug("Audio status: %s", status)
            mono = indata[:, 0].astype(np.float32, copy=True)
            if stream_sr != SAMPLE_RATE:
                mono = resample_audio(mono, stream_sr, SAMPLE_RATE)
            mono = np.concatenate([residual, mono])
            whole = mono.size - mono.size % FRAME_SAMPLES
            for pos in range(0, whole, FRAME_SAMPLES):
                self._enqueue_frame(mono[pos : pos + FRAME_SAMPLES])
            residual = mono[whole:]

        blocksize = int(round(stream_sr * FRAME_SECONDS))
        stream = sd.InputStream(
            device=self._input_idx, channels=1, samplerate=stream_sr, blocksize=blocksize, dtype="float32", callback=callback
        )
        return stream, stream_sr

    def _observe_ambient(self, frame: np.ndarray) -> float:
        level = rms(frame)
        tracker = getattr(self, "_noise_floor", None)
        if tracker is not None:
            was_noisy = tracker.is_noisy
            tracker.observe(level)
            if tracker.is_noisy != was_noisy:
                log.info(
                    "%s environment (ambient RMS %.4f); speech threshold now %.4f.",
                    "Noisy" if tracker.is_noisy else "Quiet", tracker.floor, self._speech_rms_threshold(),
                )
        return level

    def _speech_rms_threshold(self, base: float = 0.009, *, ratio: float = 2.2, cap: float = 0.045) -> float:
        tracker = getattr(self, "_noise_floor", None)
        return tracker.speech_rms_threshold(base, ratio=ratio, cap=cap) if tracker is not None else base

    def _is_noisy_environment(self) -> bool:
        tracker = getattr(self, "_noise_floor", None)
        return bool(tracker.is_noisy) if tracker is not None else False

    def _vad(self, frame: np.ndarray) -> float:
        return self.wake.speech_prob(f32_to_i16(frame))

    def _is_clear_voice(self, level: float, prob: float) -> bool:
        """Someone talking close to the mic, well above the room (not distant chatter)."""
        return level >= self._speech_rms_threshold(0.020, ratio=2.6, cap=0.060) and prob >= max(0.55, self.config.wake.vad_threshold)

    def _is_user_speech_frame(self, frame: np.ndarray) -> bool:
        return rms(frame) >= self._speech_rms_threshold() and self._vad(frame) >= self.config.wake.vad_threshold

    def _take_queued_speech(self) -> np.ndarray | None:
        frames = self._drain_audio()
        if not frames or self._muted or not self._listening_enabled:
            return None
        for f in frames:
            self._observe_ambient(f)
        if self.config.conversation.mode == "wake_word" and not self._in_session:
            return None
        speech_idx = [i for i, f in enumerate(frames) if self._is_user_speech_frame(f)]
        if len(speech_idx) < 5:
            return None
        audio = np.concatenate(frames[max(0, speech_idx[0] - PREROLL_FRAMES) :])
        log.info("Kept %.1fs of speech heard while thinking; answering it next.", audio.size / SAMPLE_RATE)
        return audio

    def _note_spoken(self, text: str) -> None:
        self._last_assistant_line = text
        _safe_call(self._on_spoken, text)

    def _speak_with_optional_barge_in(
        self, text: str, *, capture_reply: bool = True, stream: ReplyStream | None = None, append_reply: bool = False,
        keep_queued: bool = True,
    ) -> np.ndarray | None:
        """
        Say `text`, then the rest of `stream` as it is written. Silencing it also ends the writing.
        `keep_queued`: what they said while it was thinking is their next turn. Not before a yes-or-no question: a "yeah"
        from before it was asked would answer it.
        `append_reply`: `text` is the end of the reply just said, not a new one.
        """
        cancel = self._active_wake_cancel
        if not text or (cancel is not None and cancel.is_set()):
            return None
        if not append_reply or not self._current_reply_id:
            self._reply_seq += 1
            self._current_reply_id = str(self._reply_seq)
        reply_id = self._current_reply_id
        self._note_spoken(f"{self._last_assistant_line} {text}" if append_reply else text)
        self.t3.drop_mac_question(unless=text)
        if capture_reply and keep_queued:
            queued = self._take_queued_speech()
        else:
            queued = None
            self._drain_audio()

        def next_turn(heard: np.ndarray | None) -> np.ndarray | None:
            self._prefix_overlapped_tts = queued is None and heard is not None
            return _join(queued, heard)

        def pieces(stream: ReplyStream) -> Iterator[str]:
            yield text
            for piece in stream:
                if piece:
                    self._note_spoken(self._last_assistant_line + piece)
                yield piece

        def speak() -> None:
            extra = {"cancel_event": cancel} if cancel is not None else {}
            if stream is None:
                self.tts.speak(text, reply_id=reply_id, **extra)
            else:
                self.tts.speak(pieces(stream), on_stop=lambda: stream.stop(self._turn_cancel), reply_id=reply_id, **extra)

        if cancel is not None and cancel.is_set():
            return None
        self._set_state(DaemonState.SPEAKING, text[:80])
        if not capture_reply or not self._barge_in_enabled():
            speak()
            time.sleep(0.28)
            self._reset_mic()
            return next_turn(None)

        speak_thread = threading.Thread(target=speak, daemon=True)
        speak_thread.start()
        recent: deque[np.ndarray] = deque(maxlen=19)
        soft_speech: deque[bool] = deque(maxlen=19)
        vad_threshold = self.config.wake.vad_threshold
        streak, started_at = 0, time.monotonic()
        while speak_thread.is_alive() and not self._stop_event.is_set():
            frame = self._next_frame(0.08)
            if not self._barge_in_enabled():
                streak = 0
                recent.clear()
                soft_speech.clear()
                continue
            if frame is None or self._muted or not self._listening_enabled or time.monotonic() - started_at < 0.35:
                continue
            recent.append(frame)
            level = rms(frame)
            prob = self._vad(frame) if level >= self._speech_rms_threshold() else 0.0
            soft_speech.append(prob >= vad_threshold)
            streak = streak + 1 if self._is_clear_voice(level, prob) else 0
            if streak >= 4:
                log.info("Barge-in detected — stopping TTS and capturing user.")
                self.tts.stop()
                speak_thread.join(timeout=1.0)
                return next_turn(np.concatenate(list(recent)))
        speak_thread.join(timeout=1.0)

        if not self._barge_in_enabled():
            time.sleep(0.28)
            self._reset_mic()
            return next_turn(None)
        if self.config.conversation.mode == "wake_word":
            self._reset_mic()
            self._prefix_overlapped_tts = False
            return None
        for frame in self._frames_for(0.15):
            recent.append(frame)
            soft_speech.append(self._is_user_speech_frame(frame))
        self.wake.reset()
        last = list(soft_speech)[-8:]
        tail = np.concatenate(list(recent)) if sum(last) >= 2 and any(last[-3:]) else None
        if tail is not None:
            log.info("Speech started as the reply ended; listening to it as the next turn.")
        return next_turn(tail)

    def _output_is_headphones(self) -> bool:
        bridge_hp = getattr(self.bridge, "output_is_headphones", None)
        if isinstance(bridge_hp, bool):
            return bridge_hp
        out = getattr(self.bridge, "output_name", "")
        if isinstance(out, str) and out:
            return is_headphone_name(out)
        return is_headphone_output(self._output_idx)

    def _barge_in_enabled(self) -> bool:
        mode = self.config.conversation.barge_in
        if mode in ("always", "off"):
            return mode == "always"
        if self.config.conversation.mode == "wake_word":
            return self._output_is_headphones()
        if self.bridge is not None and self.bridge.aec_active:
            return True  # Apple Voice Processing removes our own TTS from the mic
        return self._output_is_headphones()

    def _local_reply(self, reply: str, *, capture_reply: bool = True) -> np.ndarray | None:
        with contextlib.suppress(Exception):
            self.registry.record_usage("local")
        log.info("%s [LOCAL]: %s", self.assistant_name, reply)
        _safe_call(self._on_reply, reply, "")
        return self._speak_with_optional_barge_in(reply, capture_reply=capture_reply)

    def _default_ctrl(self) -> ListenControl:
        conv = self.config.conversation
        return ListenControl(
            listen_mode="conversation", session_timeout_sec=conv.default_session_timeout_sec,
            pause_tolerance_sec=conv.default_pause_tolerance_sec,
        )

    def _open_session(self, ctrl: ListenControl | None = None) -> None:
        self._wake_alarm_session = False
        self._listen_ctrl = ctrl = ctrl or self._default_ctrl()
        self._in_session = ctrl.listen_mode != "standby" and self._listening_enabled
        self._session_last_activity = time.monotonic()
        self._session_checkin_sent = False
        self._set_idle_state()

    def _close_session(self) -> None:
        self.t3.drop_mac_question()
        self._wake_alarm_session = False
        self._in_session = self._session_checkin_sent = False
        self._set_idle_state()

    def _open_standby_reply_window(self, ctrl: ListenControl | None = None) -> None:
        conv = self.config.conversation
        timeout = conv.standby_reply_window_sec
        if ctrl is not None and isinstance(ctrl.session_timeout_sec, (int, float)) and ctrl.session_timeout_sec > 0:
            timeout = min(timeout, int(ctrl.session_timeout_sec))
        noisy = self._is_noisy_environment()
        if noisy:
            timeout = min(timeout, 12)
        pause = ctrl.pause_tolerance_sec if ctrl else conv.default_pause_tolerance_sec
        mode = ctrl.listen_mode if ctrl is not None and ctrl.listen_mode in ("extended_think", "confirm") else "conversation"
        if self._listening_enabled:
            log.info("Listening: reply window open for %ds without the wake word (%s%s)", timeout, mode, ", noisy room" if noisy else "")
        self._open_session(ListenControl(listen_mode=mode, session_timeout_sec=timeout, pause_tolerance_sec=pause))

    def _reply_window(self, ctrl: ListenControl | None = None, *, otherwise_open: bool = True) -> None:
        if self.config.conversation.mode == "wake_word":
            self._open_standby_reply_window(ctrl)
        elif otherwise_open:
            self._open_session(ctrl)
        else:
            self._close_session()

    def _listens_without_wake_word(self) -> bool:
        return self._in_session or self.config.conversation.mode == "always_on"

    def _go_quiet(self, reason: str, *, quiet_checkins: bool = False) -> None:
        self.t3.drop_mac_question()
        self._in_session = self._session_checkin_sent = self._wake_alarm_session = False
        self._drain_audio()
        with contextlib.suppress(Exception):
            self.wake.reset()
        self.set_mode("wake_word", source=reason)
        scheduler = getattr(self, "scheduler", None)
        until = scheduler.quiet_for_standby() if quiet_checkins and scheduler is not None else None
        if until is not None:
            log.info("Check-ins paused until %s (asked for quiet)", until.strftime("%H:%M"))
        self._set_idle_state()

    def _check_session_timeout(self) -> np.ndarray | None:
        conv = self.config.conversation
        elapsed = time.monotonic() - self._session_last_activity
        timed_out = elapsed >= float(self._listen_ctrl.session_timeout_sec)
        if timed_out and conv.mode == "wake_word":
            log.info("No reply in %.0fs — closing the follow-up window, back to standby.", elapsed)
            self._close_session()
        elif timed_out and not self._session_checkin_sent:
            self._session_checkin_sent = True
            phrase = self._listen_ctrl.checkin_phrase or "Still there?"
            log.info("Session quiet for %.0fs — gentle check-in: %r", elapsed, phrase)
            barge = self._speak_with_optional_barge_in(phrase)
            self._session_last_activity = time.monotonic()
            self._set_idle_state()
            return barge
        elif self._session_checkin_sent and elapsed >= float(conv.checkin_grace_sec):
            log.info("No response after check-in — closing the session, back to %s listening.", conv.mode)
            self._play(self.config.audio.cancel_sound)
            self._close_session()
        return None

    def run_forever(self) -> None:
        self._stop_event.clear()
        if count_late_start_as_awake(self.config, self.memory):
            log.info("Started after today's wake-up time: counting you as awake, no alarm today")
        self._set_state(DaemonState.STARTING, "Warming up audio & voice...")
        self.whisper.warmup()
        self.smart_turn.warmup(auto_download=True)
        self.tts.ensure_kokoro_loaded(auto_download=True)
        if self.config.conversation.backchannels_enabled:
            self.tts.warmup_backchannels()
        if self.local_brain.warmup(on_phase=self._local_model_phase(current_local_model(self.config))):
            self.t3.prewarm_local_hub(background=True)
        if self.config.checkin.prevent_idle_sleep:
            try:
                quiet = subprocess.DEVNULL
                self._caffeinate_proc = subprocess.Popen(["caffeinate", "-i"], stdout=quiet, stderr=quiet)
            except Exception as exc:
                log.debug("Could not launch caffeinate: %s", exc)
        self._restore_wake_volume()
        self.scheduler.start()
        self.pomodoro.start_watcher()
        self.watcher.start()
        self._start_file_watch()
        mic, stream_sr = self._open_mic()
        sync_from_disk(self.config)
        self._set_idle_state()
        self._start_power_monitor()
        cfg = self.config
        hub_desc = (
            f"local ({cfg.local_llm.model})"
            if cfg.uses_local_hub
            else f"{cfg.t3.provider}/{cfg.t3.model} ({cfg.t3.chat_thought_level})"
        )
        log.info(
            "%s online | mode=%s%s | mic=%s%s (%dHz) | voice=%s | local_llm=%s | hub=%s | build=%s/%s (%s)",
            self.assistant_name, cfg.conversation.mode, " (standby)" if cfg.conversation.mode == "wake_word" else "",
            self.input_device_name, " [native AEC]" if self.bridge and self.bridge.aec_active else "", stream_sr,
            cfg.tts.voice_preset, cfg.local_llm.model if cfg.local_llm.enabled else "disabled",
            hub_desc, cfg.t3.provider, cfg.t3.model, cfg.t3.build_thought_level,
        )
        # It waits for the updater's lock, which a download can hold for minutes.
        threading.Thread(target=mark_good, name="mark-good", daemon=True).start()

        preroll: deque[np.ndarray] = deque(maxlen=PREROLL_FRAMES)
        pending: np.ndarray | None = None
        with mic:
            try:
                while not self._stop_event.is_set():
                    if self._ptt_requested.is_set():
                        self._ptt_requested.clear()
                        prefix = np.concatenate(list(preroll)[-4:]) if preroll else _EMPTY
                        preroll.clear()
                        log.info("Listening: started by push-to-talk")
                        pending = self._run_conversational_turn(
                            prefix_audio=prefix, play_ack=True, triggered_by_wake=True, push_to_talk=True
                        )
                    elif not self._text_queue.empty():
                        pending = self._run_text_turn(self._text_queue.get_nowait())  # what was heard before it is dropped
                    elif pending is not None:
                        pending = self._run_conversational_turn(prefix_audio=pending, play_ack=False, triggered_by_wake=False)
                    elif not self._proactive_queue.empty():
                        text, listen_after, chime = self._proactive_queue.get_nowait()
                        pending = self._handle_proactive(text, listen_after=listen_after, chime=chime)
                    elif self._manual_listen_event.is_set():
                        self._manual_listen_event.clear()
                        pending = self._manual_listen_turn()
                    else:
                        pending = self._idle_step(preroll)
            finally:
                self.stop()

    def _idle_step(self, preroll: deque[np.ndarray]) -> np.ndarray | None:
        if self._in_session and not self._muted and self._listening_enabled:
            barge = self._check_session_timeout()
            if barge is not None:
                return barge
        mode = self.config.conversation.mode
        if self._music_changed.is_set() and not self._muted and not self._in_session and mode != "wake_word":
            self._music_changed.clear()
            self._maybe_comment_on_music()
        frame = self._next_frame(0.12)
        if frame is None or self._muted:
            return None
        self._observe_ambient(frame)
        preroll.append(frame)
        if not self._listening_enabled:
            return None
        if self._listens_without_wake_word():
            if not self._is_user_speech_frame(frame):
                return None
            prefix = np.concatenate(preroll)
            preroll.clear()
            if self._in_session:
                log.info("Listening: started by speech in the follow-up window")
            else:
                log.debug("Listening: started by speech (always-on)")
            return self._run_conversational_turn(prefix_audio=prefix, play_ack=False, triggered_by_wake=False)
        wake_event = self.wake.process_frame(frame)
        if wake_event is None:
            return None
        if self.config.conversation.mode == "session":
            self._open_session()
        preroll.clear()
        return self._run_conversational_turn(prefix_audio=wake_event.captured_audio, play_ack=True, triggered_by_wake=True)

    def _manual_listen_turn(self) -> np.ndarray | None:
        log.info("Listening: started by %s", self._listen_source)
        if self.config.conversation.mode != "wake_word":
            self._open_session()
        return self._run_conversational_turn(prefix_audio=_EMPTY, play_ack=True, triggered_by_wake=True)

    def _maybe_comment_on_music(self) -> None:
        now = datetime.now()
        if _is_sleep_hours(self.config, now, self.memory.load_state()):
            return
        np_info = self.music.check_for_comment_opportunity(now=now)
        if np_info is None:
            return
        comment = self.local_brain.generate_music_comment(
            np_info, assistant_name=self.assistant_name, personality=self.config.assistant.personality
        )
        if comment:
            log.info("Casual music comment (%s): %s", np_info.label, comment)
            _safe_call(self._on_reply, comment, "")
            self._speak_with_optional_barge_in(comment, capture_reply=False)
            self._set_idle_state()

    def _wake_alarm_dismissed(self, cancel: threading.Event | None, confirm_seq: int, manual: bool) -> bool:
        return (
            (cancel is not None and cancel.is_set())
            or self._wake_confirm_seq != confirm_seq
            or (not manual and self.memory.is_awake_confirmed())
        )

    def _handle_proactive(self, text: str, *, listen_after: bool, chime: str | None) -> np.ndarray | None:
        if not text:
            return None
        manual_wake_alarm = chime == "wake_alarm_test"
        wake_alarm = chime in ("wake_alarm", "wake_alarm_test")
        sound = "wake_alarm" if manual_wake_alarm else chime
        confirm_seq = 0
        with self._busy_lock:
            alarm_cancel: threading.Event | None = None
            try:
                if wake_alarm:
                    with self._wake_lock:
                        if not manual_wake_alarm and self.memory.is_awake_confirmed():
                            return None
                        confirm_seq = self._wake_confirm_seq
                        alarm_cancel = threading.Event()
                        self._active_wake_cancel = alarm_cancel
                if sound:
                    self._play(sound, blocking=True)
                if alarm_cancel is not None and alarm_cancel.is_set():
                    return None
                if self._on_reply:
                    hub = self.registry.get_hub_thread()
                    _safe_call(self._on_reply, text, hub.thread_id if hub else "")
                barge = self._speak_with_optional_barge_in(text)
            finally:
                if alarm_cancel is not None:
                    with self._wake_lock:
                        if self._active_wake_cancel is alarm_cancel:
                            self._active_wake_cancel = None
                if wake_alarm:
                    self._restore_wake_volume()
        if barge is not None:
            ctrl = ListenControl(listen_mode="conversation", session_timeout_sec=120)
            if wake_alarm:
                with self._wake_lock:
                    dismissed = self._wake_alarm_dismissed(alarm_cancel, confirm_seq, manual_wake_alarm)
                    if not dismissed:
                        self._open_session(ctrl)
                        self._wake_alarm_session = True
                        self._wake_alarm_pending_seq = confirm_seq
                if dismissed:
                    self._set_idle_state()
                    return None
                return barge
            self._open_session(ctrl)
            return barge
        if listen_after and not self._muted and self._listening_enabled and not self._stop_event.is_set():
            ctrl = ListenControl(
                listen_mode="extended_think", session_timeout_sec=120, pause_tolerance_sec=3.0, checkin_phrase="Still with me?",
            )
            if wake_alarm:
                with self._wake_lock:
                    dismissed = self._wake_alarm_dismissed(alarm_cancel, confirm_seq, manual_wake_alarm)
                    if not dismissed:
                        self._open_session(ctrl)
                        self._wake_alarm_session = True
                if dismissed:
                    self._set_idle_state()
                    return None
                log.info("Listening: for an answer to the check-in, up to 120s without the wake word")
                with self._wake_lock:
                    if self._wake_confirm_seq == confirm_seq and self._wake_alarm_session:
                        self._play(self.config.audio.ack_sound)
            else:
                log.info("Listening: for an answer to the check-in, up to 120s without the wake word")
                self._open_session(ctrl)
                self._play(self.config.audio.ack_sound)
        else:
            self._set_idle_state()
        return None

    def _run_conversational_turn(
        self, *, prefix_audio: np.ndarray, play_ack: bool, triggered_by_wake: bool, push_to_talk: bool = False
    ) -> np.ndarray | None:
        with self._busy_lock:
            with self._wake_lock:
                pending_seq = self._wake_alarm_pending_seq
                self._wake_alarm_pending_seq = None
                if pending_seq is not None and not triggered_by_wake and not push_to_talk and self._wake_confirm_seq != pending_seq:
                    return None
                was_in_session = self._in_session
                self._turn_cancel.clear()
                self._state = DaemonState.RECORDING
            self._set_state(DaemonState.RECORDING, "Push-to-talk — release to send" if push_to_talk else "Listening...")
            if play_ack:
                self._play(self.config.audio.ack_sound)
            self.t3.prewarm_local_hub(background=True)
            self.t3.prepare_mac_control()
            if push_to_talk:
                user_text, reason = self._listen_push_to_talk(prefix_audio=prefix_audio)
            else:
                user_text, reason = self._listen_with_semantic_gate(
                    prefix_audio=prefix_audio, triggered_by_wake=triggered_by_wake, chime_guard_sec=0.28 if play_ack else 0.0
                )
                push_to_talk = reason in ("push_to_talk", "user_sent")
            if not user_text:
                level = logging.INFO if self._in_session or triggered_by_wake else logging.DEBUG
                log.log(level, "Turn ended with nothing to send (%s, clear voice heard: %s).", reason, self._heard_user_voice)
                if self._heard_user_voice and reason not in ("self_echo", "user_cancelled"):
                    self._session_last_activity = time.monotonic()  # they were talking: the silence timer starts over
                if triggered_by_wake and reason.startswith("ignored"):
                    log.info("Wake word, but what followed was background audio (%s): no conversation opened.", reason)
                    self._in_session = self._session_checkin_sent = self._wake_alarm_session = False
                if triggered_by_wake and self.config.conversation.mode == "wake_word":
                    self._play(self.config.audio.cancel_sound)
                if not self._listens_without_wake_word():
                    self._drain_audio()
                self.wake.reset()
                self._set_idle_state()
                return None
            name = self.assistant_name
            cleaned = strip_leading_wake_word(split_at_stop_phrase(user_text, self.config.stt.stop_phrase)[1], name)
            if not cleaned:
                self._cancel_utterance(user_text, triggered_by_wake=triggered_by_wake)
                return None
            self._wake_alarm_session = False
            with contextlib.suppress(Exception):
                self.memory.mark_user_interaction()
            try:
                with cancellable(self._turn_cancel):
                    check_cancelled()
                    return self._respond(cleaned, reason, push_to_talk=push_to_talk, triggered_by_wake=triggered_by_wake)
            except TurnCancelled:
                log.info("Thinking cancelled from the orb (%r).", cleaned)
                self.t3.drop_mac_question()
                # As if it had not been said: a reply window that was open starts over, standby stays standby
                self._in_session = was_in_session
                self._session_last_activity = time.monotonic()
                self._reset_mic()
                self._set_idle_state()
                return None

    def _run_text_turn(self, text: str) -> np.ndarray | None:
        """Answer a typed message, muted, with listening off or in standby too, then rest as before."""
        with self._busy_lock:
            self._wake_alarm_session = False
            self._wake_alarm_pending_seq = None
            was_in_session = self._in_session
            self._turn_cancel.clear()
            self._set_state(DaemonState.THINKING, "Thinking...")
            with contextlib.suppress(Exception):
                self.memory.mark_user_interaction()
            try:
                with cancellable(self._turn_cancel):
                    check_cancelled()
                    return self._respond(text, "typed", push_to_talk=True)
            except TurnCancelled:
                log.info("Thinking cancelled from the orb (typed %r).", text)
                self.t3.drop_mac_question()
                self._in_session = was_in_session
                self._session_last_activity = time.monotonic()
                self._reset_mic()
                self._set_idle_state()
                return None
            finally:
                if self._muted:
                    self._in_session = False  # a muted mic opens no reply window

    def _heard(self, cleaned: str, reason: str, *, play_done: bool = True) -> None:
        if play_done:
            self._play(self.config.audio.done_sound)
        log.info("User said (%s): %s", reason, cleaned)
        _safe_call(self._on_transcript, cleaned)

    def _cancel_utterance(self, heard: str, *, triggered_by_wake: bool) -> None:
        log.info("Cancelled utterance (%r)", heard)
        self.t3.drop_mac_question()
        if triggered_by_wake:
            self._play(self.config.audio.cancel_sound)
        self._reset_mic()
        self._set_idle_state()

    def _classify_turn_control(self, cleaned: str, *, push_to_talk: bool) -> str:
        try:
            return self.local_brain.classify_turn_control(
                cleaned, mode=self.config.conversation.mode, in_session=self._in_session, push_to_talk=push_to_talk,
                pomodoro_active=self.pomodoro.is_active(),
            )
        except Exception as exc:
            log.debug("Local turn-control classifier failed: %s", exc)
            return "pass"

    def _respond(self, cleaned: str, reason: str, *, push_to_talk: bool, triggered_by_wake: bool = False) -> np.ndarray | None:
        name = self.assistant_name
        scheduler = getattr(self, "scheduler", None)
        intent = self._classify_turn_control(cleaned, push_to_talk=push_to_talk)
        if intent == "cancel":
            self._cancel_utterance(cleaned, triggered_by_wake=triggered_by_wake)
            return None
        if intent in ("standby", "not_you"):
            log.info("User asked for standby (%s): %r", intent, cleaned)
            _safe_call(self._on_transcript, cleaned)
            if scheduler is not None:
                scheduler.handle_user_reply(cleaned, goodbye=True)
            opener = "Oops, sorry! Going quiet." if intent == "not_you" else "Okay, going quiet."
            self._local_reply(opener, capture_reply=False)
            self._go_quiet(f"asked: {cleaned!r}", quiet_checkins=True)
            return None
        if intent == "goodbye":
            log.info("User wrapped up session (%r)", cleaned)
            if scheduler is not None:
                scheduler.handle_user_reply(cleaned, goodbye=True)
            self._speak_with_optional_barge_in("Got it, holler whenever you need me.", capture_reply=False)
            self._close_session()
            return None
        if intent == "always_on":
            return self._resume_listening(cleaned)
        if intent == "always_on_and_talk":
            self.set_mode("always_on", source=f"asked to go back to conversation: {cleaned!r}")
        if intent == "ignore":
            log.debug("Ignored stray filler (%r)", cleaned)
            self._set_idle_state()
            return None
        if self._state in (DaemonState.RECORDING, DaemonState.TRANSCRIBING):
            self._set_state(DaemonState.THINKING, "Thinking...")
        if intent == "pomodoro":
            pomodoro = parse_pomodoro_command(cleaned, assistant_name=name, active=self.pomodoro.is_active(), brain=self.local_brain)
            if pomodoro is not None:
                self._heard(cleaned, reason)
                log.info("Pomodoro command (%s): %r", pomodoro.action.value, cleaned)
                barge = self._local_reply(execute_pomodoro_command(pomodoro, self.pomodoro))
                self._reply_window()
                return barge
        if intent == "setting":
            commands = parse_settings(cleaned, self.config, self.local_brain)
            check_cancelled()
            if commands:
                self._heard(cleaned, reason)
                return self._handle_settings_commands(commands)
        nudge = scheduler.handle_user_reply(cleaned) if scheduler is not None else None
        if nudge is not None:
            r = nudge.reply
            log.info("Nudge reply (progress=%s stuck=%s not_now=%s): %s", r.progress, r.stuck, r.not_now_minutes, cleaned)
            if nudge.local_reply:
                self._heard(cleaned, reason)
                barge = self._local_reply(nudge.local_reply)
                self._reply_window(otherwise_open=False)
                return barge
        return self._hub_turn(cleaned, reason, nudge)

    def _hub_turn(self, cleaned: str, reason: str, nudge: Any) -> np.ndarray | None:
        self._in_session, self._session_checkin_sent = True, False
        self._session_last_activity = time.monotonic()
        self._heard(cleaned, reason, play_done=False)  # a reply that needs thinking gets the thinking sound instead
        # The local hub reports build requests itself (`escalate_build`), so don't ask the same model twice.
        hub_decides = self.config.uses_local_hub and self.registry.get_focus() is None
        decision = route_utterance(
            cleaned, self.config, self.registry, local_brain=None if hub_decides else self.local_brain,
            last_assistant_line=self._last_assistant_line,
        )
        target = decision.project.name if decision.project else getattr(decision.target_thread, "title", "local")
        log.info("Routed [%s/%s] -> %s (%s)", decision.tier.upper(), decision.action, target, decision.reason)
        local_hub = decision.action == "hub_chat" and self.config.uses_local_hub
        notes = [nudge.context_note] if nudge is not None else []
        np_info = self.music.current(max_age_sec=12.0)
        if np_info.playing and np_info.label:
            notes.append(f"[Now playing: {np_info.label}]")
        if self.config.conversation.mode == "wake_word":
            notes.append(STANDBY_MODE_NOTE)
        notes.append(describe_proactive_schedule(self.config, self.memory.load_state(), datetime.now()))
        label = (
            "Launching HIGH build thread..."
            if decision.action == "spawn_build"
            else "Thinking locally..."
            if local_hub
            else f"Asking T3 Code ({decision.thought_level.upper()})..."
        )
        self._in_session = True  # keep speech heard while executing this turn so follow-ups chain seamlessly
        self._set_state(DaemonState.THINKING, label)
        context = "\n".join(n for n in notes if n)
        stream = ReplyStream() if local_hub else None
        barge = None
        if stream is None:
            reply_text, thread_id, ctrl, private = self._ask_hub(decision, cleaned, context)
        else:
            (reply_text, thread_id, ctrl, private), barge = self._ask_hub_aloud(decision, cleaned, context, stream)

        if ctrl.listen_mode == "standby" and self.config.conversation.mode != "wake_word":
            ctrl = self._guard_hub_standby(cleaned, ctrl)
        standby = ctrl.listen_mode == "standby"
        log.info(
            "%s [%s | next=%s/%ds] (%s): %s", self.assistant_name, decision.tier.upper(), ctrl.listen_mode,
            ctrl.session_timeout_sec, thread_id or "local",
            "(about their day, not logged)" if private else reply_text or "(silent)",
        )
        if stream is not None and stream.started:
            unsaid = reply_text[len(stream.text) :].strip() if reply_text.startswith(stream.text) else reply_text.strip()
            if barge is None and unsaid:
                barge = self._speak_with_optional_barge_in(unsaid, capture_reply=not standby, append_reply=True)
            self._last_assistant_line = reply_text
        elif reply_text:
            _safe_call(self._on_reply, reply_text, thread_id)
            barge = self._speak_with_optional_barge_in(reply_text, capture_reply=not standby, keep_queued=ctrl.listen_mode != "confirm")
        elif not standby:  # done on screen: subtle chime, and what they said meanwhile is the next turn
            self._play(self.config.audio.done_sound)
            self._last_assistant_line = ""
            self._prefix_overlapped_tts = False
            barge = self._take_queued_speech()
            self.wake.reset()
        if standby:
            if nudge is not None:
                self.scheduler.back_off_nudges()
            self._go_quiet(f"hub reply to {cleaned!r}")
            return None
        self._reply_window(ctrl)
        return barge

    def _ask_hub_aloud(
        self, decision: RouteDecision, cleaned: str, context: str, stream: ReplyStream
    ) -> tuple[tuple[str, str, ListenControl, bool], np.ndarray | None]:
        """`_ask_hub` on a worker thread, while this one says the reply from its first finished sentence on."""
        barge = None
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="hub-reply") as pool:
            answer = pool.submit(copy_context().run, self._ask_hub, decision, cleaned, context, stream)
            answer.add_done_callback(lambda _: stream.cut_short())
            try:
                if first := stream.begin():
                    barge = self._speak_with_optional_barge_in(first, stream=stream)
            finally:
                stream.stop(self._turn_cancel)
        if stream.started:
            self._turn_cancel.clear()
        return answer.result(), barge

    def _ask_hub(
        self, decision: RouteDecision, cleaned: str, context: str, stream: ReplyStream | None = None
    ) -> tuple[str, str, ListenControl, bool]:
        private = False
        try:
            with self._thinking_feedback():
                t3_reply = self.t3.execute_route(decision, extra_context=context, stream=stream)
            if t3_reply.launched_async or (stream is not None and stream.started):
                self._turn_cancel.clear()  # too late: the build is running, or the reply is being said
            check_cancelled()
            thread_id, ctrl, private = t3_reply.thread_id, t3_reply.listen_control, t3_reply.private_log
            silent = t3_reply.silent or (ctrl.listen_mode == "standby" and not t3_reply.reply)
            if t3_reply.mac_failed:
                self._play(self.config.audio.cancel_sound)
            reply_text = "" if silent else (t3_reply.reply or "Done.")
            if t3_reply.volume and not t3_reply.volume_applied and not self._apply_hub_volume(t3_reply.volume):
                reply_text = f"{reply_text} Actually, I couldn't change the Mac volume right now.".strip()
            self._apply_awake_signal(t3_reply.awake_confirmed, cleaned, source="hub")
            if not t3_reply.launched_async and (reply_text or t3_reply.quiet_until):
                try:
                    honor_reply_promises(
                        self.config, self.memory, spoken=reply_text, quiet_until=t3_reply.quiet_until, brain=self.local_brain
                    )
                except Exception as promise_exc:
                    log.warning("Could not apply the hub's promised break (%s)", promise_exc)
        except Exception as exc:
            local_hub_err = decision.action == "hub_chat" and self.config.uses_local_hub and not is_quota_error(str(exc))
            log.error("%s call failed: %s", "Local Voice Hub" if local_hub_err else "T3 Code", exc)
            self._apply_awake_signal(self._local_awake_judgment(cleaned), cleaned, source="local fallback")
            if is_quota_error(str(exc)):
                reply_text = (
                    f"{current_model(self.config).provider_label} is out of quota. Say 'switch to Sonnet', "
                    "or Opus, Sol or Terra, or pick another model in Settings."
                )
            elif local_hub_err:
                reply_text = "Sorry, my local model hit a snag right now. Try saying that again."
            else:
                reply_text = "Sorry, I couldn't reach T3 Code right now. Make sure T3 Code is open and try again."
            thread_id, ctrl = "", ListenControl(listen_mode="conversation")
            send_macos_notification(
                f"{self.assistant_name} — {'Local Model Error' if local_hub_err else 'T3 Code Error'}", str(exc)
            )
        if stream is not None and stream.started:
            reply_text = stream.finish(reply_text)
            _safe_call(self._on_reply, reply_text, thread_id)
        return reply_text, thread_id, ctrl, private

    def _handle_settings_commands(self, commands: list[SettingCommand]) -> np.ndarray | None:
        replies: list[str] = []
        deferred: list[Callable[[], None]] = []
        was_standby = self.config.conversation.mode == "wake_word"
        for cmd in commands:
            log.info("Local settings change (%s): %s=%s heard=%r", cmd.source, cmd.setting, cmd.value or "?", cmd.heard)
            try:
                result = apply_setting(cmd, self.config, daemon=self)
            except Exception as exc:
                log.error("Settings change %s=%s failed: %s", cmd.setting, cmd.value, exc)
                replies.append("Sorry, I couldn't change that setting.")
                continue
            replies.append(result.reply)
            if result.after:
                deferred.append(result.after)
        going_quiet = self.config.conversation.mode == "wake_word" and not was_standby
        barge = self._local_reply(" ".join(replies), capture_reply=not going_quiet)
        if going_quiet:
            self._close_session()
        else:
            self._reply_window()
        for action in deferred:
            try:
                action()
            except Exception as exc:
                log.warning("Deferred settings action failed: %s", exc)
        if deferred:
            self._set_idle_state()
        if self._muted or not self._listening_enabled:
            return None
        return barge

    def _resume_listening(self, heard: str) -> np.ndarray | None:
        _safe_call(self._on_transcript, heard)
        scheduler = getattr(self, "scheduler", None)
        if scheduler is not None:
            with contextlib.suppress(Exception):
                scheduler.handle_user_reply(heard)
        self.set_mode("always_on", source=f"asked to go back to conversation: {heard!r}")
        barge = self._local_reply("Okay, I'm back. Just talk.")
        self._open_session()
        return barge

    def _guard_hub_standby(self, heard: str, ctrl: ListenControl) -> ListenControl:
        if self._ask_local("judge_standby_request", heard) is not False:
            return ctrl
        log.info("Hub chose standby but the user didn't ask for quiet (%r); staying in conversation.", heard)
        return ListenControl(
            listen_mode="conversation", session_timeout_sec=int(self.config.conversation.default_session_timeout_sec),
            pause_tolerance_sec=ctrl.pause_tolerance_sec, checkin_phrase=ListenControl.checkin_phrase,
        )

    def _local_awake_judgment(self, text: str) -> bool | None:
        try:
            today, state = datetime.now().date(), self.memory.load_state()
            if not wake_active(self.config, state, today) or state.awake_confirmed_date == today.isoformat():
                return None
        except Exception as exc:
            log.debug("Wake-up state unavailable: %s", exc)
            return None
        return self._ask_local("judge_awake", text)

    def _apply_awake_signal(self, awake: bool | None, heard: str, *, source: str) -> None:
        try:
            if awake and not self.memory.is_awake_confirmed():
                self.memory.confirm_awake()
                log.info("Awake confirmed (%s): %r", source, heard)
                self._restore_wake_volume()
            elif awake is False and self.memory.unconfirm_awake():
                log.info("Awake confirmation undone, user still in bed (%s): %r", source, heard)
        except Exception as exc:
            log.warning("Could not update awake state: %s", exc)

    def _transcribe_final(self, audio: np.ndarray) -> str:
        return self.whisper.transcribe(audio, initial_prompt=wake_prompt(self.assistant_name))

    def _sent_text(self, audio: np.ndarray) -> str:
        self._set_state(DaemonState.TRANSCRIBING, "Transcribing...")
        text = self._transcribe_final(audio)
        return "" if looks_like_music_noise(text) else text

    def _listen_push_to_talk(self, *, prefix_audio: np.ndarray) -> tuple[str, str]:
        frames = [prefix_audio.astype(np.float32, copy=True)] if prefix_audio.size else []
        max_sec = float(self.config.conversation.max_utterance_seconds)
        deadline = time.monotonic() + max_sec
        while self._ptt_held.is_set() and not self._stop_event.is_set():
            if time.monotonic() >= deadline:
                log.info("Push-to-talk hit max utterance duration (%.0fs) — sending.", max_sec)
                break
            frames.append(self._next_frame(0.05))
        frames += self._frames_for(0.2)
        audio = _join(*frames)
        if audio is None or audio.size < int(SAMPLE_RATE * 0.3):
            return "", "ptt_too_short"
        text = self._sent_text(audio)
        return (text, "push_to_talk") if text else ("", "ptt_empty")

    def _listen_with_semantic_gate(
        self, *, prefix_audio: np.ndarray, triggered_by_wake: bool, chime_guard_sec: float = 0.0
    ) -> tuple[str, str]:
        conv, stt = self.config.conversation, self.config.stt
        overlapped_tts, self._prefix_overlapped_tts = self._prefix_overlapped_tts, False
        frames = [prefix_audio.astype(np.float32, copy=True)] if prefix_audio.size else []
        prefix_sec = prefix_audio.size / SAMPLE_RATE
        has_speech = prefix_audio.size >= int(SAMPLE_RATE * 0.4)
        heard_post_wake_speech = not (triggered_by_wake and prefix_audio.size > 0)
        started_at = speech_started_at = last_speech_at = time.monotonic()
        last_llm_check_at = float("-inf")
        speech_frames = len(frames)  # how many of `frames` run up to the last speech heard
        st_checked, st_prob = False, None  # Smart Turn's one verdict on the current pause
        last_backchannel_at = 0.0
        clear_voice_hold = clear_voice_frames = 0
        self._heard_user_voice = False
        cached_transcript = ""
        woken_patient = triggered_by_wake and conv.mode in ("session", "always_on")
        initial_wait = float(self._listen_ctrl.session_timeout_sec if woken_patient else stt.initial_silence_timeout)
        pause_tol = float(self._listen_ctrl.pause_tolerance_sec or conv.default_pause_tolerance_sec)
        now_playing = self.music.current(max_age_sec=10.0) if self.config.music.ignore_lyrics else None
        name = self.assistant_name
        in_convo = self._in_session or triggered_by_wake
        st = getattr(self, "smart_turn", None)
        st_cfg = self.config.smart_turn
        use_smart_turn = st is not None and st.available
        self._turn_end_request = None

        def orb_request(transcript: str = "") -> tuple[str, str] | None:
            """How an orb click ends this turn, or None without one. `transcript` is what `frames` were just heard as."""
            request, self._turn_end_request = self._turn_end_request, None
            if request == "cancel":
                log.info("Listening cancelled from the orb.")
                self._drain_audio()
                return "", "user_cancelled"
            if request != "send":
                return None
            clicked_after = time.monotonic() - started_at
            late = self._drain_audio()  # said while Whisper or the turn gate was running
            frames.extend(late)
            audio = np.concatenate(frames) if frames else _EMPTY
            if not has_speech and audio.size < int(SAMPLE_RATE * 0.3):
                return "", "empty"
            if transcript and not any(self._is_user_speech_frame(f) for f in late):
                self._set_state(DaemonState.TRANSCRIBING, "Transcribing...")
                text = "" if looks_like_music_noise(transcript) else transcript
            else:
                text = self._sent_text(audio) or ("" if looks_like_music_noise(transcript) else transcript)
            log.info("Sent from the orb after %.1fs.", clicked_after)
            return text, "user_sent"

        while not self._stop_event.is_set():
            now = time.monotonic()
            elapsed = now - started_at
            if ended := orb_request():
                return ended
            if elapsed >= conv.max_utterance_seconds:
                log.info("Reached max utterance duration (%.0fs) — sending.", conv.max_utterance_seconds)
                break
            if not has_speech and elapsed >= initial_wait:
                return "", "initial_timeout"
            if self._ptt_requested.is_set():
                self._ptt_requested.clear()
                self._set_state(DaemonState.RECORDING, "Push-to-talk — release to send")
                return self._listen_push_to_talk(prefix_audio=_join(*frames) if frames else _EMPTY)
            frame = self._next_frame(0.05)
            if frame is None:
                continue
            frames.append(frame)
            if elapsed < chime_guard_sec:
                continue
            level, threshold = rms(frame), self._speech_rms_threshold(0.010)
            loud = max(0.032, threshold * 2.2)
            prob = self._vad(frame) if level >= threshold else 0.0
            # The user's own voice is not room noise: counting it raised the threshold until they were cut off mid-sentence.
            if self._is_clear_voice(level, prob):
                clear_voice_hold = CLEAR_VOICE_HOLD_FRAMES
                clear_voice_frames += 1
                needed = USER_VOICE_FRAMES_NOISY if self._is_noisy_environment() else USER_VOICE_FRAMES
                self._heard_user_voice = self._heard_user_voice or clear_voice_frames >= needed
            elif clear_voice_hold:
                clear_voice_hold -= 1
            else:
                self._observe_ambient(frame)
            if level >= threshold and (prob >= self.config.wake.vad_threshold or level >= loud):
                if not has_speech:
                    has_speech, speech_started_at = True, now
                heard_post_wake_speech = True
                last_speech_at, speech_frames = now, len(frames)
                last_llm_check_at, st_checked, st_prob = float("-inf"), False, None
                continue
            if not has_speech:
                continue

            pause_sec = now - last_speech_at
            speech_sec = last_speech_at - speech_started_at + prefix_sec
            listen_mode = self._listen_ctrl.listen_mode
            llm_min_pause = 0.85 if listen_mode == "confirm" else 1.45
            long_pause_limit = max(pause_tol * 3.5, 12.0)

            potential_bc = (
                conv.backchannels_enabled
                and now - last_backchannel_at >= conv.backchannel_min_gap_sec
                and speech_sec >= conv.backchannel_min_speech_sec
                and pause_sec >= conv.backchannel_min_pause_sec
            )

            if use_smart_turn:
                if listen_mode == "confirm":
                    st_min_pause = min(float(st_cfg.min_pause_sec), llm_min_pause)
                elif listen_mode == "extended_think":
                    st_min_pause = float(st_cfg.extended_think_min_pause_sec)
                else:
                    st_min_pause = float(st_cfg.min_pause_sec)
                if triggered_by_wake and not heard_post_wake_speech:
                    st_min_pause = max(st_min_pause, chime_guard_sec + 0.55)
                if pause_sec < st_min_pause:
                    continue
                if not st_checked:
                    st_checked = True
                    st_pred = st.predict(np.concatenate(frames[: speech_frames + SMART_TURN_TAIL_FRAMES]))
                    if st_pred is not None:
                        st_prob = st_pred.probability
                        log.debug("SmartTurn p=%.2f (%.0fms, pause=%.1fs, speech=%.1fs)",
                                  st_prob, st_pred.latency_ms, pause_sec, speech_sec)
            if (
                st_prob is not None and st_prob < float(st_cfg.incomplete_threshold)
                and pause_sec < pause_tol and not potential_bc
            ):
                continue
            smart_turn_complete = st_prob is not None and st_prob >= float(st_cfg.complete_threshold)
            if (pause_sec < llm_min_pause and not smart_turn_complete) or now - last_llm_check_at < 0.85:
                continue
            audio = np.concatenate(frames)
            if audio.size < int(SAMPLE_RATE * 0.35):
                continue

            last_llm_check_at = now
            music_playing = bool(now_playing and now_playing.playing)
            # In a conversation, a clear close voice is the user: their words are never thrown away as background chatter.
            user_voice = in_convo and self._heard_user_voice
            noisy = self._is_noisy_environment() and not user_voice
            can_fast_send = (
                smart_turn_complete
                and in_convo
                and not noisy
                and not music_playing
                and not potential_bc
            )

            transcript = self.whisper.transcribe(audio, initial_prompt=wake_prompt(name))
            if not transcript and in_convo and pause_sec >= 1.6 and speech_sec >= 0.6 and getattr(self.whisper, "supports_initial_prompt", True):
                transcript = self.whisper.transcribe(audio)
            cached_transcript = transcript
            if ended := orb_request(transcript):
                return ended
            loudness = logging.INFO if in_convo else logging.DEBUG
            if not transcript or looks_like_music_noise(transcript):
                if pause_sec >= 1.6:
                    log.log(loudness, "Dropped audio: no words recognized (%.1fs of speech, %r)", speech_sec, transcript)
                    return "", "ignored_noise"
                continue
            if overlapped_tts and _echoes_reply(transcript, self._last_assistant_line):
                log.info("Dropped our own echo (%r)", transcript)
                return "", "self_echo"
            if split_at_stop_phrase(transcript, stt.stop_phrase)[0]:
                return transcript, "stop_phrase"
            if triggered_by_wake and not strip_leading_wake_word(transcript, name):
                log.debug("Heard wake word only (%r); waiting for request.", transcript)
                del frames[: speech_frames + SMART_TURN_TAIL_FRAMES]  # keep the rest: it may hold the request's soft onset
                speech_frames, prefix_sec, has_speech = 0, 0.0, False
                heard_post_wake_speech = True
                cached_transcript = ""
                continue

            addressed = in_convo
            allow_bc = (
                conv.backchannels_enabled and now - last_backchannel_at >= conv.backchannel_min_gap_sec
                and speech_sec >= conv.backchannel_min_speech_sec and pause_sec >= conv.backchannel_min_pause_sec
                and (addressed or contains_wake_word(transcript, name))
            )
            trailing_incomplete = False
            if can_fast_send and not allow_bc:
                if has_trailing_incomplete_cue(transcript):
                    trailing_incomplete = True
                    log.debug(
                        "SmartTurn [HOLD] (p=%.2f, pause=%.1fs): trailing filler/connective in %r",
                        st_prob or 0.0, pause_sec, transcript,
                    )
                    if pause_sec < llm_min_pause:
                        continue
                else:
                    log.debug(
                        "SmartTurn [SEND] (p=%.2f, pause=%.1fs, speech=%.1fs): %r",
                        st_prob or 0.0, pause_sec, speech_sec, transcript,
                    )
                    return transcript, f"smart_turn:{st_prob:.2f}"

            gate = self.local_brain.evaluate_turn(
                transcript, assistant_name=name, in_session=addressed, listen_mode=listen_mode,
                last_assistant_line=self._last_assistant_line, speech_sec=speech_sec, pause_sec=pause_sec,
                pause_tolerance_sec=pause_tol, now_playing=now_playing, backchannels_allowed=allow_bc,
                noisy_environment=noisy, standby=conv.mode == "wake_word" and not user_voice,
                smart_turn_complete=smart_turn_complete and not trailing_incomplete,
            )
            log.debug("TurnGate [%s] (pause=%.1fs, speech=%.1fs): %r (%s)", gate.action, pause_sec, speech_sec, transcript,
                      gate.reason)
            if ended := orb_request(transcript):
                return ended
            if gate.action == "IGNORE":
                log.log(loudness, "Ignored (%s): %r", gate.reason, transcript)
                return "", f"ignored:{gate.reason}"
            if gate.action == "SEND":
                return transcript, gate.reason
            if gate.action == "BACKCHANNEL":
                last_backchannel_at = now
                self.tts.play_backchannel(gate.backchannel, blocking=True)
                time.sleep(0.12)
                self._drain_audio()
                last_speech_at = time.monotonic()
                last_llm_check_at = float("-inf")
            elif pause_sec >= long_pause_limit:
                if in_convo or (contains_wake_word(transcript, name) and len(transcript.split()) >= 4):
                    return transcript, "long_pause_flush"
                return "", "abandoned_fragment"

        if frames and has_speech:
            return cached_transcript or self._transcribe_final(np.concatenate(frames)), "max_duration"
        return "", "empty"

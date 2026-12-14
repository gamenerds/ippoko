from __future__ import annotations

import logging
import os
import signal
import threading
from typing import Any, Callable

from ippoko import computer_use, instance_lock
from ippoko.audio import send_macos_notification
from ippoko.bridge import NativeBridge
from ippoko.config import IppokoConfig, parse_hhmm, set_setting
from ippoko.daemon import DaemonState, IppokoDaemon
from ippoko.models import (
    CATALOG,
    UTILITY_MODEL,
    LocalModelChoice,
    SpeechModelChoice,
    chat_quality,
    current_local_model,
    delete_local_model_cache,
    fetch_download_size,
    find_local_model,
    is_downloaded,
    is_speech_model_downloaded,
    known_download_size,
    local_catalog,
    local_model_disk_sizes,
    repo_disk_size,
    speech_catalog,
)
from ippoko.models import current as current_model
from ippoko.models import find as find_model
from ippoko.music import NowPlaying
from ippoko.pomodoro import PomodoroPhase
from ippoko.ram import (
    FitStatus,
    LocalModelFit,
    SystemMemory,
    assess_local_model_fit,
    effective_ram_gb,
    min_machine_ram_gb,
    read_system_memory,
    speech_ram_mb_for,
    utility_model_ram_gb,
)
from ippoko.t3_client import PERSONALITY_PROMPTS
from ippoko.trace import TraceLog
from ippoko.tts import VOICE_PRESETS, extract_emojis
from ippoko.updater import UpdateError, Updater
from ippoko.voice_settings import MODES, focus_label, next_in, set_voice_preset
from ippoko.wake_schedule import clear_wake_once, set_wake_enabled, set_wake_time, wake_summary
from ippoko.wake_train import WAKE_TRAIN_TIERS, wake_model_status

log = logging.getLogger("ippoko.native")


def _bg(fn: Callable, *args: Any, **kwargs: Any) -> None:
    threading.Thread(target=fn, args=args, kwargs=kwargs, daemon=True).start()


def _minutes(msg: dict[str, Any], key: str) -> int | None:
    """A whole number of minutes from the app, or None when it sent none (or not a number)."""
    value = msg.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        return int(float(value))
    except ValueError:
        return None


class NativeHost:
    _speech_models_cache: tuple[tuple[str, int], list[dict[str, Any]]] | None = None
    _catalog_speech_model: str | None = None  # the speech model the last catalog's `min_ram_gb` counted
    _system_memory: SystemMemory | None = None  # None = read this Mac's

    def __init__(self, config: IppokoConfig, audio_sock: str, ctrl_sock: str, system_memory: SystemMemory | None = None) -> None:
        self.config = config
        self._system_memory = system_memory
        self.bridge = NativeBridge(audio_sock, ctrl_sock)
        self.daemon: IppokoDaemon | None = None
        self._stop = threading.Event()
        self._last_state, self._last_detail = DaemonState.STARTING, "Warming up..."
        self._pending: list[dict[str, Any]] = []
        self._pending_lock = threading.Lock()
        self._push_lock = threading.RLock()
        self._last_payload: dict[str, Any] | None = None
        self.trace = TraceLog(config, on_event=lambda ev: self.bridge.send({"type": "trace", "event": ev}))
        self.updater = Updater(on_change=lambda _status: self._push_state(), notify=self._update_failed)

    def _meta(self) -> dict[str, Any]:
        cfg, d = self.config, self.daemon
        out: dict[str, Any] = {"model": current_model(cfg).key, "local_model": current_local_model(cfg).id,
                               "speech_model": cfg.stt.model, "speech_models": self._speech_models(),
                               "speech_downloading": sorted(d._speech_downloading) if d is not None and isinstance(getattr(d, "_speech_downloading", None), set) else [],
                               "assistant_name": cfg.assistant.name.strip() or "Dopa",
                               "personality": cfg.assistant.personality, "custom_persona": cfg.assistant.custom_persona,
                               "mode": cfg.conversation.mode, "voice": cfg.tts.voice_preset, "update": self.updater.status.to_dict(),
                               "auto_update": cfg.updates.enabled,
                               "computer_use": {"enabled": cfg.computer_use.enabled,
                                                "unavailable": computer_use.unavailable_reason(cfg, self._system_memory),
                                                "min_free_gb": computer_use.MIN_AVAILABLE_GB},
                               "work_hours": {"enabled": bool(cfg.nudges.enabled and cfg.checkin.enabled),
                                              "start": cfg.nudges.work_start, "end": cfg.nudges.work_end}}
        try:
            out["wake_model"] = d.wake_model_info() if d is not None else wake_model_status(cfg.models_dir, cfg.assistant.name)
        except Exception as exc:
            log.debug("Wake model status failed: %s", exc)
        if d is None:
            return out
        out.update(listening=d.listening_enabled, muted=d.muted, pomodoro=d.pomodoro.snapshot().to_dict())
        try:
            out.update(d.live_listen)
        except Exception as exc:
            log.debug("Live listen state failed: %s", exc)
        try:
            focus, usage, playing = d.registry.get_focus(), d.registry.load_usage(), d.music.current()
            out.update(
                focus=focus_label(focus, cfg),
                music=playing.label[:60] if playing.playing and playing.label else "",
                awake=d.memory.is_awake_confirmed(),
                usage={"local": usage.local_turns, "low": usage.low_turns, "high": usage.high_turns},
                music_comments=bool(cfg.music.occasional_comments),
                wake=wake_summary(cfg, d.memory.load_state()),
            )
        except Exception as exc:
            log.debug("Meta refresh failed: %s", exc)
        return out

    def _speech_models(self) -> list[dict[str, Any]]:
        key = (self.config.stt.model, getattr(self.daemon, "_speech_download_gen", 0))
        cached = self._speech_models_cache
        if cached is None or cached[0] != key:
            models = [{"id": c.id, "label": c.label, "note": c.note, "ram_mb": c.ram_mb, "downloaded": is_speech_model_downloaded(c.id)}
                      for c in speech_catalog(self.config)]
            self._speech_models_cache = (key, models)
            if self._catalog_speech_model not in (None, self.config.stt.model):
                _bg(self._send_model_catalog)  # `min_ram_gb` counts the speech model's RAM
            return models
        return cached[1]

    def _push_state(self, *, force: bool = False) -> None:
        with self._push_lock:
            payload = {"type": "state", "state": self._last_state.value, "detail": self._last_detail, **self._meta()}
            if payload != self._last_payload or force:
                self._last_payload = payload
                self.bridge.send(payload)

    def _on_state(self, state: DaemonState, detail: str) -> None:
        prev, self._last_state, self._last_detail = self._last_state, state, detail
        self._push_state()
        if prev == DaemonState.DOWNLOADING != state:
            _bg(self._send_model_catalog)

    def _on_spoken(self, text: str) -> None:
        emojis = extract_emojis(text)
        self.bridge.send({"type": "spoke", "text": text, "emoji": emojis[0] if emojis else "",
                          "reply_id": getattr(self.daemon, "current_reply_id", "")})

    def _mic_health_check(self) -> None:
        if self._stop.wait(15.0):
            return
        n, peak = self.bridge.frames_received, self.bridge.peak_rms
        if n == 0:
            log.warning("No mic frames from Ippoko.app after 15s — check System Settings → Privacy → Microphone.")
        elif peak < 1e-5:
            log.warning("Mic frames are pure silence (%d frames) — microphone permission is probably denied for Ippoko.app.", n)
        else:
            log.info("Native mic healthy: %d frames in 15s, peak RMS %.4f", n, peak)

    def _send_model_catalog(self) -> None:
        models = [{"provider": c.provider, "model": c.model, "label": c.label, "group": c.provider_label} for c in CATALOG]
        choices = local_catalog(self.config)
        sizes = local_model_disk_sizes(choices)
        speech_model = self.config.stt.model
        speech_ram_mb = speech_ram_mb_for(speech_model)
        entries = [(c, sizes.get(c.id, 0), is_downloaded(c)) for c in choices]
        rams = {c.id: effective_ram_gb(c, disk_bytes=size if downloaded else 0) for c, size, downloaded in entries}
        util_ram = rams.get(UTILITY_MODEL) or utility_model_ram_gb(UTILITY_MODEL)
        local_models = []
        for c, size, downloaded in entries:
            ram = rams[c.id]
            min_ram = min_machine_ram_gb(ram, is_utility=c.id == UTILITY_MODEL, utility_ram_gb=util_ram, speech_ram_mb=speech_ram_mb)
            local_models.append({"id": c.id, "label": c.label, "note": c.note, "quality": chat_quality(c), "engine": c.engine, "size_bytes": size, "ram_gb": ram,
                                 "min_ram_gb": min_ram, "downloaded": downloaded, "is_utility": c.id == UTILITY_MODEL})
        self._catalog_speech_model = speech_model
        local_models.sort(key=lambda m: m["ram_gb"] or float("inf"))  # unknown last
        self.bridge.send({"type": "model_catalog", "models": models, "local_models": local_models})

    def _refresh_local_models(self) -> None:
        self._speech_models_cache = None
        self._send_model_catalog()
        self._push_state()
        unsized = [c.repo for c in local_catalog(self.config) if not find_local_model(c.id) and not known_download_size(c.repo)]
        if any([fetch_download_size(repo) for repo in unsized]):
            self._send_model_catalog()

    def _report_download(self, previous: str) -> str:
        """Tell the app how far the running model download is; returns its repo ("" = none)."""
        repo = self.daemon.local_brain.downloading if self.daemon else ""
        if repo:
            self.bridge.send({"type": "local_model_download", "id": repo, "size_bytes": repo_disk_size(repo),
                              "total_bytes": fetch_download_size(repo)})
        elif previous:
            self.bridge.send({"type": "local_model_download", "id": ""})
            self._send_model_catalog()
        return repo

    def _watch_downloads(self) -> None:
        repo = ""
        while not self._stop.wait(1.0):
            try:
                repo = self._report_download(repo)
            except Exception as exc:
                log.debug("Download progress failed: %s", exc)

    def _on_reconnect(self) -> None:
        self._speech_models_cache = None
        self._send_model_catalog()
        self._push_state(force=True)

    def _set_name(self, d: IppokoDaemon, msg: dict[str, Any]) -> None:
        name = str(msg.get("name", "")).strip()[:40]
        if name and set_setting(self.config, "assistant", "name", name, source="app"):
            _bg(d.t3.reset_thread)

    def _set_personality(self, d: IppokoDaemon, msg: dict[str, Any]) -> None:
        if (p := str(msg.get("personality", "")).strip()) in PERSONALITY_PROMPTS:
            set_setting(self.config, "assistant", "personality", p, source="app")

    def _set_custom_persona(self, d: IppokoDaemon, msg: dict[str, Any]) -> None:
        set_setting(self.config, "assistant", "custom_persona", str(msg.get("text", "")).strip()[:600], source="app")

    def _set_voice(self, d: IppokoDaemon, msg: dict[str, Any]) -> None:
        if (preset := str(msg.get("preset", ""))) in VOICE_PRESETS:
            set_voice_preset(self.config, preset, source="app")
            _bg(d.tts.warmup_backchannels)

    def _find_local_model(self, msg: dict[str, Any]) -> LocalModelChoice | None:
        return next((c for c in local_catalog(self.config) if c.id == msg.get("id")), None)

    def _find_speech_model(self, msg: dict[str, Any]) -> SpeechModelChoice | None:
        return next((c for c in speech_catalog(self.config) if c.id == msg.get("id")), None)

    def _on_model_downloaded(self, kind: str, choice: LocalModelChoice | SpeechModelChoice) -> None:
        name = self.config.assistant.name.strip() or "Dopa"
        send_macos_notification(f"{name} — Model Ready", f"{choice.label} finished downloading. Switch to it in Settings.")
        if kind == "local":
            self._send_model_catalog()
        else:
            self._speech_models_cache = None
            self._push_state()
        self.bridge.send({"type": "model_downloaded", "kind": kind, "id": choice.id, "label": choice.label})

    def _local_model_fit(self, choice: LocalModelChoice) -> LocalModelFit:
        current = current_local_model(self.config)
        disk = repo_disk_size(choice.repo) if is_downloaded(choice) else 0
        util_choice = next((c for c in local_catalog(self.config) if c.id == UTILITY_MODEL), None)
        util_disk = repo_disk_size(UTILITY_MODEL) if util_choice and is_downloaded(util_choice) else 0
        util_ram = utility_model_ram_gb(UTILITY_MODEL, disk_bytes=util_disk)
        return assess_local_model_fit(
            effective_ram_gb(choice, disk_bytes=disk), candidate_is_utility=choice.id == UTILITY_MODEL,
            current_ram_gb=effective_ram_gb(current), current_is_utility=current.id == UTILITY_MODEL,
            memory=self._system_memory or read_system_memory(), utility_ram_gb=util_ram,
            speech_ram_mb=speech_ram_mb_for(self.config.stt.model),
        )

    def _fits_this_mac(self, choice: LocalModelChoice) -> bool:
        """Refuses a model this Mac's total RAM can't hold, and puts the app's selection back; low free RAM is the user's call."""
        fit = self._local_model_fit(choice)
        if fit.status != FitStatus.BLOCKED_TOTAL_RAM:
            return True
        log.warning("Not using %s: it needs a Mac with at least %d GB RAM, and this one has %.0f GB.", choice.label, fit.min_total_gb, fit.total_ram_gb)
        self._push_state(force=True)
        _bg(self._send_model_catalog)
        return False

    def _set_local_model(self, d: IppokoDaemon, msg: dict[str, Any]) -> None:
        if (choice := self._find_local_model(msg)) and self._fits_this_mac(choice):
            d.switch_local_model(choice)

    def _download_local_model(self, d: IppokoDaemon, msg: dict[str, Any]) -> None:
        if (choice := self._find_local_model(msg)) and self._fits_this_mac(choice):
            d.download_local_model(choice, on_done=lambda c: self._on_model_downloaded("local", c))

    def _download_speech_model(self, d: IppokoDaemon, msg: dict[str, Any]) -> None:
        if choice := self._find_speech_model(msg):
            d.download_speech_model_only(choice, on_done=lambda c: self._on_model_downloaded("speech", c))

    def _delete_local_model(self, d: IppokoDaemon, msg: dict[str, Any]) -> None:
        choice = self._find_local_model(msg)
        if choice is None:
            return

        def run() -> None:
            if choice.id == UTILITY_MODEL:
                log.warning("Not deleting %s: it is the built-in tools & vision worker.", choice.label)
            elif choice.id == current_local_model(self.config).id:
                log.warning("Not deleting %s: it is the local model in use.", choice.label)
            else:
                try:
                    freed = delete_local_model_cache(choice)
                    log.info("Deleted cached local model %s (freed %.1f MB)", choice.label, freed / 1e6)
                except Exception as exc:
                    log.error("Could not delete cached local model %s: %s", choice.label, exc)
            self._send_model_catalog()

        _bg(run)

    def _set_wake_time(self, d: IppokoDaemon, msg: dict[str, Any]) -> None:
        if (when := parse_hhmm(str(msg.get("time", "")))) is not None:
            log.info("Settings: everyday wake-up -> %s", set_wake_time(self.config, d.memory, when, every_day=True, keep_once=True))

    def _mic_dead(self, d: IppokoDaemon, msg: dict[str, Any]) -> None:
        log.error("Mic delivers no audio after repeated relaunches (%s); macOS audio likely needs a restart", msg.get("mic"))
        send_macos_notification(f"{self.config.assistant.name} can't hear you",
                                "The mic sends no audio. Fix: in Terminal run  sudo killall coreaudiod  (or restart the Mac).")
        _bg(d.tts.speak, "Heads up, I can't hear your microphone. Mac audio seems stuck; restarting it usually fixes this.")

    def _aec_status(self, d: IppokoDaemon, msg: dict[str, Any]) -> None:
        log.info("Native audio: AEC=%s mic=%s out=%s", msg.get("enabled"), msg.get("mic"), msg.get("output") or "default")
        if d.state in (DaemonState.IDLE, DaemonState.SESSION):
            d._set_idle_state()

    def _pomodoro_start(self, d: IppokoDaemon, msg: dict[str, Any]) -> None:
        phase = PomodoroPhase.BREAK if msg.get("phase") == "break" else PomodoroPhase.WORK
        d.pomodoro.start(phase, minutes=_minutes(msg, "minutes"), work_minutes=_minutes(msg, "work_minutes"),
                         break_minutes=_minutes(msg, "break_minutes"))

    def _pomodoro_set(self, d: IppokoDaemon, msg: dict[str, Any]) -> None:
        work, rest = _minutes(msg, "work_minutes"), _minutes(msg, "break_minutes")
        if work is not None or rest is not None:
            d.pomodoro.set_defaults(work_minutes=work, break_minutes=rest)
        if (minutes := _minutes(msg, "minutes")) is not None:
            d.pomodoro.adjust(minutes)

    def _set_auto_update(self, enabled: bool) -> None:
        """Turning automatic updates on checks right away instead of waiting for the next scheduled check; turning them off
        stops a download in progress and deletes what it wrote."""
        set_setting(self.config, "updates", "enabled", enabled, source="app")
        if enabled:
            self.updater.allow_downloads(True)
            _bg(self.updater.check)
        else:
            _bg(self.updater.allow_downloads, False)

    def _set_computer_use(self, enabled: bool) -> None:
        """Turning it off also ends a loaded pointer worker, so its memory comes back at once."""
        set_setting(self.config, "computer_use", "enabled", enabled, source="app")
        if not enabled:
            _bg(computer_use.shutdown)

    def _update_failed(self, body: str) -> None:
        send_macos_notification(f"{self.config.assistant.name.strip() or 'Dopa'} — Update Failed", body)

    def _install_update(self, version: str) -> None:
        if moved := self.updater.install(version):
            self.bridge.send({"type": "restart_for_update", "from": moved[0], "to": moved[1]})

    def _send_releases(self) -> None:
        try:
            items, error = [{"version": r.version, "date": r.date, "notes_md": r.notes_md} for r in self.updater.releases()], ""
        except UpdateError as exc:
            items, error = [], str(exc)
        self.bridge.send({"type": "releases", "current": self.updater.status.current, "items": items, "error": error,
                          "failed": self.updater.home.failed()})

    def _train_wake_model(self, d: IppokoDaemon, msg: dict[str, Any]) -> None:
        tier = str(msg.get("tier", "basic"))
        if not d.start_wake_training(tier if tier in WAKE_TRAIN_TIERS else "basic"):
            log.info("Fast wake word training is already running")

    _HANDLERS: dict[str, Callable[[NativeHost, IppokoDaemon, dict[str, Any]], None]] = {
        "trace_history": lambda h, d, m: h.trace.send_history(lambda events: h.bridge.send({"type": "trace_history", "events": events})),
        "talk_now": lambda h, d, m: d.trigger_manual_listen(str(m.get("from") or "the app")),
        "cancel_listening": lambda h, d, m: d.cancel_turn(),
        "interrupt": lambda h, d, m: d.interrupt(str(m.get("from") or "the app")),
        "set_listening": lambda h, d, m: d.set_listening(bool(m.get("enabled", True))),
        "ptt_start": lambda h, d, m: d.ptt_start(),
        "send_text": lambda h, d, m: d.submit_text(str(m.get("text", ""))),
        "ptt_end": lambda h, d, m: d.ptt_end(),
        "cycle_mode": lambda h, d, m: d.set_mode(next_in(MODES, h.config.conversation.mode), source="app hotkey"),
        "set_name": _set_name,
        "preview_voice": lambda h, d, m: _bg(
            d.tts.speak, f"Hey, it's {h.config.assistant.name.strip() or 'Dopa'}. This is how I sound now. Ready when you are."),
        "set_model": lambda h, d, m: (c := find_model(str(m.get("provider", "")), str(m.get("model", "")))) and d.switch_model(c),
        "set_local_model": _set_local_model,
        "download_local_model": _download_local_model,
        "set_speech_model": lambda h, d, m: (c := h._find_speech_model(m)) and d.switch_speech_model(c),
        "download_speech_model": _download_speech_model,
        "refresh_local_models": lambda h, d, m: _bg(h._refresh_local_models),
        "delete_local_model": _delete_local_model,
        "set_music_comments": lambda h, d, m: d.set_music_comments(bool(m.get("enabled", True)), source="app"),
        "set_auto_update": lambda h, d, m: h._set_auto_update(bool(m.get("enabled", True))),
        "set_computer_use": lambda h, d, m: h._set_computer_use(bool(m.get("enabled", True))),
        "set_muted": lambda h, d, m: d.set_muted(bool(m.get("muted"))),
        "set_mode": lambda h, d, m: str(m.get("mode", "")) in MODES and d.set_mode(str(m["mode"]), source="app"),
        "set_voice": _set_voice,
        "set_personality": _set_personality,
        "set_custom_persona": _set_custom_persona,
        "set_wake_time": _set_wake_time,
        "train_wake_model": _train_wake_model,
        "cancel_wake_training": lambda h, d, m: d.cancel_wake_training(),
        "delete_wake_model": lambda h, d, m: _bg(d.delete_wake_model),
        "delete_wake_training_data": lambda h, d, m: _bg(d.delete_wake_training_data),
        "set_wake_enabled": lambda h, d, m: set_wake_enabled(h.config, bool(m.get("enabled", True))),
        "clear_wake_once": lambda h, d, m: clear_wake_once(d.memory),
        "confirm_awake": lambda h, d, m: d.confirm_awake(),
        "focus_hub": lambda h, d, m: d.registry.set_focus(None),
        "reset_thread": lambda h, d, m: d.t3.reset_thread(),
        "test_pester": lambda h, d, m: _bg(d.scheduler.trigger_wake_pester, manual=True),
        "mic_dead": _mic_dead,
        "aec_status": _aec_status,
        "check_update": lambda h, d, m: _bg(lambda: h.updater.check(by_user=True)),
        "install_update": lambda h, d, m: _bg(lambda: h._install_update(str(m.get("version", "")))),
        "get_releases": lambda h, d, m: _bg(h._send_releases),
        "pomodoro_start": _pomodoro_start,
        "pomodoro_pause": lambda h, d, m: d.pomodoro.pause(),
        "pomodoro_resume": lambda h, d, m: d.pomodoro.resume(),
        "pomodoro_stop": lambda h, d, m: d.pomodoro.stop(),
        "pomodoro_skip": lambda h, d, m: d.pomodoro.skip(),
        "pomodoro_set": _pomodoro_set,
        "now_playing": lambda h, d, m: d.music.update(NowPlaying(playing=bool(m.get("playing")), artist=str(m.get("artist", "")),
                                                                 track=str(m.get("track", "")), app=str(m.get("app", "")))),
    }

    _WITHOUT_DAEMON = frozenset({"trace_history"})

    def _on_message(self, msg: dict[str, Any]) -> None:
        kind = str(msg.get("type"))
        with self._pending_lock:
            d = self.daemon
            if d is None and kind not in self._WITHOUT_DAEMON:
                self._pending.append(msg)
                return
        if handler := self._HANDLERS.get(kind):
            handler(self, d, msg)

    def _on_disconnect(self) -> None:
        log.warning("Ippoko.app went away — shutting down the Python brain.")
        self.stop()

    def stop(self) -> None:
        self._stop.set()
        self.updater.stop(wait=False)
        if self.daemon is not None:
            self.daemon.stop()

    def run(self) -> int:
        b = self.bridge
        b.on_message, b.on_disconnect, b.on_reconnect = self._on_message, self._on_disconnect, self._on_reconnect
        self.trace.seed(self.config.logs_dir / "ippoko.log")
        logging.getLogger("ippoko").addHandler(self.trace)
        b.connect()
        self._send_model_catalog()
        b.send({"type": "state", "state": "starting", "detail": "Warming up..."})
        self.daemon = IppokoDaemon(
            self.config, on_state=self._on_state, on_changed=self._push_state, on_spoken=self._on_spoken, bridge=b,
            on_transcript=lambda text: b.send({"type": "transcript", "text": text}),
            on_reply=lambda text, thread_id: b.send({"type": "reply", "text": text, "thread_id": thread_id}),
        )
        with self._pending_lock:
            early, self._pending = self._pending, []
        for m in early:
            self._on_message(m)
        _bg(self._refresh_local_models)
        threading.Thread(target=self._watch_downloads, name="model-downloads", daemon=True).start()
        threading.Thread(target=self._mic_health_check, name="native-mic-check", daemon=True).start()
        threading.Thread(target=self.updater.run_forever, args=(self._stop, lambda: self.config.updates.enabled),
                         name="updates", daemon=True).start()
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda _signum, _frame: self.stop())
        try:
            self.daemon.run_forever()
        finally:
            self._stop.set()
            self.updater.stop(wait=True, timeout=1.0)
            logging.getLogger("ippoko").removeHandler(self.trace)
            b.close()
        return 0


def _default_runtime_dir() -> str:
    import tempfile
    from pathlib import Path

    caches = Path.home() / "Library" / "Caches" / "Ippoko" / "run"
    chosen = caches if len(str(caches).encode("utf-8")) <= 76 else Path(tempfile.gettempdir()) / f"ippoko-{os.getuid()}"
    chosen.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(chosen, 0o700)
    return str(chosen)


def run_native_bridge(config: IppokoConfig, audio_sock: str | None, ctrl_sock: str | None) -> int:
    run_dir = _default_runtime_dir()
    instance_lock.acquire(instance_lock.lock_path(config.data_dir), wait=True)
    return NativeHost(config, audio_sock or f"{run_dir}/audio.sock", ctrl_sock or f"{run_dir}/ctrl.sock").run()

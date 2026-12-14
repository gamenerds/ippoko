from __future__ import annotations

import dataclasses
import json
import logging
import os
import re
import sys
import tempfile
import threading
import tomllib
from collections.abc import Callable, Iterable
from dataclasses import field, make_dataclass
from datetime import datetime, time
from pathlib import Path
from typing import Any

from ippoko import CODE_ROOT
from ippoko.updater import AppHome, app_home

log = logging.getLogger("ippoko.settings")


def _default_root() -> Path:
    """The data home (config.toml, data/, models/): IPPOKO_HOME, else the one an installed copy was installed from,
    else the code's own checkout."""
    if env_root := os.environ.get("IPPOKO_HOME"):
        return Path(env_root).expanduser().resolve()
    home = AppHome(app_home())
    return home.data_home() if home.holds(CODE_ROOT) else CODE_ROOT


DEFAULT_VOICE_PRESET = "playful"
DEFAULT_SPEECH_MODEL = "mlx-community/whisper-small.en-mlx"

_SCHEMA: dict[str, tuple[str, dict[str, Any]]] = {
    "assistant": ("AssistantConfig", dict(name="Dopa", personality="blunt_friend", custom_persona="")),
    "conversation": ("ConversationConfig", dict(
        mode="always_on", default_session_timeout_sec=150, checkin_grace_sec=60,
        standby_reply_window_sec=10, default_pause_tolerance_sec=2.6, max_utterance_seconds=180.0,
        backchannels_enabled=True, backchannel_min_speech_sec=15.0, backchannel_min_gap_sec=30.0,
        backchannel_min_pause_sec=3.0, backchannel_volume=0.9, backchannel_pitch_semitones=-1.5,
        barge_in="auto", use_structured_output=True,
    )),
    "smart_turn": ("SmartTurnConfig", dict(
        enabled=True, model_path="", min_pause_sec=1.5, extended_think_min_pause_sec=2.0,
        complete_threshold=0.60, incomplete_threshold=0.30,
    )),
    "local_llm": ("LocalLlmConfig", dict(
        enabled=True, model="mlx-community/Qwen3-VL-4B-Instruct-4bit", model_choices=[], use_for_routing_fallback=True,
        llama_server_path="", llama_port=8431, llama_ctx_size=24576, reply_max_tokens=2048,
    )),
    "music": ("MusicConfig", dict(
        enabled=True, ignore_lyrics=True, occasional_comments=True, comment_cooldown_minutes=5, comment_chance=0.40,
    )),
    "t3": ("T3Config", dict(
        cli_path="~/.t3/bin/t3", project="~/.t3/scratch", provider="antigravity_gemini", model="gemini-4-neon",
        chat_thought_level="low", build_thought_level="high", thought_level="", thread_mode="smart",
        thread_title="Dopa", timeout_seconds=300,
    )),
    "routing": ("RoutingConfig", dict(
        hub_backend="local", async_builds=True, hub_max_turns=25, focus_auto_return_minutes=15, enable_local_fast_path=True,
        watcher_poll_seconds=15, sleep_start_hour=23, sleep_start_minute=30,
    )),
    "audio": ("AudioConfig", dict(
        input_device="", output_device="", sample_rate=16000, ack_sound="chime", done_sound="tick", cancel_sound="dismiss",
        thinking_sound="thinking",
    )),
    "wake": ("WakeConfig", dict(oww_threshold=0.45, vad_threshold=0.45, detect_bare_ippoko=True, cooldown_seconds=1.8)),
    "stt": ("SttConfig", dict(
        model=DEFAULT_SPEECH_MODEL,
        initial_silence_timeout=12.0, stop_phrase="over and out",
    )),
    "tts": ("TtsConfig", dict(
        engine="kokoro", voice_preset=DEFAULT_VOICE_PRESET, kokoro_voice="", kokoro_speed=0.0, macos_voice="Daniel", macos_rate=195,
    )),
    "morning_pester": ("MorningPesterConfig", dict(
        enabled=True, start_hour=7, start_minute=0, end_hour=11, end_minute=30, interval_minutes=5,
        use_llm=True, escalate_volume=True, min_volume=45, max_volume=80, listen_after_pester=True,
    )),
    "checkin": ("CheckinConfig", dict(
        enabled=True, schedule_reminders=True, use_llm=True, idle_checkin_minutes=60,
        active_start_hour=8, active_end_hour=22, prevent_idle_sleep=True,
    )),
    "nudges": ("NudgeConfig", dict(
        enabled=True, interval_minutes=35, work_start="09:00", work_end="20:00",
        days="mon,tue,wed,thu,fri,sat,sun", quiet_hours=[], quiet_after_interaction_minutes=10,
        not_now_snooze_minutes=20, escalate_after=2, use_llm=True, local_after_unanswered=2,
        backoff_after_unanswered=4, block_nudges=True, include_frontmost_app=True, standby_quiet_minutes=30,
        capture_screens=True, screen_reader="local", screenshot_max_px=1280, skip_when_screen_locked=True,
    )),
    "memory_tidy": ("MemoryTidyConfig", dict(
        enabled=True, after_hour=3, idle_minutes=45, use_local_llm=True,
        protect_days=2, max_removal_fraction=0.25, keep_backups=14,
    )),
    "activity": ("ActivityConfig", dict(enabled=False, interval_minutes=5, keep_days=14, private_apps=[])),
    "updates": ("UpdatesConfig", dict(enabled=True)),
    "pomodoro": ("PomodoroConfig", dict(work_minutes=15, break_minutes=5)),
    "computer_use": ("ComputerUseConfig", dict(enabled=False, idle_minutes=5, timeout_s=15.0)),
}

_DATA_FILES = {
    "goals_path": "goals.md", "goals_done_path": "goals_done.md", "schedule_path": "schedule.json", "memory_path": "memory.md",
    "context_path": "context.md", "pronunciations_path": "pronunciations.json",
    "memory_review_path": "memory_review.md", "memory_backups_dir": "memory_backups",
    "state_path": "state.json", "hub_session_path": "hub_session.json", "screens_dir": "screens", "threads_path": "threads.json",
    "usage_path": "usage.json", "reply_schema_path": "reply_schema.json", "logs_dir": "logs", "activity_dir": "activity",
}


def _make_section(cls_name: str, defaults: dict[str, Any], ns: dict[str, Any] | None = None) -> type:
    fields = [
        (k, list[str], field(default_factory=list)) if isinstance(v, list) else (k, type(v), v)
        for k, v in defaults.items()
    ]
    return make_dataclass(cls_name, fields, namespace=ns)


_T3_NS = {
    "resolved_cli_path": property(lambda self: str(Path(os.environ.get("T3CODE_CLI_PATH") or self.cli_path).expanduser())),
    "resolved_project": property(
        lambda self: str(Path(self.project).expanduser()) if self.project.startswith("~") or "/" in self.project or self.project == "." else self.project
    ),
}

_SECTION_CLASSES: dict[str, type] = {}
for _sec, (_cls_name, _defaults) in _SCHEMA.items():
    _cls = _make_section(_cls_name, _defaults, _T3_NS if _sec == "t3" else None)
    _SECTION_CLASSES[_sec] = _cls
    globals()[_cls_name] = _cls

_IPPOKO_NS: dict[str, Any] = {
    "data_dir": property(lambda self: self.root_dir / "data"),
    "models_dir": property(lambda self: self.root_dir / "models"),
    "uses_local_hub": property(lambda self: str(self.routing.hub_backend or "local").strip().lower() != "cloud"),
    "effective_thread_title": property(
        lambda self: self.assistant.name.strip() if self.t3.thread_title == "Dopa" and self.assistant.name.strip() else (self.t3.thread_title or self.assistant.name or "Dopa")
    ),
    **{attr: property(lambda self, n=fname: self.data_dir / n) for attr, fname in _DATA_FILES.items()},
}

IppokoConfig: Any = make_dataclass(
    "IppokoConfig",
    [
        ("root_dir", Path, field(default_factory=_default_root)),
        ("config_file", Path | None, None),
        ("projects", dict[str, str], field(default_factory=dict)),
        *[(sec, cls, field(default_factory=cls)) for sec, cls in _SECTION_CLASSES.items()],
    ],
    namespace=_IPPOKO_NS,
)


def _sections(config: IppokoConfig) -> dict[str, Any]:
    return {sec: getattr(config, sec) for sec in _SECTION_CLASSES}


def ensure_macos() -> None:
    if sys.platform != "darwin":
        raise RuntimeError("Ippoko is macOS (OS X) only.")


def write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    ) as tmp:
        tmp.write(text)
    try:
        os.replace(tmp.name, path)
    except BaseException:
        Path(tmp.name).unlink(missing_ok=True)
        raise


def write_json_atomic(path: Path, data: Any) -> None:
    write_atomic(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def hide_name(config: IppokoConfig, text: str) -> str:
    """`text` with "{assistant_name}" where the assistant's name is. "Ippoko" stays: it is the app, whatever the assistant is called."""
    name = config.assistant.name.strip() or "Dopa"
    if name.lower() == "ippoko":
        return text
    # Not inside a word, path or hyphenated term like "L-dopa"
    return re.sub(rf"(?i)(?<![\w/~.-]){re.escape(name)}(?![\w/-])", "{assistant_name}", text)


def read_memory(config: IppokoConfig) -> str:
    """memory.md with the current name filled in. Read and write the file only through these two."""
    return config.memory_path.read_text(encoding="utf-8").replace("{assistant_name}", config.assistant.name.strip() or "Dopa")


def write_memory(config: IppokoConfig, text: str) -> None:
    write_atomic(config.memory_path, hide_name(config, text))


def read_json(path: Path, default: Any) -> Any:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default
    return value if isinstance(value, type(default)) else default


def stamp(now: datetime | None = None) -> str:
    return (now or datetime.now()).isoformat(timespec="seconds")


def parse_iso(value: str | None) -> datetime | None:
    try:
        return datetime.fromisoformat(value) if value else None
    except (TypeError, ValueError):
        return None


def parse_hhmm(value: str | None, default: time | None = None) -> time | None:
    m = re.fullmatch(r"\s*(\d{1,2}):(\d{2})\s*", str(value or ""))
    if not m or int(m.group(1)) > 23 or int(m.group(2)) > 59:
        return default
    return time(int(m.group(1)), int(m.group(2)))


def fmt_clock(t: time | datetime, *, meridiem: bool = True) -> str:
    return t.strftime("%I:%M %p" if meridiem else "%I:%M").lstrip("0")


def _toml_string_end(text: str, i: int) -> int:
    quote = text[i]
    if text.startswith(quote * 3, i):
        j = i + 3
        while j < len(text):
            if quote == '"' and text[j] == "\\":
                j += 2
            elif text.startswith(quote * 3, j):
                j += 3
                while j < len(text) and text[j] == quote:  # up to two quotes may end the content
                    j += 1
                return j
            else:
                j += 1
        return len(text)
    j = i + 1
    while j < len(text) and text[j] not in (quote, "\n"):
        j += 2 if quote == '"' and text[j] == "\\" else 1
    return min(j + 1, len(text))


def _toml_statements(text: str) -> list[tuple[int, int]]:
    """(start, end) of each top-level line: a table header, or a key with its whole value, multiline strings and arrays included."""
    spans, start, depth, i = [], 0, 0, 0
    while i < len(text):
        c = text[i]
        if c == "\n":
            if depth == 0:
                spans.append((start, i))
                start = i + 1
            i += 1
        elif c == "#":
            nl = text.find("\n", i)
            i = len(text) if nl < 0 else nl
        elif c in "\"'":
            i = _toml_string_end(text, i)
        else:
            depth = max(0, depth + (c in "[{") - (c in "]}"))
            i += 1
    if start < len(text):
        spans.append((start, len(text)))
    return spans


def _toml_key_pattern(name: str) -> str:
    esc = re.escape(name)
    return rf"(?:{esc}|\"{esc}\"|'{esc}')"


def _patch_toml_text(text: str, section: str, key: str, value: str | bool | int | float | list[str]) -> str:
    if isinstance(value, bool):
        literal = "true" if value else "false"
    elif isinstance(value, (int, float)):
        literal = repr(value)
    else:
        literal = json.dumps(value, ensure_ascii=False)  # a JSON string is also a TOML one, with newlines escaped
    line = f"{key} = {literal}"
    sec_pat, key_pat = _toml_key_pattern(section), _toml_key_pattern(key)
    header = re.compile(rf"[ \t]*\[[ \t]*{sec_pat}[ \t]*\][ \t\r]*(?:#[^\r\n]*)?\r?")
    assignment = re.compile(rf"[ \t]*{key_pat}[ \t]*=")
    dotted = re.compile(rf"[ \t]*{sec_pat}[ \t]*\.[ \t]*{key_pat}[ \t]*=")
    spans = _toml_statements(text)
    at = next((n for n, (s, e) in enumerate(spans) if header.fullmatch(text, s, e)), None)
    patched: str | None = None
    if at is not None:
        for s, e in spans[at + 1:]:
            if text[s:e].lstrip().startswith("["):
                break
            if assignment.match(text, s, e):
                patched = text[:s] + line + text[e:]
                break
    if patched is None:
        for s, e in spans:
            if text[s:e].lstrip().startswith("["):
                break
            if dotted.match(text, s, e):
                patched = text[:s] + f"{section}.{key} = {literal}" + text[e:]
                break
    if patched is None:
        if at is None:
            sep = "\n" if text.endswith("\n") or not text else "\n\n"
            patched = f"{text}{sep}[{section}]\n{line}\n"
        else:
            header_end = spans[at][1]
            patched = text[:header_end] + f"\n{line}" + text[header_end:]
    try:
        tomllib.loads(patched)
    except tomllib.TOMLDecodeError as exc:
        try:
            tomllib.loads(text)
        except tomllib.TOMLDecodeError:
            return patched
        raise ValueError(f"Updating {section}.{key} would produce invalid TOML") from exc
    return patched


def update_toml_value(config_path: Path, section: str, key: str, value: str | bool | int | float | list[str]) -> None:
    with _lock:
        text = config_path.read_text(encoding="utf-8") if config_path.exists() else ""
        write_atomic(config_path, _patch_toml_text(text, section, key, value))


def ensure_config_file(config: IppokoConfig) -> tuple[Path, bool]:
    """Ensure `config.toml` exists on disk, seeding it from `config.example.toml` on first run."""
    path = config.config_file or (config.root_dir / "config.toml")
    if path.exists():
        return path, False
    example = CODE_ROOT / "config.example.toml"
    content = example.read_text(encoding="utf-8") if example.exists() else ""
    write_atomic(path, content)
    config.config_file = path
    return path, True


def load_config(config_path: str | Path | None = None) -> IppokoConfig:
    root = _default_root()
    path = Path(config_path).expanduser().resolve() if config_path else root / "config.toml"
    cfg = IppokoConfig(root_dir=root, config_file=path)
    if path.exists():
        with path.open("rb") as f:
            raw = tomllib.load(f)
        for name, section in _sections(cfg).items():
            for key, value in (raw.get(name) or {}).items():
                if hasattr(section, key):
                    setattr(section, key, value)
        if isinstance(raw.get("projects"), dict):
            cfg.projects = {str(k).lower().strip(): str(v) for k, v in raw["projects"].items()}
    for directory in (cfg.data_dir, cfg.models_dir, cfg.logs_dir):
        directory.mkdir(parents=True, exist_ok=True)
    return cfg


Change = tuple[str, str, Any, Any]
SettingListener = Callable[[list[Change], str], None]
_lock = threading.RLock()


def on_setting_change(config: IppokoConfig, listener: SettingListener) -> None:
    config.__dict__.setdefault("_setting_listeners", []).append(listener)


def _notify(config: IppokoConfig, changes: list[Change], source: str) -> None:
    for section, key, old, new in changes:
        log.info("Setting %s.%s: %r -> %r (%s)", section, key, old, new, source or "unknown")
    for listener in list(config.__dict__.get("_setting_listeners", [])):
        try:
            listener(changes, source)
        except Exception as exc:
            log.warning("Setting listener failed: %s", exc)


_FileSig = tuple[int, int, int]


def _file_sig(config: IppokoConfig) -> _FileSig | None:
    try:
        if not config.config_file:
            return None
        st = config.config_file.stat()
        return (st.st_mtime_ns, st.st_ino, st.st_size)
    except OSError:
        return None


def _read_disk_state(path: Path) -> tuple[dict[tuple[str, str], Any], _FileSig] | None:
    try:
        with path.open("rb") as f:
            st = os.fstat(f.fileno())
            text = f.read().decode("utf-8")
        return _values_from_toml(text), (st.st_mtime_ns, st.st_ino, st.st_size)
    except Exception as exc:
        log.debug("Could not read config.toml: %s", exc)
        return None


def _remember_disk(
    config: IppokoConfig, *, snapshot: dict[tuple[str, str], Any] | None = None, sig: _FileSig | None = None
) -> None:
    if snapshot is not None and sig is not None:
        config.__dict__["_disk_snapshot"] = snapshot
        config.__dict__["_disk_sig"] = sig
        return
    if not config.config_file or not config.config_file.exists():
        return
    if state := _read_disk_state(config.config_file):
        config.__dict__["_disk_snapshot"], config.__dict__["_disk_sig"] = state


def _values_from_toml(text: str) -> dict[tuple[str, str], Any]:
    raw = tomllib.loads(text)
    cfg = IppokoConfig()
    for name, section in _sections(cfg).items():
        for key, value in (raw.get(name) or {}).items():
            if hasattr(section, key):
                setattr(section, key, value)
    return {
        (name, f.name): getattr(sec, f.name)
        for name, sec in _sections(cfg).items()
        for f in dataclasses.fields(sec)
    }


def _write_atomic_with_sig(path: Path, new_text: str, *, expected_text: str | None = None) -> _FileSig | None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    ) as tmp:
        tmp.write(new_text)
        tmp.flush()
        st = os.fstat(tmp.fileno())
    tmp_path = Path(tmp.name)
    try:
        if expected_text is not None:
            try:
                current_text = path.read_text(encoding="utf-8")
            except OSError:
                tmp_path.unlink(missing_ok=True)
                return None
            if current_text != expected_text:
                tmp_path.unlink(missing_ok=True)
                return None
        os.replace(tmp_path, path)
        return (st.st_mtime_ns, st.st_ino, st.st_size)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


_UNSET = object()


def set_settings(
    config: IppokoConfig,
    changes: Iterable[tuple[str, str, Any]],
    *,
    source: str = "",
    expected: dict[tuple[str, str], Any] | None = None,
) -> bool:
    applied: list[Change] = []
    with _lock:
        sections = _sections(config)
        pending = list(changes)
        for section, key, _value in pending:
            if not hasattr(sections[section], key):
                raise AttributeError(f"Unknown setting {section}.{key}")
        path = config.config_file if config.config_file and config.config_file.exists() else None
        raw_text: str | None = None
        if expected:
            for (section, key), want in expected.items():
                if getattr(sections[section], key) != want:
                    return False
            if path is not None:
                try:
                    raw_text = path.read_text(encoding="utf-8")
                    disk = _values_from_toml(raw_text)
                except Exception as exc:
                    log.debug("Could not read config.toml before guarded write: %s", exc)
                    return False
                for (section, key), want in expected.items():
                    if disk.get((section, key)) != want:
                        return False
        updates = [(s, k, getattr(sections[s], k), v) for s, k, v in pending if getattr(sections[s], k) != v]
        if not updates:
            return False
        written_sig: _FileSig | None = None
        written_snapshot: dict[tuple[str, str], Any] | None = None
        if path is not None:
            base_text = raw_text if raw_text is not None else path.read_text(encoding="utf-8")
            patched = base_text
            try:
                for section, key, _old, value in updates:
                    patched = _patch_toml_text(patched, section, key, value)
            except ValueError as exc:
                log.warning("Skipped updating config.toml (%s)", exc)
                if expected:
                    return False
                raise
            written_sig = _write_atomic_with_sig(path, patched, expected_text=raw_text if expected else None)
            if written_sig is None:
                return False
            try:
                written_snapshot = _values_from_toml(patched)
            except Exception as exc:
                log.debug("Could not snapshot patched config.toml: %s", exc)
        for section, key, old, value in updates:
            setattr(sections[section], key, value)
            applied.append((section, key, old, value))
        if applied:
            if written_snapshot is not None and written_sig is not None:
                _remember_disk(config, snapshot=written_snapshot, sig=written_sig)
            else:
                _remember_disk(config)
    if applied:
        _notify(config, applied, source)
    return bool(applied)


def set_setting(
    config: IppokoConfig, section: str, key: str, value: Any, *, source: str = "", expected: Any = _UNSET
) -> bool:
    guard = {(section, key): expected} if expected is not _UNSET else None
    return set_settings(config, [(section, key, value)], source=source, expected=guard)


def sync_from_disk(config: IppokoConfig, *, source: str = "config.toml edited") -> bool:
    applied: list[Change] = []
    with _lock:
        sig = _file_sig(config)
        if sig is None or not config.config_file:
            return False
        if "_disk_snapshot" not in config.__dict__:
            _remember_disk(config)
            return False
        if sig == config.__dict__.get("_disk_sig"):
            return False
        before = config.__dict__["_disk_snapshot"]
        state = _read_disk_state(config.config_file)
        if state is None:
            return False
        after, read_sig = state
        config.__dict__["_disk_snapshot"], config.__dict__["_disk_sig"] = after, read_sig
        sections = _sections(config)
        for (section, key), value in after.items():
            old = getattr(sections[section], key)
            if before.get((section, key)) != value and old != value:
                setattr(sections[section], key, value)
                applied.append((section, key, old, value))
    if applied:
        _notify(config, applied, source)
    return bool(applied)

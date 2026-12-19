"""Model-generated short purposes for installed macOS apps, cached on disk by bundle id."""

from __future__ import annotations

import json
import logging
import plistlib
import re
import threading
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TYPE_CHECKING

from ippoko.config import IppokoConfig, write_atomic
from ippoko.local_llm import CLASSIFIER_SLOT
from ippoko.mac.link import App

if TYPE_CHECKING:
    from ippoko.local_llm import LocalBrain

log = logging.getLogger("ippoko.mac.apps")

CATALOG_PROMPT = """For each installed macOS app below, give its primary purpose in 1 to 3 short words (for example: "VPN", "web browser", "music player", "code editor", "AI assistant", "terminal", "voice dictation", "screen recorder", "notes", "chat", "video editor").
- Do NOT repeat the app's own name as its purpose; return "" if the app name already states what it does (such as Terminal, Contacts, Calculator, Disk Utility).
- A "mic:" or "camera:" note is only a macOS permission string and may be a secondary feature, not the app's main purpose.
Reply with ONLY a JSON object mapping each exact bundle id to its short purpose, or "" if redundant or unknown."""

_BATCH_SIZE = 15
_MAX_PURPOSE_CHARS = 32
_MAX_HINT_CHARS = 140
_CACHE_FILE = "app_purposes.json"
_HINT_KEYS = (
    ("info", "CFBundleGetInfoString"),
    ("mic", "NSMicrophoneUsageDescription"),
    ("camera", "NSCameraUsageDescription"),
)
_DEFAULT_APP_FOLDERS = (Path("/Applications"), Path("/System/Applications"), Path.home() / "Applications")


def _clean_purpose(raw: object) -> str:
    if not isinstance(raw, str):
        return ""
    text = " ".join(raw.replace("\n", " ").split()).strip(" .,:;\"'()")
    return text[:_MAX_PURPOSE_CHARS].strip()


def _parse_json_map(reply: str) -> dict[str, str]:
    text = reply.strip()
    if fenced := re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL):
        text = fenced[1]
    elif (start := text.find("{")) >= 0 and (end := text.rfind("}")) > start:
        text = text[start : end + 1]
    try:
        parsed = json.loads(text)
    except ValueError:
        return {}
    if not isinstance(parsed, dict):
        return {}
    return {str(k): _clean_purpose(v) for k, v in parsed.items() if isinstance(k, str)}


def _read_bundle_hints(folders: tuple[Path, ...] = _DEFAULT_APP_FOLDERS) -> dict[str, str]:
    """Read lightweight Info.plist category and usage-description hints for installed .app bundles."""
    hints: dict[str, str] = {}

    def scan(folder: Path, *, deeper: bool) -> None:
        if not folder.is_dir():
            return
        try:
            entries = sorted(folder.iterdir())
        except OSError:
            return
        for entry in entries:
            if entry.name.startswith("."):
                continue
            if entry.suffix == ".app":
                plist_path = entry / "Contents" / "Info.plist"
                try:
                    info = plistlib.loads(plist_path.read_bytes())
                except Exception:
                    continue
                bundle = str(info.get("CFBundleIdentifier") or "").strip()
                if not bundle or bundle in hints:
                    continue
                parts: list[str] = []
                cat = str(info.get("LSApplicationCategoryType") or "").removeprefix("public.app-category.").replace("-", " ").strip()
                if cat:
                    parts.append(f"category: {cat}")
                for label, key in _HINT_KEYS:
                    val = " ".join(str(info.get(key) or "").split())
                    if val:
                        parts.append(f"{label}: {val}")
                        break
                if parts:
                    hints[bundle] = "; ".join(parts)[:_MAX_HINT_CHARS]
            elif deeper and entry.is_dir():
                scan(entry, deeper=False)

    for folder in folders:
        scan(folder, deeper=True)
    return hints


class AppCatalog:
    """Caches model-inferred short purposes for installed apps in `data/app_purposes.json`."""

    def __init__(
        self,
        config: IppokoConfig,
        brain: LocalBrain,
        *,
        hint_reader: Callable[[], dict[str, str]] = _read_bundle_hints,
    ) -> None:
        self._path = config.data_dir / _CACHE_FILE
        self._brain = brain
        self._hint_reader = hint_reader
        self._lock = threading.Lock()
        self._purposes: dict[str, str] = self._load()
        self._attempted: set[str] = set()
        self._running = False

    def _load(self) -> dict[str, str]:
        if not self._path.exists():
            return {}
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(raw, dict):
            return {}
        return {str(k): _clean_purpose(v) for k, v in raw.items() if isinstance(k, str)}

    def _save_locked(self) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            write_atomic(self._path, json.dumps(self._purposes, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
        except OSError as exc:
            log.debug("Could not save app purposes cache: %s", exc)

    def snapshot(self) -> dict[str, str]:
        """Non-empty cached purposes keyed by bundle id. Never blocks on model inference."""
        with self._lock:
            return {bundle: purpose for bundle, purpose in self._purposes.items() if purpose}

    def tag_missing(self, apps: Iterable[App], *, stop: Callable[[], bool] = lambda: False) -> int:
        """Tag any unseen installed apps in small batches using the local utility model. Returns how many were tagged."""
        unseen = self._unseen(apps)
        if not unseen or stop():
            return 0
        hints = self._hint_reader()
        added = 0
        for i in range(0, len(unseen), _BATCH_SIZE):
            if stop():
                break
            batch = unseen[i : i + _BATCH_SIZE]
            lines = [
                f"{app.bundle} | {app.name}" + (f" | {hint}" if (hint := hints.get(app.bundle)) else "")
                for app in batch
            ]
            reply = self._brain.chat(
                [{"role": "system", "content": CATALOG_PROMPT}, {"role": "user", "content": "\n".join(lines)}],
                max_tokens=320,
                temperature=0.0,
                cache_key=CATALOG_PROMPT,
                slot=CLASSIFIER_SLOT,
            )
            parsed = _parse_json_map(reply or "")
            with self._lock:
                for app in batch:
                    self._attempted.add(app.bundle)
                    if app.bundle in parsed:
                        self._purposes[app.bundle] = parsed[app.bundle]
                        added += 1
                if parsed:
                    self._save_locked()
            time.sleep(0.05)  # yield the utility model lock to any incoming voice turn
        if added:
            log.info("App catalog tagged %d installed app(s)", added)
        return added

    def refresh_async(self, apps: Iterable[App], *, stop: Callable[[], bool] = lambda: False) -> bool:
        """Start a single background pass to tag unseen apps once the utility model is ready."""
        if getattr(self._brain, "_util_model", None) is None:
            return False
        unseen = self._unseen(apps)
        if not unseen:
            return False
        with self._lock:
            if self._running:
                return False
            self._running = True

        def run() -> None:
            try:
                self.tag_missing(unseen, stop=stop)
            except Exception as exc:
                log.debug("Background app tagging stopped: %s", exc)
            finally:
                with self._lock:
                    self._running = False

        threading.Thread(target=run, name="mac-app-catalog", daemon=True).start()
        return True

    def _unseen(self, apps: Iterable[App]) -> list[App]:
        seen: set[str] = set()
        out: list[App] = []
        with self._lock:
            known = set(self._purposes) | self._attempted
        for app in apps:
            if not app.bundle or app.bundle in known or app.bundle in seen:
                continue
            seen.add(app.bundle)
            out.append(app)
        return out

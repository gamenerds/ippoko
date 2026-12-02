from __future__ import annotations

import logging
import re
import threading
from datetime import datetime
from datetime import time as dt_time
from typing import Any, Callable

from ippoko.audio import send_macos_notification
from ippoko.config import IppokoConfig
from ippoko.memory import IppokoState, MemoryStore
from ippoko.nudges import _in_window
from ippoko.registry import ThreadRegistry, TrackedThread
from ippoko.t3_client import T3CodeClient
from ippoko.tts import sanitize_for_speech
from ippoko.wake_schedule import daily_window, wake_window

log = logging.getLogger("ippoko.watcher")
_TERMINAL = ("completed", "failed", "cancelled", "interrupted")


def _is_sleep_hours(config: IppokoConfig, now: datetime, state: IppokoState | None = None) -> bool:
    start = dt_time(config.routing.sleep_start_hour, config.routing.sleep_start_minute)
    end = wake_window(config, state, now.date()).start if state is not None else daily_window(config).start
    return _in_window(now.time(), start, end)


def _summarize_reply_for_speech(text: str, max_chars: int = 220) -> str:
    out = ""
    for s in re.split(r"(?<=[.!?])\s+", sanitize_for_speech(text) or ""):
        if out and len(out) + len(s) + 1 > max_chars:
            break
        out = f"{out} {s}".strip() if out else s.strip()
        if len(out) >= 120:
            break
    return out[:max_chars].strip()


def _live_status(meta: dict[str, Any], worker: TrackedThread) -> tuple[str, str]:
    status = "waiting" if int(meta.get("pendingRequestCount") or 0) > 0 else str(meta.get("status") or worker.status)
    return status, str(meta.get("title") or worker.title)


class ThreadWatcher:
    def __init__(self, config: IppokoConfig, registry: ThreadRegistry, t3: T3CodeClient, *,
                 on_announce: Callable[[str, bool, str | None], None], is_busy: Callable[[], bool]) -> None:
        self.config, self.registry, self.t3 = config, registry, t3
        self._on_announce, self._is_busy = on_announce, is_busy
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if not (self._thread and self._thread.is_alive()):
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name="ippoko-watcher", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3.0)

    def _loop(self) -> None:
        poll_sec = max(5, int(self.config.routing.watcher_poll_seconds))
        if self._stop.wait(8.0):
            return
        while not self._stop.is_set():
            try:
                self.poll_once()
            except Exception as exc:
                log.debug("ThreadWatcher poll error: %s", exc)
            if self._stop.wait(poll_sec):
                break

    def poll_once(self, now: datetime | None = None) -> list[str]:
        now = now or datetime.now()
        announcements: list[str] = []
        active = self.registry.list_active_workers()
        if not active:
            return announcements
        try:
            state = MemoryStore(self.config).load_state()
        except Exception:
            state = None
        quiet_sleep = _is_sleep_hours(self.config, now, state)
        for worker in active:
            info = self.t3.show_thread(worker.thread_id, messages=2)
            if not info:
                continue
            status, title = _live_status(info.get("thread") or {}, worker)
            last = next((str(m["text"]) for m in reversed(info.get("messages") or []) if m.get("role") == "assistant" and m.get("text")), "")
            summary = _summarize_reply_for_speech(last) if last else worker.summary
            updates: dict[str, object] = {"status": status, "title": title, **({"summary": summary} if summary else {})}
            where, note = f"{title} in {worker.project_name}", ""
            if status == "waiting" and not worker.announced_waiting:
                updates["announced_waiting"] = True
                note = f"Build thread '{title}' ({worker.project_name}) is waiting for your input."
                msg, alert = f"Heads up—your build thread {where} is waiting for your input in T3 Code.", f"Ippoko — Input Needed ({title})"
            elif status in _TERMINAL and not worker.announced_terminal:
                updates["announced_terminal"] = True
                alert = f"Ippoko — {title} ({status})"
                if status == "completed":
                    note = f"Finished build '{title}' ({worker.project_name}): {summary or 'completed.'}"
                    msg = f"Your build thread {where} just finished. {summary}" if summary else f"Your build thread {where} just finished."
                else:
                    err = sanitize_for_speech(str(info.get("error") or status))[:140]
                    note = f"Build '{title}' ({worker.project_name}) stopped ({status}): {err}"
                    msg = f"Heads up—your build thread {title} stopped with status {status}. {err}"
            self.registry.update_thread(worker.thread_id, **updates)
            if not note:
                continue
            self.registry.append_context_note(note, now=now)
            if quiet_sleep:
                log.info("Queued overnight thread update silently: %s", note)
                continue
            announcements.append(msg)
            send_macos_notification(alert, msg)
            if not self._is_busy():
                self._on_announce(msg, False, "chime")
        return announcements

    def refresh_all_recent(self, limit: int = 8) -> list[TrackedThread]:
        refreshed: list[TrackedThread] = []
        for w in self.registry.list_threads(include_hub=False, limit=limit):
            info = self.t3.show_thread(w.thread_id, messages=1)
            if info and info.get("thread"):
                status, title = _live_status(info["thread"], w)
                w = self.registry.update_thread(w.thread_id, status=status, title=title) or w
            refreshed.append(w)
        return refreshed

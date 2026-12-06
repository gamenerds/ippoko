"""The daemon's INFO log as a stream of decision events for the app's Activity window."""

from __future__ import annotations

import logging
import re
import threading
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from ippoko.config import IppokoConfig

TraceEvent = dict[str, str]  # {"ts": "HH:MM:SS", "kind", "level": info|warning|error, "source": logger without "ippoko.", "text"}

_LOGGER_KINDS = {
    "ippoko.wake": "listen",
    "ippoko.smart_turn": "turn",
    "ippoko.router": "route", "ippoko.t3": "route",
    "ippoko.local_hub": "model", "ippoko.local_llm": "model",
    "ippoko.reply_stream": "reply",
    "ippoko.scheduler": "checkin", "ippoko.nudges": "checkin", "ippoko.promises": "checkin", "ippoko.screens": "checkin",
}
# ippoko.daemon logs every kind; the first matching message prefix wins
_DAEMON_PREFIXES = (
    ("Listening", "listen"), ("No reply in", "listen"), ("Barge-in", "listen"), ("Sent from the orb", "listen"),
    ("Speech started as the reply ended", "listen"), ("Wake word, but", "listen"), ("Session quiet for", "listen"),
    ("No response after check-in", "listen"), ("Reached max utterance", "listen"), ("Push-to-talk hit", "listen"),
    ("Switched to battery power", "listen"),
    ("User said", "turn"), ("Ignored", "turn"), ("Turn ended", "turn"), ("Kept", "turn"), ("Cancelled utterance", "turn"),
    ("Thinking cancelled", "turn"), ("Dropped our own echo", "turn"), ("Nudge reply", "turn"),
    ("User asked for standby", "turn"), ("User wrapped up", "turn"),
    ("Routed", "route"),
    ("Casual music comment", "reply"),
    ("Check-ins paused", "checkin"),
)
_LINE = re.compile(r"^\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d),\d+ \[(\w+)\] ([\w.]+): (.*)$")
_local = threading.local()


def kind_of(logger: str, text: str, assistant_name: str) -> str:
    if logger == "ippoko.daemon":
        if text.startswith(f"{assistant_name} ["):
            return "reply"
        return next((kind for prefix, kind in _DAEMON_PREFIXES if text.startswith(prefix)), "system")
    return _LOGGER_KINDS.get(logger, "system")


def _ignored(logger: str, text: str) -> bool:
    return logger == "ippoko.wake" and text.startswith("Standby heard ''")


def _level(levelno: int) -> str:
    return "error" if levelno >= logging.ERROR else "warning" if levelno >= logging.WARNING else "info"


class TraceLog(logging.Handler):
    """Keeps the latest events and passes each new one to `on_event`."""

    def __init__(self, config: IppokoConfig, on_event: Callable[[TraceEvent], Any] | None = None, maxlen: int = 1500) -> None:
        super().__init__(logging.INFO)
        self.config, self.on_event = config, on_event
        self.events: deque[TraceEvent] = deque(maxlen=maxlen)
        self._events_lock = threading.Lock()

    @property
    def assistant_name(self) -> str:
        return self.config.assistant.name.strip() or "Dopa"

    def _event(self, ts: str, levelno: int, logger: str, text: str) -> TraceEvent:
        return {"ts": ts, "kind": kind_of(logger, text, self.assistant_name), "level": _level(levelno),
                "source": logger.removeprefix("ippoko."), "text": text}

    def history(self) -> list[TraceEvent]:
        with self._events_lock:
            return list(self.events)

    def send_history(self, send: Callable[[list[TraceEvent]], Any]) -> None:
        """Send history under the same lock as live delivery so history and live events cannot cross."""
        with self._events_lock:
            send(list(self.events))

    def emit(self, record: logging.LogRecord) -> None:
        if getattr(_local, "busy", False):
            return  # a log line written while passing an event on
        _local.busy = True
        try:
            text = record.getMessage()
            if _ignored(record.name, text):
                return
            ev = self._event(datetime.fromtimestamp(record.created).strftime("%H:%M:%S"), record.levelno, record.name, text)
            with self._events_lock:
                self.events.append(ev)
                if self.on_event is not None:
                    self.on_event(ev)
        except Exception:  # logging must never break the code that logs
            pass
        finally:
            _local.busy = False

    def seed(self, path: Path, lines: int = 400) -> None:
        """Start from the tail of the log file, so the window shows what happened before this run too."""
        try:
            with path.open("rb") as f:
                f.seek(max(0, f.seek(0, 2) - lines * 400))
                tail = f.read().decode("utf-8", errors="replace").splitlines()[-lines:]
        except OSError:
            return
        name, events, keep = self.assistant_name, [], False
        for line in tail:
            line = line.replace("{assistant_name}", name)
            if m := _LINE.match(line):
                ts, level, logger, text = m.groups()
                if keep := logger.startswith("ippoko") and level != "DEBUG" and not _ignored(logger, text):
                    events.append(self._event(ts, logging.getLevelNamesMapping().get(level, logging.INFO), logger, text))
            elif keep:
                events[-1]["text"] += "\n" + line
        with self._events_lock:
            events += self.events
            self.events.clear()
            self.events.extend(events)

from __future__ import annotations

import functools
import re
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timedelta
from typing import Any, TypeVar

from ippoko.config import IppokoConfig, parse_iso, read_json, stamp, write_atomic, write_json_atomic

T = TypeVar("T")
_LOCK = threading.RLock()


def _locked(method: Callable[..., T]) -> Callable[..., T]:
    @functools.wraps(method)
    def run(*args: Any, **kwargs: Any) -> T:
        with _LOCK:
            return method(*args, **kwargs)

    return run

_ACTIVE = ("running", "starting", "queued", "preparing")
_RECENT_ALIASES = ("last", "latest", "recent", "that", "build", "last build", "that thread", "build thread")
_STOPWORDS = frozenset("the a an in on to for of at by with my this that it is are and or".split())
_USAGE_COUNTERS = {
    "local": ("local_turns", "total_local_turns"), "low": ("low_turns", "total_low_turns"),
    "high": ("high_turns", "total_high_turns"), "local_pester": ("local_pesters",), "compaction": ("hub_compactions",),
}


@dataclass
class TrackedThread:
    thread_id: str
    title: str
    role: str = "hub"
    project_name: str = "No project"
    project_path: str = ""
    thought_level: str = "low"
    status: str = "idle"
    created_at: str = ""
    created_date: str = ""
    last_used_at: str = ""
    turn_count: int = 0
    summary: str = ""
    link: str = ""
    announced_terminal: bool = False
    announced_waiting: bool = False


@dataclass
class RegistryData:
    hub_thread_id: str | None = None
    focus_thread_id: str | None = None
    focus_updated_at: str | None = None
    threads: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class UsageStats:
    date: str = ""
    local_turns: int = 0
    low_turns: int = 0
    high_turns: int = 0
    local_pesters: int = 0
    hub_compactions: int = 0
    total_local_turns: int = 0
    total_low_turns: int = 0
    total_high_turns: int = 0


def _known(cls: type, raw: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in raw.items() if k in {f.name for f in fields(cls)}}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


class ThreadRegistry:
    def __init__(self, config: IppokoConfig) -> None:
        self.config = config
        config.data_dir.mkdir(parents=True, exist_ok=True)
        if not config.context_path.exists():
            config.context_path.write_text("# Ippoko Rolling Context\n\n> Compact rolling summary of recent sessions, open loops, "
                                           "and background agent outcomes.\n", encoding="utf-8")

    def _load_data(self) -> RegistryData:
        raw = read_json(self.config.threads_path, {})
        threads = raw.get("threads")
        return RegistryData(**{**_known(RegistryData, raw), "threads": threads if isinstance(threads, dict) else {}})

    def _save_data(self, data: RegistryData) -> None:
        write_json_atomic(self.config.threads_path, asdict(data))

    @staticmethod
    def _dict_to_thread(raw: dict[str, Any]) -> TrackedThread:
        return TrackedThread(**_known(TrackedThread, raw))

    @_locked
    def register_thread(self, thread: TrackedThread, *, set_hub: bool = False, set_focus: bool = False) -> None:
        now_iso = stamp()
        thread.created_at = thread.created_at or now_iso
        thread.created_date = thread.created_date or datetime.now().date().isoformat()
        thread.last_used_at = thread.last_used_at or now_iso
        data = self._load_data()
        data.threads[thread.thread_id] = asdict(thread)
        if set_hub:
            data.hub_thread_id = thread.thread_id
        if set_focus:
            data.focus_thread_id, data.focus_updated_at = thread.thread_id, now_iso
        self._save_data(data)

    def get_thread(self, thread_id: str) -> TrackedThread | None:
        raw = self._load_data().threads.get(thread_id)
        return self._dict_to_thread(raw) if raw else None

    @_locked
    def update_thread(self, thread_id: str, **updates: Any) -> TrackedThread | None:
        data = self._load_data()
        raw = data.threads.get(thread_id)
        if not raw:
            return None
        raw.update(_known(TrackedThread, updates))
        self._save_data(data)
        return self._dict_to_thread(raw)

    @_locked
    def increment_turn(self, thread_id: str, *, summary: str | None = None, status: str | None = None) -> TrackedThread | None:
        t = self.get_thread(thread_id)
        if not t:
            return None
        updates: dict[str, Any] = {"turn_count": t.turn_count + 1, "last_used_at": stamp()}
        if summary is not None:
            updates["summary"] = summary[:240]
        if status is not None:
            updates["status"] = status
        return self.update_thread(thread_id, **updates)

    def get_hub_thread(self) -> TrackedThread | None:
        hub_id = self._load_data().hub_thread_id
        return self.get_thread(hub_id) if hub_id else None

    @_locked
    def clear_hub_thread(self) -> None:
        data = self._load_data()
        data.hub_thread_id = None
        self._save_data(data)

    def list_threads(self, *, include_hub: bool = True, limit: int = 30) -> list[TrackedThread]:
        items = [self._dict_to_thread(v) for v in self._load_data().threads.values()]
        items = [t for t in items if include_hub or t.role != "hub"]
        items.sort(key=lambda t: t.last_used_at or t.created_at, reverse=True)
        return items[:limit]

    def list_active_workers(self) -> list[TrackedThread]:
        return [t for t in self.list_threads(include_hub=False, limit=50) if t.status in (*_ACTIVE, "waiting")]

    def most_recent_worker(self) -> TrackedThread | None:
        return next(iter(self.list_threads(include_hub=False, limit=1)), None)

    def _clear_focus(self, data: RegistryData) -> None:
        data.focus_thread_id = data.focus_updated_at = None
        self._save_data(data)

    @_locked
    def get_focus(self, now: datetime | None = None, *, persist: bool = True) -> TrackedThread | None:
        data = self._load_data()
        if not data.focus_thread_id or data.focus_thread_id == data.hub_thread_id:
            return None
        auto_min = self.config.routing.focus_auto_return_minutes
        updated = parse_iso(data.focus_updated_at)
        if auto_min > 0 and updated and (now or datetime.now()) - updated >= timedelta(minutes=auto_min):
            if persist:
                self._clear_focus(data)
            return None
        return self.get_thread(data.focus_thread_id)

    @_locked
    def set_focus(self, thread_id: str | None, now: datetime | None = None) -> TrackedThread | None:
        data = self._load_data()
        if thread_id in (None, "hub", data.hub_thread_id):
            self._clear_focus(data)
            return None
        if thread_id not in data.threads:
            return None
        data.focus_thread_id, data.focus_updated_at = thread_id, stamp(now)
        self._save_data(data)
        return self._dict_to_thread(data.threads[thread_id])

    @_locked
    def touch_focus(self, now: datetime | None = None) -> None:
        data = self._load_data()
        if data.focus_thread_id:
            data.focus_updated_at = stamp(now)
            self._save_data(data)

    def find_thread_by_query(self, query: str) -> TrackedThread | None:
        q = _norm(query)
        if q in _RECENT_ALIASES:
            return self.most_recent_worker()
        q_words = set(q.split()) - _STOPWORDS
        if not q_words:
            return None
        threads = self.list_threads(include_hub=False, limit=40)
        for t in threads:
            if t.thread_id.lower().startswith(q):
                return t
        for t in threads:
            proj = _norm(t.project_name)
            if proj and (q in proj or proj in q):
                return t
        need, best = len(q_words) // 2 + 1, (0, None)
        for t in threads:
            title = _norm(t.title)
            if q in title:
                return t
            overlap = len(q_words & (set(title.split()) - _STOPWORDS))
            if overlap >= need and overlap > best[0]:
                best = (overlap, t)
        return best[1]

    def read_rolling_context(self) -> str:
        try:
            return self.config.context_path.read_text(encoding="utf-8").strip()
        except Exception:
            return ""

    @_locked
    def append_context_note(self, note: str, now: datetime | None = None) -> None:
        lines = [ln for ln in self.read_rolling_context().splitlines() if ln.strip()]
        header = [ln for ln in lines if not ln.startswith("- [")][:3]
        bullets = [ln for ln in lines if ln.startswith("- [")][-23:]
        bullets.append(f"- [{(now or datetime.now()).strftime('%Y-%m-%d %H:%M')}] {note.strip()}")
        write_atomic(self.config.context_path, "\n".join(header) + "\n\n" + "\n".join(bullets) + "\n")

    def format_threads_brief(self, limit: int = 5) -> str:
        workers = self.list_threads(include_hub=False, limit=limit)
        if not workers:
            return "(No active or recent worker threads.)"
        focus = self.get_focus()
        return "\n".join(
            f"- {t.title} ({t.project_name}, {t.thought_level}, {t.status})"
            f"{' [FOCUSED]' if focus and focus.thread_id == t.thread_id else ''} [{t.thread_id}]"
            f"{f' — {t.summary}' if t.summary else ''}"
            for t in workers
        )

    def format_spoken_status(self, *, persist: bool = True, now: datetime | None = None) -> str:
        workers = self.list_threads(include_hub=False, limit=6)
        running = [t for t in workers if t.status in _ACTIVE]
        waiting = [t for t in workers if t.status == "waiting"]
        done = [t for t in workers if t.status == "completed"]
        focus = self.get_focus(now=now, persist=persist)
        parts: list[str] = []
        if running:
            parts.append(f"You've got {len(running)} running right now: {', '.join(f'{t.title} in {t.project_name}' for t in running[:3])}.")
        if waiting:
            parts.append(f"{len(waiting)} waiting for your input in T3 Code: {', '.join(t.title for t in waiting[:2])}.")
        if not running and not waiting:
            parts.append(f"Nothing's actively running right now. Your latest finished build was {done[0].title} in {done[0].project_name}."
                         if done else "No build threads are running right now. It's just me on the voice hub.")
        if focus:
            parts.append(f"Your voice is currently focused on {focus.title}.")
        return " ".join(parts)

    def load_usage(self, now: datetime | None = None) -> UsageStats:
        today = (now or datetime.now()).date().isoformat()
        stats = UsageStats(**_known(UsageStats, read_json(self.config.usage_path, {})))
        if stats.date != today:
            totals = {k: v for k, v in asdict(stats).items() if k.startswith("total_")}
            stats = UsageStats(date=today, **totals)
        return stats

    @_locked
    def record_usage(self, kind: str, now: datetime | None = None) -> UsageStats:
        stats = self.load_usage(now)
        for name in _USAGE_COUNTERS.get(kind, ()):
            setattr(stats, name, getattr(stats, name) + 1)
        write_json_atomic(self.config.usage_path, asdict(stats))
        return stats

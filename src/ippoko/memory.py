from __future__ import annotations

import contextlib
import re
import threading
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Iterator

from ippoko.config import IppokoConfig, parse_iso, read_json, read_memory, stamp, write_json_atomic
from ippoko.memory_tidy import read_review_items

_STATE_LOCK = threading.RLock()
OFF_WORK_HOURS_NOTE = (
    "\n[Off hours: relax and stay completely in the moment with whatever they're doing or talking about. "
    "Never break character, check the clock, or bring up work, goals, or stopping unless they ask.]"
)


@dataclass
class IppokoState:
    thread_id: str | None = None
    thread_created_date: str | None = None
    awake_confirmed_date: str | None = None
    wake_pester_date: str | None = None
    wake_pester_count: int = 0
    last_wake_pester_at: str | None = None
    wake_volume_step: int = -1
    wake_saved_volume: int | None = None
    wake_set_volume: int | None = None
    snoozed_until: str | None = None
    last_user_interaction_at: str | None = None
    last_idle_checkin_at: str | None = None
    notified_schedule_keys: list[str] = field(default_factory=list)
    nudge_date: str | None = None
    nudge_count: int = 0
    last_nudge_at: str | None = None
    last_nudge_text: str = ""
    nudge_awaiting_reply: bool = False
    goals_archived_date: str | None = None
    goals_review_date: str | None = None
    nudge_unanswered_streak: int = 0
    nudge_no_progress_streak: int = 0
    nudge_snoozed_until: str | None = None
    last_progress_at: str | None = None
    last_checkin_activity: str = ""
    last_work_seen_at: str | None = None
    progress_done_count: int | None = None
    standby_quiet_until: str | None = None
    wake_override_date: str | None = None
    wake_override_time: str | None = None
    memory_tidy_date: str | None = None

    def pesters_on(self, today: str) -> tuple[int, datetime | None]:
        if self.wake_pester_date != today:
            return 0, None
        return self.wake_pester_count, parse_iso(self.last_wake_pester_at)


SNOOZE_PATTERN = re.compile(
    r"\b(?:snooze|give\s+me|wait|sleep)?\s*(?:for\s+)?(\d{1,2})\s*(?:more\s+)?min(?:ute)?s?\b",
    re.IGNORECASE,
)
_SNOOZE_CONTEXT = ("not up", "snooze", "more min", "give me")
# "give me 5 minutes to explain this bug" asks for time to do something, not for more sleep
_MINUTES_TO_DO_RE = re.compile(r"\bmin(?:ute)?s?\s+to\s+(?!(?:sleep|wake|rest|snooze|get\s+up)\b)\w", re.IGNORECASE)

_DEFAULT_GOALS = (
    "# My Goals\n\n## Long-Term / North Star\n-\n\n"
    "## Why It Matters\n- (Why these goals matter to you, in your own words.)\n\n"
    "## This Week\n-\n\n## Today's Top Priorities\n-\n"
)
_DEFAULT_MEMORY = "# Ippoko Memory & Working Style\n\n- Talk like a sharp, warm friend who understands ADHD.\n"


def _read_text(path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except Exception:
        return ""


class MemoryStore:
    def __init__(self, config: IppokoConfig) -> None:
        self.config = config
        config.data_dir.mkdir(parents=True, exist_ok=True)
        for path, text in ((config.goals_path, _DEFAULT_GOALS), (config.memory_path, _DEFAULT_MEMORY)):
            if not path.exists():
                path.write_text(text, encoding="utf-8")
        if not config.schedule_path.exists():
            write_json_atomic(config.schedule_path, {"date": date.today().isoformat(), "blocks": []})

    def load_state(self) -> IppokoState:
        raw = read_json(self.config.state_path, {})
        return IppokoState(**{k: v for k, v in raw.items() if k in IppokoState.__dataclass_fields__})

    def save_state(self, state: IppokoState) -> None:
        with _STATE_LOCK:
            write_json_atomic(self.config.state_path, asdict(state))

    @contextlib.contextmanager
    def edit_state(self) -> Iterator[IppokoState]:
        with _STATE_LOCK:
            state = self.load_state()
            yield state
            self.save_state(state)

    def mark_user_interaction(self, now: datetime | None = None) -> IppokoState:
        with self.edit_state() as state:
            state.last_user_interaction_at = stamp(now)
        return state

    def confirm_awake(self, now: datetime | None = None) -> IppokoState:
        now = now or datetime.now()
        with self.edit_state() as state:
            state.awake_confirmed_date = now.date().isoformat()
            state.snoozed_until = None
            state.last_user_interaction_at = stamp(now)
        return state

    def clear_saved_wake_volume(self) -> None:
        """The user chose a volume: the wake alarm must not put the old one back."""
        state = self.load_state()
        if state.wake_saved_volume is None and state.wake_set_volume is None:
            return
        with self.edit_state() as state:
            state.wake_saved_volume = state.wake_set_volume = None

    def reset_wake_today(self) -> IppokoState:
        with self.edit_state() as state:
            state.awake_confirmed_date = state.last_wake_pester_at = state.snoozed_until = None
            state.wake_pester_count = 0
            state.wake_volume_step = -1
        return state

    def is_awake_confirmed(self, now: datetime | None = None) -> bool:
        return self.load_state().awake_confirmed_date == (now or datetime.now()).date().isoformat()

    def unconfirm_awake(self, now: datetime | None = None) -> bool:
        with self.edit_state() as state:
            was_set = state.awake_confirmed_date == (now or datetime.now()).date().isoformat()
            if was_set:
                state.awake_confirmed_date = None
        return was_set

    def detect_snooze_intent(self, transcript: str, now: datetime | None = None, *, persist: bool = True) -> str | None:
        """`snoozed:<minutes>` when the user asks the wake-up alarm for more time; with `persist`, the snooze is saved."""
        now = now or datetime.now()
        text = transcript.strip()
        m = SNOOZE_PATTERN.search(text)
        if not m or _MINUTES_TO_DO_RE.search(text):
            return None
        # Once they are up, only an explicit "snooze" counts: "give me 5 more minutes" is then about something else
        context = ("snooze",) if self.is_awake_confirmed(now) else _SNOOZE_CONTEXT
        if not any(k in text.lower() for k in context):
            return None
        mins = int(m.group(1))
        if persist:
            with self.edit_state() as state:
                state.snoozed_until = stamp(now + timedelta(minutes=max(1, min(90, mins))))
        return f"snoozed:{mins}"

    def read_goals(self) -> str:
        return _read_text(self.config.goals_path)

    def read_schedule(self) -> dict[str, Any]:
        data = read_json(self.config.schedule_path, {})
        data.setdefault("date", "")
        data.setdefault("blocks", [])
        return data

    def build_context_header(self, now: datetime | None = None, *, include_full_files: bool = False) -> str:
        from ippoko.nudges import is_work_time

        now = now or datetime.now()
        state = self.load_state()
        awake = "yes" if state.awake_confirmed_date == now.date().isoformat() else "no"
        off_hours = not is_work_time(self.config, now)
        pesters, _ = state.pesters_on(now.date().isoformat())
        pester_note = f" | Wake pesters today: {pesters}" if awake == "no" and pesters > 0 else ""
        name = self.config.assistant.name.strip() or "Dopa"
        header = (
            f"[{name} | Local time: {now.strftime('%a %Y-%m-%d %I:%M %p')} "
            f"| Awake confirmed today: {awake}{pester_note}{' | Off hours' if off_hours else ''}]"
            f"{OFF_WORK_HOURS_NOTE if off_hours else ''}"
        )
        if not include_full_files:
            return header
        cfg = self.config
        sched = self.read_schedule()
        blocks = sched.get("blocks") or []
        sched_lines = [f"Schedule ({sched.get('date') or 'unspecified date'}):"] + [
            f"- {b.get('time', '??:??')}{f' ({d}m)' if (d := b.get('duration_min')) else ''} "
            f"[{b.get('status', 'pending')}] {b.get('title', 'Untitled')}"
            for b in blocks
        ]
        sched_text = "\n".join(sched_lines) if blocks else "(No schedule blocks set yet.)"
        memory = read_memory(cfg).strip() if cfg.memory_path.exists() else ""
        review = read_review_items(cfg)
        review_block = (
            f"\n\n### Memory review queue ({cfg.memory_review_path}, {len(review)} open)\n"
            + "\n".join(f"- {item}" for item in review[:3])
            if review
            else ""
        )
        return (
            f"{header}\n\n"
            f"### Current goals.md ({cfg.goals_path})\n{self.read_goals()}\n\n"
            f"### Current schedule.json ({cfg.schedule_path})\n{sched_text}\n\n"
            f"### Current memory.md ({cfg.memory_path})\n{memory}"
            f"{review_block}"
        )

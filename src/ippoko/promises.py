from __future__ import annotations

import logging
import re
from datetime import datetime, time, timedelta

from ippoko.config import IppokoConfig, fmt_clock, parse_hhmm, parse_iso
from ippoko.memory import IppokoState, MemoryStore
from ippoko.nudges import extend_until, is_work_time, next_work_time, should_nudge
from ippoko.wake_schedule import LATEST, _spoken_numbers, _time_was_said, ask_local, first_line, wake_pending, wake_window

log = logging.getLogger("ippoko.promises")

MAX_HOLD = timedelta(hours=16)


def _next_occurrence(t: time, now: datetime) -> datetime:
    at = now.replace(hour=t.hour, minute=t.minute, second=0, microsecond=0)
    return at if at > now else at + timedelta(days=1)


def resolve_hold_time(value: str | None, now: datetime, *, ambiguous_meridiem: bool = False) -> datetime | None:
    t = parse_hhmm(value)
    if t is None:
        return None
    at = _next_occurrence(t, now)
    if ambiguous_meridiem and 1 <= t.hour <= 12:
        at = min(at, _next_occurrence(time((t.hour + 12) % 24, t.minute), now))
    return at if at - now <= MAX_HOLD else None


HOLD_PROMISE_PROMPT = """You read one thing a voice assistant just said to its user. The assistant runs an automatic morning wake-up alarm and daytime check-ins, and those must keep any promise it makes. Judge whether it promised to leave the user alone (no alarm, no waking them, no nagging, no check-ins) until a time or for some amount of time, or promised to come back to them at a time. Judge the meaning, not particular words.

Reply with exactly one line:
hold=HH:MM   until that clock time (24-hour; the current time is given, use the next time that fits)
hold=+N      for N minutes from now
none         no such promise with a time or amount, or the time is about something else (a meeting, an event, a reminder for a task, what time it is now)

Examples (current time 06:39):
You've got till seven, and then I'm coming for you! -> hold=07:00
Okay, I'll leave you alone for ten more minutes. -> hold=+10
Rest up, I'll check back at quarter past seven. -> hold=07:15
Fine, I'll give you half an hour, then you're getting up. -> hold=+30
I've snoozed it until seven for real now, so enjoy your break. -> hold=07:00
I'll be quiet for an hour. -> hold=+60
It's only six thirty-six, so rest a bit, but I'll come back to bug you. -> none
Your standup is at nine, want me to remind you at eight thirty? -> none
Good morning! Feet on the floor and tell me you're up. -> none
Nice, take a five minute break and then back to the essay. -> none"""

_HOLD_ANSWER_RE = re.compile(r"^\W*hold\s*=\s*(?:(?P<h>\d{1,2})\s*:\s*(?P<m>\d{2})|\+\s*(?P<mins>\d{1,3}))\b")
_AM_PM_RE = re.compile(r"\b(?:a\.?\s?m\b\.?|p\.?\s?m\b\.?|morning|afternoon|evening|tonight|noon|midnight)", re.IGNORECASE)
_HOUR_PHRASES = {30: r"\bhalf (?:an )?hour\b", 60: r"\b(?:an|one) hour\b", 120: r"\bcouple(?: of)? hours\b"}


def _minutes_were_said(minutes: int, text: str) -> bool:
    said, low = _spoken_numbers(text), text.lower()
    return (
        minutes in said
        or (minutes % 60 == 0 and minutes // 60 in said and "hour" in low)
        or bool(minutes in _HOUR_PHRASES and re.search(_HOUR_PHRASES[minutes], low))
    )


def interpret_hold_answer(answer: str, spoken: str, now: datetime) -> datetime | None:
    m = _HOLD_ANSWER_RE.match(first_line(answer))
    if not m:
        return None
    if m.group("mins"):
        minutes = int(m.group("mins"))
        ok = 1 <= minutes <= MAX_HOLD.total_seconds() // 60 and _minutes_were_said(minutes, spoken)
        return now + timedelta(minutes=minutes) if ok else None
    h, mi = int(m.group("h")), int(m.group("m"))
    if h > 23 or mi > 59 or not _time_was_said(time(h, mi), spoken):
        return None
    return resolve_hold_time(f"{h:02d}:{mi:02d}", now, ambiguous_meridiem=not _AM_PM_RE.search(spoken))


def hold_proactive(config: IppokoConfig, memory: MemoryStore, until: datetime, *, now: datetime | None = None) -> str:
    now = now or datetime.now()
    if until <= now or until - now > MAX_HOLD:
        return ""
    note = f"Holding the wake-up alarm and check-ins until {fmt_clock(until)}"
    with memory.edit_state() as state:
        extend_until(state, "snoozed_until", until)
        extend_until(state, "nudge_snoozed_until", until)
        state.nudge_awaiting_reply = False
        if wake_pending(config, state, until) and wake_window(config, state, until.date()).end <= until.time() <= LATEST:
            state.wake_override_date, state.wake_override_time = until.date().isoformat(), until.strftime("%H:%M")
            note += " (this morning's wake window now starts then)"
    log.info("%s.", note)
    return note


def honor_reply_promises(
    config: IppokoConfig, memory: MemoryStore, *, spoken: str, quiet_until: str = "", brain=None, now: datetime | None = None
) -> datetime | None:
    now = now or datetime.now()
    until = resolve_hold_time(quiet_until, now) if quiet_until else None
    if until is None and quiet_until:
        log.warning("Hub sent an unusable quiet_until %r; checking the spoken reply instead.", quiet_until)
    if until is None and config.local_llm.enabled and spoken.strip():
        answer = ask_local(brain, HOLD_PROMISE_PROMPT, f"Current time {now:%H:%M}. Assistant said: {spoken.strip()}")
        until = interpret_hold_answer(answer, spoken, now)
        if until is not None:
            log.info("Hub promised a break out loud without quiet_until; caught it locally (until %s).", fmt_clock(until))
    if until is None:
        return None
    hold_proactive(config, memory, until, now=now)
    return until


def _checkins_off_note(config: IppokoConfig, state: IppokoState, now: datetime) -> str:
    if not (config.nudges.enabled and config.checkin.enabled) or is_work_time(config, now):
        return ""
    holds = (parse_iso(ts) for ts in (state.snoozed_until, state.nudge_snoozed_until, state.standby_quiet_until))
    resume = next_work_time(config, max([now, *(h for h in holds if h)]))
    start, end = parse_hhmm(config.nudges.work_start, time(9, 0)), parse_hhmm(config.nudges.work_end, time(20, 0))
    note = f"automatic check-ins are off right now because they only run {fmt_clock(start)} to {fmt_clock(end)}"
    if config.nudges.quiet_hours:
        note += f", except quiet hours {', '.join(map(str, config.nudges.quiet_hours))}"
    if resume is None:
        return note
    days = (resume.date() - now.date()).days
    day = {0: "today", 1: "tomorrow"}.get(days, f"{resume:%A}")
    return f"{note}; they resume {day} at {fmt_clock(resume)}"


_ASKS_ABOUT_SCHEDULE_RE = re.compile(
    r"\b(?:check(?:ed|ing)?[- ]?ins?|nudge[sd]?|nag(?:ging)?|pester(?:ing)?|alarm|wake(?:\s+me)?\s+up|remind(?:er)?s?|"
    r"quiet\s+hours?|work\s+hours?|schedule)\b",
    re.IGNORECASE,
)


def asks_about_schedule(text: str) -> bool:
    return _ASKS_ABOUT_SCHEDULE_RE.search(text) is not None


def describe_proactive_schedule(
    config: IppokoConfig, state: IppokoState, now: datetime, *, include_off_hours: bool = True
) -> str:
    part = ""
    today = now.date()
    if wake_pending(config, state, now):
        window = wake_window(config, state, today)
        start, end = datetime.combine(today, window.start), datetime.combine(today, window.end)
        held = parse_iso(state.snoozed_until)
        interval = max(1, config.morning_pester.interval_minutes)
        count, last = state.pesters_on(today.isoformat())
        if now < start:
            part = f"morning wake-up alarm starts at {fmt_clock(start)}"
        elif now <= end and held is not None and held > now:
            part = f"morning wake-up alarm is held until {fmt_clock(held)}, then resumes every {interval} min"
        elif now <= end:
            nxt = max(now, last + timedelta(minutes=interval)) if last else now
            part = (
                f"morning wake-up alarm fires again around {fmt_clock(nxt)} (attempt {count + 1}, louder each time) "
                "until the user says they're up"
            )
    elif config.nudges.enabled and config.checkin.enabled:
        due = should_nudge(config, state, now).due_at
        if due is not None and now < due <= now + timedelta(hours=3):
            part = f"next automatic check-in around {fmt_clock(due)}"
    off_note = _checkins_off_note(config, state, now) if include_off_hours else ""
    part = "; ".join(p for p in (part, off_note) if p)
    if not part:
        return ""
    return f"[Daemon schedule (runs on its own): {part}. If you promise a break or a time, set `quiet_until` so it holds until then.]"

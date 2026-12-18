from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

from ippoko.config import IppokoConfig, parse_hhmm, set_setting, set_settings
from ippoko.memory import IppokoState, MemoryStore

__all__ = ["parse_hhmm"]

EARLIEST = time(3, 0)
LATEST = time(14, 0)
DEFAULT_WINDOW = timedelta(hours=5)


@dataclass(frozen=True)
class WakeWindow:
    start: time
    end: time
    one_off: bool


def _window_length(start: time, end: time) -> timedelta:
    length = datetime.combine(date.min, end) - datetime.combine(date.min, start)
    return length if timedelta(minutes=30) <= length <= timedelta(hours=12) else DEFAULT_WINDOW


def _end_for(new_start: time, old_start: time, old_end: time) -> time:
    day = date(2000, 1, 1)
    end = datetime.combine(day, new_start) + _window_length(old_start, old_end)
    return end.time() if end.date() == day else time(23, 59)


def daily_window(config: IppokoConfig) -> WakeWindow:
    mp = config.morning_pester
    return WakeWindow(time(mp.start_hour, mp.start_minute), time(mp.end_hour, mp.end_minute), False)


def wake_window(config: IppokoConfig, state: IppokoState, day: date) -> WakeWindow:
    usual = daily_window(config)
    once = parse_hhmm(state.wake_override_time) if state.wake_override_date == day.isoformat() else None
    return usual if once is None else WakeWindow(once, _end_for(once, usual.start, usual.end), True)


def wake_active(config: IppokoConfig, state: IppokoState, day: date) -> bool:
    return config.morning_pester.enabled or wake_window(config, state, day).one_off


def wake_pending(config: IppokoConfig, state: IppokoState, at: datetime) -> bool:
    return wake_active(config, state, at.date()) and state.awake_confirmed_date != at.date().isoformat()


def in_wake_window(config: IppokoConfig, state: IppokoState, at: datetime) -> bool:
    """The alarm is still waiting for them to get up, and it is the time of day it rings."""
    window = wake_window(config, state, at.date())
    return wake_pending(config, state, at) and window.start <= at.time() <= window.end


def count_late_start_as_awake(config: IppokoConfig, memory: MemoryStore, now: datetime | None = None) -> bool:
    """Ippoko was started after today's wake-up time: the user is already up, so no alarm today."""
    now = now or datetime.now()
    today = now.date()
    with memory.edit_state() as state:
        if state.awake_confirmed_date == today.isoformat() or now.time() < wake_window(config, state, today).start:
            return False
        state.awake_confirmed_date = today.isoformat()
    return True


def spoken_clock(t: time) -> str:
    if t == time(12, 0):
        return "noon"
    hour, suffix = t.hour % 12 or 12, "AM" if t.hour < 12 else "PM"
    return f"{hour} {suffix}" if t.minute == 0 else f"{hour}:{t.minute:02d} {suffix}"


_NUMBER_WORDS = {
    "oh": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
}
_WORD_EXTRAS = {"half": (30,), "quarter": (15, 45), "noon": (12,)}


def _spoken_numbers(text: str) -> set[int]:
    s = text.lower()
    found = {int(n) for pair in re.findall(r"(?<!\d)(\d{1,2})\s*[:.]\s*(\d{2})(?!\d)", s) for n in pair}
    for n in re.findall(r"(?<!\d)\d{1,4}(?!\d)", s):
        found.add(int(n))
        if len(n) >= 3:  # Whisper writes "6:30" as "630"
            found.update((int(n[:-2]), int(n[-2:])))
    words = re.findall(r"[a-z]+", s)
    for w, nxt in zip(words, words[1:] + [""]):
        if (n := _NUMBER_WORDS.get(w)) is not None:
            found.add(n)
            if n >= 20 and _NUMBER_WORDS.get(nxt, 10) < 10:
                found.add(n + _NUMBER_WORDS[nxt])
        found.update(_WORD_EXTRAS.get(w, ()))
    return found


def _time_was_said(t: time, text: str) -> bool:
    said = _spoken_numbers(text)
    to_words = re.search(r"\b(?:to|till|til|before)\b", text.lower()) is not None
    if not ((t.hour % 12 or 12) in said or t.hour in said or (to_words and t.minute >= 30 and ((t.hour + 1) % 12 or 12) in said)):
        return False
    return t.minute == 0 or t.minute in said or (to_words and (60 - t.minute) in said)


def first_line(answer: str | None) -> str:
    return ((answer or "").strip().lower().splitlines() or [""])[0]


def ask_local(brain, prompt: str, text: str, *, max_tokens: int = 12) -> str:
    if brain is None:
        return ""
    try:
        return first_line(brain.classify_setting(prompt, text, max_tokens=max_tokens))
    except Exception as exc:
        logging.getLogger("ippoko.local_llm").debug("Local classification failed (%s)", exc)
        return ""


def _day_label(day: date, t: time, now: datetime) -> str:
    return "tomorrow" if day != now.date() else ("this morning" if t < time(12, 0) else "today")


def _clear_once(state: IppokoState) -> None:
    state.wake_override_date = state.wake_override_time = None


def _rearm_if_today(state: IppokoState, day: date, before: WakeWindow, now: datetime, *, asked_for_today: bool) -> None:
    if day != now.date():
        return
    state.wake_pester_count, state.last_wake_pester_at, state.wake_volume_step, state.snoozed_until = 0, None, -1, None
    if (asked_for_today or now.time() < before.start) and state.awake_confirmed_date == day.isoformat():
        state.awake_confirmed_date = None


def set_wake_time(
    config: IppokoConfig, memory: MemoryStore, when: time, *, every_day: bool, keep_once: bool = False, now: datetime | None = None
) -> str:
    now = now or datetime.now()
    clock = spoken_clock(when)
    if not (EARLIEST <= when <= LATEST):
        return (
            f"I can only move your morning wake-up, somewhere between {spoken_clock(EARLIEST)} and {spoken_clock(LATEST)}. "
            f"{clock} is outside that."
        )
    day = now.date() if now.time() < when else now.date() + timedelta(days=1)
    usual = daily_window(config)
    enabled = config.morning_pester.enabled
    with memory.edit_state() as state:
        before = wake_window(config, state, now.date())
        if every_day:
            end = _end_for(when, usual.start, usual.end)
            values = {"start_hour": when.hour, "start_minute": when.minute, "end_hour": end.hour, "end_minute": end.minute, "enabled": True}
            set_settings(config, [("morning_pester", k, v) for k, v in values.items()], source="wake-up time")
            if not keep_once:
                _clear_once(state)
            _rearm_if_today(state, day, before, now, asked_for_today=False)
            extra = "" if enabled else " Morning wake-ups were off, so I turned them back on."
            return f"Done, I'll wake you up at {clock} every day.{extra}"
        if when == usual.start and enabled:
            _clear_once(state)
            return f"{clock} is already your usual wake-up time, so you're set."
        state.wake_override_date, state.wake_override_time = day.isoformat(), f"{when:%H:%M}"
        _rearm_if_today(state, day, before, now, asked_for_today=True)
    after = f" After that it's back to your usual {spoken_clock(usual.start)}." if enabled else " Just that once, since morning wake-ups are off."
    return f"Okay, I'll wake you up at {clock} {_day_label(day, when, now)}.{after}"


def set_wake_enabled(config: IppokoConfig, enabled: bool) -> None:
    set_setting(config, "morning_pester", "enabled", enabled, source="wake-up toggle")


def clear_wake_once(memory: MemoryStore) -> None:
    with memory.edit_state() as state:
        _clear_once(state)


def wake_summary(config: IppokoConfig, state: IppokoState, now: datetime | None = None) -> dict[str, object]:
    now = now or datetime.now()
    once = parse_hhmm(state.wake_override_time)
    try:
        once_day = date.fromisoformat(state.wake_override_date) if state.wake_override_date else None
    except ValueError:
        once_day = None
    upcoming = once is not None and once_day is not None and datetime.combine(once_day, once) > now
    return {
        "enabled": bool(config.morning_pester.enabled),
        "time": f"{daily_window(config).start:%H:%M}",
        "once_time": f"{once:%H:%M}" if upcoming else "",
        "once_label": _day_label(once_day, once, now) if upcoming else "",
        "earliest": f"{EARLIEST:%H:%M}",
        "latest": f"{LATEST:%H:%M}",
    }

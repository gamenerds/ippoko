from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from datetime import time as dt_time
from typing import Any

from ippoko.config import IppokoConfig, fmt_clock, parse_hhmm, parse_iso, stamp
from ippoko.memory import IppokoState
from ippoko.screens import NON_WORK_EXAMPLES, WORK_EXAMPLES
from ippoko.wake_schedule import wake_active, wake_window

log = logging.getLogger("ippoko.nudges")

DAY_KEYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
REPLY_WINDOW_MIN = 20
DONE_STATUSES = ("done", "completed", "complete", "finished")
PENDING_STATUSES = ("pending", "todo", "upcoming", "in_progress", "active", "")


def _in_window(t: dt_time, start: dt_time, end: dt_time) -> bool:
    return start <= t < end if start <= end else (t >= start or t < end)


_warned_quiet_hours: set[str] = set()


def in_quiet_hours(config: IppokoConfig, now: datetime) -> bool:
    for spec in config.nudges.quiet_hours or []:
        parts = str(spec).split("-")
        if len(parts) != 2:
            continue
        start, end = (parse_hhmm(p) for p in parts)
        if start is None or end is None:
            if spec not in _warned_quiet_hours:
                _warned_quiet_hours.add(spec)
                log.warning("Ignoring quiet hours %r: use HH:MM-HH:MM.", spec)
            continue
        if start != end and _in_window(now.time(), start, end):
            return True
    return False


def is_work_time(config: IppokoConfig, now: datetime) -> bool:
    cfg = config.nudges
    days = {d.strip().lower()[:3] for d in str(cfg.days or "").split(",") if d.strip()}
    if days and DAY_KEYS[now.weekday()] not in days:
        return False
    in_hours = _in_window(now.time(), parse_hhmm(cfg.work_start, dt_time(9, 0)), parse_hhmm(cfg.work_end, dt_time(20, 0)))
    return in_hours and not in_quiet_hours(config, now)


def next_work_time(config: IppokoConfig, after: datetime) -> datetime | None:
    """The first moment from `after` on, within a week, when check-ins may run."""
    if is_work_time(config, after):
        return after
    ends = [str(spec).split("-")[-1] for spec in config.nudges.quiet_hours or []]
    edges = {dt_time(0, 0), parse_hhmm(config.nudges.work_start, dt_time(9, 0)), *(parse_hhmm(e, dt_time(0, 0)) for e in ends)}
    starts = (datetime.combine(after.date() + timedelta(days=d), t) for d in range(8) for t in sorted(edges))
    return next((at for at in starts if at > after and is_work_time(config, at)), None)


_PLACEHOLDER = re.compile(r"^\(.*\)$|Tell Ippoko|Confirm your top", re.IGNORECASE)
_LONG_TERM_HEADING = re.compile(r"long[- ]term|north star|\bwhy\b|mission", re.IGNORECASE)
_WHY_HEADING = re.compile(r"\bwhy\b", re.IGNORECASE)


def _goal_sections(goals_md: str) -> list[tuple[str, list[str]]]:
    sections: list[tuple[str, list[str]]] = [("", [])]
    for line in goals_md.splitlines():
        if line.lstrip().startswith("#"):
            sections.append((line.lstrip("#").strip(), []))
        else:
            sections[-1][1].append(line)
    return sections


_DATED = re.compile(r"\((\d{4}-\d{2}-\d{2})\)\s*$")


def _dated_bullets(lines: list[str]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for s in (raw.strip() for raw in lines):
        if not s.startswith("-") or re.match(r"^-\s*\[[xX]\]", s):
            continue
        m = _DATED.search(s)
        added = m.group(1) if m else ""
        item = _DATED.sub("", re.sub(r"^-\s*(?:\[\s*\]\s*)?", "", s).strip()).strip()
        if item and not _PLACEHOLDER.search(item):
            out.append((item, added))
    return out


def _bullet_items(lines: list[str]) -> list[str]:
    return [item for item, _ in _dated_bullets(lines)]


def big_picture(goals_md: str) -> tuple[str, str]:
    north, why = "", ""
    for heading, lines in _goal_sections(goals_md):
        items = _bullet_items(lines) if heading and _LONG_TERM_HEADING.search(heading) else []
        if items and _WHY_HEADING.search(heading):
            why = why or "; ".join(items[:2])
        elif items:
            north = north or items[0]
    return north, why


def unchecked_priorities(goals_md: str, limit: int = 3) -> list[str]:
    sections = _goal_sections(goals_md)
    today = [(h, lines) for h, lines in sections if "today" in h.lower() and "priorit" in h.lower()]
    pool = [ln for h, lines in today or sections if today or not _LONG_TERM_HEADING.search(h) for ln in lines]
    return _bullet_items(pool)[: max(0, limit)]


def _section_items(goals_md: str, word: str) -> list[tuple[str, str]]:
    """(item, date it was added or "") for each open bullet in the first section whose heading has `word`."""
    for heading, lines in _goal_sections(goals_md):
        if word in heading.lower():
            return _dated_bullets(lines)
    return []


def goals_review_note(goals_md: str, now: datetime) -> str:
    """Once a day: what to ask about the goal list, or "" when it's in order."""
    today = now.date().isoformat()
    monday = (now.date() - timedelta(days=now.weekday())).isoformat()
    priorities = _section_items(goals_md, "priorit")
    stale = [f"{item} ({added[5:]})" for item, added in priorities if added and added < today]
    asks = []
    if stale:
        asks.append(
            f"Left on their list from earlier days: {'; '.join(stale)}. Ask which still matter today, merge duplicates, "
            "and offer to drop the rest."
        )
    if not [item for item, added in priorities if not added or added >= today]:
        asks.append("Nothing is set for today: ask for their top 1 to 3 priorities.")
    week = _section_items(goals_md, "week")
    if not week or all(added and added < monday for _, added in week):
        asks.append("This Week is empty or from last week: ask what matters most this week.")
    if not _section_items(goals_md, "why"):
        asks.append("Why It Matters is empty: ask once what their long-term goals are really for, and save it in their words.")
    if not asks:
        return ""
    return (
        "[Goals check, once today. After answering what they said, bring these up one at a time, never in the middle of "
        "roleplay, venting or a focused task:\n" + "\n".join(f"- {a}" for a in asks) + "]"
    )


def today_blocks(schedule: dict[str, Any], now: datetime, statuses: tuple[str, ...] = PENDING_STATUSES) -> list[dict]:
    d = str(schedule.get("date") or "").strip()
    if d and d != now.date().isoformat():
        return []
    return [b for b in schedule.get("blocks") or [] if isinstance(b, dict) and str(b.get("status") or "").lower() in statuses]


def done_count(goals_md: str, schedule: dict[str, Any], now: datetime) -> int:
    return len(re.findall(r"(?m)^\s*-\s*\[[xX]\]", goals_md)) + len(today_blocks(schedule, now, DONE_STATUSES))


def block_start(block: dict[str, Any], now: datetime) -> datetime | None:
    t = parse_hhmm(str(block.get("time") or ""))
    return None if t is None else now.replace(hour=t.hour, minute=t.minute, second=0, microsecond=0)


def current_and_next_block(schedule: dict[str, Any], now: datetime) -> tuple[dict | None, dict | None]:
    current = nxt = nxt_start = None
    for b in today_blocks(schedule, now):
        start = block_start(b, now)
        if start is None:
            continue
        try:
            dur = int(b.get("duration_min") or 60)
        except Exception:
            dur = 60
        if start <= now < start + timedelta(minutes=max(5, dur)):
            current = b
        elif start > now and (nxt_start is None or start < nxt_start):
            nxt, nxt_start = b, start
    return current, nxt


def block_label(b: dict | None) -> str:
    title, t = (str((b or {}).get(k) or "").strip() for k in ("title", "time"))
    return f"{title} at {t}" if title and t else title


@dataclass
class NudgeDecision:
    fire: bool
    reason: str
    due_at: datetime | None = None


_DAILY_RESET = dict(
    nudge_count=0, last_nudge_at=None, last_nudge_text="", nudge_awaiting_reply=False, nudge_unanswered_streak=0,
    nudge_no_progress_streak=0, nudge_snoozed_until=None, progress_done_count=None,
)


def reset_nudges_if_new_day(state: IppokoState, now: datetime) -> bool:
    today = now.date().isoformat()
    if state.nudge_date == today:
        return False
    state.nudge_date = today
    for k, v in _DAILY_RESET.items():
        setattr(state, k, v)
    return True


def is_up_today(config: IppokoConfig, state: IppokoState, now: datetime) -> bool:
    if not wake_active(config, state, now.date()) or state.awake_confirmed_date == now.date().isoformat():
        return True
    last_user = parse_iso(state.last_user_interaction_at)
    start = wake_window(config, state, now.date()).start
    wake_start = now.replace(hour=start.hour, minute=start.minute, second=0, microsecond=0)
    return last_user is not None and last_user.date() == now.date() and last_user >= wake_start


def effective_interval(config: IppokoConfig, state: IppokoState) -> timedelta:
    cfg = config.nudges
    minutes = max(5, int(cfg.interval_minutes))
    if cfg.backoff_after_unanswered > 0 and state.nudge_unanswered_streak >= cfg.backoff_after_unanswered:
        minutes *= 2
    return timedelta(minutes=minutes)


def extend_until(state: IppokoState, attr: str, until: datetime) -> None:
    """Push a hold out to `until`, never shortening a longer one."""
    current = parse_iso(getattr(state, attr))
    if current is None or current < until:
        setattr(state, attr, stamp(until))


def held_by_user(config: IppokoConfig, state: IppokoState, now: datetime) -> NudgeDecision | None:
    """Why the user has put check-ins on hold right now (not up yet, a snooze, standby quiet), or None."""
    if not is_up_today(config, state, now):
        return NudgeDecision(False, "not confirmed awake yet (morning pester owns this)")
    for label, ts in (("snoozed", state.snoozed_until), ("nudges snoozed", state.nudge_snoozed_until), ("standby", state.standby_quiet_until)):
        until = parse_iso(ts)
        if until and now < until:
            return NudgeDecision(False, f"{label} until {until.strftime('%H:%M')}", due_at=until)
    return None


def should_nudge(config: IppokoConfig, state: IppokoState, now: datetime) -> NudgeDecision:
    cfg = config.nudges
    if not cfg.enabled or not config.checkin.enabled:
        return NudgeDecision(False, "nudges disabled")
    if not is_work_time(config, now):
        return NudgeDecision(False, "outside working hours / quiet hours")
    if (held := held_by_user(config, state, now)) is not None:
        return held
    last_nudge = parse_iso(state.last_nudge_at)
    due = last_nudge + effective_interval(config, state) if last_nudge is not None and last_nudge.date() == now.date() else None
    last_user = parse_iso(state.last_user_interaction_at)
    if last_user is not None and cfg.quiet_after_interaction_minutes > 0:
        quiet_until = last_user + timedelta(minutes=cfg.quiet_after_interaction_minutes)
        due = quiet_until if due is None or quiet_until > due else due
    if due is not None and now < due:
        return NudgeDecision(False, f"next check-in due {due.strftime('%H:%M')}", due_at=due)
    return NudgeDecision(True, "due", due_at=due or now)


def tone_level(config: IppokoConfig, no_progress_streak: int) -> int:
    return max(0, min(2, no_progress_streak // max(1, int(config.nudges.escalate_after))))


TONE_GUIDE = {
    0: "light and curious: ask what they're up to and whether it's what they meant to be doing",
    1: (
        "firmer and direct: name what you see on screen, ask if that's what they meant to be doing, and nudge "
        "one 2-minute step toward their top priority"
    ),
    2: (
        "blunt tough love (the user explicitly asked you to fight their procrastination): name what's on screen, "
        "call out the avoidance kindly but plainly, and push them to start a 5-minute timer right now"
    ),
}


@dataclass
class NudgeContext:
    now: datetime
    count: int
    no_progress_streak: int
    unanswered_streak: int
    tone: int
    priorities: list[str]
    current_block: dict | None
    next_block: dict | None
    block: dict | None = None
    front_app: str = ""
    north_star: str = ""
    why: str = ""
    screens: list = field(default_factory=list)
    timeline: str = ""


def build_nudge_prompt(ctx: NudgeContext) -> str:
    read = [s for s in ctx.screens if s.activity]
    unread = [s for s in ctx.screens if not s.activity]
    block = ctx.block or {}
    notes = str(block.get("notes") or "").strip()
    picture = "; ".join(p for p in (ctx.north_star and f"north star: {ctx.north_star}", ctx.why and f"why it matters to them: {ctx.why}") if p)
    work_ask = (
        "if they're already on this block, cheer them on in a few words; otherwise nudge them to start it by naming its very first 2-minute step"
        if ctx.block
        else "say in a few words what you know they've been doing, then ask ONE specific follow-up about it, warm and curious"
        if ctx.timeline
        else "ask what they're working on right now (you may name what you see), warm and curious; at most offer one small next step"
    )
    lines = [
        f"Accountability check-in #{ctx.count} today, {fmt_clock(ctx.now)}.",
        "\n".join(
            ["SCREENS FIRST: an on-device model looked at every display just now (you don't get the images). What it saw:"]
            + [f"- {s.label}: {s.seen or 'nothing readable'} ({s.activity.replace('_', '-')})" for s in read]
        ) if read else "",
        "\n".join(
            [("Also screenshots" if read else "SCREENS FIRST: screenshots of every display were taken just now.") + " Open and look at ALL of them before you decide anything:"]
            + [f"- {s.path} ({s.label})" for s in unread]
        ) if unread else "",
        (
            "Judge what they're doing from these screens, not from goal checkboxes or the app in front (nobody ticks boxes while coding). "
            f"Working: {WORK_EXAMPLES}. Music or Spotify playing is never slacking. Not working: {NON_WORK_EXAMPLES}, with no work visible on any screen."
        ) if ctx.screens else "No screenshots this time, so you can't see their screens. Don't assume they're slacking or haven't made progress.",
        f"Their schedule block '{block.get('title', 'task')}' ({block.get('time', '')}) starts now." + (f" Notes: {notes}" if notes else "") if ctx.block else "",
        f"Scheduled right now: {block_label(ctx.current_block)}." if ctx.current_block and not ctx.block else "",
        f"Next block: {block_label(ctx.next_block)}." if ctx.next_block and not ctx.block else "",
        "Open top priorities today: " + "; ".join(ctx.priorities) + "." if ctx.priorities else "",
        f"At the last {ctx.no_progress_streak} check-in(s) in a row, their screens showed non-work." if ctx.no_progress_streak else "",
        "The last check-in went unanswered." if ctx.unanswered_streak else "",
        f"Frontmost app: {ctx.front_app}" + (" (only a hint; the screenshots win)." if ctx.screens else ".") if ctx.front_app else "",
        f"Bigger picture (goals.md) {picture}. "
        + ("Tie the tiny step to this in a few of their own words; no lecture." if ctx.tone >= 1 else "Use it only if it helps; no lecture.")
        if picture else "",
        (
            f"Their day so far, recorded on this Mac (private, may have gaps, and shows where they were, not what they got done):\n{ctx.timeline}\n"
            "You know this already, so never ask \"what are you working on\". Never claim anything is finished. If a listed priority "
            "looks done, ask, and offer to tick it off. No comments on how long they took."
        ) if ctx.timeline else "",
        (
            "How to respond:\n"
            f"- Screens show work on any display: they ARE working. {work_ask[0].upper() + work_ask[1:]}. Never say "
            "they've made no progress, nothing has moved, or that they're avoiding anything.\n"
            f"- Screens clearly show non-work and no work anywhere: Tone: {TONE_GUIDE[ctx.tone]}.\n"
            + (
                "- Can't tell (blank, locked, unreadable): go by their day so far and ask one specific thing, light and curious.\n"
                if ctx.timeline
                else "- Can't tell (blank, locked, unreadable): just ask what they're working on, light and curious.\n"
            ) +
            'Set `screen_activity` in your reply to "work", "non_work" or "unclear" to match what you saw.'
        ) if ctx.screens else f'Tone: warm and curious: {work_ask}. Set `screen_activity` to "unclear".',
        "Speak 1-2 short sentences. No greeting, no lists. If they answer 'not now', accept it gracefully.",
    ]
    return "\n".join(line for line in lines if line)


_LOCAL_LINES = {
    0: [
        "Quick check-in, it's {t}. What are you working on right now?{goal_q}",
        "Hey, {t} check-in. What's on your screen right now?{goal_q}",
        "Checking in, it's {t}. Are you on something useful?{goal_q}",
    ],
    1: [
        "Check-in number {n}, it's {t}. Last time I looked, your screens weren't on work. What are you on now? If it's not {goal}, what's one two-minute step you can start?",
        "It's {t}, and the last couple of times I looked you weren't on work. Pick the smallest piece of {goal} and just open it. What is it?",
    ],
    2: [
        "Okay, {n} check-ins and your screens keep showing anything but work. I'm not letting this slide. Five-minute timer on {goal}, starting now. What's the first thing you'll touch?",
        "It's {t}. You asked me to fight you on this, so I am. Five minutes on {goal}, starting now. What's the very first thing you'll touch?",
    ],
}


def _speakable(item: str) -> str:
    item = re.sub(r"\s*/\s*", " and ", item.strip().rstrip("."))
    if len(item) > 1 and item[0].isupper() and not item[1].isupper():
        item = item[0].lower() + item[1:]
    return item


def compose_local_nudge(ctx: NudgeContext) -> str:
    t = fmt_clock(ctx.now, meridiem=False)
    if ctx.block:
        title = str(ctx.block.get("title") or "your next block")
        push = " And no wandering off this time." if ctx.tone >= 1 else ""
        return f"It's {t}, time for {title}. Don't overthink it, open it up and do the first two minutes.{push} What's the very first thing?"
    goal = ctx.priorities[0] if ctx.priorities else ""
    if ctx.current_block:
        goal = str(ctx.current_block.get("title") or goal)
    goal = _speakable(goal)
    variants = _LOCAL_LINES[ctx.tone if goal else 0]
    line = variants[(ctx.count - 1) % len(variants)]
    goal_q = (
        f" If it's not {goal}, what's the tiniest step on it you could do in the next two minutes?"
        if goal
        else " Name one tiny thing you can finish in the next ten minutes."
    )
    line = line.format(t=t, n=ctx.count, goal=goal or "your top priority", goal_q=goal_q)
    return _with_why(line, ctx) if ctx.tone >= 1 else line


def _with_why(line: str, ctx: NudgeContext) -> str:
    why = ctx.why.split(";")[0].strip().rstrip(".")
    if not why or len(why) > 110:
        return line
    cut = line.rfind(". ")
    if cut < 0:
        return f"{line} Remember why: {why}."
    return f"{line[: cut + 1]} Remember why: {why}.{line[cut + 1 :]}"


_NOT_NOW = re.compile(
    r"\b(not now|not right now|later|leave me alone|stop (?:nagging|bugging|asking|pestering)|back off|"
    r"i'?m busy|busy right now|in a (?:meeting|call)|on a call|on the phone|(?:taking|on) a break|"
    r"having (?:lunch|dinner|breakfast)|eating|snooze|give me (?:a (?:bit|sec|second|minute|few)|an hour|\d+)|"
    r"check (?:back|in) (?:later|in)|ask me (?:again )?later|remind me later|not in the mood)\b",
    re.IGNORECASE,
)
_PROGRESS = re.compile(
    r"\b(done|finished|completed|i did (?:it|that)|i'?ve (?:started|done|finished|been working|made progress)|"
    r"i'?m (?:on it|doing it|writing|editing|fixing|coding|building|working)|working on|making progress|"
    r"almost (?:done|there|finished)|started|halfway|knocked (?:it|that) out|shipped|submitted|crushed it|nailed it)\b",
    re.IGNORECASE,
)
_NO_PROGRESS = re.compile(
    r"\b(haven'?t|have not|didn'?t|did not|not yet|nothing|no progress|not (?:working|started|done|really)|"
    r"can'?t (?:start|focus|get)|stuck|procrastinat\w*|scrolling|wasting)\b",
    re.IGNORECASE,
)


@dataclass
class NudgeReply:
    progress: bool = False
    stuck: bool = False
    not_now_minutes: int | None = None


_SNOOZE_RULES = (
    (r"\bhalf (?:an )?hour\b", lambda m: 30),
    (r"\bcouple (?:of )?hours\b", lambda m: 120),
    (r"\b(\d{1,2})\s*hours?\b", lambda m: min(240, int(m.group(1)) * 60)),
    (r"\b(?:an|one) hour\b", lambda m: 60),
    (r"\b(\d{1,3})\s*(?:more\s+)?min(?:ute)?s?\b", lambda m: max(5, min(240, int(m.group(1))))),
)


def _snooze_minutes(text: str, default: int) -> int:
    low = text.lower()
    return next((fn(m) for pat, fn in _SNOOZE_RULES if (m := re.search(pat, low))), default)


def classify_nudge_reply(text: str, *, default_snooze: int = 20) -> NudgeReply:
    stuck = bool(_NO_PROGRESS.search(text))
    not_now = bool(_NOT_NOW.search(text))
    return NudgeReply(
        progress=bool(_PROGRESS.search(text)) and not stuck,
        stuck=stuck,
        not_now_minutes=_snooze_minutes(text, default_snooze) if not_now else None,
    )

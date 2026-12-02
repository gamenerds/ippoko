"""A private, on-device record of which app is in front and what it shows. Off until the user turns it on."""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from itertools import pairwise
from pathlib import Path
from typing import Any

from ippoko import screens
from ippoko.config import IppokoConfig, fmt_clock, stamp

log = logging.getLogger("ippoko.activity")

PRIVATE = "Private"
_PRIVATE_APPS = (
    "1password", "bitwarden", "passwords", "keychain access", "lastpass", "dashlane", "keepass", "strongbox", "proton pass",
    "nordpass", "enpass", "keeper", "roboform", "secrets", "securityagent", "coreauthui",
)
_BROWSER_RE = re.compile(r"browser|chrom(?:e|ium)|safari|firefox|\b(?:edge|brave|arc|opera|vivaldi|orion|zen)\b", re.IGNORECASE)
_MAX_PLACES, _MAX_STRETCHES = 6, 6


@dataclass(frozen=True)
class Sample:
    at: datetime
    app: str = ""
    title: str = ""
    seen: str = ""
    activity: str = ""
    away: bool = False


@dataclass(frozen=True)
class Front:
    """What may be recorded about the front window. Only one that may be looked at has a `window_id`."""

    app: str
    title: str = ""
    window_id: int = 0


def place(app: str, title: str) -> str:
    """What time is grouped by: a browser's site as page titles usually end with it ("Feed | LinkedIn"), else the app."""
    parts = re.split(r" [|/·–—-] ", title)
    return parts[-1].strip() or app if len(parts) > 1 and _BROWSER_RE.search(app) else app


def _clean(text: Any) -> str:
    return " ".join("".join(c if c.isprintable() else " " for c in str(text or "")).split())[:200]


def front_window() -> Front | None:
    """The front window as macOS reports it, before any privacy rule."""
    try:
        import objc
        import Quartz

        with objc.autorelease_pool():
            options = Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements
            for w in Quartz.CGWindowListCopyWindowInfo(options, Quartz.kCGNullWindowID) or []:
                if w.get("kCGWindowLayer") == 0:
                    app = _clean(w.get("kCGWindowOwnerName"))
                    return Front(app, _clean(w.get("kCGWindowName")), window_id=int(w["kCGWindowNumber"])) if app else None
    except Exception as exc:
        log.debug("Can't read the front window (%s)", type(exc).__name__)
    return None


def identify_front(private_apps: list[str]) -> Front | None:
    """The front window, or only "Private" when it belongs to a private app."""
    window = front_window()
    private = (*_PRIVATE_APPS, *(p for a in private_apps if (p := _clean(a).casefold())))
    return Front(PRIVATE) if window is not None and window.app.casefold().startswith(private) else window


def _day_file(config: IppokoConfig, day: date) -> Path:
    return config.activity_dir / f"{day.isoformat()}.jsonl"


def _delete_old_days(config: IppokoConfig, today: date) -> None:
    for path in config.activity_dir.glob("*.jsonl"):
        try:
            if date.fromisoformat(path.stem) < today - timedelta(days=max(0, config.activity.keep_days)):
                path.unlink()
        except (ValueError, OSError):
            continue


def append_sample(config: IppokoConfig, sample: Sample) -> None:
    config.activity_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = _day_file(config, sample.at.date())
    if not path.exists():
        _delete_old_days(config, sample.at.date())
    line = json.dumps({**asdict(sample), "at": stamp(sample.at)}, ensure_ascii=False)
    with open(os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600), "a", encoding="utf-8", errors="replace") as f:
        f.write(line + "\n")


def _parse_sample(line: str) -> Sample | None:
    try:
        raw = json.loads(line)
        texts = {k: str(raw.get(k) or "") for k in ("app", "title", "seen", "activity")}
        return Sample(datetime.fromisoformat(raw["at"]).replace(tzinfo=None), **texts, away=raw.get("away") is True)
    except (ValueError, TypeError, KeyError, AttributeError):
        return None


def read_samples(config: IppokoConfig, day: date) -> list[Sample]:
    try:
        with _day_file(config, day).open(encoding="utf-8", errors="replace") as f:
            return [s for s in map(_parse_sample, f) if s is not None]
    except OSError:
        return []


def _duration(spent: timedelta) -> str:
    hours, minutes = divmod(round(spent.total_seconds() / 60), 60)
    return f"{hours}h {minutes}m" if hours else f"{minutes}m" if minutes else "under 1m"


def summarize(samples: list[Sample], now: datetime, interval_minutes: int) -> str:
    """Time per place and the latest stretches. A sample speaks for at most two intervals, so daemon downtime isn't counted."""
    if not samples:
        return ""
    cap = timedelta(minutes=2 * max(1, interval_minutes))
    totals: Counter[str] = Counter()
    stretches: list[tuple[datetime, str, timedelta]] = []
    away, after_gap = timedelta(0), True
    for s, until in pairwise([*samples, Sample(now)]):
        gap = until.at - s.at
        spent = max(timedelta(0), min(gap, cap))
        where = "away from the Mac" if s.away else place(s.app, s.title)
        if s.away:
            away += spent
        else:
            totals[where] += spent.total_seconds()
        if not after_gap and stretches[-1][1] == where:
            start, _, so_far = stretches[-1]
            stretches[-1] = (start, where, so_far + spent)
        else:
            stretches.append((s.at, where, spent))
        after_gap = gap > cap
    spent_on = [f"{where} {_duration(timedelta(seconds=sec))}" for where, sec in totals.most_common(_MAX_PLACES)]
    lines = [
        f"Time per app or site today: {', '.join(spent_on)}." if spent_on else "",
        f"Away from the Mac: {_duration(away)}." if away else "",
        "Most recent, in order: " + "; ".join(f"{fmt_clock(at)} {where} for {_duration(d)}" for at, where, d in stretches[-_MAX_STRETCHES:]) + ".",
    ]
    last = samples[-1]
    if last.title:
        lines.append(f"Front window at {fmt_clock(last.at)}: {last.title}")
    if look := next((s for s in reversed(samples) if s.seen and s.at >= stretches[-_MAX_STRETCHES:][0][0]), None):
        lines.append(f"Last look at {fmt_clock(look.at)}: {look.seen}")
    return "\n".join(line for line in lines if line)


def timeline_for_local_hub(config: IppokoConfig, now: datetime) -> str:
    """Today's summary for a prompt, and the only way one gets it: empty unless tracking is on and the hub runs on this Mac."""
    if not config.activity.enabled or not config.uses_local_hub:
        return ""
    return summarize(read_samples(config, now.date()), now, config.activity.interval_minutes)


_DAY_PART = r"(?:day|time|morning|afternoon|evening|hours?|week)"
_TODAY = r"(?:today|all day|so far|this (?:morning|afternoon|evening)|(?:with|of) (?:my|the) (?:whole )?" + _DAY_PART + r")"
_DO = r"(?:do|done|did|doing|get done|gotten done|accomplish(?:ed)?|work(?:ed|ing)? on|been up to|up to|spen[dt] \w+ time on)"
_ABOUT_DAY_RE = re.compile(
    r"\b(?:"
    rf"what (?:(?:did|have|was) i|i(?:'ve| did| have| was)?)(?: \w+)? {_DO}\b[^.?!]*\b{_TODAY}|"
    rf"where (?:did|has|have) (?:all )?(?:my|the)(?: \w+)? {_DAY_PART} (?:go|gone)|"
    r"how (?:long|much time) (?:(?:have|did|was) i|i(?:'ve| have| was)?)(?: (?:been|spen[dt]|waste[d]?))*"
    r" (?:on|doing|work(?:ing)?|coding|watching|scrolling|browsing|playing|away|sitting|at (?:this|it|my))\b|"
    r"(?:did|have) i(?: \w+)? (?:get|got|gotten) (?:anything|something|much|enough|any \w+)(?: \w+)? done|"
    rf"(?:did|have) i(?: \w+)? (?:do|done|accomplish(?:ed)?) (?:any work|anything|much|enough)(?: \w+)? {_TODAY}|"
    rf"how (?:did|have) i (?:spen[dt]|used?) (?:my|the)(?: \w+)? {_DAY_PART}|"
    rf"(?:was i|have i been) productive|how productive (?:was i|have i been)|(?:recap|sum up|summari[sz]e) my (?:whole )?{_DAY_PART}"
    r")\b",
    re.IGNORECASE,
)


def asks_about_day(text: str) -> bool:
    return _ABOUT_DAY_RE.search(text.replace("’", "'")) is not None


class ActivityTracker:
    def __init__(self, config: IppokoConfig, brain: Any | None, on_prompt: Callable[[], None]) -> None:
        self.config, self._brain, self._on_prompt = config, brain, on_prompt
        self._sampled_at = datetime.min
        self.thread: threading.Thread | None = None

    def record(self, now: datetime, *, is_locked: Callable[[], bool], is_idle: Callable[[], bool]) -> None:
        """Take a sample if one is due, off the scheduler's thread: a look can take seconds, and alarms must not wait for it."""
        cfg = self.config.activity
        if not cfg.enabled or abs(now - self._sampled_at) < timedelta(minutes=max(1, cfg.interval_minutes)):
            return
        if self.thread is not None and self.thread.is_alive():
            return
        self._sampled_at = now
        self.thread = threading.Thread(target=self._sample, args=(now, is_locked, is_idle), name="ippoko-activity", daemon=True)
        self.thread.start()

    def _sample(self, now: datetime, is_locked: Callable[[], bool], is_idle: Callable[[], bool]) -> None:
        try:
            if is_locked():
                return append_sample(self.config, Sample(now, away=True))
            front = identify_front(self.config.activity.private_apps)
            if front is None:
                return
            seen, activity = self._look(front.window_id) if front.window_id else ("", "")
            append_sample(self.config, Sample(now, front.app, front.title, seen, activity, away=is_idle()))
        except Exception as exc:
            log.warning("Couldn't record activity (%s)", type(exc).__name__)

    def _look(self, window_id: int) -> tuple[str, str]:
        if self._brain is None or not self.config.local_llm.enabled:
            return "", ""
        try:
            with tempfile.TemporaryDirectory(prefix="ippoko-look-") as tmp:
                shot = Path(tmp) / "window.jpg"
                if screens.capture_window(window_id, shot, max_px=self.config.nudges.screenshot_max_px, on_prompt=self._on_prompt):
                    return self._brain.read_screen(shot)
        except Exception as exc:
            log.warning("Couldn't look at the front window (%s)", type(exc).__name__)
        return "", ""

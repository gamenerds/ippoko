from __future__ import annotations

import contextlib
import logging
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable

from ippoko.config import IppokoConfig, hide_name, read_memory, write_memory

log = logging.getLogger("ippoko.memory_tidy")

_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_PLACEHOLDER_RE = re.compile(r"^\(.*\)\.?$")
_STOPWORDS = frozenset(
    """a an and are as at be been but by do does for from has have i if in into is it its me my of on
    or so than that the their them then there they this to too up us was we were what when which who will
    with you your user user's just very also it's i'm""".split()
)
_VERIFY_CONTAINMENT = 0.75
_PAIR_MIN_SHARED = 3
_PAIR_MIN_OVERLAP = 0.35
_MAX_PAIRS = 8

MEMORY_PAIR_PROMPT = """Two lines from a voice assistant's memory about its user. Line B was written after line A.

Reply with exactly one word:
same       B already says everything A says, so A can be deleted
replaced   B changes, reverses or contradicts A, so A is out of date
different  they say different things, or both are still true

Examples:
A: Prefers short spoken replies. B: Keep spoken replies short and natural. -> same
A: Build threads run on Gemini 4 Neon. B: Build threads now run on Claude Opus. -> replaced
A: Wakes up at 7. B: Gets distracted by the phone in bed after waking. -> different
A: Likes lo-fi music while working. B: Never count music as a sign of not working. -> different"""

REVIEW_HEADER = (
    "# Memory review\n\n"
    "> Lines in memory.md that the nightly tidy thinks may be outdated or repeated. At a calm moment (never during "
    "a wake-up or a check-in push), ask the user about ONE of them, fix memory.md, then delete that item here.\n"
)


@dataclass
class Entry:
    num: int
    start: int
    end: int
    section: str
    text: str
    words: set[str] = field(init=False, repr=False)
    placeholder: bool = field(init=False, repr=False)
    newest: date | None = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.words = content_words(self.text)
        self.placeholder = bool(_PLACEHOLDER_RE.match(self.text.strip()))
        dates = []
        for d in _DATE_RE.findall(self.text):
            with contextlib.suppress(ValueError):
                dates.append(date.fromisoformat(d))
        self.newest = max(dates, default=None)


@dataclass
class Removal:
    tier: int
    entry: Entry
    reason: str


@dataclass
class TidyResult:
    removed: list[Removal] = field(default_factory=list)
    queued: list[str] = field(default_factory=list)
    new_text: str = ""
    written: bool = False
    backup: Path | None = None
    skipped: str = ""
    retry: bool = False

    def summary(self) -> str:
        if self.skipped:
            return f"skipped: {self.skipped}"
        dry = "" if self.written or not self.removed else " (dry run)"
        return f"{len(self.removed)} line(s) removed, {len(self.queued)} queued for review{dry}"


def parse_entries(text: str) -> list[Entry]:
    lines = text.splitlines()
    entries: list[Entry] = []
    section, i = "", 0
    while i < len(lines):
        line = lines[i]
        i += 1
        if line.startswith("#"):
            section = line.lstrip("#").strip()
        elif re.match(r"^[-*]\s+", line):
            start = i - 1
            while i < len(lines) and re.match(r"^\s{2,}\S", lines[i]):
                i += 1
            body = " ".join([re.sub(r"^[-*]\s+", "", line).strip()] + [ln.strip() for ln in lines[start + 1 : i]])
            entries.append(Entry(len(entries) + 1, start, i, section, body))
    return entries


def content_words(text: str) -> set[str]:
    words = (w.strip("'") for w in re.findall(r"[a-z0-9à-ÿ']+", _DATE_RE.sub(" ", text.lower())))
    return {w for w in words if w and w not in _STOPWORDS}


def _normalized(text: str) -> str:
    text = _DATE_RE.sub(" ", text.lower())
    text = re.sub(r"\(\s*(?:,|and|\s)*\)", " ", text)
    return " ".join(re.findall(r"[a-z0-9à-ÿ']+", text))


def _keeper_and_drop(a: Entry, b: Entry) -> tuple[Entry, Entry]:
    return (a, b) if (len(a.words), a.num) > (len(b.words), b.num) else (b, a)


def candidate_pairs(entries: list[Entry], limit: int = _MAX_PAIRS) -> list[tuple[Entry, Entry]]:
    scored: list[tuple[float, Entry, Entry]] = []
    for i, a in enumerate(entries):
        for b in entries[i + 1 :]:
            if not a.words or not b.words:
                continue
            shared = len(a.words & b.words)
            overlap = shared / min(len(a.words), len(b.words))
            if shared >= _PAIR_MIN_SHARED and overlap >= _PAIR_MIN_OVERLAP:
                older, newer = (b, a) if (a.newest and b.newest and a.newest > b.newest) else (a, b)
                scored.append((overlap, older, newer))
    scored.sort(key=lambda t: t[0], reverse=True)
    return [(o, n) for _, o, n in scored[: max(0, limit)]]


def parse_judgement(raw: str) -> str:
    words = re.sub(r"[^a-z]", " ", (raw or "").lower()).split()
    first = words[0] if words else ""
    if first.startswith("same"):
        return "same"
    return "replaced" if first.startswith(("replac", "outdated", "contradict")) else "different"


def _quote(text: str, limit: int = 140) -> str:
    t = re.sub(r"\s+", " ", text).strip()
    return f'"{t[: limit - 1]}…"' if len(t) > limit else f'"{t}"'


def plan_tidy(
    text: str,
    *,
    today: date,
    judge_fn: Callable[[str, str], str] | None = None,
    protect_days: int = 2,
    max_removal_fraction: float = 0.25,
) -> TidyResult:
    result = TidyResult(new_text=text)
    entries = parse_entries(text)
    if not entries:
        result.skipped = "no entries"
        return result
    real = [e for e in entries if not e.placeholder]
    removed: dict[int, Removal] = {}

    real_sections = {e.section for e in real}
    for e in entries:
        if e.placeholder and e.section in real_sections:
            removed[e.num] = Removal(1, e, "placeholder")

    live = [e for e in entries if e.num not in removed]
    for i, a in enumerate(live):
        for b in live[i + 1 :]:
            if a.num in removed or b.num in removed:
                continue
            na = _normalized(a.text)
            if na and (na == _normalized(b.text) or (a.words and a.words == b.words)):
                keep, drop = _keeper_and_drop(a, b)
                removed[drop.num] = Removal(1, drop, f"duplicate of line {keep.num}")

    queued: list[str] = []
    live = [e for e in real if e.num not in removed]
    fresh_after = today - timedelta(days=max(0, protect_days))
    pairs = candidate_pairs(live) if judge_fn is not None and len(live) >= 2 else []
    for older, newer in pairs:
        if older.num in removed or newer.num in removed:
            continue
        try:
            verdict = parse_judgement(judge_fn(older.text, newer.text))
        except Exception as exc:
            log.warning("Local model memory review failed (%s); tidying without it.", exc)
            break
        if verdict == "replaced":
            queued.append(f"Possibly outdated: {_quote(older.text)}. Newer line: {_quote(newer.text)}")
            continue
        keep, drop = _keeper_and_drop(older, newer)
        if verdict != "same" or any(e.newest is not None and e.newest > fresh_after for e in (keep, drop)):
            continue
        if not drop.words or len(drop.words & keep.words) / len(drop.words) >= _VERIFY_CONTAINMENT:
            removed[drop.num] = Removal(2, drop, f"repeats line {keep.num}")
        else:
            queued.append(f"Possibly the same as another line: {_quote(drop.text)} and {_quote(keep.text)}")

    real_removals = [r for r in removed.values() if r.reason != "placeholder"]
    model_removals = [r for r in real_removals if r.tier == 2]
    if model_removals and len(real_removals) > max(1, int(len(real) * max_removal_fraction)):
        for r in model_removals:
            del removed[r.entry.num]
            queued.append(f"Possibly the same as another line: {_quote(r.entry.text)}")

    result.removed = sorted(removed.values(), key=lambda r: r.entry.num)
    result.queued = queued
    if removed:
        drop_lines = {i for r in removed.values() for i in range(r.entry.start, r.entry.end)}
        result.new_text = "\n".join(ln for i, ln in enumerate(text.splitlines()) if i not in drop_lines).rstrip() + "\n"
    return result


def tidy_memory(
    config: IppokoConfig,
    *,
    judge_fn: Callable[[str, str], str] | None = None,
    now: datetime | None = None,
    dry_run: bool = False,
) -> TidyResult:
    now = now or datetime.now()
    cfg = config.memory_tidy
    path = config.memory_path
    try:
        st = path.stat()
        before = hide_name(config, read_memory(config))
    except OSError:
        return TidyResult(skipped="memory.md not found")
    result = plan_tidy(
        before, today=now.date(), judge_fn=judge_fn, protect_days=cfg.protect_days, max_removal_fraction=cfg.max_removal_fraction
    )
    if result.skipped or dry_run:
        return result
    if result.removed:
        try:
            st2 = path.stat()
            unchanged = (st2.st_mtime, st2.st_size) == (st.st_mtime, st.st_size) and hide_name(config, read_memory(config)) == before
        except OSError:
            unchanged = False
        if not unchanged:
            result.skipped, result.retry = "memory.md changed while tidying; trying again next time", True
            return result
        folder = config.memory_backups_dir
        folder.mkdir(parents=True, exist_ok=True)
        result.backup = folder / f"memory-{now.strftime('%Y%m%d-%H%M%S')}.md"
        result.backup.write_text(before, encoding="utf-8")
        backups = sorted(folder.glob("memory-*.md"))
        for old in backups[: max(0, len(backups) - max(1, cfg.keep_backups))]:
            with contextlib.suppress(OSError):
                old.unlink()
        write_memory(config, result.new_text)
        result.written = True
    if result.queued:
        review = config.memory_review_path
        existing = review.read_text(encoding="utf-8") if review.exists() else ""
        result.queued = [it for it in result.queued if it not in existing]
        if result.queued:
            body = existing.rstrip() if existing.strip() else REVIEW_HEADER.rstrip()
            review.write_text(body + "\n" + "".join(f"\n- [{now.date().isoformat()}] {it}" for it in result.queued) + "\n", encoding="utf-8")
    for r in result.removed:
        log.info("Memory tidy (tier %d, %s): removed %s", r.tier, r.reason, _quote(r.entry.text, 90))
    for q in result.queued:
        log.info("Memory tidy queued for review: %s", q[:160])
    return result


def read_review_items(config: IppokoConfig) -> list[str]:
    try:
        text = config.memory_review_path.read_text(encoding="utf-8")
    except OSError:
        return []
    name = config.assistant.name.strip() or "Dopa"
    return [ln[2:].strip().replace("{assistant_name}", name) for ln in text.splitlines() if ln.startswith("- ")]

from __future__ import annotations

import hashlib
import json
import logging
import re
import tempfile
import threading
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ippoko.activity import timeline_for_local_hub
from ippoko.audio import adjust_macos_volume
from ippoko.cancel import TurnCancelled, check_cancelled
from ippoko.computer_use import NotDone
from ippoko.config import IppokoConfig, parse_hhmm, read_json, read_memory, write_atomic, write_json_atomic, write_memory
from ippoko.local_llm import CLASSIFIER_SLOT, HUB_SLOT
from ippoko.mac.bridge_link import BridgeLink
from ippoko.mac.control import QUESTION_LASTS_S, MacControl, Report
from ippoko.memory import MemoryStore
from ippoko.models import current as current_model
from ippoko.models import current_local_model
from ippoko.nudges import goals_review_note, is_work_time, unchecked_priorities
from ippoko.pronounce import Pronouncer
from ippoko.registry import ThreadRegistry
from ippoko.reply_stream import ReplyStream
from ippoko.router import discover_projects
from ippoko.screens import capture_screens
from ippoko.t3_client import (
    T3Reply,
    ThreadMessage,
    _awake_from_output,
    _escalate_build_from_output,
    _field,
    _listen_control_from_output,
    _screen_activity_from_output,
    _volume_from_output,
    build_hub_core_prompt,
)
from ippoko.wake_schedule import in_wake_window

if TYPE_CHECKING:
    from ippoko.local_llm import LocalBrain
    from ippoko.mac.link import MacLink

log = logging.getLogger("ippoko.local_hub")

_MAX_HISTORY_MESSAGES = 12
_COMPACT_TURN_THRESHOLD = 600
_CHARS_PER_TOKEN = 3
_ROLLING_CONTEXT_LINES = 6
_VALID_SCHEDULE_STATUSES = ("pending", "active", "done", "skipped")
_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_PLACEHOLDER_LINE_RE = re.compile(r"^-\s*(?:\(.*\)\.?|)$")

_GOAL_SECTIONS: dict[str, str] = {
    "today": "Today's Top Priorities",
    "priorities": "Today's Top Priorities",
    "today's top priorities": "Today's Top Priorities",
    "week": "This Week",
    "this_week": "This Week",
    "this week": "This Week",
    "north_star": "Long-Term / North Star",
    "north star": "Long-Term / North Star",
    "long_term": "Long-Term / North Star",
    "long-term": "Long-Term / North Star",
    "long-term / north star": "Long-Term / North Star",
    "why": "Why It Matters",
    "why_it_matters": "Why It Matters",
    "why it matters": "Why It Matters",
}

_MEMORY_SECTIONS: dict[str, str] = {
    "communication": "Communication Style",
    "communication style": "Communication Style",
    "style": "Communication Style",
    "patterns": "Known Patterns & Excuses",
    "known patterns": "Known Patterns & Excuses",
    "known patterns & excuses": "Known Patterns & Excuses",
    "excuses": "Known Patterns & Excuses",
}

_FILE_ALIASES: dict[str, str] = {
    "goal": "goals",
    "goals": "goals",
    "goals.md": "goals",
    "memory": "memory",
    "memory.md": "memory",
    "schedule": "schedule",
    "schedule.json": "schedule",
    "context": "context",
    "context.md": "context",
    "pronunciation": "pronunciations",
    "pronunciations": "pronunciations",
    "pronunciations.json": "pronunciations",
    "memory_review": "memory_review",
    "memory_review.md": "memory_review",
}


def _compact_markdown(text: str) -> str:
    """Drop template comments above the first `##` section, placeholder bullets and repeated blank lines."""
    out: list[str] = []
    preamble = True
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            preamble = not stripped.startswith("##")
        if _PLACEHOLDER_LINE_RE.match(stripped) or (preamble and stripped.startswith(">")):
            continue
        if stripped or (out and out[-1]):
            out.append(line.rstrip())
    return "\n".join(out).strip()


def _norm(text: str) -> str:
    cleaned = _DATE_RE.sub(" ", text.lower())
    cleaned = re.sub(r"^-\s*(?:\[[ xX]\]\s*)?", "", cleaned)
    return " ".join(re.findall(r"[a-z0-9à-ÿ']+", cleaned))


def _match_score(needle: str, candidate: str) -> float:
    n, c = _norm(needle), _norm(candidate)
    if not n or not c:
        return 0.0
    if n == c:
        return 2.0
    if n in c or c in n:
        return 1.0 + min(len(n), len(c)) / max(len(n), len(c))
    nw, cw = set(n.split()), set(c.split())
    overlap = len(nw & cw) / max(1, min(len(nw), len(cw)))
    return overlap if overlap >= 0.5 else 0.0


def _best_line_index(lines: list[str], match: str, *, only_unchecked: bool = False) -> int | None:
    best_idx, best_score = None, 0.0
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped.startswith("- "):
            continue
        if only_unchecked and not re.match(r"^-\s*\[\s*\]\s+", stripped):
            continue
        score = _match_score(match, stripped)
        if score > best_score:
            best_idx, best_score = idx, score
    return best_idx


def _section_bounds(lines: list[str], heading: str) -> tuple[int, int] | None:
    target = heading.lower().strip()
    start = None
    for idx, line in enumerate(lines):
        if line.lstrip().startswith("##"):
            title = line.lstrip("#").strip().lower()
            if title == target or target in title or title in target:
                start = idx
                break
    if start is None:
        return None
    end = len(lines)
    for idx in range(start + 1, len(lines)):
        if lines[idx].lstrip().startswith("#"):
            end = idx
            break
    return start, end


def _insert_bullet_in_section(lines: list[str], heading: str, bullet: str, *, dedupe_text: str) -> tuple[list[str], bool]:
    bounds = _section_bounds(lines, heading)
    if bounds is None:
        out = list(lines)
        if out and out[-1].strip():
            out.append("")
        out.extend([f"## {heading}", bullet])
        return out, True
    start, end = bounds
    body = lines[start + 1 : end]
    want = _norm(dedupe_text)
    if want and any(_norm(ln) == want for ln in body if ln.strip().startswith("-")):
        return lines, False
    filtered = [ln for ln in body if not _PLACEHOLDER_LINE_RE.match(ln.strip())]
    while filtered and not filtered[-1].strip():
        filtered.pop()
    filtered.append(bullet)
    if end < len(lines):
        filtered.append("")
    return lines[: start + 1] + filtered + lines[end:], True


def _update_goals(config: IppokoConfig, action: str, item: dict[str, Any], today: str) -> str | None:
    path = config.goals_path
    text = path.read_text(encoding="utf-8") if path.exists() else "# My Goals\n"
    lines = text.splitlines()
    if action in ("add", "append"):
        body = str(item.get("text") or item.get("goal") or item.get("title") or "").strip()
        if not body:
            return None
        sec_key = str(item.get("section") or "today").strip().lower()
        heading = _GOAL_SECTIONS.get(sec_key, "Today's Top Priorities")
        dated = body if _DATE_RE.search(body) else f"{body} ({today})"
        bullet = f"- [ ] {dated}" if heading == "Today's Top Priorities" else f"- {dated}" if heading == "This Week" else f"- {body}"
        updated, changed = _insert_bullet_in_section(lines, heading, bullet, dedupe_text=body)
        if not changed:
            return None
        write_atomic(path, "\n".join(updated).rstrip() + "\n")
        return f"goals.md: added '{body}' under {heading}"
    if action in ("complete", "done", "check"):
        match = str(item.get("match") or item.get("text") or item.get("title") or "").strip()
        if not match:
            return None
        idx = _best_line_index(lines, match, only_unchecked=True)
        if idx is None:
            return None
        lines[idx] = re.sub(r"^(\s*-\s*)\[\s*\]", r"\1[x]", lines[idx], count=1)
        write_atomic(path, "\n".join(lines).rstrip() + "\n")
        return f"goals.md: completed '{match}'"
    if action in ("remove", "delete"):
        match = str(item.get("match") or item.get("text") or item.get("title") or "").strip()
        if not match:
            return None
        idx = _best_line_index(lines, match)
        if idx is None:
            return None
        removed = lines.pop(idx).strip()
        write_atomic(path, "\n".join(lines).rstrip() + "\n")
        return f"goals.md: removed '{removed[:60]}'"
    return None


def archive_done_goals(config: IppokoConfig, today: str) -> int:
    """Move checked-off goals to goals_done.md. Run at the start of a day, so they were all done on an earlier one."""
    path = config.goals_path
    if not path.exists():
        return 0
    lines = path.read_text(encoding="utf-8").splitlines()
    done = [ln.strip() for ln in lines if re.match(r"^\s*-\s*\[[xX]\]", ln)]
    if not done:
        return 0
    archive = config.goals_done_path
    old = archive.read_text(encoding="utf-8").rstrip() + "\n" if archive.exists() else "# Done Goals\n"
    write_atomic(archive, old + f"\n## Archived {today}\n" + "\n".join(done) + "\n")
    write_atomic(path, "\n".join(ln for ln in lines if ln.strip() not in done).rstrip() + "\n")
    return len(done)


def _update_memory(config: IppokoConfig, action: str, item: dict[str, Any], today: str) -> str | None:
    text = read_memory(config) if config.memory_path.exists() else "# Ippoko Memory & Working Style\n"
    lines = text.splitlines()
    if action in ("add", "append"):
        body = str(item.get("text") or item.get("note") or "").strip()
        if not body:
            return None
        sec_key = str(item.get("section") or "patterns").strip().lower()
        heading = _MEMORY_SECTIONS.get(sec_key, "Known Patterns & Excuses")
        dated = body if _DATE_RE.search(body) else f"{body} ({today})"
        updated, changed = _insert_bullet_in_section(lines, heading, f"- {dated}", dedupe_text=body)
        if not changed:
            return None
        write_memory(config, "\n".join(updated).rstrip() + "\n")
        return f"memory.md: added '{body[:60]}'"
    if action in ("replace", "update"):
        match = str(item.get("match") or "").strip()
        body = str(item.get("text") or item.get("note") or "").strip()
        if not body:
            return None
        dated = body if _DATE_RE.search(body) else f"{body} ({today})"
        idx = _best_line_index(lines, match) if match else None
        if idx is not None:
            lines[idx] = f"- {dated}"
            write_memory(config, "\n".join(lines).rstrip() + "\n")
            return f"memory.md: updated '{body[:60]}'"
        updated, changed = _insert_bullet_in_section(lines, "Known Patterns & Excuses", f"- {dated}", dedupe_text=body)
        if not changed:
            return None
        write_memory(config, "\n".join(updated).rstrip() + "\n")
        return f"memory.md: added '{body[:60]}'"
    if action in ("remove", "delete"):
        match = str(item.get("match") or item.get("text") or "").strip()
        if not match:
            return None
        idx = _best_line_index(lines, match)
        if idx is None:
            return None
        removed = lines.pop(idx).strip()
        write_memory(config, "\n".join(lines).rstrip() + "\n")
        return f"memory.md: removed '{removed[:60]}'"
    return None


def _clean_block(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    t = parse_hhmm(str(raw.get("time") or ""))
    title = str(raw.get("title") or raw.get("text") or "").strip()
    if t is None or not title:
        return None
    status = str(raw.get("status") or "pending").strip().lower()
    if status not in _VALID_SCHEDULE_STATUSES:
        status = "pending"
    block: dict[str, Any] = {"time": f"{t.hour:02d}:{t.minute:02d}", "title": title, "status": status}
    if raw.get("duration_min") is not None:
        try:
            dur = int(raw["duration_min"])
            block["duration_min"] = max(5, min(480, dur))
        except (TypeError, ValueError):
            pass
    if notes := str(raw.get("notes") or "").strip():
        block["notes"] = notes
    return block


def _find_block_index(blocks: list[dict[str, Any]], match: str) -> int | None:
    if not match:
        return None
    t = parse_hhmm(match)
    if t is not None:
        hhmm = f"{t.hour:02d}:{t.minute:02d}"
        for idx, b in enumerate(blocks):
            if str(b.get("time") or "").strip() == hhmm:
                return idx
    best_idx, best_score = None, 0.0
    for idx, b in enumerate(blocks):
        score = _match_score(match, str(b.get("title") or ""))
        if score > best_score:
            best_idx, best_score = idx, score
    return best_idx


def _update_schedule(config: IppokoConfig, memory: MemoryStore, action: str, item: dict[str, Any], today: str) -> str | None:
    data = memory.read_schedule()
    blocks: list[dict[str, Any]] = [b for b in data.get("blocks") or [] if isinstance(b, dict)]
    if data.get("date") and data["date"] != today:
        blocks = []
    data["date"] = today

    if action == "clear":
        write_json_atomic(config.schedule_path, {"date": today, "blocks": []})
        return "schedule.json: cleared blocks"
    if action in ("set_blocks", "replace"):
        raw_blocks = item.get("blocks")
        if not isinstance(raw_blocks, list):
            return None
        cleaned = [b for b in (_clean_block(x) for x in raw_blocks) if b is not None]
        cleaned.sort(key=lambda b: b["time"])
        write_json_atomic(config.schedule_path, {"date": today, "blocks": cleaned})
        return f"schedule.json: set {len(cleaned)} block(s)"
    if action in ("add", "append"):
        block = _clean_block(item)
        if block is None:
            return None
        existing = next(
            (i for i, b in enumerate(blocks) if b.get("time") == block["time"] and _norm(str(b.get("title") or "")) == _norm(block["title"])),
            None,
        )
        if existing is not None:
            blocks[existing].update(block)
        else:
            blocks.append(block)
        blocks.sort(key=lambda b: str(b.get("time") or ""))
        write_json_atomic(config.schedule_path, {"date": today, "blocks": blocks})
        return f"schedule.json: added {block['time']} {block['title']}"
    if action in ("update", "complete", "done", "skip", "start"):
        match = str(item.get("match") or item.get("title") or item.get("time") or "").strip()
        idx = _find_block_index(blocks, match)
        if idx is None:
            return None
        b = blocks[idx]
        status_from_action = {"complete": "done", "done": "done", "skip": "skipped", "start": "active"}.get(action)
        status = str(item.get("status") or status_from_action or "").strip().lower()
        if status in _VALID_SCHEDULE_STATUSES:
            b["status"] = status
        if item.get("time") and (t := parse_hhmm(str(item["time"]))) is not None:
            b["time"] = f"{t.hour:02d}:{t.minute:02d}"
        if item.get("title") and str(item["title"]).strip() and match != str(item["title"]).strip():
            b["title"] = str(item["title"]).strip()
        if item.get("duration_min") is not None:
            try:
                b["duration_min"] = max(5, min(480, int(item["duration_min"])))
            except (TypeError, ValueError):
                pass
        if "notes" in item and item["notes"] is not None:
            b["notes"] = str(item["notes"]).strip()
        blocks.sort(key=lambda blk: str(blk.get("time") or ""))
        write_json_atomic(config.schedule_path, {"date": today, "blocks": blocks})
        return f"schedule.json: updated {b.get('title', match)}"
    if action in ("remove", "delete"):
        match = str(item.get("match") or item.get("title") or item.get("time") or "").strip()
        idx = _find_block_index(blocks, match)
        if idx is None:
            return None
        removed = blocks.pop(idx)
        write_json_atomic(config.schedule_path, {"date": today, "blocks": blocks})
        return f"schedule.json: removed {removed.get('title', match)}"
    return None


def _update_context(registry: ThreadRegistry, action: str, item: dict[str, Any], now: datetime) -> str | None:
    if action not in ("add", "append", "note"):
        return None
    text = str(item.get("text") or item.get("note") or "").strip()
    if not text:
        return None
    registry.append_context_note(text, now=now)
    return f"context.md: noted '{text[:60]}'"


def _update_pronunciations(config: IppokoConfig, action: str, item: dict[str, Any]) -> str | None:
    pron = Pronouncer(config.pronunciations_path)
    if action in ("set", "add", "update"):
        word = str(item.get("word") or item.get("key") or "").strip()
        said = str(item.get("said") or item.get("respelling") or item.get("pronunciation") or item.get("value") or "").strip()
        if not word or not said:
            return None
        pron.save_word(word, said)
        return f"pronunciations.json: {word} -> {said}"
    if action in ("remove", "delete"):
        word = str(item.get("word") or item.get("match") or item.get("key") or "").strip()
        if not word or not pron.remove_word(word):
            return None
        return f"pronunciations.json: removed {word}"
    return None


def _update_memory_review(config: IppokoConfig, action: str, item: dict[str, Any]) -> str | None:
    if action not in ("remove", "delete", "resolve"):
        return None
    path = config.memory_review_path
    if not path.exists():
        return None
    match = str(item.get("match") or item.get("text") or "").strip()
    if not match:
        return None
    lines = path.read_text(encoding="utf-8").splitlines()
    idx = _best_line_index(lines, match)
    if idx is None:
        return None
    lines.pop(idx)
    write_atomic(path, "\n".join(lines).rstrip() + "\n")
    return f"memory_review.md: resolved '{match[:60]}'"


def apply_file_updates(
    updates: Any,
    config: IppokoConfig,
    memory: MemoryStore,
    registry: ThreadRegistry,
    *,
    now: datetime | None = None,
) -> list[str]:
    if isinstance(updates, dict):
        updates = [updates]
    if not isinstance(updates, list):
        return []
    now = now or datetime.now()
    today = now.date().isoformat()
    applied: list[str] = []
    for raw in updates:
        if not isinstance(raw, dict):
            continue
        target = _FILE_ALIASES.get(str(raw.get("file") or raw.get("target") or "").strip().lower(), "")
        action = str(raw.get("action") or raw.get("op") or "").strip().lower()
        if not target or not action:
            continue
        try:
            note: str | None = None
            if target == "goals":
                note = _update_goals(config, action, raw, today)
            elif target == "memory":
                note = _update_memory(config, action, raw, today)
            elif target == "schedule":
                note = _update_schedule(config, memory, action, raw, today)
            elif target == "context":
                note = _update_context(registry, action, raw, now)
            elif target == "pronunciations":
                note = _update_pronunciations(config, action, raw)
            elif target == "memory_review":
                note = _update_memory_review(config, action, raw)
            if note:
                applied.append(note)
                log.info("Local hub file update: %s", note)
        except Exception as exc:
            log.warning("Skipping invalid file update %r: %s", raw, exc)
    return applied


def _extract_balanced_object(text: str) -> str | None:
    start = text.find("{")
    if start < 0:
        return None
    depth, in_str, esc = 0, False, False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return None


_REPLY_KEYS = (
    "speak", "listen_mode", "session_timeout_sec", "pause_tolerance_sec", "checkin_phrase", "volume", "awake_confirmed",
    "quiet_until", "screen_activity", "escalate_build", "file_updates", "thread_message",
)
_REPLY_KEY = f"(?:{'|'.join(_REPLY_KEYS)})"
_CONTROL_TOKEN = re.compile(r"</?s>|\[/?(?:INST|TOOL_CALLS|AVAILABLE_TOOLS|SYSTEM_PROMPT)\]|<\|[a-z_]+\|>")
_UNQUOTED_KEY = re.compile(rf"([{{,]\s*)({_REPLY_KEY})(\s*:)")
_SPEAK_START = re.compile(r"""["“”]?\bspeak["“”]?\s*:\s*["“”]""")
_SPEAK_END = re.compile(rf"""["“”]\s*(?:,\s*["“”]?{_REPLY_KEY}["“”]?\s*:|\}}|$)""")
_JSON_TAIL = re.compile(rf"""(?:```(?:json)?\s*)?\{{\s*["“”]?{_REPLY_KEY}["“”]?\s*:.*""", re.DOTALL)
# The next key after a `speak` that lost its closing quote or comma. It needs a JSON value: people do say '"volume": up'.
_NEXT_KEY = re.compile(
    rf"""(?:["“”]\s*[,\n]\s*{_REPLY_KEY}|["“”]?\s*,?\s*["“”]{_REPLY_KEY}["“”])\s*:"""
    r"""\s*(?:["“”{\[\d]|(?:true|false|null|conversation|extended_think|confirm|standby)\b).*""",
    re.DOTALL,
)
_LOST_REPLY = "Sorry, I lost my train of thought. Say that again?"


def _before_control_tokens(text: str) -> str:
    """What the model said before it ran past the end of its turn."""
    return next((part.strip() for part in _CONTROL_TOKEN.split(text) if part.strip()), "")


def speakable(text: str) -> str:
    """The words to say from a reply that may be, or end in, broken JSON. Never returns the JSON itself."""
    text = _before_control_tokens(text)
    if start := _SPEAK_START.search(text):
        rest = text[start.end():]
        end = _SPEAK_END.search(rest)
        text = (rest[: end.start()] if end else rest).replace("\\n", "\n").replace('\\"', '"')
    text = _NEXT_KEY.sub("", _JSON_TAIL.sub("", text)).strip()
    return _LOST_REPLY if not text or text.startswith("{") else text


# A fence line with its language tag ("```json", "``` json-ld"), or a fence mark inside a line
_FENCE = re.compile(r"^[ \t]*```[ \t]*[\w+.-]*[ \t]*$|```", re.MULTILINE)
# A line that opens more JSON, with the bare language label some models write above it
_JSON_START = re.compile(r"^[ \t]*(?:json[ \t]*\n[ \t]*)?[\[{]", re.MULTILINE | re.IGNORECASE)


def dropped_prose(raw: str, out: dict[str, Any]) -> str:
    """
    Words a model wrote outside `speak`: under a key it made up ("scenario", "story"), or after the JSON closed. Roleplay
    models do both: a one-line teaser in `speak`, then the story where nobody reads it aloud.
    """
    extra = [v.strip() for k, v in out.items() if k not in _REPLY_KEYS and isinstance(v, str) and len(v.split()) > 5]
    text = _before_control_tokens(raw)
    if (obj := _extract_balanced_object(text)) is not None:
        tail = _FENCE.sub("", text[text.find(obj) + len(obj) :])
        tail = _JSON_START.split(tail, 1)[0].strip()
        if len(tail.split()) > 5:
            extra.append(tail)
    return "\n\n".join(extra)


_OBJECT_TOKEN = re.compile(r'"(?:[^"\\]|\\.)*\\?(?:"|$)|[{}\[\]]|\bspeak\b', re.DOTALL)
# Up to the first quote that may end the string, and never half an escape sequence
_STRING_START = re.compile(r"""(?:[^"“”\\]|[“”](?!\s*(?:[,}]|$))|\\u[0-9a-fA-F]{4}|\\[^u])*""")
_SENTENCE_GAP = re.compile(r"(?<=[.!?])\s+(?=\S)")
_ABBREVIATION_END = re.compile(r"(?:\b(?:mr|mrs|ms|dr|prof|st|jr|sr|vs|etc|approx|\w|\d+)|\.\w)\.$", re.IGNORECASE)


def streamed_sentences(raw: str) -> list[str]:
    """
    The finished sentences of `speak` in a reply that is still being written. Joined, they are the start of what `speakable`
    makes of the whole reply. Anything odd (a stray quote, code, JSON inside the words) ends the list: better late than wrong.
    """
    text, depth, start = _before_control_tokens(raw), 0, None
    for token in _OBJECT_TOKEN.finditer(text):
        if depth == 1 and (start := _SPEAK_START.match(text, token.start())):
            break
        if token[0] in "{[":
            depth += 1
        elif token[0] in "}]":
            depth -= 1
    if not start:
        return []
    try:
        speak = json.loads(f'"{_STRING_START.match(text, start.end())[0]}"', strict=False)
    except json.JSONDecodeError:
        return []
    speak = _NEXT_KEY.sub("", speak.partition("{")[0]).lstrip()
    sentences: list[str] = []
    begin = 0
    for gap in _SENTENCE_GAP.finditer(speak):
        said = speak[: gap.start()]
        unclosed = said.count("`") % 2 or said.count("[") != said.count("]")
        if not unclosed and not _ABBREVIATION_END.search(said):
            sentences.append(speak[begin : gap.start()])
            begin = gap.start()
    return sentences


def parse_hub_json(raw: str) -> dict[str, Any] | None:
    text = _before_control_tokens(raw or "")
    if not text:
        return None
    fenced = re.match(r"^```(?:json)?\s*\n(.*?)\n```\s*$", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    candidates = [text]
    if (balanced := _extract_balanced_object(text)) and balanced != text:
        candidates.append(balanced)
    for cand in candidates:
        no_trailing_commas = re.sub(r",\s*([}\]])", r"\1", cand)
        for attempt in (cand, no_trailing_commas, _UNQUOTED_KEY.sub(r'\1"\2"\3', no_trailing_commas)):
            try:
                parsed = json.loads(attempt, strict=False)  # models put real line breaks inside strings
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                return parsed
    return None


def _known_project_aliases(config: IppokoConfig) -> str:
    names = sorted({pm.name for pm in discover_projects(config).values() if not pm.is_scratch})
    return ", ".join(names[:14]) if names else "(none)"


def build_local_hub_system_prompt(config: IppokoConfig) -> str:
    core = build_hub_core_prompt(
        config,
        runtime_note=f"You run on {current_local_model(config).label}, local. Builds run on {current_model(config).label}, not you (memory.md may be stale).",
    )
    projects = _known_project_aliases(config)
    return f"""{core}

ONE JSON: speak, listen_mode, rest if needed.
listen_mode: conversation|extended_think (plans)|confirm (yes/no)|standby (ONLY if told quiet/talking to others, NEVER check-ins/goodbyes)
session_timeout_sec, pause_tolerance_sec, checkin_phrase: rarely
volume: "up"|"down"|"max"|"*2" (double)|"*1.5" (+50%)|"*0.5" (half)|"+N"|"-N" (points)|"0"-"100" sets Mac volume; never claim it without this or say you can't
awake_confirmed: true = out of bed, false = in bed; "good morning" is neither
quiet_until: "HH:MM" (24h) for promised breaks
escalate_build: REQUIRED now, no confirming, to write/fix/build code. Projects: {projects}
file_updates: list, ONLY when user asks to save/change/remember (never log arguments/assumptions):
"file":"goals" add(section today|week|north_star|why, text), complete(match)
"file":"memory" add(text), replace(match, text)
"file":"schedule" add(time, title, duration_min, notes), update(match, status done|active|skipped)
"file":"context" add(text)
"file":"pronunciations" set(word, said), remove(word)
all, memory_review: remove(match)
CHECK-INS: screen_activity work|non_work|unclear; judge screens, not checkboxes. Editors/terminals/T3/résumé = work; music OK; if working, cheer, never say no progress.
GROUNDING: never invent screen text, calendar events, error messages, names or UI actions that are not in the notes above. Never claim you clicked, typed, opened or updated anything on screen unless [What already happened before your reply] says it was done.

Format only (placeholders, not real tasks):
{{"speak":"<short reply>","listen_mode":"conversation"}}
{{"speak":"<short reply>","listen_mode":"conversation","file_updates":[{{"file":"<file>","action":"<action>","text":"<what the user asked to save>"}}]}}"""


def build_tool_planner_prompt(config: IppokoConfig) -> str:
    return f"""You pick actions for a Mac voice assistant. Another model writes the spoken reply, so never answer, log or describe what the user said. Judge ONLY the last "User:" line (speech recognition, may be garbled).
Return ONE JSON object with only the actions that line orders. Questions, chat, jokes, stories, roleplay, flirting, feelings, complaints, greetings, thanks and the user's own work need no action: return {{}}.

volume: ONLY when told to change loudness: "up" (a bit louder)|"down" (a bit quieter)|"max"|"*2" (double)|"*0.5" (half)|"+50%"|"-30%"|"+10"|"-10" (points)|"40" (exact level)
escalate_build: {{"task","project"}} ONLY when told to write, fix or build code, or when they accept the assistant's offer to. "I'm coding" or "I'm building X" is their own work: {{}}. Projects: {_known_project_aliases(config)}
send_to_thread: "<title from [Build threads]>" when told to send, pass on, forward or tell something to a build thread, worker or agent that already exists, finished ones too. New work is escalate_build
awake_confirmed: true ONLY for "I'm up", "out of bed" or "at my desk"; false for "still in bed" or "not up". "good morning" is neither: {{}}
file_updates: list, ONLY when told to add, save, change, complete or remember something, never to log a chat, request or mood:
"file":"goals" add(section today|week|north_star|why, text) ONLY when told to add a goal or answering the assistant's question about goals; a goal is a task still to do ("Apply to Sony"), never a past or passing action. complete(match) when they say they did one of the [Open goals]. Their news ("I applied to 3 jobs", "grabbing coffee") is no goal: {{}}
"file":"memory" add(text), replace(match, text)
"file":"schedule" add(time "HH:MM", title, duration_min), update(match, time, status done|active|skipped)
"file":"context" add(text)
"file":"pronunciations" set(word, said), remove(word)
all, memory_review: remove(match)

User: What do you think about lizards?
{{}}
User: Add a goal to call Ana, say Nguyen as Win.
{{"file_updates":[{{"file":"goals","action":"add","text":"Call Ana"}},{{"file":"pronunciations","action":"set","word":"Nguyen","said":"Win"}}]}}
User: Good morning!
{{}}
User: I called Ana, mark it done.
{{"file_updates":[{{"file":"goals","action":"complete","match":"Call Ana"}}]}}
[Open goals: Apply to Sony; Keep improving Ippoko]
User: I already applied to Sony.
{{"file_updates":[{{"file":"goals","action":"complete","match":"Apply to Sony"}}]}}
[Open goals: Keep improving Ippoko]
User: I applied to multiple jobs and finished the project.
{{}}
User: I'm gonna go grab some coffee.
{{}}
[Previous turn, already handled | User: good morning | Assistant: Want to keep "Job apps" for today, or drop it?]
User: drop it
{{"file_updates":[{{"file":"goals","action":"remove","match":"Job apps"}}]}}
User: Make the system volume 2x louder.
{{"volume":"*2"}}
User: I'm building my site, stop nagging me.
{{}}
User: Speak up and fix the Ippoko menu.
{{"volume":"up","escalate_build":{{"task":"Fix the Ippoko menu","project":"ippoko"}}}}
User: Fix the login bug in Ippoko.
{{"escalate_build":{{"task":"Fix the login bug in Ippoko","project":"ippoko"}}}}
[Build threads: "Build: Fix the Ippoko menu" (ippoko, running)]
User: Tell the menu build to add a test too.
{{"send_to_thread":"Build: Fix the Ippoko menu"}}
[Build threads: "Build: Draw a logo" (scratch, completed)]
[Previous turn, already handled | User: describe it | Assistant: A red fox on a green hill, flat vector, 512 square.]
User: Send that to the build thread, not to me.
{{"send_to_thread":"Build: Draw a logo"}}
[Build threads: "Build: Draw a logo" (scratch, completed)]
User: How's the logo coming along?
{{}}
User: 20 percent quieter.
{{"volume":"-20%"}}
User: Tell me a story.
{{}}
User: I'm out of bed.
{{"awake_confirmed":true}}
User: What's next today?
{{}}"""


GOAL_ADD_JUDGE_PROMPT = """A voice assistant keeps the user's goal list. Read the assistant's previous line and what the user just said (speech recognition, may be garbled). Did the user ask for a NEW goal on the list?

Reply with exactly one word:
goal   they tell it to add or set a goal, priority or task for today, this week or long term, or name their goals when the assistant asked for them
news   anything else: what they did, are doing or are about to do ("I applied to Sony", "grabbing coffee", "closing Facebook"), checking a goal off, chat

Examples:
User: add a goal to call Ana -> goal
Assistant: What are your top priorities today? / User: apply to two jobs and fix the orb -> goal
User: this week I want to ship the updater -> goal
User: I already applied to Sony -> news
User: I'm gonna grab some coffee -> news
User: I finished the project and made a summary of my month -> news
User: I'm closing Facebook, okay? -> news"""


def _is_goal_add(update: Any) -> bool:
    return (
        isinstance(update, dict)
        and _FILE_ALIASES.get(str(update.get("file") or "").strip().lower()) == "goals"
        and str(update.get("action") or "").strip().lower() in ("add", "append")
    )


SAVE_JUDGE_PROMPT = """A voice assistant keeps the user's goals, schedule, memory notes and word pronunciations. Read the assistant's previous line and what the user just said (speech recognition, may be garbled). Did the user order a change to them?

Reply with exactly one word:
save   the user tells it to add, save, remember, note, change, complete, skip or remove something, says a goal or block is done, corrects how a word is said, or accepts the assistant's offer to save
chat   anything else: questions about them, requests to talk, jokes, roleplay, feelings, complaints, thanks, unclear text

Examples:
User: add a goal to call Ana -> save
User: remember that I hate mushrooms -> save
User: I finished the résumé, check it off -> save
User: move lunch to one -> save
User: skip the gym block -> save
User: it's pronounced Keev -> save
Assistant: Want me to save that plan? / User: yeah -> save
Assistant: Added calling Ana. / User: thanks, now tell me a joke -> chat
User: what's on my schedule -> chat
User: what's next -> chat
User: did I get anything done today -> chat
User: you're so annoying today -> chat
User: I'm worried about my goals -> chat
User: pretend you're a knight -> chat"""


SEND_JUDGE_PROMPT = """A voice assistant can pass messages to its background build threads (coding or art agents). Read the assistant's previous line and what the user just said (speech recognition, may be garbled). Did the user order something sent to a build thread?

Reply with exactly one word:
send   they tell it to send, pass on, forward or tell something to a build thread, worker or agent, or complain it wasn't sent
chat   anything else: asking how a build is going, chat, praise, roleplay, feelings, new work for a new build

Examples:
User: send that to the build thread -> send
User: tell the orb build to add a test too -> send
User: you didn't send anything to the build thread -> send
Assistant: Want me to pass that to the logo build? / User: yes -> send
User: how's the image coming along? -> chat
User: is the build done yet? -> chat
User: I love that description -> chat
User: fix the login bug in Ippoko -> chat"""


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


_JSON_REPAIR_PROMPT = (
    "Convert the assistant's reply into ONE valid JSON object with required keys `speak` (string) and "
    "`listen_mode` (conversation|extended_think|confirm|standby), plus any applicable optional keys "
    "(`awake_confirmed`, `quiet_until`, `screen_activity`, `volume`, `escalate_build`, `file_updates`). "
    "Output ONLY the JSON object."
)


NUDGE_COOLDOWN_TURNS = 3
REPLY_JSON_TOKENS = 100  # the reply's JSON keys and quotes, on top of `reply_max_tokens`
_PACING_NOTE = (
    "[Pacing: Stay strictly on the user's current command or topic. Do not nudge about work, goals, wake-up, or phone "
    "unless the user explicitly asks about them.]"
)

_EXECUTED_NOTE = (
    "[What already happened before your reply:\n{results}\nReply briefly and plainly from these facts. What is done is ALREADY "
    "done: never say 'let me do that' or 'increasing volume'. If an action failed, timed out, was stopped, or was not done, "
    "say plainly that it did not happen and why; never claim or imply it succeeded.]"
)
_UNMET_NOTE = (
    "[If they just ordered something done on their Mac: no action fit it and nothing was done. Say plainly that you "
    "couldn't do it. Never say or imply you clicked, typed, opened, changed or updated anything. If they were just "
    "talking, ignore this.]"
)
_SEND_TO_THREAD_NOTE = (
    "[You are sending a message to the build thread \"{title}\". It can't see this chat: put the complete message for "
    "it in `thread_message`, with every detail it needs from this conversation. In `speak`, tell the user you sent it.]"
)
_BUILD_STARTED_NOTE = (
    "[The build has only just started and will take a while: nothing is fixed or built yet. Say you started it and will "
    "report back when it finishes.]"
)


ON_REQUEST_SCREENSHOT_MIN_PX = 1600

_SCREEN_NOTE = (
    "[They asked you to look at their screen. Screenshots of every display were taken just now and an on-device "
    "model described them (you don't get the images). Answer only from this, and give your honest opinion. If it "
    "doesn't show what they asked about, say you can't see it there:\n{notes}]"
)
_NO_SCREEN_NOTE = (
    "[They asked you to look at their screen, but no screenshot could be read just now (no Screen Recording "
    "permission, or the vision model is off). Say so plainly; never pretend you can see it or say you're looking.]"
)

_DAY_NOTE = (
    "[Their day so far, recorded on this Mac. It shows where they were, not what they got done, and may have gaps. "
    "Answer their question from it, with no judging or pushing:\n{timeline}]"
)


class LocalVoiceHub:
    def __init__(
        self,
        config: IppokoConfig,
        memory: MemoryStore,
        registry: ThreadRegistry,
        brain: LocalBrain,
        link: MacLink | None = None,
        *,
        on_status: Callable[[str], None] = lambda _s: None,
    ) -> None:
        self.config = config
        self.memory = memory
        self.registry = registry
        self.brain = brain
        self.mac = MacControl(
            config,
            brain,
            link or BridgeLink(),
            set_volume=self._change_volume,
            projects=lambda: _known_project_aliases(config),
            on_status=on_status,
        )
        self._lock = threading.Lock()
        self._history: list[dict[str, str]] = []
        self._turn_count = 0
        self._turns_since_nudge = 0
        self._date = ""
        self._compacting: set[tuple[str, str]] = set()
        self._last_turn_silent = False  # the last turn was done on screen, so its question, if any, was answered
        self._load_session()
        self._warm_hash = ""
        self._prewarm_inflight = threading.Event()

    def reset(self) -> None:
        self.mac.drop_question()
        self.mac.clear_recent()
        with self._lock:
            self._history.clear()
            self._compacting.clear()
            self._turn_count = 0
            self._turns_since_nudge = 0
            self._date = ""
            self._last_turn_silent = False
            self._save_session()

    def _load_session(self) -> None:
        """Pick the conversation up where it was: a restart doesn't undo what was said, and the usual rules still apply."""
        saved = read_json(self.config.hub_session_path, {})
        history = saved.get("history") if isinstance(saved, dict) else None
        if not isinstance(history, list) or len(history) % 2 != 0:
            return
        trimmed = history[-_MAX_HISTORY_MESSAGES:]
        for i in range(0, len(trimmed), 2):
            u, a = trimmed[i], trimmed[i + 1]
            if not (isinstance(u, dict) and u.get("role") == "user" and isinstance(u.get("content"), str)):
                return
            if not (isinstance(a, dict) and a.get("role") == "assistant" and isinstance(a.get("content"), str)):
                return
            try:
                parsed = json.loads(a["content"])
            except json.JSONDecodeError:
                return
            if not (isinstance(parsed, dict) and isinstance(parsed.get("speak"), str)):
                return
        try:
            turn_count = max(0, int(saved.get("turn_count") or 0))
            turns_since_nudge = max(0, int(saved.get("turns_since_nudge") or 0))
        except (TypeError, ValueError):
            return
        self._history = trimmed
        self._turn_count = turn_count
        self._turns_since_nudge = turns_since_nudge
        self._date = str(saved.get("date") or "")
        if self._history:
            log.info("Resumed the conversation from %s (%d turns)", self._date, self._turn_count)

    def _save_session(self) -> None:
        try:
            write_json_atomic(self.config.hub_session_path, {
                "date": self._date, "turn_count": self._turn_count, "turns_since_nudge": self._turns_since_nudge,
                "history": self._history,
            })
        except OSError as exc:
            log.warning("Couldn't save the conversation (%s); a restart will forget it.", exc)

    def _needs_rollover(self, now: datetime) -> bool:
        today = now.date().isoformat()
        if not self._date:
            return False
        if self._date != today:
            return True
        return self._turn_count >= max(5, self.config.routing.hub_max_turns)

    def _compact_history(self, now: datetime) -> None:
        if self._turn_count < 3 or not self._history:
            return
        log.info("Compacting local Voice Hub session (%d turns) into context.md", self._turn_count)
        transcript = "\n".join(f"{m['role']}: {m['content'][:220]}" for m in self._history[-10:])
        msgs = [
            {
                "role": "system",
                "content": (
                    "Summarize the key open loops, decisions, and personal context from this voice session in "
                    "1 to 2 crisp sentences (plain text, under 220 characters)."
                ),
            },
            {"role": "user", "content": transcript},
        ]
        try:
            summary = self.brain.chat(msgs, max_tokens=80, temperature=0.0, json_object=False, slot=CLASSIFIER_SLOT)
            if summary and summary.strip():
                self.registry.append_context_note(f"Local hub summary: {summary.strip()[:220]}", now=now)
                self.registry.record_usage("compaction", now=now)
        except Exception as exc:
            log.debug("Local hub compaction skipped (%s)", exc)

    def _threads_brief(self) -> str:
        active = self.registry.list_active_workers()
        active_ids = {t.thread_id for t in active}
        finished = [t for t in self.registry.list_threads(include_hub=False) if t.thread_id not in active_ids][:1]
        focus = self.registry.get_focus()
        return "\n".join(
            f"- {t.title} ({t.project_name}, {t.status})"
            f"{' [FOCUSED]' if focus and focus.thread_id == t.thread_id else ''}"
            f"{f' [{t.thread_id}]' if t.thread_id in active_ids else ''}"
            f"{f' — {t.summary}' if t.summary else ''}"
            for t in (*active, *finished)
        ) or "(none)"

    def _live_context_parts(self, now: datetime) -> tuple[str, str]:
        full = self.memory.build_context_header(now, include_full_files=True)
        time_line, _, files_block = full.partition("\n\n")
        files_block = _compact_markdown(files_block)
        rolling_lines = [ln for ln in self.registry.read_rolling_context().splitlines() if ln.strip()]
        rolling = "\n".join(rolling_lines[-_ROLLING_CONTEXT_LINES:]) or "(empty)"
        threads = self._threads_brief()
        stable_parts = [p for p in (files_block, f"### Rolling Context\n{rolling}", f"### Tracked Worker Threads\n{threads}") if p]
        return "\n\n".join(stable_parts), time_line

    def _live_context(self, now: datetime) -> str:
        stable, time_line = self._live_context_parts(now)
        return f"{time_line}\n\n{stable}" if stable else time_line

    def _build_system_content(self, now: datetime) -> tuple[str, str, str]:
        system_prompt = build_local_hub_system_prompt(self.config)
        stable_ctx, time_header = self._live_context_parts(now)
        return system_prompt, f"{system_prompt}\n\n{stable_ctx}" if stable_ctx else system_prompt, time_header

    def invalidate_warm_cache(self) -> None:
        self._warm_hash = ""
        if (clear := getattr(self.brain, "clear_prompt_cache", None)) is not None:
            clear()

    def prewarm(self, *, now: datetime | None = None) -> bool:
        """Load the current system prompt into the hub's KV cache; False when it is already there (or loading)."""
        if not self.config.local_llm.enabled or self._prewarm_inflight.is_set():
            return False
        system_prompt, system_content, _ = self._build_system_content(now or datetime.now())
        digest = _digest(system_content)
        if digest == self._warm_hash:
            return False
        self._prewarm_inflight.set()
        try:
            with self._lock:
                if digest == self._warm_hash:
                    return False
                res = self.brain.chat(
                    [{"role": "system", "content": system_content}, {"role": "user", "content": "hi"}],
                    max_tokens=1,
                    temperature=0.0,
                    cache_key=system_prompt,
                    slot=HUB_SLOT,
                )
                if res is None:
                    return False
                self._warm_hash = digest
                warmed = True
        finally:
            self._prewarm_inflight.clear()
        if warmed and self.config.computer_use.enabled:
            self.mac.warm_app_catalog()
        return warmed

    def _read_unparsed_screenshots(self, prompt_text: str) -> str:
        screens_dir = str(self.config.screens_dir)
        if screens_dir not in prompt_text:
            return ""
        notes: list[str] = []
        for match in re.finditer(r"-\s+([^\n]+\.(?:jpg|jpeg|png))\s+\(([^)]+)\)", prompt_text, re.IGNORECASE):
            shot_path = Path(match.group(1).strip())
            label = match.group(2).strip()
            if shot_path.exists():
                seen, activity = self.brain.read_screen(shot_path)
                if seen or activity:
                    notes.append(f"- {label}: {seen or 'nothing readable'} ({activity.replace('_', '-')})")
        if not notes:
            return ""
        return "On-device vision reading of those screenshots:\n" + "\n".join(notes)

    def _context_need(self, text: str, last_reply: str = "") -> tuple[bool, bool]:
        """(look at the screens, read today's timeline): what the model says this turn needs, given what we last said."""
        classify = getattr(self.brain, "classify_context_need", None)
        return classify(text, last_assistant_line=last_reply) if classify is not None else (False, False)

    def _look_at_screens(self, now: datetime, *, question: str = "") -> str:
        """Screenshot every display and describe each one with `question` in mind, for a user who asked about their screen."""
        describe = getattr(self.brain, "describe_screen", None)
        notes: list[str] = []
        if describe is not None:
            # Sharper than check-in shots: month grids and mail fields are small text for the vision model.
            max_px = max(self.config.nudges.screenshot_max_px, ON_REQUEST_SCREENSHOT_MIN_PX)
            with tempfile.TemporaryDirectory(prefix="ippoko-screen-") as tmp:
                for shot in capture_screens(Path(tmp), now, max_px=max_px):
                    if seen := describe(shot.path, question=question):
                        notes.append(f"- {shot.label}: {seen}")
        log.info("Looked at the screen on request: %d display(s) described", len(notes))
        return _SCREEN_NOTE.format(notes="\n".join(notes)) if notes else _NO_SCREEN_NOTE

    def _archive_done_goals_once_a_day(self, today: str) -> None:
        with self.memory.edit_state() as state:
            if state.goals_archived_date == today:
                return
            state.goals_archived_date = today
        if moved := archive_done_goals(self.config, today):
            log.info("Archived %d finished goal(s) to %s", moved, self.config.goals_done_path.name)

    def _pending_goals_check(self, now: datetime) -> tuple[bool, str]:
        """(should_mark_reviewed, note) on the first work-hours turn of the day. Does not stamp state until the reply completes."""
        today = now.date().isoformat()
        if not is_work_time(self.config, now) or self.memory.load_state().goals_review_date == today:
            return False, ""
        note = goals_review_note(self.memory.read_goals(), now)
        if note:
            log.info("Goals check for today: %s", note.splitlines()[1:])
        return True, note

    def _last_reply(self) -> str:
        return json.loads(self._history[-1]["content"])["speak"] if self._history else ""

    def _plan_actions(self, spoken_text: str, time_header: str) -> dict[str, Any] | None:
        """What the utility model says to do; None without a usable plan, and the chat model's own fields then count."""
        if not hasattr(self.brain, "plan_actions"):
            return None
        last_turn = ""
        if self._history:
            last_turn = f"[Previous turn, already handled | {self._history[-2]['content'][:200]} | Assistant: {self._last_reply()[:300]}]"
        open_goals = f"[Open goals: {'; '.join(unchecked_priorities(self.memory.read_goals(), limit=20)) or 'none'}]"
        workers = self.registry.list_threads(include_hub=False, limit=5)
        listed = "; ".join(f'"{t.title}" ({t.project_name}, {t.status})' for t in workers)
        threads = f"[Build threads: {listed}]" if workers else ""
        user_prompt = "\n".join(b for b in (time_header, open_goals, threads, last_turn, f"User: {spoken_text}") if b)
        try:
            raw = self.brain.plan_actions(build_tool_planner_prompt(self.config), user_prompt)
            plan = parse_hub_json(raw or "")
            if plan is None:
                log.warning("Unusable tool plan %r; the chat model decides this turn.", raw)
                return None
            return self._confirm_plan({"file_updates": [plan]} if "file" in plan else plan, spoken_text)
        except Exception as exc:
            log.warning("Tool planning failed (%s); the chat model decides this turn.", exc)
            return None

    def _confirm_plan(self, plan: dict[str, Any], spoken_text: str) -> dict[str, Any]:
        """Drop builds, file updates, messages and wake-up signals the one-question judges disagree with: the planner over-reports them."""
        last_line = self._last_reply()
        heard = f"Assistant: {last_line[-240:]} / User: {spoken_text}" if last_line else f"User: {spoken_text}"
        if plan.get("file_updates"):
            if not self.brain.classify_setting(SAVE_JUDGE_PROMPT, heard, max_tokens=3).lower().startswith("save"):
                del plan["file_updates"]
            elif any(_is_goal_add(u) for u in plan["file_updates"]) and not self.brain.classify_setting(
                GOAL_ADD_JUDGE_PROMPT, heard, max_tokens=3
            ).lower().startswith("goal"):
                log.info("Dropped a planned new goal: they didn't ask for one")
                plan["file_updates"] = [u for u in plan["file_updates"] if not _is_goal_add(u)]
        if build := _escalate_build_from_output(plan):
            projects = [pm.name for pm in discover_projects(self.config).values() if not pm.is_scratch]
            verdict, project = self.brain.classify_route(spoken_text, projects, last_assistant_line=last_line)
            if verdict == "high":
                plan["escalate_build"] = {"task": build.task, "project": project or build.project}
            else:
                del plan["escalate_build"]
        if named := str(plan.pop("send_to_thread", None) or "").strip():
            if not self.brain.classify_setting(SEND_JUDGE_PROMPT, heard, max_tokens=3).lower().startswith("send"):
                log.info("Dropped a planned message to %r: they didn't ask to send one", named)
            elif worker := self.registry.find_thread_by_query(named) or self.registry.most_recent_worker():
                plan["send_to_thread"] = worker
        awake = _awake_from_output(plan)
        if awake is not None and self.brain.judge_awake(spoken_text) is not awake:
            del plan["awake_confirmed"]
        return plan

    def _change_volume(self, volume: str) -> str:
        changed = adjust_macos_volume(volume)
        if changed is None:
            log.warning("Planned Mac volume %r, but macOS volume control is unavailable.", volume)
            raise NotDone("Tried to change Mac system volume, but macOS volume control was unavailable.")
        old, new = changed
        log.info("Mac volume (tool, %s): %d -> %d", volume, old, new)
        self.memory.clear_saved_wake_volume()
        return f"Mac system volume is now {new}% (was {old}%)."

    def _control_mac(self, said: str) -> Report:
        """Do what they ordered done on this Mac."""
        if not self.config.computer_use.enabled:
            self.mac.drop_question()
            return Report(ask_planner=True)
        try:
            return self.mac.handle(said, "" if self._last_turn_silent else self._last_reply())
        except Exception as exc:
            log.warning("Couldn't tell what to do on the Mac (%s); the planner decides this turn.", type(exc).__name__)
            return Report(ask_planner=True)

    def _plan_turn(self, said: str, time_header: str, done: Report) -> dict[str, Any] | None:
        """The planner's part of a turn after `done` was done on the Mac; see `_plan_actions`."""
        plan = self._plan_actions(said, time_header)
        chosen = [k for k, v in (plan or {}).items() if v or v is False]
        log.info("Planner: %s", "no usable plan, the chat model decides" if plan is None else
                 f"chose {', '.join(chosen)}" if chosen else "no actions")
        if plan and done.volume:
            plan.pop("volume", None)  # it heard the same words
        return plan

    def _execute_plan(self, plan: dict[str, Any], now: datetime) -> list[str]:
        """Carry out the plan and return what really happened, one line per action."""
        results: list[str] = []
        if volume := _volume_from_output(plan):
            try:
                results.append(self._change_volume(volume))
            except NotDone as exc:
                results.append(str(exc))
        if updates := plan.get("file_updates"):
            applied = apply_file_updates(updates, self.config, self.memory, self.registry, now=now)
            results += [f"Saved: {note}." for note in applied] or ["No file changed: already saved, or nothing matched."]
        if build := _escalate_build_from_output(plan):
            results.append(f"Starting background build in {build.project or 'project'}: {build.task}.")
        return results

    def _write_reply(
        self, messages: list[dict[str, Any]], system_prompt: str, digest: str, stream: ReplyStream | None
    ) -> tuple[str, dict[str, Any] | None]:
        """The chat model's answer, raw and parsed. Its finished sentences go to `stream` as they come."""
        raw = self.brain.chat(
            messages,
            max_tokens=int(self.config.local_llm.reply_max_tokens) + REPLY_JSON_TOKENS,
            temperature=0.6,
            repetition_penalty=1.10,
            json_object=True,
            cache_key=system_prompt,
            slot=HUB_SLOT,
            on_text=None if stream is None else lambda so_far: stream.add(streamed_sentences(so_far)),
        )
        if raw is None:
            raise RuntimeError("Local Voice Hub model is unavailable. Check [local_llm] in config.toml.")
        self._warm_hash = digest

        out = parse_hub_json(raw)
        if out is None:
            log.warning("Local Voice Hub returned non-JSON; attempting one repair pass.")
            repaired = self.brain.chat(
                [{"role": "system", "content": _JSON_REPAIR_PROMPT}, {"role": "user", "content": raw}],
                max_tokens=int(self.config.local_llm.reply_max_tokens),
                temperature=0.0,
                json_object=True,
                slot=CLASSIFIER_SLOT,
            )
            out = parse_hub_json(repaired or "")
            log.info("Repair pass %s", "worked" if out is not None else "failed; speaking the raw text")
            if out is not None and stream is not None and stream.started:
                out["speak"] = speakable(raw)  # the repair may reword what the user is already hearing
        check_cancelled()
        return raw, out

    def _history_within_budget(self, system_content: str, user_content: str) -> list[dict[str, str]]:
        """Recent (user, assistant) pairs that fit in the context slot, dropping oldest pairs first when long."""
        recent = self._history[-_MAX_HISTORY_MESSAGES:]
        if not recent:
            return []
        slot_tokens = max(4096, int(self.config.local_llm.llama_ctx_size) // 2)
        out_tokens = int(self.config.local_llm.reply_max_tokens) + REPLY_JSON_TOKENS
        input_tokens = max(2048, slot_tokens - out_tokens - 512)
        budget = max(0, input_tokens * _CHARS_PER_TOKEN - len(system_content) - len(user_content))
        kept: list[dict[str, str]] = []
        used = 0
        for i in range(len(recent) - 2, -1, -2):
            u, a = recent[i], recent[i + 1]
            cost = len(u["content"]) + len(a["content"])
            if kept and used + cost > budget:
                break
            kept[0:0] = [u, a]
            used += cost
        return kept

    @staticmethod
    def _turn_text(entry: dict[str, str]) -> str:
        if entry["role"] == "assistant":
            return str(json.loads(entry["content"])["speak"])
        content = entry["content"]
        return content.removeprefix("User (spoken): ")

    @staticmethod
    def _with_turn_text(entry: dict[str, str], compacted: str) -> str:
        if entry["role"] == "assistant":
            data = json.loads(entry["content"])
            data["speak"] = compacted
            return json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        prefix = "User (spoken): " if entry["content"].startswith("User (spoken): ") else ""
        return f"{prefix}{compacted}"

    def _schedule_turn_compaction(self) -> None:
        """Compact at most one long older turn per turn in the background, keeping the latest turn verbatim."""
        if not hasattr(self.brain, "compact_turn") or len(self._history) < 4:
            return
        date = self._date
        candidates: list[tuple[int, str, str, str]] = []
        for entry in self._history[:-2]:
            raw_text = self._turn_text(entry)
            key = (date, entry["content"])
            if len(raw_text) > _COMPACT_TURN_THRESHOLD and key not in self._compacting:
                candidates.append((len(raw_text), entry["role"], entry["content"], raw_text))
        if not candidates:
            return
        _, role, original, raw_text = max(candidates, key=lambda c: c[0])
        self._compacting.add((date, original))

        def run() -> None:
            compacted: str | None = None
            try:
                compacted = self.brain.compact_turn(role, raw_text)
            except Exception as exc:
                log.debug("Background turn compaction skipped (%s)", exc)
            with self._lock:
                if not compacted or len(compacted) >= len(raw_text) or self._date != date:
                    return
                for idx in range(len(self._history) - 2):
                    if self._history[idx]["role"] == role and self._history[idx]["content"] == original:
                        self._history[idx] = {"role": role, "content": self._with_turn_text(self._history[idx], compacted)}
                        self._save_session()
                        break

        threading.Thread(target=run, name="hub-compact-turn", daemon=True).start()

    def send(
        self,
        spoken_text: str,
        *,
        force_new_thread: bool = False,
        extra_context: str = "",
        now: datetime | None = None,
        stream: ReplyStream | None = None,
    ) -> T3Reply:
        now = now or datetime.now()
        today = now.date().isoformat()
        with self._lock:
            if force_new_thread or self._needs_rollover(now):
                same_day = not force_new_thread and self._date == today
                if not force_new_thread:
                    self._compact_history(now)
                self._history = self._history[-2:] if same_day else []
                self._compacting.clear()
                self._turn_count = 0
                self._turns_since_nudge = 0
                self._date = today
            elif not self._date:
                self._date = today

            proactive = spoken_text.startswith("[PROACTIVE EVENT")
            self._archive_done_goals_once_a_day(today)
            system_prompt, system_content, time_header = self._build_system_content(now)
            said = spoken_text if proactive else f"User (spoken): {spoken_text}"
            vision_note = self._read_unparsed_screenshots(spoken_text) if proactive else ""
            nudging = proactive or "accountability check-in" in extra_context.lower()
            turns_since_nudge = 0 if nudging else self._turns_since_nudge + 1
            pacing_note = _PACING_NOTE if is_work_time(self.config, now) and 0 < turns_since_nudge <= NUDGE_COOLDOWN_TURNS else ""
            if proactive:
                self.mac.drop_question()  # a "yes" now answers what is about to be said
                done, plan = Report(), None
            else:
                done = self._control_mac(spoken_text)
                # While the alarm is on, the planner also hears "I'm up, play some music".
                ask_planner = done.ask_planner or in_wake_window(self.config, self.memory.load_state(), now)
                plan = self._plan_turn(spoken_text, time_header, done) if ask_planner else {}
            check_cancelled()
            # `plan is None` means the planner failed, and then the chat model decides what else to do.
            self._last_turn_silent = done.silent and plan == {}
            if self._last_turn_silent:
                log.info("Mac order completed silently (%d step(s))", len(done.lines))
                return T3Reply(
                    thread_id="",
                    reply="",
                    status="completed",
                    thought_level="local",
                    listen_control=_listen_control_from_output(None, self.config)[1],
                    volume=done.volume,
                    volume_applied=bool(done.volume),
                    silent=True,
                )
            results = [*done.lines, *(self._execute_plan(plan, now) if plan else [])]
            mac_only_report = bool(done.lines) and not done.ask_planner
            mark_goals_reviewed, goals_note = (
                (False, "") if proactive or nudging or pacing_note or done.question or mac_only_report else self._pending_goals_check(now)
            )
            if goals_note:
                turns_since_nudge = 0  # asking about goals is a nudge: the next few turns stay clear of it
            if mac_only_report:
                pacing_note = ""
            done_note = _EXECUTED_NOTE.format(results="\n".join(f"- {r}" for r in results)) if results else ""
            unmet_note = _UNMET_NOTE if done.unmet and plan == {} else ""
            needs_screen, needs_day = (
                (False, False) if proactive or done.question or mac_only_report else self._context_need(spoken_text, self._last_reply())
            )
            timeline = timeline_for_local_hub(self.config, now) if needs_day else ""
            day_note = _DAY_NOTE.format(timeline=timeline) if timeline else ""
            # After `_control_mac`, so a window it just opened is the one in front.
            screen_note = self._look_at_screens(now, question=spoken_text) if needs_screen else ""
            build_note = _BUILD_STARTED_NOTE if _escalate_build_from_output(plan) else ""
            worker = (plan or {}).get("send_to_thread")
            send_note = _SEND_TO_THREAD_NOTE.format(title=worker.title) if worker else ""
            # `system_content` stays as it was before any file update, so its KV cache is reused; `done_note` has the news.
            user_blocks = [b for b in (time_header, extra_context, vision_note, screen_note, day_note, goals_note, pacing_note, done_note, unmet_note, build_note, send_note, said) if b]
            user_content = "\n\n".join(user_blocks)
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": system_content},
                *self._history_within_budget(system_content, user_content),
                {"role": "user", "content": user_content},
            ]

            # Without a plan the reply may claim actions that have not run, and a build or message can still fail: say those whole.
            if plan is None or _escalate_build_from_output(plan) or worker:
                stream = None
            cut_short = False
            try:
                if done.question:
                    raw, out = done.question, {
                        "speak": done.question, "listen_mode": "confirm", "session_timeout_sec": QUESTION_LASTS_S,
                    }
                else:
                    raw, out = self._write_reply(messages, system_prompt, _digest(system_content), stream)
            except (TurnCancelled, Exception) as exc:
                cut_short = True
                self._warm_hash = ""  # its KV cache went with it; the next turn warms it again while the user talks
                spoken = stream.cut_short() if stream is not None else ""
                if not spoken:
                    raise
                if isinstance(exc, TurnCancelled):
                    log.info("Speech was stopped before the reply was written; keeping what was said.")
                else:
                    log.warning("The reply broke off (%s); keeping what was said.", exc)
                raw, out = spoken, {"speak": spoken}
            if plan is None and out is not None:
                apply_file_updates(out.get("file_updates"), self.config, self.memory, self.registry, now=now)
            actions = out if plan is None else plan
            # A build brief goes to the cloud, so a model that has just read the timeline may not write one.
            escalate = None if plan is None and (proactive or timeline) else _escalate_build_from_output(actions)

            speak, listen = _listen_control_from_output(out, self.config)
            if speak and out is not None and (extra := dropped_prose(raw, out)):
                log.info("Speaking %d chars the model wrote outside `speak`", len(extra))
                speak = f"{speak}\n\n{extra}"
            if len(raw) > 2 * len(speak or "") + 200:
                log.info("Raw reply much longer than what's said (%d chars): %r", len(raw), raw[:3000])
            reply_text = speakable(raw if speak is None else speak) if speak != "" else ""
            if stream is not None:
                reply_text = stream.finish(reply_text)
            log.info("Reply written: %d chars, %s", len(reply_text), "cut short" if cut_short else
                     "spoken as it was written" if stream is not None and stream.started else "spoken once complete")
            volume = done.volume or _volume_from_output(actions)
            # Keep `volume` in the history: a model that sees itself say "louder" without it copies that.
            remembered = {"speak": reply_text, "listen_mode": listen.listen_mode, **({"volume": volume} if volume else {})}
            compact_assistant = json.dumps(remembered, ensure_ascii=False, separators=(",", ":"))
            heard = "\n".join(said.splitlines()[:2]) if proactive else said  # later turns must not see a check-in's timeline
            self._history.append({"role": "user", "content": heard})
            self._history.append({"role": "assistant", "content": compact_assistant})
            if len(self._history) > _MAX_HISTORY_MESSAGES:
                self._history = self._history[-_MAX_HISTORY_MESSAGES:]
            self._turn_count += 1
            self._turns_since_nudge = turns_since_nudge if turns_since_nudge <= NUDGE_COOLDOWN_TURNS else 0
            if mark_goals_reviewed:
                with self.memory.edit_state() as state:
                    state.goals_review_date = today
            self._save_session()
            self._schedule_turn_compaction()

            return T3Reply(
                thread_id="",
                reply=reply_text,
                status="completed",
                thought_level="local",
                listen_control=listen,
                escalate_build=escalate,
                send_to_thread=ThreadMessage(worker.thread_id, str(_field(out, "thread_message") or "").strip() or spoken_text)
                if worker else None,
                awake_confirmed=_awake_from_output(actions),
                quiet_until=str(_field(out, "quiet_until") or "").strip(),
                screen_activity=_screen_activity_from_output(out),
                volume=volume,
                volume_applied=bool(done.volume) or (bool(volume) and plan is not None),
                mac_failed=done.failed,
                private_log=bool(timeline),
            )

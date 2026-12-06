from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from ippoko.config import IppokoConfig
from ippoko.memory import MemoryStore
from ippoko.registry import ThreadRegistry, TrackedThread

if TYPE_CHECKING:
    from ippoko.local_llm import LocalBrain

log = logging.getLogger("ippoko.router")


@dataclass(frozen=True)
class ProjectMatch:
    name: str
    path: str
    is_scratch: bool = False


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()


def discover_projects(config: IppokoConfig) -> dict[str, ProjectMatch]:
    scratch = config.t3.resolved_project
    found = {k: ProjectMatch("No project", scratch, True) for k in ("no project", "scratch")}
    code_root = Path.home() / "code"
    try:
        entries = sorted(code_root.iterdir()) if code_root.is_dir() else []
    except OSError:
        entries = []
    for entry in entries:
        if entry.is_dir() and not entry.name.startswith("."):
            norm = _norm(entry.name)
            for key in (norm, norm.replace(" ", "")):
                if key:
                    found.setdefault(key, ProjectMatch(entry.name, str(entry.resolve())))
    for alias, raw in config.projects.items():
        path = str(Path(raw).expanduser().resolve()) if ("/" in raw or raw.startswith("~")) else raw
        pm = ProjectMatch(alias, path, path == scratch)
        found[_norm(alias)] = pm
        if compact := _norm(alias).replace(" ", ""):
            found[compact] = pm
    return found


_PROJECT_CUE_RE = re.compile(r"\b(?:in|on|for|inside|under|to|project|repo)\s+(?:the\s+)?([a-z0-9][a-z0-9 _-]{1,32})", re.I)
_FALLBACK_SKIP = {"ippoko", "code", "app", "test", "main", "web"}


def match_project_in_text(text: str, config: IppokoConfig) -> ProjectMatch | None:
    projects = discover_projects(config)
    lower = _norm(text)
    if not lower:
        return None
    if re.search(r"\b(?:no\s+project|scratch)\b", lower):
        return projects["no project"]
    candidates = sorted(
        ((a, pm) for a, pm in projects.items() if a not in ("no project", "scratch") and len(a) >= 3),
        key=lambda item: len(item[0]), reverse=True,
    )
    for m in _PROJECT_CUE_RE.finditer(text):
        phrase = _norm(m.group(1))
        for alias, pm in candidates:
            if phrase == alias or phrase.startswith(alias + " ") or (alias == "ippoko" and phrase in ("yourself", "ippoko")):
                return pm
    if "ippoko" in projects and re.search(r"\b(?:yourself|your\s+own\s+code|ippoko\s+(?:repo|code|app|daemon))\b", lower):
        return projects["ippoko"]
    return next((pm for a, pm in candidates if a not in _FALLBACK_SKIP and re.search(rf"\b{re.escape(a)}\b", lower)), None)


@dataclass
class RouteDecision:
    tier: str
    action: str
    reason: str
    cleaned_message: str
    thought_level: str = "low"
    project: ProjectMatch | None = None
    target_thread: TrackedThread | None = None
    async_run: bool = False
    local_reply: str = ""
    extra_context: str = ""


def _rx(pattern: str) -> re.Pattern:
    return re.compile(pattern, re.I)


_END = r"\s*[?!.]*\s*$"
_FORCE_HIGH_RE = _rx(r"^\s*(?:use\s+high(?:\s+reasoning)?|high\s+reasoning|think\s+hard|deep\s+mode|deep\s+dive)\b[\s,.:;-]*")
_FORCE_LOW_RE = _rx(r"^\s*(?:use\s+low(?:\s+reasoning)?|low\s+reasoning|quick\s+question|just\s+chat)\b[\s,.:;-]*")
_TIME_RE = _rx(r"^\s*(?:what(?:'s|\s+is)\s+the\s+(?:current\s+)?time|what\s+time\s+is\s+it|what\s+day\s+is\s+it|what(?:'s|\s+is)\s+(?:today'?s\s+)?date)" + _END)
_THREAD_STATUS_RE = _rx(
    r"^\s*(?:what(?:'s|\s+is|\s+are)\s+(?:all\s+)?(?:my\s+)?(?:threads?|agents?|builds?)\s+(?:doing|running|up\s+to)|"
    r"(?:check|show|list)\s+(?:my\s+)?(?:running\s+)?(?:threads?|agents?|builds?)|(?:thread|agent|build)\s+status)" + _END
)
_TOKEN_STATS_RE = _rx(r"^\s*(?:how\s+are\s+we\s+doing\s+on\s+tokens|token\s+(?:stats|usage|summary)|how\s+many\s+tokens)" + _END)
_SWITCH_FOCUS_RE = _rx(r"^\s*(?:switch\s+(?:context\s+)?to|focus\s+on|jump\s+to)\s+(?:the\s+)?(.+?)(?:\s+thread)?\s*[.!?]*\s*$")
_REPLY_TO_WORKER_RE = _rx(
    r"^\s*(?:tell|ask|reply\s+to|message)\s+(?:the\s+)?(last\s+build|build\s+thread|that\s+thread|that\s+agent|latest\s+thread|worker)\b[\s,.:;-]*(.+)$"
)
_READ_GOALS_RE = _rx(r"^\s*(?:read|what\s+are)\s+my\s+goals" + _END)
_READ_SCHEDULE_RE = _rx(r"^\s*(?:read\s+my\s+schedule|what(?:'s|\s+is)\s+on\s+my\s+schedule(?:\s+today)?)" + _END)
_LIFE_CHAT_RE = _rx(
    r"\b(schedule|calendar|wake\s*up|alarm|pester|snooze|bed|sleep|tired|exhausted|procrastinat|distract|adhd|overwhelm|"
    r"stuck\s+in\s+bed|motivat|lunch|dinner|breakfast|coffee|water|workout|gym|walk|meds|medicine|my\s+goals|"
    r"today'?s\s+priorities|how\s+are\s+you)\b"
)
_IPPOKO_SELF_TECH_RE = _rx(
    r"\b(?:tts|kokoro|whisper|crackling|static|audio\s+playback|buffer\s+underrun|daemon|menubar|wake\s*word|pause\s+detection|backchannel|ippoko)\b"
)
_NEW_WORK_RE = _rx(r"\b(?:new\s+(?:app|project|script|repo|thread)|from\s+scratch)\b")


def _back_to_hub_matches(text: str, assistant_name: str) -> bool:
    name = re.escape((assistant_name or "Dopa").strip())
    return bool(re.match(
        rf"^\s*(?:switch\s+)?(?:back\s+to\s+(?:{name}|dopa|ippoko|chat|hub|main)|return\s+to\s+(?:chat|hub)|clear\s+focus|unfocus|no\s+project\s+mode)\s*[.!?]*\s*$",
        text, re.I,
    ))


def _goal_items(goals_md: str) -> list[str]:
    """The open goals: list items that are not ticked off, empty, or the template's "(Why these goals...)" hints."""
    items = []
    for line in goals_md.splitlines():
        m = re.match(r"^\s*-\s+(?:\[(.)\]\s*)?(.*)$", line)
        if m and m.group(1) not in ("x", "X") and (item := m.group(2).strip()) and not re.match(r"^\(.*\)\.?$", item):
            items.append(item)
    return items


def _local_reply(
    msg: str, config: IppokoConfig, memory: MemoryStore, registry: ThreadRegistry, now: datetime, *, dry_run: bool = False,
) -> RouteDecision | None:
    def local(reason: str, reply: str, target: TrackedThread | None = None) -> RouteDecision:
        return RouteDecision("local", "local_reply", f"{reason} (0 tokens)", msg, target_thread=target, local_reply=reply)

    short = len(msg.split()) <= 10  # a longer message goes to the hub, and the daemon saves its snooze then
    intent = memory.detect_snooze_intent(msg, now=now, persist=short and not dry_run)
    if intent and intent.startswith("snoozed:") and short:
        mins = intent.split(":", 1)[1]
        return local(f"snooze {mins}m", f"Alright, {mins} minutes. Don't get too comfy, I'll be right back.")
    if _TIME_RE.match(msg):
        return local("local clock", f"It's {now.strftime('%I:%M %p').lstrip('0')} on {now.strftime('%A, %B %d')}.")
    if _THREAD_STATUS_RE.match(msg):
        return local("local thread registry status", registry.format_spoken_status())
    if _TOKEN_STATS_RE.match(msg):
        st = registry.load_usage(now)
        return local("local token telemetry", f"Today I've handled {st.local_turns} requests locally for zero tokens, "
                     f"{st.low_turns} on low reasoning for chat, and {st.high_turns} on high reasoning for builds.")
    if _back_to_hub_matches(msg, config.assistant.name.strip() or "Dopa"):
        if not dry_run:
            registry.set_focus(None, now=now)
        return local("focus returned to voice hub", "Back on the main voice hub. What's up?")
    if m := _SWITCH_FOCUS_RE.match(msg):
        query = m.group(1).strip()
        if found := registry.find_thread_by_query(query):
            if not dry_run:
                registry.set_focus(found.thread_id, now=now)
            return local(f"focused thread {found.thread_id}", f"Switched focus to {found.title} in {found.project_name} "
                         f"({found.thought_level} reasoning). Anything you say next goes straight there.", found)
        return local("focus target not found", f"I couldn't find a tracked thread matching {query}. Say 'thread status' to hear what's active.")
    if _READ_GOALS_RE.match(msg):
        items = _goal_items(memory.read_goals())
        return local("local goals readout", "Here's what's on your goals list: " + "; ".join(items[:5]) + "." if items
                     else "Your goals list is still empty. Tell me what you want to work toward and I'll save it.")
    if _READ_SCHEDULE_RE.match(msg):
        schedule = memory.read_schedule()
        blocks = (schedule.get("blocks") or []) if schedule.get("date") == now.date().isoformat() else []
        return local("local schedule readout", "Today's schedule: " + ", then ".join(f"{b.get('time', '')} {b.get('title', '')}" for b in blocks[:6]) + "."
                     if blocks else "You don't have any blocks scheduled yet today. Want me to help you map one out?")
    return None


def _reply_to(target: TrackedThread, cleaned: str, reason: str, config: IppokoConfig, **kw) -> RouteDecision:
    high = target.thought_level == "high"
    return RouteDecision("high" if high else "low", "thread_reply", reason, cleaned, thought_level=target.thought_level,
                         target_thread=target, async_run=high and config.routing.async_builds, **kw)


def route_utterance(
    text: str,
    config: IppokoConfig,
    memory: MemoryStore,
    registry: ThreadRegistry,
    *,
    now: datetime | None = None,
    force_tier: str | None = None,
    force_project: str | None = None,
    local_brain: LocalBrain | None = None,
    last_assistant_line: str = "",
    dry_run: bool = False,
) -> RouteDecision:
    """Where `text` goes. With `dry_run`, nothing is saved: no snooze, no focus change."""
    now = now or datetime.now()
    msg = text.strip()
    scratch_pm = ProjectMatch("No project", config.t3.resolved_project, True)
    explicit_project = None
    if force_project:
        explicit_project = match_project_in_text(f"in {force_project}", config) or ProjectMatch(
            force_project, force_project, force_project == config.t3.resolved_project)

    if config.routing.enable_local_fast_path and not force_tier:
        if decision := _local_reply(msg, config, memory, registry, now, dry_run=dry_run):
            return decision

    if m := _REPLY_TO_WORKER_RE.match(msg):
        body = m.group(2).strip()
        target = registry.find_thread_by_query(m.group(1)) or registry.most_recent_worker()
        if target and body:
            if not dry_run:
                registry.set_focus(target.thread_id, now=now)
            return _reply_to(target, body, f"explicit follow-up to {target.title}", config)

    override_tier, cleaned = force_tier, msg
    if not override_tier:
        for tier, rx in (("high", _FORCE_HIGH_RE), ("low", _FORCE_LOW_RE)):
            if rx.match(msg):
                override_tier, cleaned = tier, rx.sub("", msg, count=1).strip() or msg
                break

    matched_proj = explicit_project or match_project_in_text(cleaned, config)
    focused = registry.get_focus(now=now)

    is_build_intent = False
    if override_tier is None and local_brain is not None:
        proj_names = list({pm.name for pm in discover_projects(config).values() if not pm.is_scratch})
        try:
            verdict = local_brain.classify_route(cleaned, proj_names, last_assistant_line=last_assistant_line)
        except Exception as exc:
            log.warning("Build-intent judge failed (%s); routing to the hub.", exc)
            verdict = None
        if isinstance(verdict, tuple) and len(verdict) == 2 and verdict[0] == "high":
            is_build_intent = True
            hint = verdict[1] if isinstance(verdict[1], str) else ""
            if matched_proj is None and hint:
                matched_proj = match_project_in_text(f"in {hint}", config)

    extra = ""
    if is_build_intent and last_assistant_line and len(cleaned.split()) <= 16:
        extra = f"Previous assistant message that the user is replying to:\n{last_assistant_line}"
    if is_build_intent and matched_proj is None and _IPPOKO_SELF_TECH_RE.search(f"{cleaned}\n{last_assistant_line}"):
        matched_proj = match_project_in_text("in ippoko", config)

    if override_tier == "high" or (override_tier != "low" and is_build_intent):
        build = dict(thought_level=config.t3.build_thought_level, async_run=config.routing.async_builds, extra_context=extra)
        if (focused is not None and focused.thought_level == "high" and not _NEW_WORK_RE.search(cleaned)
                and (matched_proj is None or matched_proj.path == focused.project_path)):
            return RouteDecision("high", "thread_reply", f"continuing focused high thread ({focused.title})", cleaned,
                                 project=ProjectMatch(focused.project_name, focused.project_path), target_thread=focused, **build)
        reason = "build/engineering task -> high reasoning" if is_build_intent else "explicit high reasoning"
        return RouteDecision("high", "spawn_build", reason, cleaned, project=matched_proj or scratch_pm, **build)

    if focused is not None and override_tier != "low" and not _LIFE_CHAT_RE.search(cleaned):
        return _reply_to(focused, cleaned, f"active focus ({focused.title})", config,
                         project=ProjectMatch(focused.project_name, focused.project_path))

    return RouteDecision(
        "low", "hub_chat",
        "everyday talk/planning -> local voice hub" if config.uses_local_hub else "everyday talk/planning -> low reasoning hub",
        cleaned, thought_level="local" if config.uses_local_hub else config.t3.chat_thought_level,
        project=matched_proj or scratch_pm,
    )

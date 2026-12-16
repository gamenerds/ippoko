from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from ippoko.config import IppokoConfig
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


def match_project_in_text(text: str, config: IppokoConfig) -> ProjectMatch | None:
    """The project whose name appears in the text as whole words, longest name first."""
    padded = f" {_norm(text)} "
    if not padded.strip():
        return None
    projects = discover_projects(config)
    return next((projects[a] for a in sorted(projects, key=len, reverse=True) if len(a) >= 3 and f" {a} " in padded), None)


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
    extra_context: str = ""


def _reply_to(target: TrackedThread, cleaned: str, reason: str, config: IppokoConfig, **kw) -> RouteDecision:
    high = target.thought_level == "high"
    return RouteDecision("high" if high else "low", "thread_reply", reason, cleaned, thought_level=target.thought_level,
                         target_thread=target, async_run=high and config.routing.async_builds, **kw)


def route_utterance(
    text: str,
    config: IppokoConfig,
    registry: ThreadRegistry,
    *,
    now: datetime | None = None,
    force_tier: str | None = None,
    force_project: str | None = None,
    local_brain: LocalBrain | None = None,
    last_assistant_line: str = "",
    dry_run: bool = False,
) -> RouteDecision:
    """Where an utterance goes. Only `force_tier` skips the model; without `local_brain` it goes to the hub, which decides."""
    now = now or datetime.now()
    msg = text.strip()
    scratch_pm = ProjectMatch("No project", config.t3.resolved_project, True)
    matched_proj = None
    if force_project:
        matched_proj = match_project_in_text(force_project, config) or ProjectMatch(
            force_project, force_project, force_project == config.t3.resolved_project)
    focused = registry.get_focus(now=now, persist=not dry_run)

    is_build_intent = False
    if force_tier is None and local_brain is not None:
        proj_names = list({pm.name for pm in discover_projects(config).values() if not pm.is_scratch})
        try:
            verdict = local_brain.classify_route(msg, proj_names, last_assistant_line=last_assistant_line)
        except Exception as exc:
            log.warning("Build-intent judge failed (%s); routing to the hub.", exc)
            verdict = None
        if isinstance(verdict, tuple) and len(verdict) == 2 and verdict[0] == "high":
            is_build_intent = True
            hint = verdict[1] if isinstance(verdict[1], str) else ""
            matched_proj = matched_proj or (match_project_in_text(hint, config) if hint else None)
    matched_proj = matched_proj or match_project_in_text(msg, config)

    if force_tier == "high" or (force_tier != "low" and is_build_intent):
        extra = ""
        if is_build_intent and last_assistant_line and len(msg.split()) <= 16:
            extra = f"Previous assistant message that the user is replying to:\n{last_assistant_line}"
        build = dict(thought_level=config.t3.build_thought_level, async_run=config.routing.async_builds, extra_context=extra)
        if (focused is not None and focused.thought_level == "high"
                and (matched_proj is None or matched_proj.path == focused.project_path)):
            return RouteDecision("high", "thread_reply", f"continuing focused high thread ({focused.title})", msg,
                                 project=ProjectMatch(focused.project_name, focused.project_path), target_thread=focused, **build)
        reason = "build/engineering task -> high reasoning" if is_build_intent else "explicit high reasoning"
        return RouteDecision("high", "spawn_build", reason, msg, project=matched_proj or scratch_pm, **build)

    if focused is not None and force_tier != "low":
        return _reply_to(focused, msg, f"active focus ({focused.title})", config,
                         project=ProjectMatch(focused.project_name, focused.project_path))

    return RouteDecision(
        "low", "hub_chat",
        "everyday talk/planning -> local voice hub" if config.uses_local_hub else "everyday talk/planning -> low reasoning hub",
        msg, thought_level="local" if config.uses_local_hub else config.t3.chat_thought_level,
        project=matched_proj or scratch_pm,
    )

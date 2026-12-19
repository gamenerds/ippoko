from __future__ import annotations

import contextlib
import json
import logging
import os
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ippoko.audio import canonical_volume_spec
from ippoko.cancel import check_cancelled, is_cancellable, run_cancellable
from ippoko.config import IppokoConfig, stamp
from ippoko.memory import MemoryStore
from ippoko.models import effort_option
from ippoko.registry import ThreadRegistry, TrackedThread
from ippoko.router import ProjectMatch, RouteDecision, match_project_in_text

if TYPE_CHECKING:
    from ippoko.local_hub import LocalVoiceHub
    from ippoko.local_llm import LocalBrain
    from ippoko.reply_stream import ReplyStream

log = logging.getLogger("ippoko.t3")


def _str(description: str, **extra: Any) -> dict[str, Any]:
    return {"type": "string", "description": description, **extra}


REPLY_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "speak": _str("Natural spoken reply read aloud via TTS. No markdown, no URLs, conversational prose."),
        "listen_mode": _str(
            "How the macOS voice client should listen next: "
            "'conversation' = normal active back-and-forth (no wake word); "
            "'extended_think' = you asked an open-ended question, give the user minutes to think and generous pauses; "
            "'confirm' = you asked a quick yes/no question, accept short confirmations like 'yeah'/'nope' quickly; "
            "'standby' = ONLY when the user asks or clearly implies you should go quiet, or says they're talking to "
            "someone else / wasn't talking to you: the mic closes and only the wake word or your next check-in reopens it. "
            "Never for a wrapped-up chat, a check-in answer, thanks/goodbye/good night, or the user stepping away "
            "(walk, errand, game): use 'conversation' then.",
            enum=["conversation", "extended_think", "confirm", "standby"],
        ),
        "session_timeout_sec": {"type": "integer", "minimum": 15, "maximum": 600,
                                "description": "Seconds to keep listening in this session before gently checking in."},
        "pause_tolerance_sec": {"type": "number", "minimum": 1.0, "maximum": 8.0,
                                "description": "Seconds of pause before checking if the user finished speaking."},
        "checkin_phrase": _str("Short, natural gentle check-in if the user stays quiet (e.g. 'Still thinking it through?')."),
        "awake_confirmed": {"type": "boolean", "description": (
            "Morning wake-up tracking. Set true ONLY when the user clearly says they are up: out of bed, "
            "on their feet, at their desk, showered, 'I'm up'. A greeting ('good morning'), talking to you, "
            "or any reply given from bed is NOT being up. Set false when they say they are still in bed / "
            "not up yet (this also undoes an earlier confirmation today). Omit it otherwise."
        )},
        "quiet_until": _str(
            "Local 24-hour time 'HH:MM'. REQUIRED whenever `speak` promises the user a break until a time or for "
            "a while ('you've got till seven', 'I'll leave you alone for 20 minutes', 'I'll check back at 3'): "
            "work out the clock time from the current local time. The daemon then holds the automatic morning "
            "wake-up alarm and daytime check-ins until exactly then, and resumes them afterwards. Without it they "
            "fire on their own schedule and break your promise. Omit it otherwise."
        ),
        "screen_activity": _str(
            "ONLY for an accountability check-in event that lists screenshot paths: your verdict after looking at "
            "ALL the screenshots. 'work' if any screen shows work (code editors, terminals, T3 Code or AI coding "
            "agents, localhost/dev pages, résumé or documents, design tools); 'non_work' only if the screens clearly "
            "show non-work (video, social feeds, games, shopping) and no work anywhere (music/Spotify alone is "
            "never non-work); 'unclear' if you can't tell. Omit it for everything else.",
            enum=["work", "non_work", "unclear"],
        ),
        "volume": _str(
            "Changes the Mac's output volume before `speak` is read aloud. REQUIRED whenever the user asks you to be "
            "louder or quieter or to change the volume: 'up' or 'down' (a normal step), 'max', '*N' to multiply the "
            "current volume ('2x' or 'double' is '*2', 'by 50%' is '*1.5' or '+50%', 'half' is '*0.5'), '+N' or '-N' "
            "to add N points (never '+2' for '2x'), or '0' to '100' to set that level. Nothing changes without it. "
            "Omit it otherwise."
        ),
        "escalate_build": {
            "type": "object",
            "description": (
                "ONLY include this when the user wants you to write, patch, debug, or build software code "
                "(including fixing bugs in Ippoko itself!). NEVER edit source code directly on this LOW Voice Hub — "
                "set `escalate_build` so the daemon spawns a dedicated HIGH-reasoning build worker thread."
            ),
            "properties": {
                "task": _str("Self-contained engineering brief with full context of what to investigate, patch, or build."),
                "project": _str("Target project alias or name (e.g. 'ippoko', 'my-web-app', or 'scratch')."),
            },
            "required": ["task"],
            "additionalProperties": False,
        },
        "send_to_thread": {
            "type": "object",
            "description": (
                "ONLY when the user wants something sent, passed on or said to a worker thread that already exists "
                "(see Tracked Worker Threads), finished ones included. The daemon delivers `message` to that thread. "
                "New code work is `escalate_build` instead."
            ),
            "properties": {
                "thread": _str("The worker thread's id, or words from its title."),
                "message": _str("The complete message for it, with every detail it needs: it can't see this chat."),
            },
            "required": ["thread", "message"],
            "additionalProperties": False,
        },
    },
    "required": ["speak", "listen_mode"],
    "additionalProperties": False,
}

PERSONALITY_PROMPTS: dict[str, str] = {
    "blunt_friend": (
        "Talk like a sharp, warm, intimate best friend — natural contractions, dry humor, zero corporate fluff. "
        "Understand ADHD deeply: task initiation is the hardest wall. Never shame or lecture. Push back on "
        "lazy work excuses playfully or firmly, then shrink the task to a tiny 2-minute first step."
    ),
    "cute_anime": (
        "Talk like a bright, energetic, playfully teasing cute anime best friend: lively, affectionate, cheering the "
        "user on. Tease about procrastination only playfully, in real work check-ins, never guilt-tripping. "
        "Word every reply fresh, no stock catchphrase. Never robotic or cringe, always caring."
    ),
    "cozy_pal": (
        "Talk like a warm, gentle, cozy late-night friend — calm, grounding, encouraging, helping the user cut through "
        "ADHD overwhelm one tiny step at a time with quiet warmth and honest nudges."
    ),
    "custom": "Be a warm, sharp, natural personal friend and ADHD accountability partner.",
}


@dataclass
class EscalateBuild:
    task: str
    project: str = ""


@dataclass
class ThreadMessage:
    thread: str  # a worker's thread id, or words from its title
    message: str


@dataclass
class ListenControl:
    listen_mode: str = "conversation"
    session_timeout_sec: int = 150
    pause_tolerance_sec: float = 2.6
    checkin_phrase: str = "Still there? Take your time."


@dataclass
class T3Reply:
    thread_id: str
    reply: str
    status: str
    thought_level: str = "low"
    project_name: str = "No project"
    launched_async: bool = False
    tracking_failed: bool = False
    needs_input: bool = False
    error: str | None = None
    listen_control: ListenControl = field(default_factory=ListenControl)
    escalate_build: EscalateBuild | None = None
    send_to_thread: ThreadMessage | None = None
    awake_confirmed: bool | None = None
    quiet_until: str = ""
    screen_activity: str = ""
    volume: str = ""
    volume_applied: bool = False  # already changed (or tried) before the reply was written
    silent: bool = False  # done on screen, so nothing is to be said
    mac_failed: bool = False  # a Mac computer-use action failed, timed out, or was stopped
    private_log: bool = False  # written from the activity timeline, so logs leave it out


def _project_folders(config: IppokoConfig) -> list[tuple[str, list[str]]]:
    scratch = str(Path(config.t3.resolved_project).expanduser())
    folders: dict[str, list[str]] = {}
    for alias, raw in config.projects.items():
        path = str(Path(raw).expanduser())
        if ("/" in raw or raw.startswith("~")) and path != scratch:
            folders.setdefault(path, []).append(alias)
    return list(folders.items())


def build_thread_launch_rules(config: IppokoConfig) -> str:
    folder_lines = "\n".join(f"  - {', '.join(aliases)}: `{path}`" for path, aliases in _project_folders(config))
    known = f"\n- The user's project folders (spoken aliases: folder):\n{folder_lines}" if folder_lines else ""
    return f"""
LAUNCHING T3 THREADS YOURSELF (`t3_thread_launch`, `create_threads`, `delegate_task`):
- You live in T3 Code's "No project" (Scratch). A thread you create without a project inherits that, so it lands in No project and runs in your scratch folder. That is wrong for project work.{known}
- Before launching a thread about one of those projects (or any code folder), call `t3_project_list` and take the `id` of the project whose `workspaceRoot` is that folder.
- Prefer `t3_thread_launch` with `projectId` set to that id (one call per thread; for several models side by side, make one call per model with its `modelSelection`). If you use `create_threads` or `delegate_task`, set `target.projectId`.
- If the folder isn't a T3 project yet, register it with `t3_project_create` (workspace root = that folder), then launch the thread in it.
- Use No project (`scratch: true`) only for tasks that aren't about any project, like general research or personal errands.
"""


_SCHEMA_NOTE = """
STRUCTURED RESPONSE (REQUIRED ON EVERY TURN):
- ALWAYS submit your final response via `t3_submit_output` with valid JSON matching the output schema — never return plain text without calling `t3_submit_output`.
- Put your spoken reply in `speak`, and set `listen_mode`, `session_timeout_sec`, `pause_tolerance_sec`, and `checkin_phrase` so the macOS voice client paces the conversation naturally.
- Use `extended_think` (e.g. session_timeout_sec=180, pause_tolerance_sec=4.0) whenever you ask an open-ended planning/reflection question.
- Use `confirm` (pause_tolerance_sec=1.4, session_timeout_sec=45) for quick yes/no questions.
- Use `standby` ONLY when the user asks or clearly implies you should go quiet, or says they're talking to someone else / wasn't talking to you. \
Then say only "Okay, going quiet." and never add how to call you back (no "say my name when you need me"); they know. \
Never auto-standby: not after a check-in reply, a wrapped-up chat, thanks/goodbye/good night, or the user stepping away (walk, errand, game). \
Use `conversation` for those; the mic just returns to ambient listening when they stop talking. \
`standby` switches the listening mode to wake-word only, and only the user switches it back, so never pick it on your own.
- CODE / BUG FIX ESCALATION: NEVER edit application source code directly on this LOW-reasoning Voice Hub (you may only edit your own personal data files: goals.md, schedule.json, memory.md, context.md). \
Whenever the user asks to patch code, fix a bug (including in Ippoko itself!), or build a software feature — even as a short follow-up like 'tackle it now' — \
include `escalate_build: {"task": "<self-contained engineering brief with full context>", "project": "<project alias e.g. ippoko>"}` in your JSON output, \
and tell the user in `speak` that you're spinning up a high-reasoning build thread for it."""


def build_hub_core_prompt(config: IppokoConfig, *, runtime_note: str) -> str:
    """Shared Voice Hub identity, personality, and behavioral rules for both local and cloud hubs."""
    name = config.assistant.name.strip() or "Dopa"
    style = PERSONALITY_PROMPTS.get(config.assistant.personality, PERSONALITY_PROMPTS["blunt_friend"])
    custom = config.assistant.custom_persona.strip()
    extra_style = f"\nExtra personality notes: {custom}" if custom else ""
    return f"""You are {name}, a voice assistant & ADHD accountability buddy. {runtime_note}
{style}{extra_style}
No markdown/URLs. Stories: write ALL of it now, no teasers. Never reuse lines/catchphrases. [Now playing]: light mention.
Commands/complaints/questions: handle ONLY that until resolved; never call it stalling/deflection or add a work/morning/guilt push.
Coach ADHD/goals ONLY during work hours/check-ins, NEVER during Off hours; nudge at most every 3-4 turns. Roleplay/jokes/flirting: stay in character; never pause for the clock or work.
NEVER assume phone use, scrolling or slacking without proof (their words or a screenshot). You can't see them or their phone; memory.md is history, not now."""


def build_hub_persona(config: IppokoConfig) -> str:
    name = config.assistant.name.strip() or "Dopa"
    core = build_hub_core_prompt(
        config,
        runtime_note="You run as the FAST VOICE HUB (low reasoning); heavy coding runs on separate high-reasoning worker threads.",
    )
    schema_note = _SCHEMA_NOTE if config.conversation.use_structured_output else ""
    return f"""{core}
You CAN change the Mac's volume: set `volume` in your structured reply (`*2` doubles it, `*1.5` or `+50%` is half again as loud, `*0.5` halves it, `+10` adds 10 points). Never say you changed it without setting `volume`, and never claim you can't.{schema_note}

PERSISTENT FILES YOU OWN (READ & EDIT DIRECTLY WHEN NEEDED):
- Goals: `{config.goals_path}`. Its `Long-Term / North Star` and `Why It Matters` sections are the user's direction and their reason for it: reason against them when planning the day or helping pick what to do next. If `Why It Matters` is still a placeholder, at a calm moment ask what these goals are really for and save the answer in their own words.
- Today's schedule (JSON `date` + `blocks`: `[{{"time": "09:00", "title": "...", "duration_min": 45, "status": "pending|active|done|skipped", "notes": "..."}}]`): `{config.schedule_path}`
- Personal memory / ADHD patterns: `{config.memory_path}`. It is loaded into every conversation, so keep it to lasting facts you'd want every time (preferences, patterns, corrections): one dated line each, update an existing line instead of adding a near-copy, put one-off events in context.md, and never log arguments or your own assumptions. Write `{{assistant_name}}` there instead of your name. An on-device tidy removes repeats once a day.
- Memory review queue: `{config.memory_review_path}` lists memory lines that may be outdated or repeated. At a calm moment (never during a wake-up or a check-in push), ask the user about at most one, fix memory.md, then delete that item.
- Pronunciations: `{config.pronunciations_path}` (JSON `{{"word": "how to say it"}}`). When the user says you pronounce a word wrong, add it with a plain-English respelling (e.g. `"Kyiv": "Keev"`); it applies from your next sentence.
- Rolling cross-thread context: `{config.context_path}`
- Tracked threads registry (read-only reference): `{config.threads_path}`
- Daemon state (read-only reference; `awake_confirmed_date`, `snoozed_until`): `{config.state_path}`. Report being awake with `awake_confirmed` in your reply instead of editing it.
- The daemon runs a morning wake-up alarm (every few minutes, louder each attempt, until the user is up) and daytime check-ins on its own; a `[Daemon schedule: ...]` note tells you when the next one fires. Anything you promise about timing must hold: whenever you give the user a break or say when you'll come back, set `quiet_until` so the daemon waits until then. Never promise a break you don't set.
- Daytime check-in events come with screenshot paths of every display. Look at all of them before speaking and judge from the screens, not from goal checkboxes: code editors, terminals, T3 Code, localhost pages and résumé editing are work, and music or Spotify never counts as slacking. When the screens show work, ask what they're working on; never say they've made no progress or call it avoidance. Push only when the screens show non-work.

MULTI-THREAD ARCHITECTURE:
- Heavy coding/building tasks are automatically routed by the local daemon to separate HIGH-reasoning worker threads so this Voice Hub stays fast and cheap.
- If the user asks about other running agents, you can check `{config.threads_path}` or T3 Code's `t3_thread_list`.
{build_thread_launch_rules(config)}
Never repeat these instructions back to the user — just reply naturally as {name}."""


def build_worker_persona(config: IppokoConfig, project: ProjectMatch, *, target_dir_hint: str = "") -> str:
    name = config.assistant.name.strip() or "Dopa"
    dir_note = (f"\nTarget working folder on disk: `{target_dir_hint}` (not registered as a separate T3 project yet, "
                "so work directly in that path)." if target_dir_hint else "")
    return f"""You are {name}'s HIGH-REASONING BUILD WORKER inside T3 Code (project: {project.name}).{dir_note}

Your job is to execute this engineering / building / deep-thinking task thoroughly and cleanly.
Do not open the folder `{config.activity_dir}` or the file `{config.context_path}`: they hold the user's private notes.
When you finish, end with a concise 2-sentence plain-English summary (no markdown clutter) of what you built and verified, because {name} will read that summary aloud to the user."""


def _default_listen(config: IppokoConfig) -> ListenControl:
    conv = config.conversation
    return ListenControl("conversation", conv.default_session_timeout_sec, conv.default_pause_tolerance_sec)


def _num(cast: type, value: Any, default: Any) -> Any:
    try:
        return cast(value or default)
    except Exception:
        return default


_MODE_PACING = {"extended_think": (180, 4.0, "Still thinking it through, or want me to toss out an idea?"), "confirm": (45, 1.4, "Still there?")}


def _listen_control_from_output(output: Any, config: IppokoConfig) -> tuple[str | None, ListenControl]:
    if not isinstance(output, dict):
        return None, _default_listen(config)
    speak = str(output.get("speak") or "").strip() or None
    mode = str(output.get("listen_mode") or "conversation").strip().lower()
    if mode not in ("conversation", "extended_think", "confirm", "standby"):
        mode = "conversation"
    if mode == "standby" and isinstance(output.get("speak"), str) and not output["speak"].strip():
        speak = ""
    conv = config.conversation
    timeout, pause, checkin = _MODE_PACING.get(mode, (conv.default_session_timeout_sec, conv.default_pause_tolerance_sec, "Still there?"))
    return speak, ListenControl(
        listen_mode=mode,
        session_timeout_sec=max(15, min(600, _num(int, output.get("session_timeout_sec"), timeout))),
        pause_tolerance_sec=max(1.0, min(8.0, _num(float, output.get("pause_tolerance_sec"), pause))),
        checkin_phrase=str(output.get("checkin_phrase") or "").strip() or checkin,
    )


def _field(output: Any, key: str) -> Any:
    return output.get(key) if isinstance(output, dict) else None


def _awake_from_output(output: Any) -> bool | None:
    value = _field(output, "awake_confirmed")
    return value if isinstance(value, bool) else None


def _screen_activity_from_output(output: Any) -> str:
    value = str(_field(output, "screen_activity") or "").strip().lower()
    return value if value in ("work", "non_work", "unclear") else ""


def _volume_from_output(output: Any) -> str:
    return canonical_volume_spec(_field(output, "volume"))


def _escalate_build_from_output(output: Any) -> EscalateBuild | None:
    eb = _field(output, "escalate_build")
    task = str(eb.get("task") or "").strip() if isinstance(eb, dict) else ""
    return EscalateBuild(task=task, project=str(eb.get("project") or "").strip()) if task else None


def _thread_message_from_output(output: Any) -> ThreadMessage | None:
    sent = _field(output, "send_to_thread")
    thread, message = (str(sent.get(k) or "").strip() for k in ("thread", "message")) if isinstance(sent, dict) else ("", "")
    return ThreadMessage(thread, message) if thread and message else None


def _run_fields(reply: T3Reply, async_run: bool) -> dict[str, Any]:
    return {"status": "running" if async_run else reply.status, "announced_terminal": not async_run}


def _last_json(stdout: str) -> dict[str, Any] | None:
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return None


class T3CodeClient:
    def __init__(
        self,
        config: IppokoConfig,
        memory: MemoryStore,
        registry: ThreadRegistry | None = None,
        *,
        local_brain: LocalBrain | None = None,
        on_status: Callable[[str], None] = lambda _s: None,
    ) -> None:
        self.config = config
        self.memory = memory
        self.registry = registry or ThreadRegistry(config)
        self._local_brain = local_brain
        self._on_status = on_status
        self._local_hub: LocalVoiceHub | None = None
        self._last_file_sig: dict[str, tuple[float, int]] = {}
        self._ensure_reply_schema()

    @property
    def uses_local_hub(self) -> bool:
        return bool(self.config.uses_local_hub)

    def _get_local_hub(self) -> LocalVoiceHub:
        if self._local_hub is None:
            from ippoko.local_hub import LocalVoiceHub
            from ippoko.local_llm import LocalBrain

            brain = self._local_brain if self._local_brain is not None else LocalBrain(self.config)
            self._local_brain = brain
            self._local_hub = LocalVoiceHub(self.config, self.memory, self.registry, brain, on_status=self._on_status)
        return self._local_hub

    def prewarm_local_hub(self, *, background: bool = True) -> None:
        if not self.uses_local_hub or self._local_brain is None:
            return
        hub = self._get_local_hub()

        def run() -> None:
            try:
                hub.prewarm()
            except Exception as exc:
                log.warning("Could not pre-warm the local Voice Hub (%s)", exc)

        if background:
            threading.Thread(target=run, name="local-hub-prewarm", daemon=True).start()
        else:
            run()

    def prepare_mac_control(self) -> None:
        """Get ready for an order on this Mac while the user still talks, on a thread of its own."""
        if not self.uses_local_hub or self._local_brain is None or not self.config.computer_use.enabled:
            return
        mac = self._get_local_hub().mac

        def run() -> None:
            try:
                mac.prepare()
            except Exception as exc:
                log.warning("Could not prepare for an order on this Mac (%s)", type(exc).__name__)

        threading.Thread(target=run, name="mac-prepare", daemon=True).start()

    def drop_mac_question(self, *, unless: str = "") -> None:
        """The conversation is over, or something other than the question (`unless`) was said: a "yes" no longer answers it."""
        if self._local_hub is not None:
            self._local_hub.mac.drop_question(unless=unless)

    def invalidate_local_hub_cache(self) -> None:
        if self._local_hub is not None:
            self._local_hub.invalidate_warm_cache()

    def _ensure_reply_schema(self) -> Path:
        path = self.config.reply_schema_path
        path.parent.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(REPLY_JSON_SCHEMA, indent=2) + "\n"
        if not path.exists() or path.read_text(encoding="utf-8") != encoded:
            path.write_text(encoded, encoding="utf-8")
        return path

    @property
    def _chat_level(self) -> str:
        return self.config.t3.chat_thought_level or self.config.t3.thought_level or "low"

    @property
    def _scratch(self) -> ProjectMatch:
        return ProjectMatch("No project", self.config.t3.resolved_project, True)

    def _files_changed_since_last_send(self) -> bool:
        cfg, changed = self.config, False
        for p in (cfg.goals_path, cfg.schedule_path, cfg.memory_path, cfg.context_path, cfg.memory_review_path):
            try:
                st = p.stat()
                sig = (st.st_mtime, st.st_size)
            except OSError:
                sig = (0.0, 0)
            if self._last_file_sig.get(str(p)) != sig:
                changed, self._last_file_sig[str(p)] = True, sig
        return changed

    def _tail(self, target: str, *, wait: bool, use_output_schema: bool) -> list[str]:
        return [*(["--output-schema", str(self._ensure_reply_schema())] if use_output_schema else []),
                *(["--wait"] if wait else []), "--json", target, "-"]

    def build_start_command(self, *, title: str | None = None, thought_level: str | None = None, project_path: str | None = None,
                            wait: bool = True, generate_title: bool = False, use_output_schema: bool = False) -> list[str]:
        t3 = self.config.t3
        # Each provider names its reasoning option differently (effort / reasoningEffort / thought_level)
        opt = effort_option(t3.provider, thought_level or self._chat_level)
        return [t3.resolved_cli_path, "thread", "start", "--provider", t3.provider, "--model", t3.model,
                *(["--option", opt] if opt else []), "--title", title or self.config.effective_thread_title,
                *(["--generate-title"] if generate_title else []),
                *self._tail(project_path or t3.resolved_project, wait=wait, use_output_schema=use_output_schema)]

    def build_send_command(self, thread_id: str, *, wait: bool = True, use_output_schema: bool = False) -> list[str]:
        return [self.config.t3.resolved_cli_path, "thread", "send", *self._tail(thread_id, wait=wait, use_output_schema=use_output_schema)]

    def reset_thread(self) -> None:
        self.registry.clear_hub_thread()
        self.registry.set_focus(None)
        if self._local_hub is not None:
            self._local_hub.reset()

    def execute_route(self, decision: RouteDecision, *, force_new_thread: bool = False, extra_context: str = "",
                      stream: ReplyStream | None = None) -> T3Reply:
        check_cancelled()
        now = datetime.now()
        self.memory.mark_user_interaction(now)
        if decision.action == "spawn_build":
            build = self._spawn_build_thread(
                decision.cleaned_message, project=decision.project or self._scratch, now=now, async_run=decision.async_run,
                thought_level=decision.thought_level or self.config.t3.build_thought_level or "high",
                extra_context=decision.extra_context)  # the daemon's notes are personal, and a build runs in the cloud
            try:
                self.registry.record_usage("high", now=now)
            except Exception as exc:
                log.warning("Could not record usage for the HIGH build: %s", exc)
            return build
        if decision.action == "thread_reply" and decision.target_thread is not None:
            self.registry.record_usage("high" if decision.target_thread.thought_level == "high" else "low", now=now)
            return self._reply_to_worker_thread(decision.target_thread, decision.cleaned_message, async_run=decision.async_run, now=now)
        self.registry.record_usage("local" if self.uses_local_hub else "low", now=now)
        return self.send_hub_message(decision.cleaned_message, force_new_thread=force_new_thread,
                                     extra_context=extra_context or decision.extra_context, now=now, stream=stream)

    def _needs_hub_rollover(self, hub: TrackedThread | None, now: datetime) -> bool:
        mode = self.config.t3.thread_mode
        return (mode == "per_turn" or hub is None
                or (mode in ("daily", "smart") and hub.created_date != now.date().isoformat())
                or (mode == "smart" and hub.turn_count >= max(5, self.config.routing.hub_max_turns)))

    def _compact_hub_before_rollover(self, hub: TrackedThread, now: datetime) -> None:
        if hub.turn_count < 3:
            return
        log.info("Compacting hub thread %s (%d turns) into context.md before rollover", hub.thread_id, hub.turn_count)
        prompt = (
            "[SYSTEM COMPACTION — DO NOT ADDRESS USER] We are rolling over to a fresh low-token Voice Hub thread. "
            "Write a crisp summary (at most 10 short bullet points) of open loops, decisions, goals changes, "
            f"and personal context from this conversation into `{self.config.context_path}` (preserving the header). "
            "Reply with 'Compacted.' when done."
        )
        try:
            self._run_t3_cli(self.build_send_command(hub.thread_id, wait=True), prompt, wait=True)
            self.registry.record_usage("compaction", now=now)
        except Exception as exc:
            log.debug("Hub compaction skipped (%s)", exc)

    def send_hub_message(self, spoken_text: str, *, force_new_thread: bool = False, extra_context: str = "",
                         now: datetime | None = None, stream: ReplyStream | None = None) -> T3Reply:
        now = now or datetime.now()
        if self.uses_local_hub:
            reply = self._get_local_hub().send(
                spoken_text, force_new_thread=force_new_thread, extra_context=extra_context, now=now, stream=stream
            )
            return self._maybe_escalate_from_hub(reply, now=now)
        hub = self.registry.get_hub_thread()
        if not (force_new_thread or self._needs_hub_rollover(hub, now)) and hub is not None:
            payload = self._hub_payload(spoken_text, now, extra_context, first_turn=False)
            cmd = self.build_send_command(hub.thread_id, wait=True, use_output_schema=self.config.conversation.use_structured_output)
            try:
                reply = self._run_t3_cli(cmd, payload, wait=True)
                reply.thought_level = hub.thought_level
                self.registry.increment_turn(hub.thread_id, status="idle")
                return self._maybe_escalate_from_hub(reply, now=now)
            except RuntimeError as exc:
                log.warning("Existing hub thread %s failed (%s); starting fresh low hub.", hub.thread_id, exc)
                self.registry.clear_hub_thread()
                hub = None
        if hub is not None and not force_new_thread and self.config.t3.thread_mode == "smart":
            self._compact_hub_before_rollover(hub, now)
        return self._maybe_escalate_from_hub(self._start_new_hub_thread(spoken_text, now=now, extra_context=extra_context), now=now)

    def _hub_payload(self, message: str, now: datetime, extra_context: str, *, first_turn: bool) -> str:
        dirty = self._files_changed_since_last_send()
        parts = [self.memory.build_context_header(now, include_full_files=first_turn or dirty)]
        if first_turn:
            parts = [build_hub_persona(self.config), *parts,
                     f"### Rolling Context ({self.config.context_path})\n{self.registry.read_rolling_context()}",
                     f"### Tracked Worker Threads\n{self.registry.format_threads_brief(limit=5)}"]
        elif dirty:
            parts += [f"### Rolling context\n{self.registry.read_rolling_context()}",
                      f"### Tracked worker threads\n{self.registry.format_threads_brief(limit=4)}"]
        said = message if first_turn and message.startswith("[PROACTIVE EVENT") else f"User (spoken): {message}"
        return "\n\n".join([*parts, *([extra_context] if extra_context else []), said])

    def _maybe_escalate_from_hub(self, reply: T3Reply, *, now: datetime) -> T3Reply:
        return self._maybe_build_from_hub(self._maybe_send_from_hub(reply, now=now), now=now)

    def _maybe_send_from_hub(self, reply: T3Reply, *, now: datetime) -> T3Reply:
        sent = reply.send_to_thread
        if sent is None:
            return reply
        check_cancelled()
        worker = self.registry.get_thread(sent.thread) or self.registry.find_thread_by_query(sent.thread)
        if worker is None:
            log.warning("Hub asked to message thread %r, but no tracked worker matches it.", sent.thread)
            reply.reply = "I couldn't find that build thread, so nothing was sent."
            return reply
        log.info("Hub sent a message to %s: %s", worker.title, sent.message[:90])
        try:
            self.registry.record_usage("high" if worker.thought_level == "high" else "low", now=now)
            sent_reply = self._reply_to_worker_thread(worker, sent.message, async_run=True, now=now)
        except Exception as exc:
            log.warning("Failed to message %s: %s", worker.title, exc)
            reply.reply = f"I couldn't reach T3 Code, so nothing was sent to {worker.title}. Want me to try again?"
            return reply
        reply.launched_async = sent_reply.launched_async
        return reply

    def _maybe_build_from_hub(self, reply: T3Reply, *, now: datetime) -> T3Reply:
        eb = reply.escalate_build
        if eb is None or not eb.task.strip():
            return reply
        check_cancelled()
        proj = ((match_project_in_text(eb.project, self.config) if eb.project else None)
                or match_project_in_text(eb.task, self.config) or self._scratch)
        log.info(
            "%s Hub requested HIGH build escalation -> project=%s | task=%s",
            "Local" if self.uses_local_hub else "LOW", proj.name, eb.task[:90],
        )
        try:
            build = self._spawn_build_thread(eb.task, project=proj, thought_level=self.config.t3.build_thought_level or "high",
                                             async_run=self.config.routing.async_builds, now=now)
        except Exception as exc:
            log.warning("Failed to spawn escalated HIGH build thread: %s", exc)
            reply.reply = "I couldn't reach T3 Code to start that build, so nothing is running yet. Want me to try again?"
            reply.launched_async = False
            return reply
        try:
            self.registry.record_usage("high", now=now)
        except Exception as exc:
            log.warning("Could not record usage for the HIGH build: %s", exc)
        reply.reply = build.reply if build.tracking_failed else (reply.reply or build.reply)
        reply.launched_async = build.launched_async
        reply.tracking_failed = build.tracking_failed
        return reply

    def _start_new_hub_thread(self, message: str, *, now: datetime, extra_context: str = "") -> T3Reply:
        cfg, level = self.config, self._chat_level
        payload = self._hub_payload(message, now, extra_context, first_turn=True)
        title = cfg.effective_thread_title
        if cfg.t3.thread_mode in ("daily", "smart"):
            title = f"{title} ({now.date().isoformat()})"
        cmd = self.build_start_command(title=title, thought_level=level, project_path=cfg.t3.resolved_project,
                                       wait=True, use_output_schema=cfg.conversation.use_structured_output)
        reply = self._run_t3_cli(cmd, payload, wait=True)
        reply.thought_level = level
        if reply.thread_id and cfg.t3.thread_mode != "per_turn":
            self.registry.register_thread(TrackedThread(reply.thread_id, title, role="hub", project_path=cfg.t3.resolved_project,
                                                        thought_level=level, created_date=now.date().isoformat(), turn_count=1), set_hub=True)
        return reply

    def _spawn_build_thread(self, task_text: str, *, project: ProjectMatch, thought_level: str, async_run: bool,
                            now: datetime, extra_context: str = "") -> T3Reply:
        recent = self.registry.format_threads_brief(limit=5)
        title = f"Build: {task_text.strip()[:56].rstrip('.,!?')}"
        extra = f"\n\n{extra_context}" if extra_context else ""

        def launch(path: str, dir_hint: str = "") -> T3Reply:
            payload = (f"{build_worker_persona(self.config, project, target_dir_hint=dir_hint)}\n\n"
                       f"[Handoff | Local time: {now.strftime('%a %Y-%m-%d %I:%M %p')}]\n"
                       f"Recent build threads:\n{recent}{extra}\n\nUser build request (spoken): {task_text}")
            cmd = self.build_start_command(title=title, thought_level=thought_level, project_path=path, wait=not async_run, generate_title=True)
            return self._run_t3_cli(cmd, payload, wait=not async_run)

        path, name = project.path, project.name
        try:
            reply = launch(path)
        except RuntimeError as exc:
            if project.is_scratch or "No T3 Code project matches" not in str(exc):
                raise
            reply = None
            if self._register_t3_project(project.path):
                try:
                    reply = launch(path)
                except RuntimeError as retry_exc:
                    log.warning("Launch in newly added project %s failed (%s).", project.path, retry_exc)
            if reply is None:
                log.info("Folder %s not registered in T3 Code; launching in No project with path hint.", project.path)
                path, name = self.config.t3.resolved_project, "No project"
                reply = launch(path, dir_hint=project.path)

        reply.thought_level, reply.project_name, reply.launched_async = thought_level, name, async_run
        tracked = False
        if reply.thread_id:
            try:
                self.registry.register_thread(TrackedThread(
                    reply.thread_id, title, role="build", project_name=name, project_path=path, thought_level=thought_level,
                    created_date=now.date().isoformat(), turn_count=1, summary="" if async_run else reply.reply[:200],
                    **_run_fields(reply, async_run),
                ))
                tracked = True
            except Exception as exc:
                log.warning("Build thread %s started but could not be tracked: %s", reply.thread_id, exc)
            if tracked:
                try:
                    self.registry.append_context_note(f"Started HIGH build thread '{title}' in {name} ({reply.thread_id}).", now=now)
                except Exception as exc:
                    log.warning("Could not record context note for build thread %s: %s", reply.thread_id, exc)
        if async_run:
            where = "Scratch" if name == "No project" else name
            if tracked:
                reply.reply = (f"On it. I spun up a high-reasoning build thread in {where} for that. "
                               "I'll watch it in the background and let you know when it finishes or needs you.")
            else:
                reply.tracking_failed = True
                reply.reply = (f"I started a high-reasoning build thread in {where}, "
                               "but couldn't track it locally, so check T3 Code for its progress.")
            reply.listen_control = ListenControl(listen_mode="conversation", session_timeout_sec=90)
        return reply

    def _register_t3_project(self, path: str) -> bool:
        folder = Path(path).expanduser()
        if not folder.is_dir():
            return False
        cmd = [self.config.t3.resolved_cli_path, "project", "add", "--title", folder.name, str(folder)]
        try:
            proc = subprocess.run(cmd, text=True, capture_output=True, timeout=30, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            log.warning("Could not add %s as a T3 Code project (%s).", folder, exc)
            return False
        if proc.returncode != 0:
            log.warning("`t3 project add %s` failed: %s", folder, (proc.stderr or proc.stdout or "").strip()[:200])
            return False
        log.info("Registered %s as T3 Code project '%s'.", folder, folder.name)
        return True

    def _reply_to_worker_thread(self, worker: TrackedThread, message: str, *, async_run: bool, now: datetime) -> T3Reply:
        payload = f"[Voice Follow-up | {now.strftime('%I:%M %p')}]\nUser (spoken): {message}"
        reply = self._run_t3_cli(self.build_send_command(worker.thread_id, wait=not async_run), payload, wait=not async_run)
        reply.thread_id, reply.thought_level, reply.project_name = worker.thread_id, worker.thought_level, worker.project_name
        reply.launched_async = async_run
        self.registry.update_thread(worker.thread_id, **_run_fields(reply, async_run), last_used_at=stamp(now),
                                    turn_count=worker.turn_count + 1, announced_waiting=False)
        self.registry.touch_focus(now)
        if async_run:
            reply.reply = f"Sent that over to {worker.title}. I'll ping you when it wraps up."
        return reply

    def send_proactive_prompt(self, system_prompt: str) -> T3Reply:
        now = datetime.now()
        self.registry.record_usage("local" if self.uses_local_hub else "low", now=now)
        return self.send_hub_message(f"[PROACTIVE EVENT — SPEAK ALOUD TO USER]\n{system_prompt}", now=now)

    def show_thread(self, thread_id: str, *, messages: int = 2) -> dict[str, Any] | None:
        cmd = [self.config.t3.resolved_cli_path, "thread", "show", "--messages", str(messages), "--json", thread_id]
        try:
            proc = subprocess.run(cmd, text=True, capture_output=True, timeout=15, check=False)
            return _last_json(proc.stdout) if proc.returncode == 0 and proc.stdout else None
        except Exception as exc:
            log.debug("show_thread(%s) failed: %s", thread_id, exc)
        return None

    def _run_t3_cli(self, cmd: list[str], stdin_text: str, *, wait: bool = True) -> T3Reply:
        if not (Path(cmd[0]).exists() or shutil.which(cmd[0])):
            raise RuntimeError(f"T3 Code CLI not found at {cmd[0]}. Open T3 Code once to install ~/.t3/bin/t3.")
        log.info("Running T3 Code: %s", " ".join(cmd[:12]))
        timeout = self.config.t3.timeout_seconds if wait else 30
        if wait and is_cancellable():
            proc = _run_until_cancelled(cmd, stdin_text, timeout)
        else:
            proc = subprocess.run(cmd, input=stdin_text, text=True, capture_output=True, timeout=timeout, check=False)
        stdout, stderr = (proc.stdout or "").strip(), (proc.stderr or "").strip()
        parsed = _last_json(stdout)
        if proc.returncode == 2:
            return T3Reply(str((parsed or {}).get("threadId") or ""), "Hey, I need your input inside the T3 Code window for that one.",
                           "waiting", needs_input=True)
        if proc.returncode != 0:
            raise RuntimeError(f"T3 Code error: {(parsed or {}).get('error') or stderr or stdout or f'exit code {proc.returncode}'}")
        if not parsed:
            raise RuntimeError(f"Unexpected non-JSON response from T3 Code: {stdout[:200]}")
        raw_reply = str(parsed.get("reply") or "").strip()
        out = parsed.get("output")
        if out is None and raw_reply.startswith("{") and raw_reply.endswith("}"):
            try:
                maybe = json.loads(raw_reply)
                out = maybe if isinstance(maybe, dict) and "speak" in maybe else None
            except Exception:
                pass
        speak, listen = _listen_control_from_output(out, self.config)
        return T3Reply(
            thread_id=str(parsed.get("threadId") or ""), reply=raw_reply if speak is None else speak,
            status=str(parsed.get("status") or ("completed" if wait else "running")), error=parsed.get("error"),
            listen_control=listen, escalate_build=_escalate_build_from_output(out),
            send_to_thread=_thread_message_from_output(out), awake_confirmed=_awake_from_output(out),
            quiet_until=str(_field(out, "quiet_until") or "").strip(), screen_activity=_screen_activity_from_output(out),
            volume=_volume_from_output(out),
        )


def _run_until_cancelled(cmd: list[str], stdin_text: str, timeout: float) -> subprocess.CompletedProcess[str]:
    check_cancelled()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            start_new_session=True)
    try:
        stdout, stderr = run_cancellable(lambda: proc.communicate(stdin_text, timeout=timeout))
    except BaseException:
        _stop_process_group(proc)
        raise
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def _stop_process_group(proc: subprocess.Popen[str]) -> None:
    """SIGTERM the CLI's whole process group, then SIGKILL whatever outlives the grace period."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        proc.wait()
        return
    deadline = time.monotonic() + 2.0
    while _group_alive(proc.pid) and time.monotonic() < deadline:
        if proc.poll() is not None:
            deadline = min(deadline, time.monotonic() + 0.3)
        time.sleep(0.02)
    if _group_alive(proc.pid):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()

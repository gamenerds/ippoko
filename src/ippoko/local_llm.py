from __future__ import annotations

import contextlib
import gc
import logging
import re
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ippoko.cancel import check_cancelled, is_cancellable, stop_generation_when_cancelled
from ippoko.config import IppokoConfig
from ippoko.llama_server import LlamaServerBackend, is_llama_model_cached
from ippoko.models import UTILITY_MODEL, LocalModelChoice, current_local_model, is_complete_mlx_snapshot
from ippoko.music import NowPlaying, looks_like_music_noise
from ippoko.screens import SCREEN_DESCRIBE_PROMPT, SCREEN_READ_PROMPT, parse_screen_reading

log = logging.getLogger("ippoko.local_llm")

HUB_SLOT, CLASSIFIER_SLOT = 0, 1
MAX_PROMPT_STATES = 28  # more than the prompts in use, so none is read again every turn
WARM_SLICE_CHARS = 1000  # about a quarter second of reading, the longest `warm` keeps another request waiting


@dataclass
class TurnDecision:
    action: str
    backchannel: str = "right"
    reason: str = ""


_INCOMPLETE_TAIL_RE = re.compile(
    r"\b(is|are|was|were|be|been|to|of|for|with|about|into|from|and|but|or|so|because|since|while|if|when|that|which|"
    r"who|like|um|uh|uhh|umm|well|actually|basically|mean|think|thinking)\s*[,.:;-]*\s*$",
    re.IGNORECASE,
)
_EXPLICIT_END_RE = re.compile(
    r"\b(?:over\s*(?:and|&|n)?\s*out|over\s+now|that'?s\s+it|that'?s\s+all|go\s+ahead)\s*[.!?]*\s*$", re.IGNORECASE
)
_QUESTION_START_RE = re.compile(
    r"^\s*(?:what|where|when|why|how|who|can\s+you|could\s+you|would\s+you|do\s+you|did\s+you|are\s+you|is\s+there|"
    r"tell\s+me|check|remind|build|fix|switch|focus)\b",
    re.IGNORECASE,
)
_CONFIRM_REPLY_RE = re.compile(
    r"^(?:yeah|yep|yes|sure|do\s+it|go\s+ahead|no|nope|nah|cancel|skip|wait)\b", re.IGNORECASE
)


def _fast_heuristic_gate(
    transcript: str,
    *,
    assistant_name: str,
    in_session: bool,
    listen_mode: str,
    pause_sec: float,
    pause_tolerance_sec: float,
    smart_turn_complete: bool = False,
) -> TurnDecision | None:
    clean = transcript.strip()
    if not clean or looks_like_music_noise(clean):
        return TurnDecision("IGNORE", reason="music/noise artifact")
    if _EXPLICIT_END_RE.search(clean):
        return TurnDecision("SEND", reason="explicit end phrase")
    words = clean.split()
    if in_session and listen_mode == "confirm" and len(words) <= 4 and _CONFIRM_REPLY_RE.match(clean):
        return TurnDecision("SEND", reason="short confirmation reply")
    if _INCOMPLETE_TAIL_RE.search(clean) and pause_sec < max(pause_tolerance_sec * 2.2, 6.0):
        return TurnDecision("WAIT", reason="incomplete trailing clause")
    addressed = assistant_name.lower() in clean.lower()
    if (
        len(words) <= 2
        and pause_sec < pause_tolerance_sec
        and not addressed
        and not clean.endswith("?")
        and not (smart_turn_complete and in_session)
    ):
        return TurnDecision("WAIT", reason="brief fragment, waiting for continuation")
    return None


AWAKE_JUDGE_PROMPT = """The assistant is waking the user up in the morning. Read what the user said (speech recognition, may be garbled) and judge whether they have actually gotten up.

Reply with exactly one word:
up     they clearly say they are out of bed / up / at their desk / showered / dressed
bed    they say they are still in bed, not up yet, or want to sleep more
none   anything else: greetings like "good morning", chatting, questions, or unclear

Examples:
good morning -> none
good morning Dopa, I'm up -> up
I'm out of bed -> up
okay okay I'm at my desk now -> up
I'm not up, I just said good morning -> bed
I'm still in bed -> bed
five more minutes -> bed
sorry, sick morning -> none
I did not say that I'm up -> bed"""


STANDBY_JUDGE_PROMPT = """You guard a voice assistant's "standby" mode (mic closed until its name is said). Standby is ONLY allowed when the user asked for it or implied it.
Read what the user just said to the assistant (speech recognition, may be garbled) and decide.

Reply with exactly one word:
quiet   the user asks or implies the assistant should go quiet / stop listening / leave them alone, or says they are talking to someone else (a call, a person in the room, "that wasn't for you")
talk    anything else, including: answering a check-in, saying they are about to do a task, stepping away for a walk or errand, thanks, goodbye, good night, unclear or out-of-character text

Examples:
go quiet for a bit -> quiet
I'm on a call right now -> quiet
hold on, I'm talking to my mom -> quiet
leave me alone for a while, I need to focus -> quiet
that wasn't for you -> quiet
it's not raining anymore -> talk
okay I'll walk the dog now -> talk
the résumé, opening it now -> talk
thanks Dopa -> talk
good night -> talk
I'm going to play a game for a bit -> talk"""


TURN_CONTROL_PROMPT = """You sort what a user just said to a voice assistant into ONE word. The text is speech recognition and may be garbled.
The first line gives the assistant's state:
mode            always_on (it listens to everything) or wake_word ("standby": it hears only turns that start with its name)
in_session      true when a conversation with the assistant is open
push_to_talk    true when the user held a key to talk, so the words are surely for the assistant
pomodoro_active true when a Pomodoro or break timer is running

Reply with exactly one word:
standby          the user tells the assistant to go quiet, enter standby, or stop responding
not_you          the user says they were not talking to the assistant (talking to someone else, on a call, "that wasn't for you")
resume           only when mode=wake_word: the user only tells the assistant to leave standby and keep listening again, with no other request
resume_and_talk  only when mode=wake_word: the user tells the assistant to leave standby AND asks a question or gives a request
goodbye          only when in_session=true: the user wraps up the conversation (thanks, bye, all good, talk later)
cancel           the user takes back what they just started saying (never mind, forget it, cancel that). NOT stopping music, a timer or a video
ignore           only when in_session=false and push_to_talk=false: a stray filler word not meant for the assistant (um, uh, hmm, yeah)
pomodoro         start, pause, resume, stop, skip, check, adjust or configure a Pomodoro, focus timer or break timer
setting          change an assistant setting: AI model, voice, speech speed, listening mode, personality, name, barge-in, backchannels, wake-up alarm time, music comments, check-ins, mute or unmute, stop listening
pass             everything else: Mac orders ("open Chrome", "click reply", "pause Spotify", "turn the volume up"), questions, chat, notes, reminders, coding work, check-in answers

Examples:
mode=always_on, in_session=true, push_to_talk=false, pomodoro_active=false
User: go quiet for a bit -> standby
mode=always_on, in_session=true, push_to_talk=false, pomodoro_active=false
User: sorry, I wasn't talking to you -> not_you
mode=always_on, in_session=false, push_to_talk=false, pomodoro_active=false
User: hold on, I'm on a call -> not_you
mode=wake_word, in_session=true, push_to_talk=false, pomodoro_active=false
User: okay you can keep listening now -> resume
mode=wake_word, in_session=true, push_to_talk=false, pomodoro_active=false
User: go back to conversation mode and tell me a joke -> resume_and_talk
mode=wake_word, in_session=true, push_to_talk=false, pomodoro_active=false
User: why do you keep going into standby -> pass
mode=always_on, in_session=true, push_to_talk=false, pomodoro_active=false
User: thanks, that's all for now -> goodbye
mode=always_on, in_session=true, push_to_talk=false, pomodoro_active=false
User: thanks, can you also build a landing page -> pass
mode=always_on, in_session=false, push_to_talk=false, pomodoro_active=false
User: never mind -> cancel
mode=always_on, in_session=true, push_to_talk=false, pomodoro_active=false
User: stop the music -> pass
mode=always_on, in_session=false, push_to_talk=false, pomodoro_active=false
User: hmm -> ignore
mode=always_on, in_session=false, push_to_talk=false, pomodoro_active=false
User: yeah, let's build that app -> pass
mode=always_on, in_session=false, push_to_talk=false, pomodoro_active=false
User: start a 25 minute pomodoro -> pomodoro
mode=always_on, in_session=true, push_to_talk=false, pomodoro_active=true
User: how much time is left -> pomodoro
mode=always_on, in_session=true, push_to_talk=false, pomodoro_active=false
User: switch to the Gemini model -> setting
mode=always_on, in_session=true, push_to_talk=false, pomodoro_active=false
User: talk a little faster -> setting
mode=always_on, in_session=true, push_to_talk=false, pomodoro_active=false
User: wake me up at 7 tomorrow -> setting
mode=always_on, in_session=true, push_to_talk=false, pomodoro_active=false
User: open Chrome and click reply -> pass
mode=always_on, in_session=true, push_to_talk=false, pomodoro_active=false
User: remind me to call mom at five -> pass
mode=always_on, in_session=true, push_to_talk=false, pomodoro_active=false
User: yeah I'm working on it -> pass"""

TURN_CONTROLS = frozenset(
    {"standby", "not_you", "resume", "resume_and_talk", "goodbye", "cancel", "ignore", "pomodoro", "setting", "pass"}
)

BUILD_INTENT_PROMPT = """You decide whether a voice assistant should start a coding job. Read what the user just said (speech recognition, may be garbled) and the assistant's previous line.

The key question: is the user telling THE ASSISTANT to do coding work now?
Reply "build" ONLY when the user asks or tells the assistant ("you", "can you", or a command like "fix X", "build me Y") to write, fix, build, change or debug code or software. Also "build" when the assistant's previous line offered to fix or build something and the user accepts ("yes", "sure", "do it", "go ahead").
Reply "chat" for everything else, including:
- the user talking about what THEY are doing, did or will do ("I'm building", "I'm implementing", "I'm refactoring", "I'm going to write code", "working on the site", "deploying later"), even with coding words
- status updates and answers to check-ins
- complaints or questions about the assistant's behaviour
- words meant for someone else, or instructions the user is dictating to another agent or window
- plans, schedules, routines, reminders, chat, questions, explanations
- "yes" when the previous line was not an offer to build or fix code
If unsure, reply "chat".

If "build" and one of the listed projects is the target, reply build|<project>. Use ippoko for anything about the assistant itself (its name is given): audio, mic, speech, alarm, check-ins, routing, threads, daemon, menubar.

Examples:
Assistant: How's the website going? / User: I'm resuming building the website and comparing design implementations -> chat
User: I'm building my website right now -> chat
User: I'm implementing the checkout flow and refactoring the API -> chat
User: okay, I'm going to write some code now -> chat
User: working on the daemon, deploying it later -> chat
User: in the other window I'm telling Claude: refactor the auth module -> chat
User: why did you start that thread, I never asked -> chat
User: why do you keep starting threads when I talk about my work? -> chat
User: help me build a morning routine -> chat
User: fix the bug in Ippoko where the mic cuts me off -> build|ippoko
User: you have to fix it, you keep starting threads when I talk about my work -> build|ippoko
User: in web app, change the hero spacing -> build|web app
User: write me a script that renames my photos -> build
Assistant: Want me to spin up a build to fix the alarm volume? / User: yes -> build|ippoko
Assistant: Want me to spin up a build to fix the alarm volume? / User: no, later -> chat
Assistant: Did you drink water? / User: yes -> chat"""


CONTEXT_NEED_PROMPT = """A voice assistant can look at the user's screens and read a private timeline of the apps they used today. Read what the user just said (speech recognition, may be garbled) and decide what it needs to answer.

Reply with exactly one word:
screen  the user asks the assistant to look at, check, read or comment on what is on their screen, display or monitor right now
day     the user asks how they spent their own time today: what they did, got done, worked on, how long they spent on something, where their time went, whether they were productive
both    the user asks for both
none    anything else, including: plans for later, what to do next, telling the assistant what they did, questions about the assistant's day, screen time or monitors as a topic, chat

When unsure, reply none.

Examples:
can you look at my screen? -> screen
check my screen and tell me what you think -> screen
what's on my main monitor right now? -> screen
what did I do today? -> day
where did my afternoon go -> day
how much time did I spend on LinkedIn -> day
did I actually get any work done today? -> day
look at my screen, have I been working all day? -> both
what should I do today -> none
I got nothing done today -> none
how was your day -> none
my screen time is way too high -> none
I need a new monitor stand -> none
tell me a joke -> none"""


TURN_GATE_PROMPT = """You are the turn-taking gate for voice assistant {name}. Classify the live mic transcript as ONE word:
IGNORE: song lyrics, TV, garbled noise, or chatter NOT directed at {name} (likely when music plays, the room is noisy, or in_session=false).
WAIT: the last sentence is cut off before it ends, or trails off.
BACKCHANNEL: long story paused midway (ONLY if backchannels_allowed=true).
SEND: the last sentence is finished: a question, command, statement, or reply to {name}. The caller handles pause length.

in_session=true "The first thing is" -> WAIT
in_session=true "I was going to call her but I" -> WAIT
in_session=true "What's on my schedule today?" -> SEND
in_session=true "I finished the laundry and now I'm making lunch." -> SEND
in_session=true "Yeah, that sounds nice." -> SEND
in_session=false, music playing "Under the bridge downtown is where I drew some blood" -> IGNORE
in_session=true, noisy "Often sizeMI Pow Sang Kas rated" -> IGNORE
in_session=false, music playing "Hey {name}, remind me to call Mom at three." -> SEND
in_session=false, music playing "{name}, what time is it?" -> SEND
speech_sec=11, backchannels_allowed=true "I've been putting off the landing page all week because" -> BACKCHANNEL

Reply with ONLY one word."""

_MUSIC_VIBES = {
    "cute_anime": "cute, upbeat, playfully teasing anime best friend",
    "cozy_pal": "warm, cozy, chill best friend",
    "blunt_friend": "sharp, warm, slightly cheeky best friend",
}

TURN_COMPACT_PROMPT = (
    "Compact this past voice-conversation turn for memory so future replies stay fast and accurate. "
    "Keep every concrete point, name, decision, request, plot detail, and ending in plain concise prose "
    "(under 350 characters). Output ONLY the compacted text."
)


def build_intent_user_prompt(
    text: str, project_names: list[str], last_assistant_line: str = "", assistant_name: str = ""
) -> str:
    lines = [f"Projects: {', '.join(project_names[:12]) or '(none)'}"]
    if assistant_name.strip():
        lines.append(f"Assistant's name: {assistant_name.strip()}")
    if last_assistant_line.strip():
        lines.append(f"Assistant: {last_assistant_line.strip()[:240]}")
    lines.append(f"User: {text.strip()}")
    return "\n".join(lines)


def parse_build_intent(raw: str) -> tuple[str, str]:
    answer = raw.strip().strip("`'\"").strip()
    if not re.match(r"build\b", answer, re.IGNORECASE):
        return "low", ""
    proj_hint = ""
    if "|" in answer:
        candidate = answer.split("|", 1)[1].splitlines()[0].strip().strip("`'\". ")
        if candidate and candidate.lower() not in ("none", "scratch", "no project", "unknown"):
            proj_hint = candidate
    return "high", proj_hint


_MISTRAL_FALLBACK_CHAT_TEMPLATE = (
    "{{ bos_token }}"
    "{%- set sys = messages[0]['content'] if messages and messages[0]['role'] == 'system' else '' -%}"
    "{%- set msgs = messages[1:] if sys else messages -%}"
    "{%- for m in msgs -%}"
    "{%- if m['role'] == 'user' -%}[INST] {{ (sys + '\\n\\n' + m['content']) if (loop.first and sys) else m['content'] }} [/INST]"
    "{%- elif m['role'] == 'assistant' -%}{{ m['content'] }}{{ eos_token }}"
    "{%- endif -%}{%- endfor -%}"
)


_FIRST_TURN_TOKENS = 12  # at most, in what `_first_turn` adds after the system prompt


def _first_turn(system_prompt: str) -> list[dict[str, Any]]:
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": "hi"}]


def cached_mlx_snapshot(repo: str) -> Path | None:
    """Return the local snapshot directory for an MLX repo if completely cached locally."""
    local = Path(repo)
    if local.is_dir():
        return local
    try:
        from mlx_vlm.utils import get_model_path

        path = get_model_path(repo, local_files_only=True)
    except Exception:
        return None
    return path if is_complete_mlx_snapshot(path) else None


def _stream_mlx(model: Any, processor: Any, prompt: str, on_text: Callable[[str], None], **kwargs: Any) -> str:
    """`mlx_vlm.generate`, with `on_text` called on all the text so far."""
    from mlx_vlm import stream_generate

    getattr(processor, "tokenizer", processor).stopping_criteria.reset(model.config.eos_token_id)
    text = ""
    with contextlib.closing(stream_generate(model, processor, prompt, **kwargs)) as chunks:
        for chunk in chunks:  # to the very end: that is when the prompt cache state is saved
            if not chunk.is_draft:
                text += chunk.text
                on_text(text)
    clean_output = getattr(processor, "clean_output", None)
    return clean_output(text) if callable(clean_output) else text


def is_local_model_cached(choice: LocalModelChoice) -> bool:
    if choice.engine == "llama_cpp":
        return is_llama_model_cached(choice)
    return cached_mlx_snapshot(choice.repo) is not None


class LocalBrain:
    """
    Two models. The utility model (`_util_*`, always `UTILITY_MODEL`) takes CLASSIFIER_SLOT requests: turn-taking, routing,
    tool planning and screenshots. The chat model the user picked takes the rest. Each covers for the other when it could
    not load, and they share one copy of the weights when the user picked the utility model.
    """

    def __init__(self, config: IppokoConfig) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._llama_idle = threading.Condition()
        self._llama_requests = 0
        self._model = None
        self._processor = None
        self._tokenizer = None
        self._llama: LlamaServerBackend | None = None
        self._load_failed = False
        self.downloading = ""  # the repo being downloaded right now
        self._prompt_states: dict[str, object] = {}
        self._hub_cache_key: str | None = None
        self._util_model = None
        self._util_processor = None
        self._util_tokenizer = None
        self._util_prompt_states: dict[str, object] = {}

    @property
    def _loaded(self) -> bool:
        return self._model is not None or self._llama is not None

    def _on_llama(self, slot: int | None) -> bool:
        return self._llama is not None and (slot != CLASSIFIER_SLOT or self._util_model is None)

    @contextlib.contextmanager
    def _in_use(self, slot: int | None = CLASSIFIER_SLOT) -> Iterator[bool]:
        """Keep the loaded models alive for one request; yields False when nothing is loaded.

        MLX requests hold `_lock`. llama-server requests release it so both slots run at once; closing waits for them.
        """
        with self._lock:
            if not self._on_llama(slot):
                yield self._loaded
                return
            with self._llama_idle:
                self._llama_requests += 1
        try:
            yield True
        finally:
            with self._llama_idle:
                self._llama_requests -= 1
                self._llama_idle.notify_all()

    def warmup(self, *, on_phase: Callable[[str], None] | None = None) -> bool:
        if not self.config.local_llm.enabled or self._load_failed:
            return False
        if self._loaded:
            return True
        with self._lock:
            return self._load_unlocked(on_phase=on_phase) or self._loaded

    def _load_unlocked(self, *, on_phase: Callable[[str], None] | None = None) -> bool:
        """Load what is missing; True when the chosen chat model is the one that answers."""
        if not self.config.local_llm.enabled or self._load_failed:
            return False
        if self._loaded:
            return True
        choice = current_local_model(self.config)
        shared = choice.id == UTILITY_MODEL
        if self._util_model is None:
            try:
                self._load_utility_unlocked(on_phase=on_phase if shared else None)
            except Exception as exc:
                self._close_utility_unlocked()
                log.warning("Could not load the utility model %s (%s).", UTILITY_MODEL, exc)
        if not shared:
            try:
                self._load_chat_unlocked(choice, on_phase=on_phase)
                log.info("Local model ready (%s)", choice.label)
                return True
            except Exception as exc:
                self._close_chat_unlocked()
                log.warning("Could not load local model %s (%s).", choice.label, exc)
        if self._util_model is None:
            log.warning("No local model loaded; falling back to heuristics.")
            self._load_failed = True
            return False
        self._model, self._processor, self._tokenizer = self._util_model, self._util_processor, self._util_tokenizer
        log.info("Local model ready (%s answers chat and tools)", UTILITY_MODEL)
        return shared

    def _load_utility_unlocked(self, *, on_phase: Callable[[str], None] | None = None) -> None:
        self._util_model, self._util_processor, self._util_tokenizer = self._load_mlx(UTILITY_MODEL, on_phase=on_phase)
        self._warm_classifiers_unlocked()

    def _load_chat_unlocked(self, choice: LocalModelChoice, *, on_phase: Callable[[str], None] | None = None) -> None:
        if choice.engine == "llama_cpp":
            backend = LlamaServerBackend(self.config, choice)
            backend.start(on_phase=on_phase)
            self._llama = backend
        else:
            self._model, self._processor, self._tokenizer = self._load_mlx(choice.repo, on_phase=on_phase)
        self._chat_unlocked([{"role": "user", "content": "Reply OK."}], max_tokens=2, temperature=0.0)
        if self._util_model is None and self._llama is None:
            self._warm_classifiers_unlocked()

    def _load_mlx(self, repo: str, *, on_phase: Callable[[str], None] | None = None) -> tuple[Any, Any, Any]:
        from mlx_vlm import load
        from mlx_vlm.utils import get_model_path

        model_path = cached_mlx_snapshot(repo)
        if model_path is None:
            log.info("Downloading local MLX model (%s)...", repo)
            if on_phase is not None:
                on_phase("downloading")
            self.downloading = repo
            try:
                model_path = get_model_path(repo)
            finally:
                self.downloading = ""
        log.info("Loading local MLX model (%s)...", repo)
        if on_phase is not None:
            on_phase("warming")
        model, processor = load(str(model_path))
        tokenizer = getattr(processor, "tokenizer", processor)
        if not getattr(tokenizer, "chat_template", None):
            tokenizer.chat_template = _MISTRAL_FALLBACK_CHAT_TEMPLATE
        return model, processor, tokenizer

    def _warm_classifiers_unlocked(self) -> None:
        from ippoko.nudges import NUDGE_REPLY_PROMPT
        from ippoko.pomodoro import POMODORO_PROMPT
        from ippoko.voice_settings import MODEL_REQUEST_PROMPT, SETTINGS_SYSTEM_PROMPT
        from ippoko.wake_schedule import WAKE_REQUEST_PROMPT

        for system_prompt in (
            TURN_CONTROL_PROMPT, POMODORO_PROMPT, MODEL_REQUEST_PROMPT, WAKE_REQUEST_PROMPT, SETTINGS_SYSTEM_PROMPT,
            BUILD_INTENT_PROMPT, CONTEXT_NEED_PROMPT, NUDGE_REPLY_PROMPT,
        ):
            self._generate_unlocked(system_prompt, "hi", max_tokens=1, cache_prefix=True)

    def _close_chat_unlocked(self) -> None:
        with self._llama_idle:
            self._llama_idle.wait_for(lambda: self._llama_requests == 0)
        llama, self._llama = self._llama, None
        if llama is not None:
            llama.stop()
        if self._model is None:
            return
        self._model = self._processor = self._tokenizer = None
        self._prompt_states.clear()
        self._hub_cache_key = None
        self._free_mlx_memory()

    def _close_utility_unlocked(self) -> None:
        if self._util_model is None:
            return
        self._util_model = self._util_processor = self._util_tokenizer = None
        self._util_prompt_states.clear()
        self._free_mlx_memory()

    @staticmethod
    def _free_mlx_memory() -> None:
        import mlx.core as mx

        gc.collect()
        mx.clear_cache()

    def clear_prompt_cache(self) -> None:
        with self._lock:
            if not self._prompt_states:
                return
            self._prompt_states.clear()
            self._hub_cache_key = None
            self._free_mlx_memory()

    def _prompt_cache_state(self, states: dict[str, object], cache_key: str, slot: int | None) -> object:
        from mlx_vlm.generate.common import PromptCacheState

        if slot == HUB_SLOT and states is self._prompt_states and cache_key != self._hub_cache_key:
            if self._hub_cache_key is not None:
                states.pop(self._hub_cache_key, None)
            self._hub_cache_key = cache_key
        state = states.pop(cache_key, None) or PromptCacheState()
        states[cache_key] = state
        while len(states) > MAX_PROMPT_STATES:
            states.pop(next(iter(states)))
        return state

    def close(self) -> None:
        with self._lock:
            self._close_chat_unlocked()
            self._close_utility_unlocked()

    def reload(self, *, on_phase: Callable[[str], None] | None = None) -> bool:
        """Swap the chat model for the configured one; False when it could not load (the utility model then chats)."""
        with self._lock:
            self._close_chat_unlocked()
            self._load_failed = False
            return self._load_unlocked(on_phase=on_phase)

    def _generate_unlocked(
        self, system_prompt: str, user_prompt: str, *, max_tokens: int = 24, cache_prefix: bool = False
    ) -> str:
        return self._chat_unlocked(
            [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            max_tokens=max_tokens,
            temperature=0.0,
            cache_key=system_prompt if cache_prefix else None,
            slot=CLASSIFIER_SLOT,
        )

    def _ask(self, system_prompt: str, user_prompt: str, *, max_tokens: int, cache_prefix: bool = True) -> str | None:
        if not self.warmup():
            return None
        with self._in_use() as ready:
            if not ready:
                return None
            return self._generate_unlocked(system_prompt, user_prompt, max_tokens=max_tokens, cache_prefix=cache_prefix)

    def _chat_unlocked(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 384,
        temperature: float = 0.2,
        repetition_penalty: float | None = None,
        json_object: bool = False,
        cache_key: str | None = None,
        images: list[str] | None = None,
        slot: int | None = None,
        reasoning_effort: str | None = None,
        on_text: Callable[[str], None] | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> str:
        check_cancelled()
        if self._on_llama(slot):
            if tools:
                return ""
            return self._llama.chat(
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                repetition_penalty=repetition_penalty,
                json_object=json_object,
                images=images,
                slot=slot,
                reasoning_effort=reasoning_effort,
                on_text=on_text,
            )
        from mlx_vlm import generate

        if self._util_model is not None and (slot == CLASSIFIER_SLOT or self._model is None):
            model, processor, tokenizer = self._util_model, self._util_processor, self._util_tokenizer
            prompt_states = self._util_prompt_states
        else:
            model, processor, tokenizer = self._model, self._processor, self._tokenizer
            prompt_states = self._prompt_states
        assert model is not None and processor is not None and tokenizer is not None
        prompt = tokenizer.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True)
        if json_object:
            prompt += "{"
        kwargs: dict[str, Any] = {}
        if cache_key and not images:
            kwargs["prompt_cache_state"] = self._prompt_cache_state(prompt_states, cache_key, slot)
        if images:
            kwargs["image"] = images
        if repetition_penalty is not None:
            kwargs.update(repetition_penalty=repetition_penalty, repetition_context_size=512)
        if is_cancellable():
            kwargs["logits_processors"] = [stop_generation_when_cancelled]
        kwargs.update(max_tokens=max_tokens, temperature=temperature)

        def whole(text: str) -> str:
            text = text.strip()
            return "{" + text if json_object and not text.startswith("{") else text

        try:
            if on_text is None:
                text = generate(model, processor, prompt, **kwargs).text
            else:
                text = _stream_mlx(model, processor, prompt, lambda so_far: on_text(whole(so_far)), **kwargs)
        except BaseException:
            # Stopped midway (cancelled, or out of GPU memory), the KV cache no longer matches the tokens recorded for it.
            if cache_key:
                prompt_states.pop(cache_key, None)
            raise
        return whole(text)

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 384,
        temperature: float = 0.2,
        repetition_penalty: float | None = None,
        json_object: bool = False,
        cache_key: str | None = None,
        images: list[str] | None = None,
        slot: int | None = None,
        reasoning_effort: str | None = None,
        on_text: Callable[[str], None] | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> str | None:
        """
        The model's answer. `on_text` gets all of it so far each time it grows, from whichever thread reads it. `tools` are
        JSON schemas for the tools model, which answers with `<tool_call>` blocks; llama-server takes none and answers "".
        """
        if not self.warmup():
            return None
        with self._in_use(slot) as ready:
            if not ready:
                return None
            return self._chat_unlocked(
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                repetition_penalty=repetition_penalty,
                json_object=json_object,
                cache_key=cache_key,
                images=images,
                slot=slot,
                reasoning_effort=reasoning_effort,
                on_text=on_text,
                tools=tools,
            )

    def warm(
        self, system_prompt: str, *, cache_key: str, stop: Callable[[], bool], tools: list[dict[str, Any]] | None = None
    ) -> None:
        """
        Read a prompt into the tools model's cache ahead of its first use, in slices, so a request that comes meanwhile waits
        for one slice and not for all of it. Ends early once `stop` says so.
        """
        if self._util_model is None or self._has_read(system_prompt, cache_key, tools):
            return
        for end in (*range(WARM_SLICE_CHARS, len(system_prompt), WARM_SLICE_CHARS), len(system_prompt)):
            if stop():
                return
            self.chat(
                _first_turn(system_prompt[:end]), max_tokens=1, temperature=0.0, cache_key=cache_key, slot=CLASSIFIER_SLOT,
                tools=tools if end == len(system_prompt) else None,
            )
            time.sleep(0.01)  # a waiting request takes the lock here; without a pause this thread could take it right back

    def _has_read(self, system_prompt: str, cache_key: str, tools: list[dict[str, Any]] | None) -> bool:
        state, tokenizer = self._util_prompt_states.get(cache_key), self._util_tokenizer
        if state is None or tokenizer is None:
            return False
        prompt = tokenizer.apply_chat_template(_first_turn(system_prompt), tools=tools, tokenize=False, add_generation_prompt=True)
        tokens = tokenizer.encode(prompt, add_special_tokens=False)
        return len(tokens) - state.find_prefix_length(tokens) <= _FIRST_TURN_TOKENS

    def plan_actions(self, system_prompt: str, user_prompt: str) -> str | None:
        # Not `json_object`: it starts the answer with "{", and Qwen then invents an action instead of closing an empty "{}".
        return self.chat(
            [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            max_tokens=200,
            temperature=0.0,
            cache_key=system_prompt,
            slot=CLASSIFIER_SLOT,
        )

    def compact_turn(self, role: str, text: str) -> str | None:
        """Condense one long past turn on the fast utility model so history stays brief without dropping points."""
        label = "User" if role == "user" else "Assistant"
        out = self._ask(TURN_COMPACT_PROMPT, f"{label}: {text}", max_tokens=160, cache_prefix=True)
        return out.strip() if out and out.strip() else None

    def download_model(self, choice: LocalModelChoice) -> None:
        """Download weights for `choice` without unloading or switching the active model."""
        if is_local_model_cached(choice):
            return
        self.downloading = choice.repo
        try:
            if choice.engine == "llama_cpp":
                from ippoko.llama_server import resolve_weight

                for filename in (choice.gguf_file, choice.mmproj_file, choice.draft_file):
                    if filename:
                        resolve_weight(choice.repo, filename)
            else:
                from mlx_vlm.utils import get_model_path

                get_model_path(choice.repo)
        finally:
            if self.downloading == choice.repo:
                self.downloading = ""

    def _judge(self, system_prompt: str, text: str, yes: str, no: str) -> bool | None:
        raw = self._ask(system_prompt, text.strip(), max_tokens=3) if text.strip() else None
        token = re.sub(r"[^a-z]", "", (raw or "").lower())
        return True if token.startswith(yes) else False if token.startswith(no) else None

    def read_screen(self, image_path: Path) -> tuple[str, str]:
        out = self._look(image_path, SCREEN_READ_PROMPT, max_tokens=70)
        return parse_screen_reading(out) if out else ("", "")

    def describe_screen(self, image_path: Path) -> str:
        """What's on that screenshot in some detail, for when the user asks for an opinion on it."""
        return " ".join(self._look(image_path, SCREEN_DESCRIBE_PROMPT, max_tokens=200).split())

    def _look(self, image_path: Path, prompt: str, *, max_tokens: int) -> str:
        if not self.warmup():
            return ""
        try:
            with self._in_use() as ready:
                return self._read_screen_unlocked(str(image_path), prompt, max_tokens) if ready else ""
        except Exception as exc:
            log.warning("Local model couldn't read %s: %s", image_path.name, exc)
            return ""

    def _read_screen_unlocked(self, image: str, prompt: str, max_tokens: int) -> str:
        content: Any = prompt  # llama-server takes the image separately
        if not self._on_llama(CLASSIFIER_SLOT):
            if self._util_model is None and not current_local_model(self.config).vision:
                return ""
            content = [{"type": "image"}, {"type": "text", "text": prompt}]
        return self._chat_unlocked(
            [{"role": "user", "content": content}], max_tokens=max_tokens, temperature=0.0, images=[image], slot=CLASSIFIER_SLOT
        ) or ""

    def evaluate_turn(
        self,
        transcript: str,
        *,
        assistant_name: str,
        in_session: bool,
        listen_mode: str = "conversation",
        last_assistant_line: str = "",
        speech_sec: float = 0.0,
        pause_sec: float = 1.0,
        pause_tolerance_sec: float = 2.6,
        now_playing: NowPlaying | None = None,
        backchannels_allowed: bool = True,
        noisy_environment: bool = False,
        standby: bool = False,
        smart_turn_complete: bool = False,
    ) -> TurnDecision:
        fast = _fast_heuristic_gate(
            transcript,
            assistant_name=assistant_name,
            in_session=in_session,
            listen_mode=listen_mode,
            pause_sec=pause_sec,
            pause_tolerance_sec=pause_tolerance_sec,
            smart_turn_complete=smart_turn_complete,
        )
        if fast is not None:
            return fast

        def by_pause(send_reason: str, wait_reason: str) -> TurnDecision:
            if pause_sec >= pause_tolerance_sec:
                return TurnDecision("SEND", reason=send_reason)
            return TurnDecision("WAIT", reason=wait_reason)

        if not self.warmup():
            return by_pause("heuristic pause timeout", "heuristic waiting")
        music_playing = bool(now_playing and now_playing.playing)
        addressed = assistant_name.lower() in transcript.lower()
        # The background only matters for IGNORE, which hearing the name rules out; then the model just judges "finished or not".
        background = not addressed
        music_ctx = (
            f"Currently playing music on Mac: {now_playing.label} (via {now_playing.app})."
            if background and music_playing and now_playing.label
            else "No music detected playing."
        )
        env_ctx = (
            "Noisy environment detected (cafe/public room background chatter) — ignore nearby strangers or garbled mic noise."
            if background and noisy_environment
            else "Quiet environment."
        )
        user_prompt = (
            f"in_session={str(in_session).lower()}, listen_mode={listen_mode}, addressed_by_name={str(addressed).lower()}, "
            f"noisy_environment={str(background and noisy_environment).lower()}, speech_sec={speech_sec:.1f}, pause_sec={pause_sec:.1f}, "
            f"pause_tolerance_sec={pause_tolerance_sec:.1f}, backchannels_allowed={str(backchannels_allowed).lower()}\n"
            f"{music_ctx}\n{env_ctx}\nlast_assistant_line: {last_assistant_line[:160] or '(none)'}\ntranscript: {transcript}"
        )
        with self._in_use() as ready:
            if not ready:
                return by_pause("local model reloading", "local model reloading")
            raw = self._generate_unlocked(TURN_GATE_PROMPT.format(name=assistant_name), user_prompt, max_tokens=6)
        token = re.sub(r"[^A-Z]", "", raw.upper())
        clean = transcript.strip()
        words = clean.split()

        if token.startswith("IGNORE"):
            if addressed:
                return by_pause("addressed by name override", "addressed by name override")
            if in_session and not music_playing and not noisy_environment and not standby:
                reason = "in-session reply (gate said IGNORE, no music playing)"
                return by_pause(reason, reason)
            return TurnDecision("IGNORE", reason="local_llm: background/music")
        if token.startswith("BACKCHANNEL") and backchannels_allowed:
            return TurnDecision(
                "BACKCHANNEL",
                backchannel="go_on" if speech_sec >= 30.0 else "right",
                reason="local_llm: brain-dump backchannel",
            )
        if token.startswith(("BACKCHANNEL", "WAIT")):
            backchannel = token.startswith("BACKCHANNEL")
            if pause_sec >= max(pause_tolerance_sec * 2.5, 6.5) and (len(words) >= 3 or in_session):
                if not (in_session or addressed):
                    return TurnDecision("IGNORE", reason="unaddressed ambient talk, never judged complete")
                return TurnDecision(
                    "SEND", reason="extended silence flush" + (" after backchannel-wait" if backchannel else "")
                )
            return TurnDecision(
                "WAIT",
                reason="local_llm: backchannel suppressed -> wait" if backchannel else "local_llm: mid-thought pause",
            )
        if token.startswith("SEND"):
            if smart_turn_complete:
                return TurnDecision("SEND", reason="local_llm+smart_turn: complete turn")
            crisp = clean.endswith("?") or (len(words) <= 10 and (addressed or bool(_QUESTION_START_RE.search(clean))))
            if listen_mode == "confirm":
                required_pause = 0.85
            else:
                required_pause = max(1.5, pause_tolerance_sec * 0.6) if crisp else pause_tolerance_sec
            if pause_sec < required_pause:
                return TurnDecision("WAIT", reason=f"holding for full pause ({pause_sec:.1f}s/{required_pause:.1f}s)")
            return TurnDecision("SEND", reason="local_llm: complete turn")
        return by_pause(f"fallback send ({raw!r})", f"fallback wait ({raw!r})")

    def judge_awake(self, text: str) -> bool | None:
        return self._judge(AWAKE_JUDGE_PROMPT, text, "up", "bed")

    def judge_standby_request(self, text: str) -> bool | None:
        return self._judge(STANDBY_JUDGE_PROMPT, text, "quiet", "talk")

    def classify_turn_control(self, text: str, *, mode: str, in_session: bool, push_to_talk: bool, pomodoro_active: bool) -> str:
        """What the user's turn asks of the assistant itself: one of TURN_CONTROLS, "pass" for an ordinary turn."""
        if not text.strip():
            return "pass"
        state = (
            f"mode={mode}, in_session={str(in_session).lower()}, push_to_talk={str(push_to_talk).lower()}, "
            f"pomodoro_active={str(pomodoro_active).lower()}"
        )
        raw = self.classify_setting(TURN_CONTROL_PROMPT, f"{state}\nUser: {text.strip()}", max_tokens=6)
        words = raw.split()
        token = re.sub(r"[^a-z_]", "", words[0].lower()) if words else ""
        allowed = {
            "resume": mode == "wake_word",
            "resume_and_talk": mode == "wake_word",
            "goodbye": in_session,
            "ignore": not in_session and not push_to_talk,
        }
        return token if token in TURN_CONTROLS and allowed.get(token, True) else "pass"

    def judge_memory_pair(self, older: str, newer: str) -> str:
        from ippoko.memory_tidy import MEMORY_PAIR_PROMPT

        if not older.strip() or not newer.strip():
            return ""
        return self._ask(MEMORY_PAIR_PROMPT, f"A: {older.strip()}\nB: {newer.strip()}", max_tokens=3) or ""

    def classify_setting(self, system_prompt: str, text: str, *, max_tokens: int = 12) -> str:
        return self._ask(system_prompt, text, max_tokens=max_tokens) or ""

    def classify_context_need(self, text: str) -> tuple[bool, bool]:
        """Whether answering `text` needs (a look at the screens, today's activity timeline)."""
        token = re.sub(r"[^a-z]", "", self.classify_setting(CONTEXT_NEED_PROMPT, text, max_tokens=4).lower()) if text.strip() else ""
        return token.startswith(("screen", "both")), token.startswith(("day", "both"))

    def classify_route(self, text: str, project_names: list[str], *, last_assistant_line: str = "") -> tuple[str, str]:
        if not text.strip() or not self.config.local_llm.use_for_routing_fallback:
            return "low", ""
        user_prompt = build_intent_user_prompt(text, project_names, last_assistant_line, self.config.assistant.name)
        return parse_build_intent(self._ask(BUILD_INTENT_PROMPT, user_prompt, max_tokens=8) or "")

    def generate_music_comment(self, now_playing: NowPlaying, *, assistant_name: str, personality: str) -> str:
        if not now_playing.label:
            return ""
        sys_prompt = (
            f"You are {assistant_name}, a {_MUSIC_VIBES.get(personality, 'warm, witty best friend')}. "
            "The user just put on a song while working. Drop ONE super short, casual, natural 1-sentence remark "
            "(under 14 words, no emojis, no quotes, no hashtags) like: "
            "'Never a bad day for some Red Hot Chili Peppers, huh?' or 'Ooh, solid focus vibes right here.'"
        )
        raw = self._ask(sys_prompt, f"Now playing: {now_playing.label}", max_tokens=28, cache_prefix=False)
        if raw is None:
            return f"Never a bad day for some {now_playing.artist}, huh?" if now_playing.artist else ""
        return raw.strip().strip('"').strip("'").splitlines()[0].strip()[:140]

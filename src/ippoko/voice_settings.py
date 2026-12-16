from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ippoko.audio import adjust_macos_volume, canonical_volume_spec
from ippoko.config import IppokoConfig, MusicConfig, set_setting, set_settings
from ippoko.local_llm import CLASSIFIER_SLOT
from ippoko.memory import MemoryStore
from ippoko.models import CATALOG, EFFORT_OPTION, ModelChoice, driver_of, set_model
from ippoko.tts import VOICE_PRESETS, resolve_voice_settings
from ippoko.wake_schedule import parse_hhmm, set_wake_time

if TYPE_CHECKING:
    from ippoko.daemon import IppokoDaemon
    from ippoko.local_llm import LocalBrain
    from ippoko.registry import TrackedThread

log = logging.getLogger("ippoko.settings")

MODES = ("always_on", "session", "wake_word")


@dataclass(frozen=True)
class SettingCommand:
    setting: str
    value: str
    source: str = "rules"
    heard: str = ""


@dataclass
class AppliedSetting:
    reply: str
    after: Callable[[], None] | None = None


_MODELS = {next(a for a in c.aliases if " " not in a and a not in ("claude", "gpt", "gemini")): c for c in CATALOG}
MODEL_IDS = {k: c.model for k, c in _MODELS.items()}

_ON_OFF = ("on", "off")
_VOICE_LABELS = {k: k.replace("_", " ") for k in VOICE_PRESETS}
_LEVELS = "low, medium, high, extra high, or max"


def _spoken_list(words: list[str], last: str = " or ") -> str:
    return f"{', '.join(words[:-1])}{last}{words[-1]}" if len(words) > 1 else words[0]


def _model_options() -> str:
    groups: dict[str, list[str]] = {}
    for key, choice in _MODELS.items():
        vendor = choice.label.split()[0].split("-")[0]
        names = groups.setdefault(vendor, [])
        if key != vendor.lower():
            names.append(key.title())
    return _spoken_list([f"{v} {_spoken_list(names)}" if names else v for v, names in groups.items()], ", or ")


@dataclass(frozen=True)
class SettingSpec:
    allowed: tuple[str, ...] = ()
    field: tuple[str, str] | None = None
    label: str = ""
    options: str = ""


SPECS: dict[str, SettingSpec] = {
    "model": SettingSpec(tuple(MODEL_IDS), options=_model_options()),
    "voice": SettingSpec((*VOICE_PRESETS, "next"), options=", ".join(_VOICE_LABELS.values())),
    "mode": SettingSpec((*MODES, "next"), options="always-on, session, or wake word"),
    "listening": SettingSpec(_ON_OFF),
    "mute": SettingSpec(_ON_OFF),
    "backchannels": SettingSpec(_ON_OFF, ("conversation", "backchannels_enabled"), "Mm-hmm backchannels are"),
    "music_comments": SettingSpec(_ON_OFF, ("music", "occasional_comments"), "Music comments are"),
    "music_frequency": SettingSpec(("more", "less", "normal")),
    "ignore_lyrics": SettingSpec(_ON_OFF, ("music", "ignore_lyrics"), "Lyric filtering is"),
    "morning_pester": SettingSpec(_ON_OFF, ("morning_pester", "enabled"), "Morning wake-up pestering is"),
    "checkins": SettingSpec(_ON_OFF, ("checkin", "enabled"), "Check-ins and schedule reminders are"),
    "tracking": SettingSpec(_ON_OFF, ("activity", "enabled"), "Activity tracking is"),
    "barge_in": SettingSpec(("auto", "always", "off")),
    "speed": SettingSpec(("faster", "slower", "normal")),
    "volume": SettingSpec(),
    "personality": SettingSpec(("blunt_friend", "cute_anime", "cozy_pal"), options="blunt friend, cute anime, or cozy pal"),
    "chat_reasoning": SettingSpec(("low", "medium", "high", "xhigh", "max"), options=_LEVELS),
    "build_reasoning": SettingSpec(("low", "medium", "high", "xhigh", "max"), options=_LEVELS),
}

SETTINGS_PARSE_PROMPT = """You turn a spoken command to a voice assistant into changes to the assistant's own settings. The text comes from speech recognition, so names are often misheard: match them by SOUND ("quad", "cloud", "clod" = Claude; "gee pee tee" = GPT; "solve", "soul" = Sol; "hiker" = Haiku).

Reply with one JSON object and nothing else:
{"changes_settings": <true or false>, "commands": [{"setting": "<name>", "value": "<value>", "heard": "<what they called it>"}]}
First decide "changes_settings": true only when the user is telling the assistant to change its own settings right now, even to an option that does not exist. Questions and opinions about models, songs or settings change nothing. Neither do requests about the user's own code, data, songs, schedule or other people. It is also false when the request asks for anything besides setting changes (a task, a question, chat): the main assistant handles those.
Then list one command per setting they ask to change, in the order they said them, or none when "changes_settings" is false. "heard" is only needed with an empty value.

Settings and their values:
model (the AI brain): sonnet (Claude Sonnet), opus (Claude Opus), haiku (Claude Haiku, cheapest Claude), fable (Claude Fable), sol (GPT Sol), astra (GPT Astra), terra (GPT Terra), neon (Gemini Neon), carbon (Gemini Carbon), argon (Gemini Argon), deepseek. Just "Claude" is sonnet, just "GPT" is sol, just "Gemini" is neon.
voice (how the assistant sounds): ippoko (British man), anime (bright anime girl), anime_warm (warm anime), anime_soft (soft gentle anime), cozy (warm American woman), playful (teasing American woman), bro (American guy), next (any different voice)
mode (listening mode): always_on (always listening, no wake word), session (say the name once, then chat), wake_word (say the name every time; also called wake or prompt mode), next (just "switch modes")
listening (stop or start listening): on, off
mute (the microphone): on, off
backchannels (mm-hmm sounds while the user talks): on, off
music_comments (remarks when a new song starts): on, off. Off only when they say to stop them entirely
music_frequency (how often to remark on music: "fewer", "chill with", "tone down" the song remarks is less): more, less, normal
ignore_lyrics (ignore song lyrics heard by the mic): on, off
morning_pester (morning wake-up nagging): on, off
checkins (check-ins and schedule reminders): on, off
tracking (remembering which apps and sites the user spends the day on): on, off
barge_in (the user may interrupt replies): auto (on), always, off
speed (talking speed): faster, slower, normal
volume (how loud the Mac is): up, down, max, 0 to 100 (set that level), +N or -N (change by N points: "a little" louder is +10, "a lot" quieter is -25), +N% or -N% (change by N percent of the current volume), *N (multiply: *2 double, *1.5, *0.5 half)
personality: blunt_friend, cute_anime, cozy_pal
chat_reasoning (how hard it thinks when chatting): low, medium, high, xhigh, max
build_reasoning (how hard it thinks when coding or building): low, medium, high, xhigh, max
name (what the assistant is called): the new name, capitalized
wake_once (wake the user just the next morning; the default for "wake me up at 8", "tomorrow", "I'm sleeping in"): 24-hour "HH:MM"
wake_daily (the usual wake-up time: "every day", "from now on", "usually", "my wake up time"): 24-hour "HH:MM"
app_only (orb, echo cancellation, hotkeys, microphone device: changed only in the Settings window): ""

For model, voice, mode, personality, chat_reasoning or build_reasoning: when they name an option that is not listed, use value "" and put the name they said in "heard".
Wake times are morning unless they say pm, afternoon or evening. "9ish", "around 9" or "like 9" is 09:00, "half past six" is 06:30, "quarter to seven" is 06:45. When they want to change the wake time but give no time at all, use value "".

Examples:
switch to Opus and talk faster -> {"changes_settings": true, "commands": [{"setting": "model", "value": "opus"}, {"setting": "speed", "value": "faster"}]}
switch to a cloud sonnet -> {"changes_settings": true, "commands": [{"setting": "model", "value": "sonnet"}]}
change model to gee pee tee soul -> {"changes_settings": true, "commands": [{"setting": "model", "value": "sol"}]}
switch your brain to mistral -> {"changes_settings": true, "commands": [{"setting": "model", "value": "", "heard": "mistral"}]}
can we use the llama model from now on -> {"changes_settings": true, "commands": [{"setting": "model", "value": "", "heard": "llama"}]}
switch voice to the british one -> {"changes_settings": true, "commands": [{"setting": "voice", "value": "ippoko"}]}
switch voice to pirate -> {"changes_settings": true, "commands": [{"setting": "voice", "value": "", "heard": "pirate"}]}
switch mode to all this on -> {"changes_settings": true, "commands": [{"setting": "mode", "value": "always_on"}]}
stop saying mm-hmm -> {"changes_settings": true, "commands": [{"setting": "backchannels", "value": "off"}]}
don't let me interrupt you -> {"changes_settings": true, "commands": [{"setting": "barge_in", "value": "off"}]}
chill with the song comments a bit -> {"changes_settings": true, "commands": [{"setting": "music_frequency", "value": "less"}]}
stop commenting on my music -> {"changes_settings": true, "commands": [{"setting": "music_comments", "value": "off"}]}
make it twice as loud -> {"changes_settings": true, "commands": [{"setting": "volume", "value": "*2"}]}
bump your loudness by 20 percent -> {"changes_settings": true, "commands": [{"setting": "volume", "value": "+20%"}]}
turn it up a little -> {"changes_settings": true, "commands": [{"setting": "volume", "value": "+10"}]}
drop the volume 10 points -> {"changes_settings": true, "commands": [{"setting": "volume", "value": "-10"}]}
put the volume at about half -> {"changes_settings": true, "commands": [{"setting": "volume", "value": "50"}]}
set build reasoning to extra high -> {"changes_settings": true, "commands": [{"setting": "build_reasoning", "value": "xhigh"}]}
call yourself mika from now on -> {"changes_settings": true, "commands": [{"setting": "name", "value": "Mika"}]}
wake me up at 8 tomorrow -> {"changes_settings": true, "commands": [{"setting": "wake_once", "value": "08:00"}]}
set an alarm for 8 -> {"changes_settings": true, "commands": [{"setting": "wake_once", "value": "08:00"}]}
wake me at 7 every day -> {"changes_settings": true, "commands": [{"setting": "wake_daily", "value": "07:00"}]}
change my wake up time -> {"changes_settings": true, "commands": [{"setting": "wake_daily", "value": ""}]}
hide the orb -> {"changes_settings": true, "commands": [{"setting": "app_only", "value": ""}]}
turn it up and tell me a joke -> {"changes_settings": false, "commands": []}
switch to opus and fix the website -> {"changes_settings": false, "commands": []}
switch to dark mode -> {"changes_settings": false, "commands": []}
what time is it -> {"changes_settings": false, "commands": []}
remind me to call mom at 7 -> {"changes_settings": false, "commands": []}
what time are you waking me up -> {"changes_settings": false, "commands": []}
give me ten more minutes -> {"changes_settings": false, "commands": []}
which model are you on -> {"changes_settings": false, "commands": []}
is claude better than gemini -> {"changes_settings": false, "commands": []}
the opus of Bach is great -> {"changes_settings": false, "commands": []}
speak to me like a coach -> {"changes_settings": false, "commands": []}
talk to me more -> {"changes_settings": false, "commands": []}
skip this song -> {"changes_settings": false, "commands": []}
book a session with my coach tomorrow -> {"changes_settings": false, "commands": []}
switch to the website thread -> {"changes_settings": false, "commands": []}
change the model to include a user id field -> {"changes_settings": false, "commands": []}"""

MUSIC_CHANCE_STEP = 0.15
MUSIC_CHANCE_MIN = 0.05


def _json_object(raw: str | None) -> dict[str, Any]:
    text = raw or ""
    start, end = text.find("{"), text.rfind("}")
    try:
        data = json.loads(text[start : end + 1]) if 0 <= start < end else None
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _valid_value(setting: str, value: str, heard: str) -> str | None:
    """The canonical value for `setting`, or None when the model answered something the setting can't take."""
    if setting == "volume":
        return canonical_volume_spec(value) or None
    if setting in ("wake_once", "wake_daily"):
        when = parse_hhmm(value)
        return "" if not value else f"{when:%H:%M}" if when else None
    if setting == "name":
        return value if 0 < len(value) <= 30 else None
    if setting == "app_only":
        return ""
    spec = SPECS.get(setting)
    if spec is None:
        return None
    if value.lower() in spec.allowed:
        return value.lower()
    return "" if not value and spec.options and heard else None


def _command(item: object) -> SettingCommand | None:
    if not isinstance(item, dict):
        return None
    setting, value, heard = ("" if item.get(k) is None else str(item[k]).strip() for k in ("setting", "value", "heard"))
    value = _valid_value(setting, value, heard)
    return None if value is None else SettingCommand(setting, value, source="local_llm", heard=heard)


def parse_settings(text: str, config: IppokoConfig, local_brain: LocalBrain | None = None) -> list[SettingCommand]:
    """The assistant-setting changes the 4B model reads in `text`; [] when it hears none or can't be asked."""
    text = (text or "").strip()
    if local_brain is None or not text:
        return []
    try:
        raw = local_brain.chat(
            [{"role": "system", "content": SETTINGS_PARSE_PROMPT}, {"role": "user", "content": text}],
            max_tokens=160, temperature=0.0, json_object=True, cache_key=SETTINGS_PARSE_PROMPT, slot=CLASSIFIER_SLOT,
        )
    except Exception as exc:
        log.debug("Local settings parse failed (%s)", exc)
        return []
    answer = _json_object(raw)
    items = answer.get("commands")
    if answer.get("changes_settings") is not True or not isinstance(items, list):
        return []
    return [cmd for item in items if (cmd := _command(item))]


_MODE_LABELS = {"always_on": "always-on", "session": "session", "wake_word": "standby (wake word)"}
_LIVE_SWITCHES = {
    "listening": ("set_listening", "off", "Okay, I'll stop listening. Use your push-to-talk or listening hotkey to bring me back.", "Listening is on."),
    "mute": ("set_muted", "on", "Muting my mic. Use the mute hotkey or the menu bar to unmute me.", "I'm unmuted."),
}
_PLAIN = {
    "barge_in": ("conversation", "barge_in", "Barge-in is set to {}.", False),
    "personality": ("assistant", "personality", "Okay, {} personality from here on.", True),
    "name": ("assistant", "name", "Alright, call me {} from now on.", True),
}


def next_in(order: tuple[str, ...], current: str) -> str:
    return order[(order.index(current) + 1) % len(order)] if current in order else order[0]


def set_voice_preset(config: IppokoConfig, key: str, *, source: str) -> bool:
    return set_settings(config, [("tts", "voice_preset", key), ("tts", "kokoro_voice", "")], source=source)


def switch_model(config: IppokoConfig, choice: ModelChoice, reset_thread: Callable[[], None] | None) -> bool:
    if not set_model(config, choice):
        return False
    if reset_thread and not config.uses_local_hub:
        reset_thread()
    log.info("AI model switched to %s (%s)", choice.label, choice.key)
    return True


def focus_label(focus: TrackedThread | None, config: IppokoConfig) -> str:
    if focus is not None:
        return f"{focus.title[:30]} ({focus.thought_level.upper()})"
    return "Voice Hub (LOCAL)" if config.uses_local_hub else f"Voice Hub ({config.t3.chat_thought_level.upper()})"


def apply_setting(
    cmd: SettingCommand, config: IppokoConfig, *, daemon: IppokoDaemon | None = None, reset_thread: Callable[[], None] | None = None
) -> AppliedSetting:
    setting, value = cmd.setting, cmd.value
    reset = daemon.t3.reset_thread if daemon is not None else reset_thread
    warmup = daemon.tts.warmup_backchannels if daemon is not None else None
    spec = SPECS.get(setting, SettingSpec())

    def save(section: str, key: str, v: Any) -> None:
        set_setting(config, section, key, v, source="voice")

    if setting == "app_only":
        return AppliedSetting("That one lives in the Settings window. Open it from my menu bar icon.")
    if setting in ("wake_once", "wake_daily"):
        when = parse_hhmm(value)
        if when is None:
            return AppliedSetting("I didn't catch the time. Say something like, wake me up at 7:30.")
        memory = daemon.memory if daemon is not None else MemoryStore(config)
        return AppliedSetting(set_wake_time(config, memory, when, every_day=setting == "wake_daily"))
    if not value:
        kind = "reasoning level" if setting.endswith("_reasoning") else setting
        said = f"I don't have a {kind} called {cmd.heard}." if cmd.heard else f"I couldn't catch which {kind} you want."
        return AppliedSetting(f"{said} You can pick {spec.options}.")

    if setting == "model":
        choice = _MODELS[value]
        changed = switch_model(config, choice, reset)
        return AppliedSetting(f"Done, I'm on {choice.label} now." if changed else f"I'm already on {choice.label}.")

    if setting == "voice":
        current = config.tts.voice_preset
        value = next_in(tuple(VOICE_PRESETS), current) if value == "next" else value
        if value == current and not config.tts.kokoro_voice:
            return AppliedSetting(f"I'm already using the {_VOICE_LABELS[value]} voice.")
        set_voice_preset(config, value, source="voice")
        return AppliedSetting(f"Okay, this is my {_VOICE_LABELS[value]} voice.", after=warmup)

    if setting == "mode":
        current = config.conversation.mode
        value = next_in(MODES, current) if value == "next" else value
        if value == current:
            return AppliedSetting(f"I'm already in {_MODE_LABELS[value]} mode.")
        save("conversation", "mode", value)
        hint = {
            "always_on": "Just talk, no wake word needed.",
            "session": "Say my name once, then keep chatting.",
            "wake_word": f"Say {config.assistant.name} each time you want me.",
        }[value]
        return AppliedSetting(f"Switched to {_MODE_LABELS[value]} mode. {hint}")

    if setting in _LIVE_SWITCHES:
        method, deferred, deferred_reply, reply = _LIVE_SWITCHES[setting]
        flag = value == "on"
        if value == deferred:
            return AppliedSetting(deferred_reply, after=(lambda: getattr(daemon, method)(flag)) if daemon is not None else None)
        if daemon is not None:
            getattr(daemon, method)(flag)
        return AppliedSetting(reply)

    if spec.field is not None:
        save(*spec.field, value == "on")
        return AppliedSetting(f"{spec.label} {value}.", after=warmup if setting == "backchannels" and value == "on" else None)

    if setting in _PLAIN:
        section, key, reply, resets = _PLAIN[setting]
        save(section, key, value)
        if resets and reset:
            reset()
        return AppliedSetting(reply.format(value.replace("_", " ")))

    if setting == "music_frequency":
        was_on, before = config.music.occasional_comments, config.music.comment_chance
        if value == "normal":
            chance = MusicConfig().comment_chance
        else:
            chance = round(min(1.0, max(MUSIC_CHANCE_MIN, before + (MUSIC_CHANCE_STEP if value == "more" else -MUSIC_CHANCE_STEP))), 2)
        changes: list[tuple[str, str, Any]] = [("music", "comment_chance", chance)]
        if not was_on and value != "less":
            changes.append(("music", "occasional_comments", True))
        set_settings(config, changes, source="voice")
        if not was_on:
            if value == "less":
                return AppliedSetting("Music comments are off right now, so I'm already quiet about your music.")
            return AppliedSetting("Music comments are back on. I'll chime in when a new song starts.")
        if value == "normal":
            return AppliedSetting("Back to my usual amount of music comments.")
        if chance == before:
            edge = "as chatty about your music as I get" if value == "more" else "already about as quiet on music as I get"
            return AppliedSetting(f"I'm {edge}. Say stop commenting on my music to turn it off.")
        return AppliedSetting(f"Okay, I'll comment on your music {value} often.")

    if setting == "volume":
        changed = adjust_macos_volume(value)
        if changed is None:
            return AppliedSetting("I couldn't change the Mac volume right now.")
        if daemon is not None:
            daemon._clear_saved_wake_volume()
        old, new = changed
        return AppliedSetting(f"Volume is already at {new}%." if new == old else f"Volume's at {new}%.")

    if setting == "speed":
        speed = 0.0
        if value != "normal":
            _, now_speed, _ = resolve_voice_settings(config)
            speed = round(min(1.5, max(0.8, now_speed + (0.1 if value == "faster" else -0.1))), 2)
        save("tts", "kokoro_speed", speed)
        return AppliedSetting("Back to my normal speed." if value == "normal" else f"Okay, talking a bit {value}.", after=warmup)

    if setting.endswith("_reasoning"):
        kind = setting.split("_")[0]
        allowed = EFFORT_OPTION.get(driver_of(config.t3.provider), ("", ()))[1]
        if allowed and value not in allowed:
            return AppliedSetting(f"This model only supports {', '.join(allowed)} reasoning.")
        save("t3", f"{kind}_thought_level", value)
        if kind == "chat" and reset:
            reset()
        return AppliedSetting(f"{kind.title()} reasoning is now {'extra high' if value == 'xhigh' else value}.")

    log.warning("Unknown setting command: %s", cmd)
    return AppliedSetting("I can't change that one by voice yet.")

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import TYPE_CHECKING, Any

from ippoko.audio import adjust_macos_volume, canonical_volume_spec
from ippoko.config import IppokoConfig, MusicConfig, set_setting, set_settings
from ippoko.memory import MemoryStore
from ippoko.models import CATALOG, EFFORT_OPTION, ModelChoice, driver_of, resolve, set_model
from ippoko.tts import VOICE_PRESETS, resolve_voice_settings
from ippoko.wake_schedule import WAKE_REQUEST_PROMPT, ask_local, interpret_wake_answer, parse_hhmm, set_wake_time

if TYPE_CHECKING:
    from ippoko.daemon import IppokoDaemon
    from ippoko.local_llm import LocalBrain
    from ippoko.registry import TrackedThread

log = logging.getLogger("ippoko.settings")

MAX_COMMAND_WORDS = 16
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


_PROVIDER_VENDOR = {"claudeAgent": "claude", "codex": "gpt", "antigravity_gemini": "gemini", "opencode": "deepseek"}
_MODELS = {next(a for a in c.aliases if " " not in a and a not in ("claude", "gpt", "gemini")): c for c in CATALOG}
MODEL_IDS = {k: c.model for k, c in _MODELS.items()}
_MODEL_VENDOR = {k: _PROVIDER_VENDOR[c.provider] for k, c in _MODELS.items()}
_VENDOR_DEFAULT = {v: k for k, v in reversed(_MODEL_VENDOR.items())}
_MODEL_SOUNDS: dict[str, tuple[str, ...]] = {
    "sonnet": ("sonnet", "sonnett", "sonet", "sonat", "sonit", "son it", "sunnet", "sonnets"),
    "opus": ("opus", "opis", "opos", "obos", "opas", "opals", "hopus", "oppress"),
    "haiku": ("haiku", "hi ku", "hai ku", "hi coo", "high coo", "haikou", "hyku", "hiker", "hikers"),
    "fable": ("fable", "fabel", "fabled"),
    "sol": ("sol", "soul", "sole", "saul"),
    "astra": ("astra", "astro", "aster", "astral", "ostra"),
    "terra": ("terra", "tera", "tara", "terror"),
    "neon": ("neon", "nia", "neo", "nyon", "neone", "neeon", "knee on"),
    "carbon": ("carbon", "karbon", "carbine"),
    "argon": ("argon", "argan", "argone", "are gone", "our gone"),
    "deepseek": ("deepseek", "deep seek", "deep seat"),
}
_MODEL_SOUNDS_WITH_VENDOR: dict[str, tuple[str, ...]] = {
    "sonnet": ("on it", "sonic"),
    "sol": ("solve", "so", "sal", "soil", "salt", "saw"),
    "astra": ("extra",),
}
_VENDOR_SOUNDS: tuple[tuple[str, str], ...] = (
    (r"anthropic'?s?|cloud|clouds|claud|clod|clawed|quad|quads|clyde|claude'?s", "claude"),
    (r"(?:cloth|clods|cords?)(?=[ -]+[a-z])", "claude"),
    (r"g\s*p\s*t|gbt|gpd|jpt|gee pee tee|chat ?gpt|open ?ai'?s?|codex", "gpt"),
    (r"google'?s?|gemeni|gemini'?s|jiminy|jemini", "gemini"),
)

_VOICE_SOUNDS: dict[str, tuple[str, ...]] = {
    "ippoko": ("ippoko", "british", "british man", "british guy", "british male", "british gentleman", "english gentleman", "george"),
    "anime": ("anime", "anime girl", "bright anime", "playful anime", "energetic anime", "anna may", "any may"),
    "anime_warm": ("anime warm", "warm anime", "anime bestie", "warm anime girl"),
    "anime_soft": ("anime soft", "soft anime", "gentle anime", "soft anime girl", "soft"),
    "cozy": ("cozy", "cosy", "cozi", "warm american"),
    "playful": ("playful", "playful american", "bella"),
    "bro": ("bro", "bruh", "dude", "guy", "american guy", "american man"),
}

_MODE_SOUNDS: dict[str, tuple[str, ...]] = {
    "always_on": (
        "always on", "alwayson", "always own", "all this on", "all these on", "all is on", "all ways on",
        "always listening", "always listen", "open mic",
    ),
    "session": ("session", "sessions", "conversation", "session based"),
    "wake_word": (
        "wake word", "wakeword", "wake", "wake up word", "wake words", "woke word", "work word",
        "wait word", "prompt", "wake prompt", "wake word prompt",
    ),
}

_PERSONALITY_SOUNDS: dict[str, tuple[str, ...]] = {
    "blunt_friend": ("blunt friend", "blunt", "straight talking friend"),
    "cute_anime": ("cute anime", "cute", "anime", "cute anime girl"),
    "cozy_pal": ("cozy pal", "cozy", "cosy pal", "cosy", "cozy friend"),
}

_LEVEL_SOUNDS: dict[str, tuple[str, ...]] = {
    "low": ("low", "lo"),
    "medium": ("medium", "med", "mid"),
    "high": ("high", "hi"),
    "xhigh": ("xhigh", "x high", "extra high", "very high"),
    "max": ("max", "maximum", "maxed"),
}

_ON_OFF = ("on", "off")
_TRACKED = r"(?:me|what i(?:'m doing| do)|my (?:day|time|activity|activities|screen|mac|computer|apps))"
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
    evidence: str = ""
    toggle: str = ""
    field: tuple[str, str] | None = None
    label: str = ""
    options: str = ""


SPECS: dict[str, SettingSpec] = {
    "model": SettingSpec(tuple(MODEL_IDS), options=_model_options()),
    "voice": SettingSpec((*VOICE_PRESETS, "next"), r"\b(?:voice|sound|accent)", options=", ".join(_VOICE_LABELS.values())),
    "mode": SettingSpec((*MODES, "next"), r"\b(?:mode|wake word|say your name|always listen|always on)", options="always-on, session, or wake word"),
    "listening": SettingSpec(_ON_OFF, r"\b(?:stop|start|turn|disable|enable|quit|resume)\b.*\blisten", r"listening"),
    "mute": SettingSpec(_ON_OFF, r"\bmute"),
    "backchannels": SettingSpec(
        _ON_OFF, r"\b(?:mm+|m+h+m+|hmm+|back ?channel|uh huh)", r"(?:back ?channels?|back channeling|(?:the )?(?:mm+[- ]?h?mm+s?|mhm+s?)(?: sounds?)?)",
        ("conversation", "backchannels_enabled"), "Mm-hmm backchannels are",
    ),
    "music_comments": SettingSpec(
        _ON_OFF, r"\b(?:comment|remark)", r"(?:music (?:comments?|remarks?)|commenting on (?:my |the )?music)", ("music", "occasional_comments"), "Music comments are"
    ),
    "ignore_lyrics": SettingSpec(
        _ON_OFF, r"\blyric", r"(?:ignoring (?:song )?lyrics|lyric (?:filter(?:ing)?|ignoring))", ("music", "ignore_lyrics"), "Lyric filtering is"
    ),
    "morning_pester": SettingSpec(
        _ON_OFF, r"\bmorning\b", r"(?:(?:the )?morning (?:wake ?up )?(?:pester(?:ing)?|alarms?|nagging))", ("morning_pester", "enabled"), "Morning wake-up pestering is"
    ),
    "checkins": SettingSpec(
        _ON_OFF, r"\b(?:check ?ins?\b|checking in|schedule reminders)", r"(?:(?:the )?check ?ins?|(?:the )?schedule reminders)", ("checkin", "enabled"),
        "Check-ins and schedule reminders are",
    ),
    "tracking": SettingSpec(
        _ON_OFF, rf"\b(?:stop|quit|disable|off|don't|no more)\b.*\btracking\b|\b(?:activity|screen) tracking\b|\btrack(?:ing)? {_TRACKED}\b",
        rf"(?:(?:activity|screen|time) )?tracking(?: {_TRACKED})?", ("activity", "enabled"), "Activity tracking is",
    ),
    "barge_in": SettingSpec(("auto", "always", "off"), r"\b(?:interrupt|barge|cut (?:me|you) off|talk over)", r"barge in"),
    "speed": SettingSpec(("faster", "slower", "normal"), r"\b(?:fast|slow|speed|pace|quick)"),
    "volume": SettingSpec(
        evidence=r"\b(?:volume|loud\w*|quiet\w*|soft\w*|hear you|speak up|turn (?:it|that|the sound|your voice|the speakers?) (?:up|down)|"
        r"(?:increase|raise|boost|crank|turn) it (?:up )?(?:by )?(?:twice|(?:two|three|\d+(?:\.\d+)?) ?(?:x|times)))\b"
    ),
    "personality": SettingSpec(tuple(_PERSONALITY_SOUNDS), r"\bpersona", options="blunt friend, cute anime, or cozy pal"),
    "chat_reasoning": SettingSpec(options=_LEVELS),
    "build_reasoning": SettingSpec(options=_LEVELS),
}


_FILLER_PREFIX = (
    r"(?:(?:hey|hi|yo|okay|ok|alright|all right|so|um|uh|and|also|actually|now|please|just|"
    r"can you|could you|would you|will you|can we|you can|you may|i want you to|i need you to|i'd like you to|"
    r"i would like you to|go ahead and|let's|lets)\b[\s,.!?:-]*)"
)
_FILLER_SUFFIX_RE = re.compile(
    r"(?:[\s,]+(?:please|for me|right now|now|from now on|instead|thanks|thank you|okay|ok))+$"
)


def normalize_command(text: str, assistant_name: str = "Dopa") -> str:
    s = (text or "").lower().replace("’", "'")
    s = re.sub(r"\b(?:[a-z][-. ]\s?){2,}[a-z]\b\.?", lambda m: re.sub(r"[^a-z]", "", m.group(0)), s)
    s = re.sub(r"\b(always|all|wake|barge|check|back)-(?=[a-z])", r"\1 ", s)
    s = re.sub(r"\b(gpt|gemini|claude|deepseek|anime)[-_]", r"\1 ", s)
    s = re.sub(r"(?<!\d)[.!?;:]+|[.!?;:]+(?!\d)|,", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    name = re.escape((assistant_name or "Dopa").strip().lower())
    names = rf"(?:{name}|dopa|ippoko)"
    prefix = re.compile(rf"^(?:{_FILLER_PREFIX}|(?:a\s+)?{names}\b\s*)")
    for _ in range(8):
        stripped = prefix.sub("", s, count=1).strip()
        stripped = _FILLER_SUFFIX_RE.sub("", stripped).strip()
        stripped = re.sub(rf"(?<!\bto)(?<!\bthe)\s+{name}$", "", stripped) if name != "ippoko" else stripped
        if stripped == s:
            break
        s = stripped
    return s


def _similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a.replace(" ", ""), b.replace(" ", "")).ratio()


def _best_fuzzy(heard: str, table: dict[str, tuple[str, ...]], threshold: float) -> str | None:
    if len(heard.replace(" ", "")) < 4:
        return None
    scores = {
        key: max(_similarity(heard, s) for s in sounds if len(s) >= 4)
        for key, sounds in table.items()
        if any(len(s) >= 4 for s in sounds)
    }
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    if ranked and ranked[0][1] >= threshold and (len(ranked) == 1 or ranked[0][1] - ranked[1][1] >= 0.06):
        return ranked[0][0]
    return None


def _lookup(value: str, table: dict[str, tuple[str, ...]], *, fillers: str, threshold: float = 0.84) -> str | None:
    value = value.replace("_", " ")
    for part in [value, *re.split(r"\b(?:also known as|known as|aka|which is|or|i mean)\b", value)]:
        words = [w for w in part.split() if not re.fullmatch(fillers, w)]
        heard = " ".join(words)
        if not heard:
            continue
        for key, sounds in table.items():
            if heard == key.replace("_", " ") or heard in sounds:
                return key
        hit = _best_fuzzy(heard, table, threshold)
        if hit:
            return hit
    return None


def _split_vendor(value: str) -> tuple[set[str], str]:
    s = value
    for pattern, vendor in _VENDOR_SOUNDS:
        s = re.sub(rf"\b(?:{pattern})(?![a-z])", vendor, s)
    vendors = set(re.findall(r"\b(claude|gpt|gemini)\b", s))
    s = re.sub(r"\b(?:claude|gpt|gemini)\b", " ", s)
    s = re.sub(r"\b\d+(?:\.\d+)?\b|\bpoint\b", " ", s)
    s = re.sub(r"\b(?:the|a|an|ai|llm|model|brain|version|one|v)\b", " ", s)
    return vendors, " ".join(s.replace("-", " ").split())


def match_model(value: str, *, strict: bool = False) -> str | None:
    vendors, rest = _split_vendor(value)
    if len(vendors) > 1:
        return None
    vendor = next(iter(vendors), "")
    if not rest:
        return _VENDOR_DEFAULT.get(vendor)
    table = {k: v for k, v in _MODEL_SOUNDS.items() if not vendor or _MODEL_VENDOR[k] == vendor}
    if vendor:
        table = {k: v + _MODEL_SOUNDS_WITH_VENDOR.get(k, ()) for k, v in table.items()}
    for key, sounds in table.items():
        if rest in sounds:
            return key
    hits = {next((k for k, v in table.items() if w in v), None) for w in rest.split()}
    if len(hits) == 1 and None not in hits:
        return hits.pop()
    return _best_fuzzy(rest, table, 0.84 if strict or not vendor else 0.72)


_LOOKUPS = {
    "voice": (_VOICE_SOUNDS, r"the|a|an|voice|preset|one|style|your|my", r"(?:a\s+|the\s+)?(?:different|another|next|new|other)(?:\s+(?:one|voice))?"),
    "mode": (_MODE_SOUNDS, r"the|a|an|mode|listening|only", r"(?:the\s+)?next(?:\s+one)?"),
    "personality": (_PERSONALITY_SOUNDS, r"the|a|an|personality|preset|one|mode", None),
}


def _match(setting: str, value: str) -> str | None:
    if setting == "model":
        return match_model(value)
    if setting == "barge_in":
        return value if value in SPECS["barge_in"].allowed else {"on": "auto", "automatic": "auto"}.get(value)
    if setting.endswith("_reasoning"):
        return _lookup(value, _LEVEL_SOUNDS, fillers=r"the|a|level|reasoning|effort|thinking", threshold=0.95)
    table, fillers, next_re = _LOOKUPS[setting]
    return "next" if next_re and re.fullmatch(next_re, value) else _lookup(value, table, fillers=fillers)


_VERB = r"(?:switch|switched|change|swap|set|move|put|update|flip)"
_SLOT = (
    r"(?P<slot>(?:ai |a i )?(?:model|brain|llm)|voice(?: preset)?|(?:(?:listening|conversation) )?mode|"
    r"personality|persona|barge in|"
    r"(?:(?:chat|talk|conversation|hub|build|builds|coding) )?(?:reasoning|thinking|effort|thought)(?: level| effort)?)"
)
_SLOT_FIRST_RE = re.compile(
    rf"^{_VERB}(?: over)?(?: (?:the|your|my|our))?(?: (?:ippoko|assistant)(?:'s)?)? {_SLOT}(?: over)?(?: back)? (?:to|into|as) (?P<value>.+)$"
)
_SLOT_LAST_RE = re.compile(
    rf"^(?:{_VERB}(?: (?:over|back))?(?: to| into)|go(?: back)?(?: to| into)|enter|use)(?: (?:the|a|your))? (?P<value>.+?)(?: as (?:the|your|my))? {_SLOT}$"
)
_BARE_RE = re.compile(
    rf"^(?:(?:switch|switched|change|swap|move)(?: (?:over|back))? (?:to|into)|{_VERB} back to)(?: using)? (?P<value>.+)$"
)
_USE_RE = re.compile(r"^use (?P<value>.+)$")
_USE_MARKER_RE = re.compile(r"\b(?:instead|from now on)\b", re.IGNORECASE)

_OFF = r"(?:turn off|disable|stop|switch off|shut off|no more|quit)"
_ON = r"(?:turn on|enable|start|switch on|resume)"

_APP_ONLY_RE = re.compile(
    rf"^(?:{_VERB}|use|show|hide|turn on|turn off|enable|disable)(?: (?:the|your|my))? "
    r"(?:(?:floating )?(?:status )?orb|echo cancell?ation|aec|(?:hot ?keys?|(?:keyboard )?shortcuts?)|"
    r"(?:mic|microphone)(?: input)?(?= to\b))(?:\s.*)?$"
)


def _slot_setting(slot: str) -> str:
    if re.search(r"reasoning|thinking|effort|thought", slot):
        return "build_reasoning" if re.search(r"build|coding", slot) else "chat_reasoning"
    if "voice" in slot:
        return "voice"
    if slot.endswith("mode"):
        return "mode"
    return "personality" if slot.startswith("persona") else "barge_in" if slot == "barge in" else "model"


_VOLUME_OWNER = (
    r"(?:(?:the|your|my|this|that|our|its|system|mac(?:book)?(?:'s)?|laptop(?:'s)?|computer(?:'s)?|speakers?|output|master|"
    r"overall|sound|audio|voice) )*"
)
_VOLUME_NOUN = rf"{_VOLUME_OWNER}volume(?: level)?"
_LOUDNESS_NOUN = rf"(?:{_VOLUME_NOUN}|{_VOLUME_OWNER}(?:sound|audio|speakers?|voice))"
_TURN_LOUDNESS = rf"(?:turn|crank) (?:{_LOUDNESS_NOUN}|it|that)"
_MOVE_VOLUME = r"(?:turn|crank|pump|bump|bring|put|move|push)"
_VOLUME_UP_RE = re.compile(
    rf"(?:increase|raise|boost|crank|bump|up) {_LOUDNESS_NOUN}(?: up)?|(?:turn|crank) up (?:{_LOUDNESS_NOUN}|it|that)|{_TURN_LOUDNESS} up|"
    rf"{_MOVE_VOLUME} (?:up {_VOLUME_NOUN}|{_VOLUME_NOUN} (?:up|higher))|{_VOLUME_NOUN} (?:up|higher)|speak up|(?:speak|talk) (?:more )?loudly|"
    rf"(?:(?:be|get|go|speak|talk|sound|make (?:yourself|it|{_LOUDNESS_NOUN})) )?louder"
)
_VOLUME_DOWN_RE = re.compile(
    rf"(?:decrease|lower|reduce|drop) {_LOUDNESS_NOUN}(?: down)?|cut {_VOLUME_NOUN}|turn down (?:{_LOUDNESS_NOUN}|it|that)|{_TURN_LOUDNESS} down|"
    rf"{_MOVE_VOLUME} (?:down {_VOLUME_NOUN}|{_VOLUME_NOUN} (?:down|lower))|{_VOLUME_NOUN} (?:down|lower)|(?:speak|talk) (?:more )?(?:quietly|softly)|"
    rf"(?:(?:be|get|go|speak|talk|sound|make (?:yourself|it|{_LOUDNESS_NOUN})) )?quieter|(?:(?:be|speak|talk|make (?:yourself|{_LOUDNESS_NOUN})) )?softer"
)
_VOLUME_LEVEL_RE = re.compile(rf"(?:(?:set|put|change|make|adjust|move|get|bring|turn|go|use|out|multiply) )?{_VOLUME_NOUN}")
_VOLUME_AMOUNT_RE = re.compile(
    r"(?:\b(?P<prep>to|at|by) )?(?:(?:about|around|like) )?"
    r"(?:(?<![\d.:+-])(?P<n>\d{1,3})(?![\d.:])(?P<percent> ?%| percent(?:age)?)?(?P<points> points?)?(?!\S)|(?:the |its )?\b(?P<max>max(?:imum)?|full(?: blast)?)\b)"
)
_FACTOR_WORDS = {"two": 2.0, "twice": 2.0, "double": 2.0, "three": 3.0, "triple": 3.0, "four": 4.0, "quadruple": 4.0, "five": 5.0}
_TIMES = r"(?:\d{1,2}(?:\.\d+)?|two|three|four|five)"
_VOLUME_FACTOR_RE = re.compile(
    r"(?:\b(?P<to>to|at) |\bby )?(?:(?:about|around|like) )?(?:"
    rf"(?<![\w.:+-])(?:(?P<x>\d{{1,2}}(?:\.\d+)?) ?[x×]|[x×](?P<y>\d{{1,2}}(?:\.\d+)?)|(?P<times>{_TIMES}) times)(?!\S)|"
    r"\b(?P<word>twice|double|triple|quadruple)\b|"
    r"(?P<half>\bhalve\b|\bin half\b|(?<=\bby )half\b|\bhalf(?= (?:as|the|your|my|its|our|system)\b)))"
)
_VOLUME_LARGER_RE = re.compile(rf"make (?:it larger|{_VOLUME_NOUN} (?:larger|bigger|higher))")
_VOLUME_AS_LOUD_RE = re.compile(
    rf"(?:(?:be|get|go|speak|talk|sound|make (?:yourself|it|{_LOUDNESS_NOUN})) )?as (?:(?P<up>loud)|quiet|soft)"
)
_VOLUME_COMPARISON_RE = re.compile(
    r" (?:compared to|from|than|of|as) (?:(?:(?:what|where) )?(?:it is|it's|you are|you're)(?: (?:currently|today|right now|now))*|"
    r"(?:the |its )?current (?:volume|level))$"
)
_VOLUME_STEPS = (
    (10, re.compile(r"\b(?:a (?:(?:little|tiny|small|wee) )?(?:bit|tad|touch|notch)|a little|slightly)\b(?: more\b)?")),
    (25, re.compile(r"\b(?:a (?:whole )?(?:lot|ton|bunch)|way|much)\b(?: more\b)?")),
)
_VOLUME_DEVICE_RE = re.compile(
    r" (?:of|on|for|from) (?:(?:the|your|my|this) )?(?:system|mac(?:book)?|laptop|computer|speakers?|machine)"
    r"(?: (?:that )?(?:you're|you are) (?:running )?on)?(?!\S)"
)
_TOO = r"(?:(?:still|just|way|much|a bit|a little|a little bit) )*too"
_VOLUME_COMPLAINTS = (
    ("up", rf"(?:you're|you are|you sound|your voice is) {_TOO} quiet|{_VOLUME_NOUN} is {_TOO} (?:low|quiet)|"
           r"(?:because |since )?i (?:can|could) (?:barely|hardly) hear you(?: at all)?|i (?:can't|cannot|can not)(?: really| even)? hear you(?: at all| very well| well)?"),
    ("down", rf"(?:you're|you are|you sound|your voice is) {_TOO} loud|{_VOLUME_NOUN} is {_TOO} (?:high|loud)"),
    ("", rf"(?:because )?(?:it's|it is|that's) {_TOO} (?:quiet|low|loud)|so (?:that )?i can (?:actually )?hear you(?: better)?"),
)
_VOLUME_COMPLAINT_RES = tuple((way, re.compile(rf"^(?:{rx})(?!\S)|(?<!\S)(?:{rx})$")) for way, rx in _VOLUME_COMPLAINTS)


def _scale_spec(m: re.Match[str], core: str, direction: str) -> str:
    """The spec for a spoken factor ("2x", "twice", "half"), given the phrase around it and which way that points."""
    spoken = m["x"] or m["y"] or m["times"] or m["word"]
    factor = 0.5 if m["half"] else _FACTOR_WORDS.get(spoken) or float(spoken)
    if not factor:
        return ""
    as_loud = _VOLUME_AS_LOUD_RE.fullmatch(core)
    if as_loud:
        factor = factor if as_loud["up"] else 1 / factor
    elif direction == "up" or _VOLUME_LARGER_RE.fullmatch(core):
        factor = factor if factor >= 1 else 1 + factor  # "increase by half"
    elif direction == "down":
        factor = 1 / factor if factor >= 1 else factor if m["to"] else 1 - factor
    elif not _VOLUME_LEVEL_RE.fullmatch(core):
        return ""
    return canonical_volume_spec(f"*{factor:.4f}")


def _volume_command(s: str) -> SettingCommand | None:
    """Peel off complaints, device, amount and size words; what is left must be a whole volume phrase."""
    complaint = ""
    stripped = True
    while stripped:
        stripped = False
        for way, rx in _VOLUME_COMPLAINT_RES:
            rest = rx.sub("", s, count=1).strip()
            if rest != s:
                s, complaint, stripped = rest, complaint or way, True
    if not s:
        return SettingCommand("volume", complaint) if complaint else None

    s, compared = _VOLUME_COMPARISON_RE.subn("", s)
    s = _VOLUME_DEVICE_RE.sub("", s)
    if s.startswith("multiply "):
        s = re.sub(rf"(?<= by )({_TIMES})$", r"\1 times", s)
    factors = list(_VOLUME_FACTOR_RE.finditer(s))
    s = _VOLUME_FACTOR_RE.sub(" ", s)
    amounts = list(_VOLUME_AMOUNT_RE.finditer(s))
    if len(amounts) + len(factors) > 1:
        return None
    amount = amounts[0] if amounts else None
    core = _VOLUME_AMOUNT_RE.sub(" ", s)
    all_the_way = " all the way" in core
    core = core.replace(" all the way", "")
    step = 0
    for size, rx in _VOLUME_STEPS:
        core, found = rx.subn(" ", core)
        step = size if found else step
    core = " ".join(re.sub(r"\b(?:just|some more)\b", " ", core).split())
    core = re.sub(rf"(?<=volume) {_VOLUME_NOUN}$", "", core)  # "increase volume by 50% system volume"

    direction = "up" if _VOLUME_UP_RE.fullmatch(core) else "down" if _VOLUME_DOWN_RE.fullmatch(core) else ""
    if factors:
        value = _scale_spec(factors[0], core, direction)
        return SettingCommand("volume", value) if value else None
    if not direction and not (amount and amount["prep"] != "by" and _VOLUME_LEVEL_RE.fullmatch(core)):
        return None
    sign = "-" if direction == "down" else "+"
    percent = "%" if amount and amount["percent"] and not amount["points"] else ""
    if amount and amount["max"]:
        value = "max"
    elif amount and (not direction or amount["prep"] in ("to", "at")):
        value = f"*{int(amount['n']) / 100}" if percent and compared else amount["n"]  # "to 50% of what it is now"
    elif amount:
        value = f"{sign}{amount['n']}{percent}"
    elif all_the_way:
        value = "max" if direction == "up" else "0"
    else:
        value = f"{sign}{step}" if step else direction
    value = canonical_volume_spec(value)
    return SettingCommand("volume", value) if value else None


def _toggle_command(s: str) -> SettingCommand | None:
    cmd = _volume_command(s)
    if cmd:
        return cmd
    for setting, target in ((k, spec.toggle) for k, spec in SPECS.items() if spec.toggle):
        tail = r"(?: (?:for now|for a bit|to me))?"
        m = re.match(rf"^(?:(?P<off>{_OFF})|(?P<on>{_ON}))(?: (?:the|your|my))? {target}{tail}$", s) or re.match(
            rf"^(?:(?:turn|switch|set)(?: (?:the|your|my))? )?{target} (?:(?:to )?(?:(?P<off>off)|(?P<on>on))){tail}$", s
        )
        if not m and setting == "backchannels":
            m = re.match(rf"^(?P<off>stop|quit) saying {target}$", s)
        if not m and setting == "tracking":
            m = re.match(rf"^(?P<off>pause|{_OFF})(?: (?:the|your|my))? {target}(?: today| (?:for|until) .+)?$", s)
        if m:
            value = "off" if m.groupdict().get("off") else "on"
            if setting == "barge_in" and value == "on":
                value = "auto"
            return SettingCommand(setting, value)
    if re.match(r"^mute(?: (?:yourself|(?:the |your |my )?(?:mic|microphone)))?$", s):
        return SettingCommand("mute", "on")
    if re.match(r"^unmute(?: (?:yourself|(?:the |your |my )?(?:mic|microphone)))?$", s):
        return SettingCommand("mute", "off")
    m = re.match(r"^(?:talk|speak)(?: (?:a (?:bit|little)|much|slightly))? (faster|slower|quicker|more slowly)$", s) or re.match(
        r"^(?:talk|speak) at (?:a )?(normal) (?:speed|pace)$|^(?:reset (?:your )?(?:talking |speaking |voice )?speed to )?(normal) speed$", s
    )
    if m:
        word = next(g for g in m.groups() if g)
        return SettingCommand("speed", {"quicker": "faster", "more slowly": "slower"}.get(word, word))
    if re.match(rf"^(?:{_VERB}(?: to)?(?: (?:the|your))? (?:a )?(?:different |another |next |new )?voice(?: preset)?|(?:use|try) (?:a )?(?:different|another|new) voice)$", s):
        return SettingCommand("voice", "next")
    if re.match(r"^(?:switch|cycle|change)(?: (?:the|your))?(?: listening)? modes?$", s):
        return SettingCommand("mode", "next")
    m = re.match(r"^(?:rename yourself(?: to)?|(?:change|set) your name to|your (?:new )?name is now) ([a-z][a-z'-]{1,20})$", s)
    if m:
        return SettingCommand("name", m.group(1).title())
    return None


def _grammar_command(s: str, raw_text: str) -> tuple[SettingCommand | None, str, str]:
    cmd = _toggle_command(s)
    if cmd:
        return cmd, cmd.setting, cmd.value
    if _APP_ONLY_RE.match(s):
        return SettingCommand("app_only", "settings_window"), "app_only", ""

    m = _SLOT_FIRST_RE.match(s)
    slot_first = bool(m)
    m = m or _SLOT_LAST_RE.match(s)
    if m:
        setting = _slot_setting(m.group("slot"))
        value = m.group("value").strip()
        found = _match(setting, value)
        if found is None and setting == "model" and (choice := resolve(value)):
            found = next((k for k, c in _MODELS.items() if c == choice), None)
        if found:
            return SettingCommand(setting, found, heard=value), setting, value
        return None, setting if slot_first else "", value

    m = _BARE_RE.match(s) or (_USE_MARKER_RE.search(raw_text) and _USE_RE.match(s))
    if m:
        value = re.sub(r"^(?:the|a|an) ", "", m.group("value").strip())
        model = match_model(value, strict=True)
        if model:
            return SettingCommand("model", model, heard=value), "", value
        for key, sounds in _MODE_SOUNDS.items():
            if value in (s_ for s_ in sounds if s_ not in ("prompt", "conversation")):
                return SettingCommand("mode", key, heard=value), "", value
        preset = value.replace(" ", "_")
        if preset in VOICE_PRESETS and preset != "ippoko":
            return SettingCommand("voice", preset, heard=value), "", value
        return None, "", value
    return None, "", ""


SETTINGS_SYSTEM_PROMPT = """You turn a spoken voice-assistant command into a settings change. The text comes from speech recognition, so names are often misspelled: match them by SOUND.

Settings and allowed values:
model (AI brain): sonnet (Claude Sonnet), opus (Claude Opus), haiku (Claude Haiku, cheapest Claude), fable (Claude Fable), sol (GPT Sol), astra (GPT Astra), terra (GPT Terra), neon (Gemini Neon), carbon (Gemini Carbon), argon (Gemini Argon), deepseek
voice (how the assistant sounds): ippoko (British man), anime (bright anime girl), anime_warm (warm anime), anime_soft (soft gentle anime), cozy (warm American woman), playful (teasing American woman), bro (American guy)
mode (listening mode): always_on (always listening, no wake word), session (wake once then chat), wake_word (say the name every time; also called wake or prompt mode)
listening: on, off
backchannels (mm-hmm sounds while the user talks): on, off
barge_in (user may interrupt replies): auto, always, off
music_comments: on, off
morning_pester (morning wake-up nagging): on, off
checkins (check-ins and schedule reminders): on, off
tracking (remembering which apps and sites the user spends the day on): on, off
speed (talking speed): faster, slower, normal
personality: blunt_friend, cute_anime, cozy_pal
volume (how loud the Mac is): up, down, max, *N (multiply: *2 double, *1.5, *0.5 half), +N% or -N% (change by N percent of the current volume), +N or -N (change by N points), or 0 to 100 (set that level)

Reply with exactly one line: setting=value
Reply none if it is not asking to change one of these settings, or the requested value is not in the list. Also reply none when a volume change is mixed with another task.

Examples:
switch to a cloud sonnet -> model=sonnet
change model to gee pee tee soul -> model=sol
switch voice to the british one -> voice=ippoko
switch mode to all this on -> mode=always_on
change mode to prompt -> mode=wake_word
stop saying mm-hmm -> backchannels=off
don't let me interrupt you -> barge_in=off
bump your loudness by 20 percent -> volume=+20%
drop the volume 10 points -> volume=-10
I want the volume twice what it is -> volume=*2
I want you half as loud -> volume=*0.5
put the volume at about half -> volume=50
don't talk so loud -> volume=down
turn it up and tell me a joke -> none
switch to dark mode -> none
switch to the website thread -> none
change the headline on my website -> none"""

MODEL_REQUEST_PROMPT = """You check whether a voice command asks the assistant to switch the AI model (LLM) that powers it. Judge the intent, not particular words: "switch to", "use", "go with", "change your brain", "put me on", past tense from speech recognition like "changed the model to" all count. The text comes from speech recognition, so model names are often misheard: match them by SOUND ("quad", "cloud", "clod" = Claude; "gee pee tee" = GPT).

Models: sonnet (Claude Sonnet), opus (Claude Opus), haiku (Claude Haiku, cheapest Claude), fable (Claude Fable), sol (GPT Sol), astra (GPT Astra), terra (GPT Terra), neon (Gemini Neon), carbon (Gemini Carbon), argon (Gemini Argon), deepseek (DeepSeek)

Reply with exactly one line:
model=<one model from the list>   the user wants to switch to that model
model=unknown: <the name they said>   the user wants to switch models but the name matches none of the list
none   anything else: questions, opinions, chat, a model in code/data/a website/a project, or a switch request mixed with another task

Examples:
changed the model to quad opus -> model=opus
use model cloud sonnet -> model=sonnet
go with the hiker one -> model=haiku
can we use the llama model from now on -> model=unknown: llama
switch your brain to mistral -> model=unknown: mistral
which model are you on -> none
what do you think about claude opus vs gpt -> none
the opus of Bach is great -> none
switch to opus and fix the website -> none
change the model to include a user id field -> none
switch to the web app -> none"""

MUSIC_FREQUENCY_PROMPT = """You check whether a voice command asks the assistant to comment on the user's music more often or less often. The assistant sometimes drops a short remark when a new song starts. Judge the intent, not particular words: "comment on my music more", "talk about my songs less", "fewer music remarks", "chime in about the music more often", "chill with the song comments a bit", "I like it when you talk about my music" all count. The text comes from speech recognition.

Reply with exactly one line:
music_comments=more     comment on music more often
music_comments=less     comment on music less often (but not stop)
music_comments=normal   go back to the usual amount
none                    anything else: stopping or starting music comments entirely, questions about a song, playing, skipping or volume, chat

Examples:
comment on my music more -> music_comments=more
you can talk about the songs more often -> music_comments=more
fewer remarks about my music please -> music_comments=less
chill with the song comments a bit -> music_comments=less
go back to the normal amount of music comments -> music_comments=normal
stop commenting on my music -> none
what song is this -> none
skip this song -> none
talk to me more -> none
speak to me like a coach -> none
comment on my code more -> none"""

_MUSIC_FREQUENCY_RE = re.compile(r"^\W*music_comments\s*=\s*(more|less|normal)\b")
_MUSIC_EVIDENCE_RE = re.compile(
    r"\b(?:music\w*|songs?|tracks?|tunes?|playlists?|albums?|artists?|bands?|beats?|listening to|playing)\b"
)
MUSIC_CHANCE_STEP = 0.15
MUSIC_CHANCE_MIN = 0.05

_MODEL_ANSWER_RE = re.compile(r"^\W*model\s*=\s*(?:(?P<unknown>unknown)\b\W*(?P<heard>.*)|(?P<value>.+))$")

_LLM_VERB_RE = re.compile(
    r"^(?:switch|switched|change|swap|set|move|put|update|use|turn|enable|disable|stop|start|quit|mute|talk|speak|"
    r"sound|be|go|run|only|don't|do not|no more|make (?:yourself|your)|i want|i'd like|"
    r"increase|raise|boost|crank|lower|decrease|reduce|bump|drop|double|triple|halve|half|multiply|cut|i can(?:'t|not| barely| hardly)(?: really| even)? hear|you're too)\b"
)
_LLM_TOPIC_RE = re.compile(
    r"\b(?:model|brain|voice|mode|listen\w*|reasoning|back ?channels?|mm+ ?h?mm\w*|interrupt\w*|barge|"
    r"music comments?|pester\w*|check ?ins?|tracking|track me|reminding|speak\w*|talk(?:ing)? (?:fast\w*|slow\w*)|faster|slower|"
    r"volume|loud\w*|quiet\w*|softer|hear you|turn (?:it|that|the sound|your voice|the speakers?) (?:up|down)|"
    r"sound (?:like|more|less)|wake word|say your name|always on|session|personality|"
    r"claude|cloud|quads?|gpt|gemini|codex|sonnet|sonat|opus|haiku|fable|sol|soul|astra|terra|neon|carbon|argon|deepseek)\b"
)
_NOT_A_SETTING_RE = re.compile(
    r"\b(?:website|web site|site|page|landing|copy|code|file|repo|branch|thread|project|app|database|schema|field|"
    r"component|document|email|reminder to|remind me|song|playlist|spotify)\b"
)
_NOT_VOLUME_RE = re.compile(
    r"\b(?:in here|in this room|outside|lights?|lamps?|heat|heating|phone|iphone|tv)\b|"
    r"\b(?:don't|do not|stop|quit|never)\b.*\b(?:increas|rais|boost|crank|turn|chang|adjust|touch|mess|lower|decreas|reduc|drop|doubl|tripl|halv|multipl|cut)"
)

_DESCRIBES_MODEL_RE = re.compile(
    r"\b(?:cheapest|smartest|fastest|quickest|best|biggest|smallest|strongest|lightest|most (?:powerful|capable|expensive))\b"
)

# Cheap pre-filters: without any of these words the local model is not asked. They only rule requests out.
_MODEL_CANDIDATE_RE = re.compile(
    r"\b(?:models?|brain|ai|llm|cloud|claude|quad|clod|gpt|gee pee tee|gemini|codex|local|llama|inkling|qwen|"
    r"cheapest|smartest|fastest|quickest|best|biggest|smallest|strongest|lightest|powerful|capable|expensive|"
    + "|".join([*(p for p, _ in _VENDOR_SOUNDS), *(re.escape(w) for ws in _MODEL_SOUNDS.values() for w in ws)])
    + r")\b"
)
_WAKE_CANDIDATE_RE = re.compile(
    r"\b(?:wak(?:e|ing)\w*|alarms?|pester\w*|get(?:ting)? (?:me )?up|sleep(?:ing)? in|mornings?|tomorrow|(?<!i )am(?! i\b)|pm|"
    r"o'?clock|[3-9]|1[0-4]|three|four|five|six|seven|eight|nine|ten|eleven|twelve|earlier|later|every ?day|daily|"
    r"from now on)\b|\d\s?[ap]\.?m\b|:\d\d|\d\s?ish\b",
    re.IGNORECASE,
)

_COMMAND_WORDS = frozenset(
    "switch switched change swap set use move put update run go to into over back your my i i'd want like you only using".split()
)


def _model_answer_fits(model: str, s: str) -> bool:
    vendors, rest = _split_vendor(s)
    if vendors and _MODEL_VENDOR[model] not in vendors:
        return False
    if _DESCRIBES_MODEL_RE.search(s):
        return True
    words = [w for w in rest.split() if w not in _COMMAND_WORDS]
    heard = words + [f"{a} {b}" for a, b in zip(words, words[1:])]
    return any(_similarity(h, sound) >= 0.7 for h in heard for sound in _MODEL_SOUNDS[model])


def _llm_command(s: str, raw_text: str, brain: LocalBrain, slot: str) -> SettingCommand | None:
    m = re.match(r"^\W*([a-z_]+)\s*=\s*([+*xX-]?[a-z0-9_.%]+)", ask_local(brain, SETTINGS_SYSTEM_PROMPT, raw_text.strip()))
    if not m:
        return None
    setting, value = m.group(1), m.group(2).rstrip(".")
    spec = SPECS.get(setting)
    if spec is None or setting == "model" or (slot and setting != slot) or not re.search(spec.evidence, s):
        return None
    if setting == "volume":
        if re.fullmatch(r"[+-]\d+", value) and re.search(r"\d ?%|\bpercent\b", s) and "point" not in s:
            value += "%"  # the small model drops the sign that makes it relative
        value = "" if _NOT_VOLUME_RE.search(s) else canonical_volume_spec(value)
        return SettingCommand(setting, value, source="local_llm", heard=s) if value else None
    return SettingCommand(setting, value, source="local_llm", heard=s) if value in spec.allowed else None


def _spoken_model_name(s: str) -> str:
    m = re.search(r"\b(?:to|into|on|with|use|using)\s+(?:the\s+|a\s+|an\s+)?(.+)$", s)
    tail = (m.group(1) if m else s).split()
    words = [w for w in tail if w not in _COMMAND_WORDS and w not in ("model", "brain", "ai", "llm", "one", "now")]
    return " ".join(words[:4])


def _model_request(s: str, raw_text: str, brain: LocalBrain, slot: str) -> SettingCommand | None:
    if slot != "model" and not _MODEL_CANDIDATE_RE.search(s):
        return None
    m = _MODEL_ANSWER_RE.match(ask_local(brain, MODEL_REQUEST_PROMPT, raw_text.strip(), max_tokens=20))
    if not m:
        return None
    value, heard = ((m.group(g) or "").strip().strip("`'\". ") for g in ("value", "heard"))
    if value in MODEL_IDS and _model_answer_fits(value, s):
        return SettingCommand("model", value, source="local_llm", heard=s)
    heard = heard or value
    for candidate in (heard, _spoken_model_name(s)):
        found = match_model(candidate, strict=True) if candidate else None
        if found and _model_answer_fits(found, s):
            return SettingCommand("model", found, source="local_llm", heard=candidate)
    heard = heard if heard and heard not in MODEL_IDS and heard != "unknown" else _spoken_model_name(s)
    return SettingCommand("model", "", source="local_llm", heard=heard)


def _wake_request(raw_text: str, brain: LocalBrain) -> SettingCommand | None:
    if not _WAKE_CANDIDATE_RE.search(raw_text):
        return None
    req = interpret_wake_answer(ask_local(brain, WAKE_REQUEST_PROMPT, raw_text.strip()), raw_text)
    if req is None:
        return None
    return SettingCommand("wake_daily" if req.every_day else "wake_once", f"{req.when:%H:%M}" if req.when else "", source="local_llm", heard=raw_text.strip())


def _music_frequency_request(raw_text: str, brain: LocalBrain) -> SettingCommand | None:
    if not _MUSIC_EVIDENCE_RE.search(raw_text.lower()):
        return None
    m = _MUSIC_FREQUENCY_RE.match(ask_local(brain, MUSIC_FREQUENCY_PROMPT, raw_text.strip(), max_tokens=10))
    if not m:
        return None
    return SettingCommand("music_frequency", m.group(1), source="local_llm", heard=raw_text.strip())


def _parse_clause(raw_text: str, config: IppokoConfig, brain: LocalBrain | None) -> SettingCommand | None:
    s = normalize_command(raw_text, config.assistant.name)
    if not s or len(s.split()) > MAX_COMMAND_WORDS:
        return None
    cmd, slot, value = _grammar_command(s, raw_text)
    if cmd:
        return cmd
    if brain is not None and slot in ("", "model"):
        cmd = _model_request(s, raw_text, brain, slot) or (None if slot else _wake_request(raw_text, brain) or _music_frequency_request(raw_text, brain))
        if cmd:
            return cmd
    if _NOT_A_SETTING_RE.search(s):
        return None
    bare = bool(_BARE_RE.match(s))
    if brain is not None and (slot or (_LLM_TOPIC_RE.search(s) and (bare or _LLM_VERB_RE.match(s)))):
        cmd = _llm_command(s, raw_text, brain, slot)
        if cmd:
            return cmd
    if SPECS.get(slot, SettingSpec()).options and 0 < len(value.split()) <= 4:
        return SettingCommand(slot, "", heard=value)
    return None


_CLAUSE_SPLIT_RE = re.compile(
    r"\s*(?:,\s*)?\b(?:and|then)\b\s+(?:then\s+)?(?:also\s+)?(?="
    r"(?:switch|change|set|swap|turn|use|stop|enable|disable|talk|speak|mute)\b|"
    r"(?:the\s+|your\s+)?(?:model|voice|mode|personality)\s+to\b)",
    re.IGNORECASE,
)


def parse_settings(text: str, config: IppokoConfig, local_brain: LocalBrain | None = None) -> list[SettingCommand]:
    text = (text or "").strip()
    if not text or len(text.split()) > MAX_COMMAND_WORDS * 2:
        return []
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(text) if c.strip()]
    if len(clauses) > 1:
        clauses[1:] = [
            f"change {c}" if re.match(r"(?:the\s+|your\s+)?(?:model|voice|mode|personality)\b", c, re.IGNORECASE) else c
            for c in clauses[1:]
        ]
    commands = [_parse_clause(c, config, local_brain) for c in clauses]
    return commands if commands and None not in commands else []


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
    if reset_thread and not config.uses_local_hub:  # the build model is not the local hub's: keep its conversation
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

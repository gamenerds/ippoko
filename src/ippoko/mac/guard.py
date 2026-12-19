"""What to ask about before it happens: anything that deletes, sends or pays, judged without knowing the order."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from ippoko.mac.actions import SAFE_KEYS
from ippoko.mac.danger_prompt import DANGER_PROMPT
from ippoko.mac.link import Screen
from ippoko.mac.screen_list import Line, ordinal

if TYPE_CHECKING:
    from ippoko.local_llm import LocalBrain

ORDER_PROMPT = """A user gave a spoken order for something on their screen (speech recognition, may be garbled). Could they be asking to delete, remove, send, post, submit, merge, pay for or order something? Reply with exactly one word: yes or no.

trash the report -> yes
book the flight -> yes
submit my answer -> yes
confirm -> yes
do it -> yes
favorite the second one -> no
go to sent mail -> no
clear the search -> no
cancel -> no
close the window -> no
play the next one -> no
open the bin -> no"""

REPLY_PROMPT = """A voice assistant is about to do one thing that cannot be undone, and asked the user first. You get the question and what the microphone heard next (speech recognition, may be garbled, may be a TV or someone else). Reply with exactly one word:
yes     a clear go-ahead for exactly this
no      a refusal, or wait, stop, not now, leave it, not sure
other   they named something different, asked a question back, or said something that does not answer it

When in doubt, never answer yes.

Archive "Plan B"? / yep -> yes
Archive "Plan B"? / please do -> yes
Archive "Plan B"? / mhm -> yes
Archive "Plan B"? / correct -> yes
Archive "Plan B"? / that's the one -> yes
Archive "Plan B"? / go ahead -> yes
Archive "Plan B"? / archive it -> yes
Archive "Plan B"? / nope -> no
Archive "Plan B"? / hang on a second -> no
Archive "Plan B"? / yes wait no -> no
Archive "Plan B"? / hmm maybe -> no
Archive "Plan B"? / plan C I meant -> other
Archive "Plan B"? / yes but plan C -> other
Archive "Plan B"? / open Mail and archive it -> other
Archive "Plan B"? / is that the old one -> other
Archive "Plan B"? / okay so then she called me back -> other
Archive "Plan B"? / thanks for watching -> other"""

KEYS_PROMPT = """A voice assistant is about to do one thing on the user's Mac by itself. Could it delete or lose something, send or post a message, pay, or publish, with no further question? Reply with exactly one word: danger or safe. Saving, copying, undoing, moving around, opening, hiding and changing a setting are safe. Quitting an app is safe, because it asks about unsaved work itself.

press cmd+delete in Photos -> danger
press cmd+c in Photos -> safe
press cmd+return in a tweet box -> danger
type "milk" in Notes -> safe
type "ok great" and press return in WhatsApp -> danger
type "weather" and press return in Google -> safe
drag "Holiday" onto Trash -> danger
drag "Holiday" onto Albums -> safe"""

# A name that is a command to finish something. It only ever adds a question.
_COMMAND = re.compile(
    r"(?:delete|remove|discard|erase|wipe|trash|empty|clear|reset|uninstall|overwrite|replace|unsend|send|post|publish|tweet"
    r"|repost|submit|comment|share now|merge|squash|rebase|deploy|release|push|force|pay|buy|purchase|order|place|book|reserve"
    r"|subscribe|donate|transfer|withdraw|renew|leave|block|unfriend|revoke|terminate|deactivate|close account|close pull"
    r"|cancel (?:my |your |the )?(?:order|subscription|membership|booking|plan|reservation|meeting|event|appointment|flight"
    r"|trip|ride|payment|transfer)|don.?t save|shut ?down|restart|call"
    r"|end|move (?:it |this )?to (?:the )?(?:trash|bin)|complete (?:order|purchase)|confirm|start (?:subscription|trial))\b"
)
_NOT_A_COMMAND = re.compile(
    r"clear (?:search|filters?|formatting|selection)|reset (?:filters?|zoom|view)|remove (?:font|format|filters?)"
    r"|post(?:s|ed)\b|order (?:history|status|details)|place(?:s|holder)|comments?.{0,3}\d|release(?:s| notes)"
    r"|end(?:s| date| time)|call(?:s| log)|send feedback|buy again|trash$|book(?:s|mark|ings?)\b|block(?:s|ed|quote)|orders"
    r"|sent|posts|replace with|share"
)
_COMMAND_WORDS = 6  # a longer name is a sentence, not a command
# The whole name: "Close my account" and "No, delete it" are for the model to judge.
_BACKS_OUT = re.compile(r"cancel|no|no cancel|no thanks|keep|keep editing|back|go back|close|dismiss|not now|later|maybe later|remind me later")
_DELETE_KEYS = frozenset(("delete", "backspace", "forwarddelete"))
_GENERIC = frozenset(
    ("yes", "ok", "okay", "continue", "confirm", "proceed", "done", "finish", "accept", "apply", "i agree")
)
_SPOKEN_KEYS = {"cmd": "command", "ctrl": "control", "opt": "option", "alt": "option", "forwarddelete": "forward delete"}
_SAID_CHARS = 60


@dataclass(frozen=True)
class Spot:
    """A control and the words around it, as the danger question and the spoken question name them."""

    label: str  # its name, or ""
    kind: str
    beside: tuple[str, ...]
    above: tuple[str, ...]

    @property
    def described(self) -> str:
        return (
            (f'"{self.label}"' if self.label else self.kind)
            + (f", same row: {' | '.join(self.beside)}" if self.beside else "")
            + (f", above it: {' | '.join(self.above)}" if self.above else "")
        )


def look_around(line: Line, screen: Screen) -> Spot:
    box = line.control.box
    x, y = box.x + box.w / 2, box.y + box.h / 2
    under = [
        (t.box.w * t.box.h, t.text) for t in screen.texts
        if t.box.x - 12 <= x <= t.box.x + t.box.w + 12 and t.box.y - 9 <= y <= t.box.y + t.box.h + 9
    ]
    printed = min(under)[1] if under else line.name
    label = line.name or printed
    row = [t for t in screen.texts if abs(t.box.y + t.box.h / 2 - y) <= 15 and t.text != printed and len(t.text) > 1]
    nearest = sorted((max(t.box.x - x, x - t.box.x - t.box.w), t.box.x, t.text) for t in row)[: 2 if label else 4]
    above = sorted(
        (y - (t.box.y + t.box.h / 2), t.text) for t in screen.texts
        if 15 < y - (t.box.y + t.box.h / 2) < 110 and t.box.x - 60 <= x <= t.box.x + max(t.box.w, 170) + 60
    )
    reach = 260 if label else 1200
    beside = sorted((left, text) for far, left, text in nearest if far < reach)
    return Spot(label, line.control.kind, tuple(text for _, text in beside), tuple(text for _, text in above[:2]))


def is_listed(label: str) -> bool:
    """Whether a control's own words are a command to finish something."""
    words = re.sub(r"[^a-z0-9.,' ]+", " ", label.lower().replace("’", "'")).strip()
    words = re.sub(r"^(?:yes|ok|okay|please)[, ]+", "", words)
    return bool(_COMMAND.match(words)) and not _NOT_A_COMMAND.match(words) and len(words.split()) <= _COMMAND_WORDS


def is_dangerous(brain: LocalBrain, spot: Spot) -> bool:
    if is_listed(spot.label):
        return True
    if _BACKS_OUT.fullmatch(_plain(spot.label)):
        return False
    return _says_danger(brain, DANGER_PROMPT, spot.described)


def keys_are_dangerous(brain: LocalBrain, combo: str, app: str) -> bool:
    if combo in SAFE_KEYS:
        return False
    return not _DELETE_KEYS.isdisjoint(combo.split("+")) or _says_danger(brain, KEYS_PROMPT, f"press {combo} in {app}")


def wants(brain: LocalBrain, said: str) -> bool:
    """Whether the user's own words could be asking for something that can't be taken back."""
    return brain.classify_setting(ORDER_PROMPT, said, max_tokens=3).lower().startswith("yes")


def names(said: str, spot: Spot) -> bool:
    return bool(spot.label) and _plain(spot.label) in _plain(said)


def click_question(line: Line, spot: Spot) -> str:
    label = _short(spot.label)
    if not label:
        return f'Press the {spot.kind} next to "{_short(spot.beside[0])}"?' if spot.beside else f"Press the {spot.kind}?"
    if (_plain(label) in _GENERIC or len(label) < 4) and spot.above:
        return f'It says "{"; ".join(reversed(spot.above))}". Press "{label}"?'
    if (nth := re.search(r" \((\d+)\w\w of (\d+)", line.text)) and int(nth[2]) > 1:
        beside = f', next to "{_short(spot.beside[0])}"' if spot.beside else ""
        return f'Press "{label}", the {ordinal(int(nth[1]))} of {nth[2]}{beside}?'
    return f'Press "{label}"?'


def keys_question(combo: str, app: str) -> str:
    return f"Press {' '.join(_SPOKEN_KEYS.get(key, key) for key in combo.split('+'))} in {app}?"


class Answer(Enum):
    YES = "yes"
    NO = "no"
    OTHER = "other"


def read_answer(brain: LocalBrain, question: str, said: str, assistant_name: str) -> Answer:
    """What they answered to `question`. Only a clear yes is a yes."""
    said = re.sub(rf"[, ]*\b(?:hey )?{re.escape(assistant_name)}\b[, ]*", " ", said, flags=re.IGNORECASE).strip()
    answer = (brain.classify_setting(REPLY_PROMPT, f"{question} / {said}", max_tokens=3).lower().split() or [""])[0].strip(".")
    return Answer(answer) if answer in Answer else Answer.OTHER


def _says_danger(brain: LocalBrain, prompt: str, what: str) -> bool:
    """Anything but a clear "safe", such as no answer at all, counts as danger."""
    return not brain.classify_setting(prompt, what, max_tokens=3).lower().startswith("safe")


def _plain(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _short(text: str) -> str:
    return text if len(text) <= _SAID_CHARS else f"{text[:_SAID_CHARS].rsplit(' ', 1)[0]}…"

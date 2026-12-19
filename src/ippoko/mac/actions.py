"""Everyday actions that need no target. The tools model picks one from a numbered list: it can't be trusted to recall shortcuts."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from ippoko.local_llm import CLASSIFIER_SLOT
from ippoko.mac.tools import Call, Tool

if TYPE_CHECKING:
    from ippoko.local_llm import LocalBrain

_KEYS = {
    "copy": "cmd+c",
    "paste": "cmd+v",
    "cut": "cmd+x",
    "undo, put it back as it was": "cmd+z",
    "redo": "cmd+shift+z",
    "select everything": "cmd+a",
    "save the file": "cmd+s",
    "find a word on the page": "cmd+f",
    "open a new tab": "cmd+t",
    "close this tab or window": "cmd+w",
    "reopen the tab that was closed": "cmd+shift+t",
    "go to the next tab": "ctrl+tab",
    "go to the previous tab": "ctrl+shift+tab",
    "go back a page": "cmd+[",
    "go forward a page": "cmd+]",
    "reload the page": "cmd+r",
    "open a new window": "cmd+n",
    "minimize the window": "cmd+m",
    "hide the app": "cmd+h",
    "full screen on or off": "ctrl+cmd+f",
    "zoom in, make the page bigger": "cmd+=",
    "zoom out, make the page smaller": "cmd+-",
    "take a screenshot of the whole screen": "cmd+shift+3",
    "take a screenshot of a part": "cmd+shift+4",
    "make the text bold": "cmd+b",
    "make the text italic": "cmd+i",
    "print": "cmd+p",
    "open the settings of this app": "cmd+,",
    "quit the whole app": "cmd+q",
    "lock the screen": "ctrl+cmd+q",
    "delete what is selected, put it in the trash": "cmd+delete",
    "press escape": "escape",
    "press return, send the message": "return",
}
_DONE_BY = {
    **{name: Call(Tool.PRESS_KEYS, keys) for name, keys in _KEYS.items()},
    "scroll down": Call(Tool.MOUSE, "Scroll down"),
    "scroll up": Call(Tool.MOUSE, "Scroll up"),
    "scroll to the top": Call(Tool.MOUSE, "Scroll to the top"),
    "scroll to the bottom": Call(Tool.MOUSE, "Scroll to the bottom"),
    "play or resume the music player (not a named website)": Call(Tool.MEDIA, "play"),
    "pause the music player (not a named website)": Call(Tool.MEDIA, "pause"),
    "skip this song, play the next one": Call(Tool.MEDIA, "next"),
    "play the song before this one": Call(Tool.MEDIA, "previous"),
    "make the sound louder": Call(Tool.SET_VOLUME, "up"),
    "make the sound quieter": Call(Tool.SET_VOLUME, "down"),
    "mute the sound": Call(Tool.SET_VOLUME, "mute"),
}
# In the list all the same: without its own line, "turn off the wifi" becomes muting the sound.
_BEYOND = (
    "restart the Mac, shut it down, log out or put it to sleep",
    "change the brightness of the screen",
    "turn Wi-Fi, Bluetooth, notifications or do not disturb on or off",
    "connect headphones, a speaker or another device",
)
ACTIONS: dict[str, list[Call]] = {**{name: [call] for name, call in _DONE_BY.items()}, **{name: [] for name in _BEYOND}}
SAFE_KEYS = frozenset(_KEYS.values()) - {"return", "cmd+delete"}  # none of them deletes, sends or pays, in any app
_HELD = ("ctrl", "cmd", "opt", "shift")  # the order the keys above are written in
_SAME_KEY = {"command": "cmd", "control": "ctrl", "option": "opt", "alt": "opt", "enter": "return", "esc": "escape", "backspace": "delete"}
_SPOKEN_KEY = _SAME_KEY | {"plus": "=", "minus": "-", "comma": ",", "period": ".", "slash": "/"} | {
    word: str(n) for n, word in enumerate("zero one two three four five six seven eight nine".split())
}
_PRESS = re.compile(r"\b(?:press|hit|push|tap|key)\b", re.IGNORECASE)

ACTIONS_PROMPT = """You help someone control their Mac by voice. Below are the simple things you can do for them. They say what they want, and you answer with the number of the one that does it.

- Pick the one that does what they asked, also when they use other words for it.
- If none does what they asked, or only a part of it, answer 0. Most of what people ask isn't in this list, such as clicking a button, opening an app or writing something, so 0 is a normal answer.
- If they don't tell you to do it now, but talk about it, complain or ask, answer 0.
- Answer with the number only.

""" + "\n".join(f"{n}. {name}" for n, name in enumerate(ACTIONS, 1))


def names_keys(said: str, combo: str) -> bool:
    """Whether they said these very keys. One key alone needs a "press": "return to the inbox" names none."""
    words = re.findall(r"\w+|[^\w\s]", _one_word(said))
    keys = set(combo.split("+"))
    return keys <= {_SPOKEN_KEY.get(word, word) for word in words} and (len(keys) > 1 or bool(_PRESS.search(said)))


def read_combo(written: str) -> str:
    """The model's "Command Shift 4", "cmd + c" or "down arrow" as `cmd+shift+4`, `cmd+c` and `down`."""
    if (written := written.lower().strip()).endswith("++"):  # cmd and the plus key
        written = f"{written[:-1]}="
    keys = [_SAME_KEY.get(key, key) for key in re.findall(r"[^\s+]+", re.sub(r"\b(?:arrow|keys?)\b", "", _one_word(written)))]
    held = [key for key in _HELD if key in keys]
    return "+".join([*held, *(key for key in keys if key not in held)])


def _one_word(text: str) -> str:
    return re.sub(r"\bpage (up|down)\b", r"page\1", text.lower())


def is_listed_key(combo: str) -> bool:
    return combo in _KEYS.values()


def pick_action(brain: LocalBrain, said: str) -> list[Call] | None:
    """The calls that do it, none for something Ippoko can't do; None when the list has nothing like it."""
    messages = [{"role": "system", "content": ACTIONS_PROMPT}, {"role": "user", "content": f"They say: {said}"}]
    answer = brain.chat(messages, max_tokens=3, temperature=0.0, cache_key=ACTIONS_PROMPT, slot=CLASSIFIER_SLOT) or ""
    number = int(found[0]) if (found := re.search(r"\d+", answer)) else 0
    return list(ACTIONS.values())[number - 1] if 0 < number <= len(ACTIONS) else None

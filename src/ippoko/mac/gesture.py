"""One mouse gesture in the pointer model's wording, and what kind of gesture it is."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ippoko.mac.link import ClickKind

_CLICKS = {"Click": ClickKind.CLICK, "Double-click": ClickKind.DOUBLE, "Right-click": ClickKind.RIGHT}
_VERBS = (*_CLICKS, "Drag", "Scroll")
_GESTURE_WORD_RE = re.compile(r"\b(?:double[- ]click|right[- ]click|click|drag|scroll)\b", re.IGNORECASE)
_DIRECTIONS = ("top", "bottom", "up", "down")  # "scroll up to the top" goes to the top
_PLAIN_SCROLL_WORDS = frozenset(
    "scroll up down top bottom to the very all way of on in a bit little lot more further this page window screen until is visible".split()
)
_CONTROL_NOUNS = "button|link|tab|item|option|icon|menu|checkbox|switch|field"
_CLICK_TARGET_RE = re.compile(rf"(?:double-|right-)?click(?: on)?(?: the)?\s+(.+?)(?:\s+(?:{_CONTROL_NOUNS}))*", re.IGNORECASE)
_QUOTED_RE = re.compile(r""""([^"]+)"|'(.+)'""")
_POINTING_WORDS = frozenset(f"it this that these those here there the one first second third last other x {_CONTROL_NOUNS.replace('|', ' ')}".split())


@dataclass(frozen=True)
class Gesture:
    verb: str
    text: str  # the whole instruction, starting with `verb`

    @property
    def click(self) -> ClickKind | None:
        return _CLICKS.get(self.verb)

    @property
    def target(self) -> frozenset[str]:
        """The words that say what to scroll to."""
        return frozenset(re.findall(r"\w+", self.text.lower())) - _PLAIN_SCROLL_WORDS

    @property
    def plain_scroll(self) -> str:
        """The direction of a scroll that names no target, else ""."""
        if self.verb != "Scroll" or self.target:
            return ""
        return next((direction for direction in _DIRECTIONS if re.search(rf"\b{direction}\b", self.text.lower())), "")


def read_gesture(instruction: str) -> Gesture | None:
    """None unless it is exactly one gesture the pointer model knows."""
    text = instruction.strip().rstrip(".").strip()
    if len(_GESTURE_WORD_RE.findall(re.sub(r'"[^"]*"', "", text))) != 1:  # quoted screen text may say "Scroll"
        return None
    for verb in _VERBS:
        if re.match(rf"{verb.replace('-', '[- ]')}\b", text, re.IGNORECASE) and len(text) > len(verb):
            return Gesture(verb, verb + text[len(verb) :])
    return None


def ocr_target(gesture: Gesture) -> str:
    """The words to look for on the screen to click there; "" when the gesture names none that could be written on it."""
    if gesture.click is None or (found := _CLICK_TARGET_RE.fullmatch(gesture.text)) is None:
        return ""
    target = found[1]
    if quoted := _QUOTED_RE.fullmatch(target):
        target = quoted[1] or quoted[2]
    elif re.search(r"\"|(?<!\w)'", target):  # the x next to "Invoice" is not "Invoice"
        return ""
    words = re.findall(r"\w+", target.lower())
    return "" if sum(map(len, words)) < 2 or _POINTING_WORDS.issuperset(words) else target.strip()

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


@dataclass(frozen=True)
class Gesture:
    verb: str
    text: str  # the whole instruction, starting with `verb`

    @property
    def click(self) -> ClickKind | None:
        return _CLICKS.get(self.verb)

    @property
    def plain_scroll(self) -> str:
        """The direction of a scroll that names no target, else ""."""
        words = re.findall(r"\w+", self.text.lower())
        if self.verb != "Scroll" or not _PLAIN_SCROLL_WORDS.issuperset(words):
            return ""
        return next((direction for direction in _DIRECTIONS if direction in words), "")


def read_gesture(instruction: str) -> Gesture | None:
    """None unless it is exactly one gesture the pointer model knows."""
    text = instruction.strip().rstrip(".").strip()
    if len(_GESTURE_WORD_RE.findall(re.sub(r'"[^"]*"', "", text))) != 1:  # quoted screen text may say "Scroll"
        return None
    for verb in _VERBS:
        if re.match(rf"{verb.replace('-', '[- ]')}\b", text, re.IGNORECASE) and len(text) > len(verb):
            return Gesture(verb, verb + text[len(verb) :])
    return None

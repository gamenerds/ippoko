"""The front window's controls as lines of text, one each, and back from a copied line to its control."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from ippoko.mac.link import Box, Control, Screen, Text

# Names that say nothing: the words printed on the control then name it, if there are any.
_VAGUE = frozenset(
    ("", "on", "off", "button", "link", "label", "input", "checkbox", "image", "icon", "toggle", "menu")
)
_USEFUL_UNNAMED = ("checkbox", "switch")  # kinds listed without a name: their place in the list tells them apart
_NAME_CHARS = 80
_ROW_CHARS = 110


@dataclass(frozen=True)
class Line:
    control: Control
    name: str  # what the app calls it, else the words printed on it, else ""
    text: str  # kind, name and, for one of several alike, which one and what else is on its line


def ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def list_controls(screen: Screen) -> tuple[Line, ...]:
    """One line per control that has any name; unlabelled icons are left out."""
    named = [(control, _name(control, screen.texts)) for control in screen.controls]
    alike = Counter((control.kind, name.lower()) for control, name in named)
    seen: Counter[tuple[str, str]] = Counter()
    lines = []
    for control, name in named:
        if not name and control.kind not in _USEFUL_UNNAMED:
            continue
        key = (control.kind, name.lower())
        text = f"{control.kind} {name[:_NAME_CHARS]!r}" if name else control.kind
        if alike[key] > 1 or not name:
            seen[key] += 1
            text += f" ({_which(seen[key], alike[key], _same_row(control.box, screen.texts))})"
        lines.append(Line(control, name, text))
    return tuple(lines)


def find(copied: str, lines: tuple[Line, ...]) -> Line | None:
    """The one control a model's copied line means; None when it means none, or could mean several."""
    reply = next(iter(copied.strip().splitlines()), "").strip()
    if not reply or reply.lower().startswith("none"):
        return None
    exact = [line for line in lines if _head(line.text) == _head(reply)]
    if len(exact) == 1:
        return exact[0]
    quoted = re.search(r"'(.*?)'(?: \(|$)", reply) or re.search(r"'(.*)", reply)
    name = (quoted[1] if quoted else reply).lower()
    found = [line for line in lines if _quoted_name(line.text) == name]
    if not found and len(name) >= 12:
        found = [line for line in lines if _quoted_name(line.text).startswith(name[:40])]
    if nth := re.search(r"\((\d+)\w\w of", reply):
        that_one = [line for line in found if re.search(rf"\({nth[1]}(?:st|nd|rd|th) of", line.text)]
        found = that_one or (found if len(found) == 1 else [])
    return found[0] if len(found) == 1 else None


def _name(control: Control, texts: tuple[Text, ...]) -> str:
    name = control.name.strip()
    if name.lower() not in _VAGUE:
        return name
    printed = " ".join(t.text for t in texts if _is_inside(t.box, control.box)).strip()
    return printed if len(re.findall(r"[^\W\d_]", printed)) >= 2 else ""


def _which(nth: int, alike: int, row: list[str]) -> str:
    last = ", the last one" if nth == alike else ""
    beside = f", on the line: {' · '.join(row)}"[:_ROW_CHARS] if row else ""
    return f"{ordinal(nth)} of {alike}{last}{beside}"


def _same_row(box: Box, texts: tuple[Text, ...]) -> list[str]:
    middle, reach = box.y + box.h / 2, max(16, min(box.h, 60) / 2)
    row = sorted(
        (t.box.x, t.text) for t in texts if abs(t.box.y + t.box.h / 2 - middle) < reach and not _is_inside(t.box, box)
    )
    return [text for x, text in row if box.x - 900 < x < box.x + box.w + 900][:5]


def _is_inside(inner: Box, outer: Box) -> bool:
    x, y = inner.x + inner.w / 2, inner.y + inner.h / 2
    return outer.x - 2 <= x <= outer.x + outer.w + 2 and outer.y - 2 <= y <= outer.y + outer.h + 2


def _head(text: str) -> str:
    """Kind, name and which one, without "the last one" and the rest of its row."""
    head = re.split(r", (?:the last|on the line)", text)[0].rstrip(")")
    return f"{head})" if " of " in text else head


def _quoted_name(text: str) -> str:
    quoted = re.search(r"'(.*)'", text)
    return (quoted[1] if quoted else text).lower()

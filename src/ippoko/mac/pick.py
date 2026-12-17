"""Which control on the screen an order means. The tools model answers twice, once by number and once by copying the line."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from ippoko.local_llm import CLASSIFIER_SLOT
from ippoko.mac.screen_list import Line, find

if TYPE_CHECKING:
    from ippoko.local_llm import LocalBrain

NUMBER_RULES = """You help someone control their Mac by voice. Below is every control on their screen that has a name. They say what they want, and you answer with the number of the one control to click to do it.

- Pick the control that does what they asked, also when they use other words for it.
- When several are alike, use the line each one is on, or whether it is the 1st, 2nd, 3rd of them.
- If no control does what they asked, answer 0. Some buttons on the screen have no name and aren't in this list, so 0 is a normal answer. Never pick something that is only a bit related.
- Answer with the number only.

Controls:
"""

COPY_RULES = """You help someone control their Mac by voice. Below is every control on their screen that has a name. They say what they want, and you answer with the one control to click to do it.

- Pick the control that does what they asked, also when they use other words for it.
- When several are alike, use the line each one is on, or whether it is the 1st, 2nd, 3rd of them.
- If no control does what they asked, answer none. Some buttons on the screen have no name and aren't in this list, so none is a normal answer. Never pick something that is only a bit related.
- Answer with the control's kind and name copied from its line. For one of several alike, copy which one it is too.
Examples of answers: button 'Reply'
checkbox (2nd of 7)
link 'Edit' (3rd of 5)
none

Controls:
"""

TIE_PROMPT = """Someone controls their Mac by voice. Which of these two controls does what they said? Answer with exactly one word: A, B or none.

They said: turn off the sound
A: slider 'Volume'
B: button 'Mute' -> B
They said: delete the third one
A: button 'Delete' (3rd of 6)
B: button 'Delete' (5th of 6) -> A
They said: email this to Sam
A: field 'Search'
B: button 'Settings' -> none"""

# One cache per question, whatever the screen: a new list then replaces the old one instead of piling up.
NUMBER_CACHE, COPY_CACHE = "mac-pick-number", "mac-pick-copy"
_TIE_LINE_CHARS = 130


def number_prompt(lines: tuple[Line, ...]) -> str:
    return NUMBER_RULES + "\n".join(f"{n}. {line.text}" for n, line in enumerate(lines, 1))


def copy_prompt(lines: tuple[Line, ...]) -> str:
    return COPY_RULES + "\n".join(line.text for line in lines)


def pick(brain: LocalBrain, lines: tuple[Line, ...], order: str, recent: str = "") -> Line | None:
    """
    The control both answers agree on, or the one a tie-break chooses. None when either answer says nothing fits. `recent` lists
    what was just done on the Mac, so "the other one" knows which one was clicked.
    """
    said = f"{recent}\nThey say: {order}" if recent else f"They say: {order}"
    counted = re.search(r"\d+", _ask(brain, number_prompt(lines), said, NUMBER_CACHE, max_tokens=4))
    number = int(counted[0]) if counted else 0
    if not 0 < number <= len(lines):
        return None
    by_number = lines[number - 1]
    by_name = find(_ask(brain, copy_prompt(lines), said, COPY_CACHE, max_tokens=30), lines)
    if by_name is None or by_name is by_number:
        return by_name
    either = f"They said: {order}\nA: {by_number.text[:_TIE_LINE_CHARS]}\nB: {by_name.text[:_TIE_LINE_CHARS]} ->"
    answer = brain.classify_setting(TIE_PROMPT, either, max_tokens=2).strip().lower()
    return by_number if answer.startswith("a") else by_name if answer.startswith("b") else None


def _ask(brain: LocalBrain, rules: str, said: str, cache_key: str, *, max_tokens: int) -> str:
    messages = [{"role": "system", "content": rules}, {"role": "user", "content": said}]
    return brain.chat(messages, max_tokens=max_tokens, temperature=0.0, cache_key=cache_key, slot=CLASSIFIER_SLOT) or ""

"""Which app a spoken name means."""

from __future__ import annotations

import difflib
import re
from collections.abc import Callable

from ippoko.mac.link import App

_CLOSE_SPELLING = 0.8
_FILLER = frozenset(("the", "app", "application", "my"))


def match_app(spoken: str, apps: tuple[App, ...], running: tuple[App, ...] = ()) -> tuple[App, ...]:
    """
    The apps that fit a spoken name best: none, the one it means, or several equally good ones. Of several, the running
    one is meant when only one is.
    """
    wanted = [w for w in _words(spoken) if w not in _FILLER] or _words(spoken)
    if not wanted:
        return ()
    fits: tuple[Callable[[list[str]], bool], ...] = (
        lambda name: "".join(name) == "".join(wanted),
        lambda name: set(wanted) <= set(name),
        lambda name: bool(name) and set(name) <= set(wanted),  # "apple music" is the app called Music
        lambda name: difflib.SequenceMatcher(None, "".join(name), "".join(wanted)).ratio() >= _CLOSE_SPELLING,
    )
    candidates = {app.bundle: app for app in apps}.values()
    for fit in fits:
        if found := tuple(app for app in candidates if fit(_words(app.name))):
            open_now = tuple(app for app in found if app in running)
            return open_now if len(open_now) == 1 else found
    return ()


def _words(name: str) -> list[str]:
    return re.findall(r"\w+", name.lower())

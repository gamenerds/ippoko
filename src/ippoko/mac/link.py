"""What the brain asks Ippoko.app to do on this Mac, and what the app answers.

Ippoko.app holds the macOS permission, so it reads the screen and acts; the brain decides. A request is one control-socket
line, `{"type": "mac_request", "id", "op", "within", **arguments}`. `within` is how many seconds the brain waits for the
answer; the app does nothing for a request it gets to later than that. It answers every request with one
`{"type": "mac_reply", "id", "error", "detail", **fields}`, where `error` is "" or a `MacError` value. Frames are in global
points, top left origin. `tests/fixtures/mac_link.json` holds one example of each message; both sides' tests read it.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol


class MacError(StrEnum):
    NO_PERMISSION = "no_permission"  # off; `detail` is "screen_recording", or else the name of Device Control and Data Access
    NO_WINDOW = "no_window"  # the front app shows no window
    CHANGED = "changed"  # the control is gone, or is no longer what `read_screen` said
    COVERED = "covered"  # another window is on top of it
    NO_FIELD = "no_field"  # the cursor is not in a text field
    NOT_FOUND = "not_found"  # no such app, key, direction, menu command or text on the screen
    STILL_OPEN = "still_open"  # the app was asked to quit and hasn't, for example to ask about unsaved work
    FAILED = "failed"  # anything else; `detail` says what
    NO_ANSWER = "no_answer"  # made here: the app is not connected, or did not answer in time


class MacLinkError(RuntimeError):
    def __init__(self, error: MacError, detail: str = "") -> None:
        super().__init__(f"{error.value}: {detail}" if detail else error.value)
        self.error = error
        self.detail = detail


@dataclass(frozen=True)
class Box:
    x: float
    y: float
    w: float
    h: float


@dataclass(frozen=True)
class Control:
    id: int  # counts up in reading order; means something only together with its screen's `snapshot`
    kind: str  # link, button, field, label, option, tab, menu item, menu, switch, checkbox, slider, row
    name: str  # what the app calls it, or ""
    box: Box


@dataclass(frozen=True)
class Text:
    text: str
    box: Box


@dataclass(frozen=True)
class Screen:
    """The visible part of the front window."""

    snapshot: int
    app: str
    bundle: str
    window: str
    labelled: bool  # whether any control besides the close, minimize and zoom buttons has a name
    controls: tuple[Control, ...]
    texts: tuple[Text, ...]


@dataclass(frozen=True)
class App:
    name: str
    bundle: str


@dataclass(frozen=True)
class BrowserTab:
    title: str
    host: str


@dataclass(frozen=True)
class Apps:
    front: str
    running: tuple[App, ...]
    installed: tuple[App, ...]
    windows: tuple[str, ...] = ()
    tabs: tuple[BrowserTab, ...] = ()


class ClickKind(StrEnum):
    CLICK = "click"
    DOUBLE = "double"
    RIGHT = "right"


class MacLink(Protocol):
    """Every method raises `MacLinkError`."""

    def read_screen(self) -> Screen: ...

    def click(self, snapshot: int, control: int, kind: ClickKind) -> None:
        """Click the middle of a control, if it is still there, still has that name and nothing covers it."""

    def scroll(self, direction: str) -> None:
        """`up` or `down` by most of a page, or `top` or `bottom`, in the front window."""

    def press_keys(self, combo: str) -> None:
        """Such as `cmd+shift+t`, `return` or `left`, in the front app."""

    def type_text(self, text: str) -> None:
        """Into the focused text field. Never presses return."""

    def apps(self) -> Apps: ...

    def open_app(self, bundle: str) -> None: ...

    def quit_app(self, bundle: str) -> None:
        """Ask it to quit, as its own Quit menu item does. Never forces it."""

    def open_url(self, url: str, *, reuse_only: bool = False) -> None: ...

    def media(self, action: str) -> None:
        """Press the `play`, `next` or `previous` media key. `play` also pauses."""

    def menu(self, item: str) -> str:
        """Use a menu bar command of the front app. Returns where it was, such as `File > Export as PDF…`."""

    def read_ocr(self) -> Screen:
        """Read visible text in the front window via Vision OCR, as clickable labels."""

    def wait_settle(self, max_ms: int) -> None:
        """Until the screen holds still, at most `max_ms` (100 to 4000)."""


def decode_screen(reply: dict[str, Any]) -> Screen:
    return Screen(
        snapshot=int(reply["snapshot"]),
        app=str(reply["app"]),
        bundle=str(reply["bundle"]),
        window=str(reply["window"]),
        labelled=bool(reply["labelled"]),
        controls=tuple(Control(int(c["id"]), str(c["kind"]), str(c["name"]), Box(*c["box"])) for c in reply["controls"]),
        texts=tuple(Text(str(t["text"]), Box(*t["box"])) for t in reply["texts"]),
    )


def decode_apps(reply: dict[str, Any]) -> Apps:
    def listed(key: str) -> tuple[App, ...]:
        return tuple(App(str(a["name"]), str(a["bundle"])) for a in reply[key])

    windows = tuple(str(w) for w in reply.get("windows") or ())
    tabs = tuple(BrowserTab(str(t.get("title") or ""), str(t["host"])) for t in reply.get("tabs") or () if t.get("host"))
    return Apps(str(reply["front"]), listed("running"), listed("installed"), windows, tabs)

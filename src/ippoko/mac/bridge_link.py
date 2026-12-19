"""`MacLink` over the control socket to Ippoko.app."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

from ippoko.bridge import NativeBridge, get_active_bridge
from ippoko.cancel import check_cancelled
from ippoko.mac.link import Apps, ClickKind, MacError, MacLinkError, Screen, decode_apps, decode_screen

T = TypeVar("T")

READ_TIMEOUT_S = 6.0  # an app that hides its labels may need seconds to show them, and so may reading a picture of the screen
ACT_TIMEOUT_S = 4.0
OPEN_TIMEOUT_S = 12.0  # macOS itself can take this long to start an app


class BridgeLink:
    def __init__(self, bridge: Callable[[], NativeBridge | None] = get_active_bridge) -> None:
        self._bridge = bridge

    def read_screen(self) -> Screen:
        return _decoded(decode_screen, self._ask("read_screen", READ_TIMEOUT_S))

    def click(self, snapshot: int, control: int, kind: ClickKind) -> None:
        self._ask("click", snapshot=snapshot, control=control, kind=kind.value)

    def scroll(self, direction: str) -> None:
        self._ask("scroll", direction=direction)

    def press_keys(self, combo: str) -> None:
        self._ask("press_keys", combo=combo)

    def type_text(self, text: str) -> None:
        self._ask("type_text", text=text)

    def apps(self) -> Apps:
        return _decoded(decode_apps, self._ask("apps"))

    def open_app(self, bundle: str) -> None:
        self._ask("open_app", OPEN_TIMEOUT_S, bundle=bundle)

    def quit_app(self, bundle: str) -> None:
        self._ask("quit_app", bundle=bundle)

    def open_url(self, url: str, *, reuse_only: bool = False) -> None:
        extra = {"reuse_only": True} if reuse_only else {}
        self._ask("open_url", OPEN_TIMEOUT_S, url=url, **extra)

    def media(self, action: str) -> None:
        self._ask("media", action=action)

    def menu(self, item: str) -> str:
        return _decoded(_matched, self._ask("menu", item=item))

    def read_ocr(self) -> Screen:
        return _decoded(decode_screen, self._ask("read_ocr", READ_TIMEOUT_S))

    def wait_settle(self, max_ms: int) -> None:
        self._ask("wait_settle", max_ms=max_ms)

    def _ask(self, op: str, timeout_s: float = ACT_TIMEOUT_S, **arguments: Any) -> dict[str, Any]:
        check_cancelled()  # a screen read or the app before this may have taken seconds
        bridge = self._bridge()
        reply = bridge.ask({"op": op, "within": timeout_s, **arguments}, timeout_s) if bridge is not None else None
        if reply is None:
            raise MacLinkError(MacError.NO_ANSWER, op)
        if error := str(reply.get("error") or ""):
            known = error in MacError
            raise MacLinkError(MacError(error) if known else MacError.FAILED, str(reply.get("detail") or "") if known else error)
        return reply


def _matched(reply: dict[str, Any]) -> str:
    return str(reply["matched"])


def _decoded(decode: Callable[[dict[str, Any]], T], reply: dict[str, Any]) -> T:
    try:
        return decode(reply)
    except (KeyError, TypeError, ValueError) as exc:
        raise MacLinkError(MacError.FAILED, f"unreadable answer ({type(exc).__name__})") from exc

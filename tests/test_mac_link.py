"""The messages between the brain and Ippoko.app, read from the file the Swift tests read too."""

from __future__ import annotations

import errno
import json
import queue
import socket
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from ippoko.bridge import NativeBridge
from ippoko.cancel import TurnCancelled, cancellable
from ippoko.mac.bridge_link import BridgeLink
from ippoko.mac.link import App, Box, ClickKind, Control, MacError, MacLinkError, Text, decode_apps, decode_screen

MESSAGES = json.loads((Path(__file__).parent / "fixtures" / "mac_link.json").read_text(encoding="utf-8"))
REPLIES = {reply["id"]: reply for reply in MESSAGES["replies"]}


def test_a_screen_reply_becomes_a_screen() -> None:
    screen = decode_screen(REPLIES["a1"])
    assert (screen.snapshot, screen.app, screen.bundle, screen.window, screen.labelled) == (
        7, "Discord", "com.hnc.Discord", "general | Discord", True,
    )
    assert screen.controls == (
        Control(0, "button", "Mute", Box(2100.5, 690, 32, 32)),
        Control(1, "button", "", Box(2140, 690, 32, 32)),
    )
    assert screen.texts == (Text("Voice connected", Box(2060, 660, 110, 16)),)


def test_an_apps_reply_lists_running_and_installed_apps() -> None:
    apps = decode_apps(REPLIES["a6"])
    assert apps.front == "Discord"
    assert apps.running == (App("Discord", "com.hnc.Discord"),)
    assert App("Notes", "com.apple.Notes") in apps.installed


def test_every_error_the_app_sends_is_known() -> None:
    assert {MacError(reply["error"]) for reply in MESSAGES["replies"] if reply["error"]} == {MacError.CHANGED, MacError.STILL_OPEN}


# --- The brain's side of the wire -----------------------------------------------------------------


class FakeApp:
    """Ippoko.app's end of both sockets: keeps each request and lets the test answer it."""

    def __init__(self) -> None:
        folder = Path(tempfile.mkdtemp(prefix="ml", dir="/tmp"))  # AF_UNIX paths must be < 104 bytes
        servers = []
        for name in ("a.sock", "c.sock"):
            server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            server.bind(str(folder / name))
            server.listen(1)
            servers.append(server)
        self.bridge = NativeBridge(str(folder / "a.sock"), str(folder / "c.sock"))
        self.bridge.connect()
        self._audio, self._ctrl = (server.accept()[0] for server in servers)
        for server in servers:
            server.close()
        self.bridge.reconnect_timeout_sec = 0.1
        self.requests: queue.Queue[dict] = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        with self._ctrl.makefile() as lines:
            for line in lines:
                self.requests.put(json.loads(line))

    def send(self, message: dict) -> None:
        self._ctrl.sendall(json.dumps(message).encode() + b"\n")

    def answers(self, *replies: dict) -> None:
        """Answer the next request with each of these; a reply without an id gets the request's."""

        def run() -> None:
            request = self.requests.get(timeout=3)
            for reply in replies:
                self.send({"type": "mac_reply", "id": request["id"], "error": "", "detail": "", **reply})

        threading.Thread(target=run, daemon=True).start()

    def quit(self) -> None:
        for sock in (self._ctrl, self._audio):
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError as e:
                if e.errno != errno.ENOTCONN:  # Ippoko closed its end first
                    raise
            sock.close()


@pytest.fixture()
def app() -> Iterator[FakeApp]:
    made = FakeApp()
    yield made
    made.bridge.close()


def _error(call: Callable[[], object]) -> MacError:
    with pytest.raises(MacLinkError) as failed:
        call()
    return failed.value.error


def test_every_request_goes_out_as_the_file_says(app: FakeApp) -> None:
    link = BridgeLink(lambda: app.bridge)
    calls: list[Callable[[], object]] = [
        link.read_screen,
        lambda: link.click(7, 1, ClickKind.DOUBLE),
        lambda: link.scroll("down"),
        lambda: link.press_keys("cmd+shift+t"),
        lambda: link.type_text("see you tomorrow"),
        link.apps,
        lambda: link.open_app("com.apple.Notes"),
        lambda: link.quit_app("com.spotify.client"),
        lambda: link.open_url("https://www.youtube.com"),
        lambda: link.media("next"),
        lambda: link.menu("Export as PDF"),
        link.read_ocr,
        lambda: link.wait_settle(800),
    ]
    for call, wanted in zip(calls, MESSAGES["requests"], strict=True):
        sent: list[dict] = []

        def answer(sent: list[dict] = sent) -> None:
            sent.append(app.requests.get(timeout=3))
            app.send({"type": "mac_reply", "id": sent[0]["id"], "error": "failed", "detail": ""})

        threading.Thread(target=answer, daemon=True).start()
        assert _error(call) is MacError.FAILED
        assert {**sent[0], "id": wanted["id"]} == wanted


def test_the_answer_to_this_request_is_the_one_that_counts(app: FakeApp) -> None:
    app.answers({"id": "another", "error": "failed"}, {k: v for k, v in REPLIES["a6"].items() if k != "id"})
    assert BridgeLink(lambda: app.bridge).apps().front == "Discord"


def test_the_app_says_which_command_it_took_and_reads_ocr_screen(app: FakeApp) -> None:
    link = BridgeLink(lambda: app.bridge)
    app.answers({k: v for k, v in REPLIES["b2"].items() if k != "id"})
    assert link.menu("export as pdf") == REPLIES["b2"]["matched"]
    app.answers({k: v for k, v in REPLIES["b3"].items() if k != "id"})
    ocr = link.read_ocr()
    assert ocr.snapshot == 8 and ocr.app == "Surfshark"
    assert ocr.controls == (Control(0, "label", "Disconnect", Box(120, 420, 96, 22)),)


def test_nothing_goes_out_once_the_turn_is_cancelled(app: FakeApp) -> None:
    """Cancelled while the screen was being read: the click after it must not happen."""
    link, cancelled = BridgeLink(lambda: app.bridge), threading.Event()
    with cancellable(cancelled):
        app.answers({k: v for k, v in REPLIES["a6"].items() if k != "id"})
        link.apps()
        cancelled.set()
        with pytest.raises(TurnCancelled):
            link.click(7, 1, ClickKind.CLICK)
    with pytest.raises(queue.Empty):
        app.requests.get(timeout=0.2)


@pytest.mark.parametrize(
    ("reply", "error"),
    [({"error": "covered"}, MacError.COVERED), ({"error": "gremlins"}, MacError.FAILED), ({"front": "Mail"}, MacError.FAILED)],
    ids=["a known error", "an error from a newer app", "half an answer"],
)
def test_an_answer_that_says_no_is_an_error(app: FakeApp, reply: dict, error: MacError) -> None:
    app.answers(reply)
    assert _error(BridgeLink(lambda: app.bridge).apps) is error


def test_an_app_that_is_late_gone_or_quits_meanwhile_gives_no_answer(app: FakeApp, monkeypatch: pytest.MonkeyPatch) -> None:
    link = BridgeLink(lambda: app.bridge)
    assert _error(BridgeLink(lambda: None).apps) is MacError.NO_ANSWER
    monkeypatch.setattr("ippoko.mac.bridge_link.READ_TIMEOUT_S", 0.05)
    assert _error(link.read_screen) is MacError.NO_ANSWER

    app.requests.get(timeout=3)
    threading.Thread(target=lambda: (app.requests.get(timeout=3), app.quit()), daemon=True).start()
    began = time.monotonic()
    assert _error(link.apps) is MacError.NO_ANSWER
    assert time.monotonic() - began < 2, "it did not wait out the whole timeout"
    assert _error(link.apps) is MacError.NO_ANSWER

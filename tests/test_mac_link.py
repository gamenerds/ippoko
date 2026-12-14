"""The messages between the brain and Ippoko.app, read from the file the Swift tests read too."""

from __future__ import annotations

import json
from pathlib import Path

from ippoko.mac.link import App, Box, Control, MacError, Text, decode_apps, decode_screen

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

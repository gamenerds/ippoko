"""Orders about this Mac, from what the user said to what Ippoko.app was told to do and what the chat model heard about it."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import ippoko.computer_use as cu
import ippoko.local_hub as hub_mod
import ippoko.mac.control as control_mod
import ippoko.music as music
import ippoko.wake_schedule as wake_schedule
from helpers import INSTALLED, FakeLink, frame, make_screen, say_turn
from ippoko.cancel import TurnCancelled
from ippoko.computer_use import NotDone
from ippoko.config import IppokoConfig
from ippoko.daemon import IppokoDaemon
from ippoko.local_hub import LocalVoiceHub
from ippoko.local_llm import HUB_SLOT
from ippoko.mac import guard
from ippoko.mac.actions import ACTIONS, ACTIONS_PROMPT
from ippoko.mac.apps import match_app
from ippoko.mac.danger_prompt import DANGER_PROMPT
from ippoko.mac.gesture import read_gesture
from ippoko.mac.link import App, Box, MacError, MacLinkError, Text
from ippoko.mac.pick import COPY_CACHE, NUMBER_CACHE
from ippoko.mac.screen_list import list_controls
from ippoko.mac.tools import GATE_PROMPT, ORDER_COMPLETE_PROMPT, TOOLS_CACHE, parse_calls
from ippoko.memory import MemoryStore
from ippoko.registry import ThreadRegistry
from ippoko.t3_client import T3CodeClient, T3Reply
from ippoko.wake import FRAME_SAMPLES

NOW = datetime(2026, 12, 1, 14, 15)
NOT_DONE = "The rest of the order was not done"


class Brain:
    """The tools model with its answers laid down, and a chat model that keeps what it was told."""

    def __init__(self, *calls: tuple[str, str], button: str = "", action: str = "", **answers: str) -> None:
        self.calls, self.button, self.action = calls, button, action
        self.answers = {"gate": "do", "danger": "safe", "wants": "yes", "keys": "safe", "reply": "yes"} | answers
        self.plan = "{}"
        self.asked: list[str] = []
        self.ordered = ""  # what the tool picker was told
        self.heard: list[str] = []  # what the order-or-talk gate was told
        self.told: list[str] = []
        self.looked_for: set[str] = set()

    def classify_setting(self, system: str, _text: str, **_kw: object) -> str:
        question = {GATE_PROMPT: "gate", ORDER_COMPLETE_PROMPT: "complete", DANGER_PROMPT: "danger", guard.ORDER_PROMPT: "wants",
                    guard.KEYS_PROMPT: "keys", guard.REPLY_PROMPT: "reply"}.get(system, "other")
        self.asked.append(question)
        if question == "gate":
            self.heard.append(_text)
        return self.answers.get(question, "none")

    def chat(self, messages: list[dict], *, cache_key: str = "", slot: int | None = None, tools: list[dict] | None = None, **_kw) -> str:
        if cache_key == TOOLS_CACHE:
            self.asked.append("tools")
            self.ordered = messages[-1]["content"]
            blocks = []
            for call in self.calls:
                tool, value, *extra = call
                args = {"action": value, "on": extra[0] if extra else "player"} if tool == "media" else {"it": value}
                blocks.append(f'<tool_call>\n{json.dumps({"name": tool, "arguments": args})}\n</tool_call>')
            return "\n".join(blocks)
        if cache_key == ACTIONS_PROMPT:
            return str(list(ACTIONS).index(self.action) + 1) if self.action else "0"
        if cache_key in (NUMBER_CACHE, COPY_CACHE):
            self.looked_for.add(messages[-1]["content"])
            controls = messages[0]["content"].rsplit("Controls:\n", 1)[1].splitlines()
            found = next((line for line in controls if f"'{self.button}'" in line), "none") if self.button else "none"
            return found.split(".")[0].replace("none", "0") if cache_key == NUMBER_CACHE else found
        assert slot == HUB_SLOT
        self.told.append(messages[-1]["content"])
        return '{"speak":"There you go.","listen_mode":"conversation"}'

    def plan_actions(self, _system: str, _user: str) -> str:
        self.asked.append("planner")
        return self.plan


@pytest.fixture()
def pointed(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """What the pointer model was told to do, on a Mac with room for it."""
    sent: list[str] = []
    monkeypatch.setattr(cu, "unavailable_reason", lambda _cfg: "")
    monkeypatch.setattr(cu, "run", lambda instruction, _cfg: sent.append(instruction) or f'Did "{instruction}" on the screen.')
    return sent


@pytest.fixture()
def start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[[Brain, FakeLink], SimpleNamespace]:
    """`start(brain, link)` gives a conversation: `say(text)` is one turn, `clock.now` the time it happens."""
    monkeypatch.setattr(cu, "unavailable_reason", lambda _cfg: "too small")
    monkeypatch.setattr(control_mod, "control_player", lambda _action: None)
    monkeypatch.setattr(hub_mod, "in_wake_window", lambda *_a: False)

    def begin(brain: Brain, link: FakeLink, *, enabled: bool = True) -> SimpleNamespace:
        cfg = IppokoConfig(root_dir=tmp_path)
        cfg.computer_use.enabled = enabled
        hub = LocalVoiceHub(cfg, MemoryStore(cfg), ThreadRegistry(cfg), brain, link)
        clock = SimpleNamespace(now=0.0)
        hub.mac._clock, hub.mac._pause = lambda: clock.now, lambda s: setattr(clock, "now", clock.now + s)

        def say(text: str, **kw: object) -> T3Reply:
            return hub.send(text, now=NOW, **kw)

        return SimpleNamespace(say=say, hub=hub, clock=clock, brain=brain, link=link)

    return begin


# --- One order ------------------------------------------------------------------------------------


def test_a_click_is_done_on_screen_without_a_word(start) -> None:
    talk = start(Brain(("mouse", 'Click the "Reply" button'), button="Reply"), FakeLink())
    reply = talk.say("click reply")
    assert reply.reply == "" and reply.silent
    assert talk.link.did == [("click", "Reply", "click")]
    assert talk.brain.told == [] and talk.hub._history == [], "the chat model neither writes a reply nor hears of it"
    assert "planner" not in talk.brain.asked


def test_just_talk_changes_nothing_and_goes_to_the_planner(start) -> None:
    talk = start(Brain(("quit_app", "Mail"), gate="chat"), FakeLink())
    talk.say("my email app is so slow")
    assert talk.link.did == [] and talk.brain.asked == ["gate", "planner"]


def test_turned_off_nothing_is_asked_about_the_mac(start) -> None:
    talk = start(Brain(("quit_app", "Mail")), FakeLink(), enabled=False)
    talk.say("quit mail")
    assert talk.link.did == [] and talk.brain.asked == ["planner"]


def test_a_reminder_goes_to_the_planner_and_the_rest_of_the_order_is_done_here(start) -> None:
    brain = Brain(("change_records", "remember that Ana likes tea"), ("open_app", "notes"), other="save")
    brain.plan = '{"file_updates":[{"file":"memory","action":"add","text":"Ana likes tea"}]}'
    talk = start(brain, FakeLink())
    talk.say("remember that ana likes tea and open notes")
    assert talk.link.did == [("open_app", "test.Notes")]
    assert "Ana likes tea" in talk.hub.config.memory_path.read_text(encoding="utf-8")
    assert "Opened Notes." in brain.told[0] and "Saved:" in brain.told[0]


@pytest.mark.parametrize(
    ("call", "did", "line"),
    [
        (("open_app", "calendar"), ("open_app", "test.Calendar"), "Opened Calendar."),
        (("quit_app", "spotify"), ("quit_app", "test.Spotify"), "Quit Spotify."),
        (("open_url", "https://www.reddit.com/r/mac"), ("open_url", "https://www.reddit.com/r/mac"), "Opened reddit.com in the browser."),
        (("type_text", "see you\ntomorrow\n"), ("type_text", "see you tomorrow"), "Typed"),
        (("media", "pause"), ("media", "play"), "Pressed the play and pause media key."),
        (("media", "next"), ("media", "next"), "Pressed the next media key."),
        (("menu", "Export as PDF"), ("menu", "Export as PDF"), 'Used "File > Export as PDF" in Mail.'),
        (("mouse", "Scroll down"), ("scroll", "down"), "Scrolled down."),
        (("mouse", "Scroll up to the top of the page"), ("scroll", "top"), "Scrolled to the top."),
    ],
)
def test_each_tool_does_its_one_thing(start, call: tuple[str, str], did: tuple[str, str], line: str) -> None:
    talk = start(Brain(call), FakeLink())
    report = talk.hub.mac.handle(f"do that, {call[1]}", "")
    assert talk.link.did == [did] and line in report.lines[0] and report.silent


@pytest.mark.parametrize(
    ("call", "line"),
    [
        (("open_app", "photoshop"), 'No app called "photoshop" was found on this Mac'),
        (("quit_app", "notes"), "Notes isn't open, so there was nothing to quit."),
        (("open_url", "file:///etc/passwd"), "That isn't a web address"),
        (("open_url", "file://server/share"), "That isn't a web address"),
        (("open_url", "https:"), "That isn't a web address"),
        (("media", "shuffle"), "nothing changed"),
        (("set_volume", "purple"), "the volume stayed as it was"),
        (("mouse", "Click Save and then scroll down"), "Couldn't tell which one thing"),
    ],
)
def test_what_cannot_be_done_is_said_and_not_tried(start, call: tuple[str, str], line: str) -> None:
    talk = start(Brain(call), FakeLink())
    talk.say("do that")
    assert talk.link.did == [] and line in talk.brain.told[0]


@pytest.mark.parametrize(
    "calls",
    [
        (),
        (("press_keys", "cmd+z"),),
        (("mouse", 'Click the "Reopen" button'),),
        (("mouse", 'Scroll down until "Reviews" is visible'),),
        (("set_volume", "max"),),
        (("media", "previous"),),
    ],
    ids=["no tool", "the wrong keys", "a button that isn't there", "a target they never said", "the wrong volume", "the wrong media key"],
)
def test_an_everyday_action_is_picked_from_the_list_when_the_tool_step_is_unsure(start, calls: tuple) -> None:
    talk = start(Brain(*calls, action="reopen the tab that was closed"), FakeLink())
    talk.say("bring back the tab i closed by accident")
    assert talk.link.did == [("press_keys", "cmd+shift+t")] and "keys" not in talk.brain.asked, "a known harmless shortcut needs no check"


def test_a_scroll_to_something_they_named_is_left_to_the_pointer(start, pointed: list[str]) -> None:
    talk = start(Brain(("mouse", 'Scroll down until "Comments" is visible'), action="scroll down"), FakeLink())
    talk.say("scroll down to the comments")
    assert pointed == ['Scroll down until "Comments" is visible'] and talk.link.did == []


def test_the_exact_volume_they_named_is_kept(start, monkeypatch: pytest.MonkeyPatch) -> None:
    made: list[str] = []
    monkeypatch.setattr(hub_mod, "adjust_macos_volume", lambda volume: made.append(volume) or (50, 30))
    start(Brain(("set_volume", "30"), action="make the sound quieter"), FakeLink()).say("turn it down to thirty")
    assert made == ["30"]


@pytest.mark.parametrize("calls", [(("press_keys", "cmd+q"),), (("press_keys", "cmd+k"), ("open_app", "notes"))], ids=["alone", "in parts"])
def test_a_shortcut_the_model_only_guessed_is_not_pressed(start, calls: tuple) -> None:
    talk = start(Brain(*calls), FakeLink())
    talk.say("restart the mac")
    assert talk.link.did == [], "cmd+q would have quit the app in front"


@pytest.mark.parametrize(
    ("said", "calls", "typed"),
    [
        ("type copy that, see you soon", (("press_keys", "cmd+c"),), "copy that, see you soon"),
        ("Type: remember the milk.", (("change_records", "remember the milk"),), "remember the milk."),
        ("type ok send it tomorrow", (("type_text", "ok"), ("press_keys", "cmd+i")), "ok send it tomorrow"),
        ("type my mail is sam at example dot com", (("type_text", "my mail is sam@example.com"),), "my mail is sam@example.com"),
        ("write down please close the window", (("press_keys", "cmd+w"),), "please close the window"),
    ],
)
def test_dictated_words_are_typed_and_not_obeyed(start, said: str, calls: tuple, typed: str) -> None:
    talk = start(Brain(*calls, action="copy"), FakeLink())
    talk.say(said)
    assert talk.link.did == [("type_text", typed)]


def test_typing_somewhere_else_goes_there_first(start) -> None:
    talk = start(Brain(("open_app", "notes"), ("type_text", "hello")), FakeLink())
    talk.say("type hello in notes")
    assert talk.link.did == [("open_app", "test.Notes"), ("type_text", "hello")]


def test_write_a_review_is_a_button(start) -> None:
    talk = start(Brain(("mouse", 'Click the "Write a review" button'), button="Write a review"), FakeLink(make_screen("Write a review")))
    talk.say("write a review")
    assert talk.link.did == [("click", "Write a review", "click")]
    talk = start(Brain(("mouse", 'Click the "Write a review" button'), action="copy"), FakeLink())
    talk.say("write a review")
    assert talk.link.did == [], "no such button here, and nothing else may stand in for it"


def test_a_step_they_named_is_not_lost_with_a_guessed_one(start) -> None:
    talk = start(Brain(("open_app", "notes"), ("press_keys", "cmd+w"), action="close this tab or window"), FakeLink())
    talk.say("open notes close the tab")
    assert talk.link.did == [("open_app", "test.Notes"), ("press_keys", "cmd+w")]


def test_write_in_a_field_goes_to_the_field(start) -> None:
    talk = start(Brain(("mouse", "Click the subject field"), button="Subject"), FakeLink(make_screen("Subject", "Send")))
    talk.say("write in the subject")
    assert talk.link.did == [("click", "Subject", "click")]


def test_they_said_click_so_no_shortcut_stands_in_for_the_button(start) -> None:
    talk = start(Brain(("mouse", 'Click the "Save" button'), action="save the file"), FakeLink())
    talk.say("click the save button")
    assert talk.link.did == [] and "Nothing on the screen in Mail fits that" in talk.brain.told[0]


@pytest.mark.parametrize("calls", [(), (("start_build", "a landing page"),)], ids=["no tool", "a build"])
def test_write_me_something_is_not_dictation(start, calls: tuple) -> None:
    talk = start(Brain(*calls), FakeLink())
    talk.say("write a landing page for my game")
    assert talk.link.did == [] and "planner" in talk.brain.asked


def test_an_app_they_did_not_name_is_quit_only_after_a_yes(start) -> None:
    talk = start(Brain(("quit_app", "spotify")), FakeLink())
    assert talk.say("shut the music player").reply == "Quit Spotify?" and talk.link.did == []
    talk.say("yes")
    assert talk.link.did == [("quit_app", "test.Spotify")]


@pytest.mark.parametrize(("said", "asks"), [("get rid of this", True), ("quit this app", False)])
def test_quitting_the_app_in_front_is_asked_unless_they_said_quit(start, said: str, asks: bool) -> None:
    talk = start(Brain(action="quit the whole app"), FakeLink())
    assert (talk.say(said).reply == "Quit Mail?") is asks and talk.link.did == ([] if asks else [("press_keys", "cmd+q")])


@pytest.mark.parametrize("said", ["return to the inbox", "pick the second option", "free up some space", "press the send button"])
def test_everyday_words_do_not_name_keys(start, said: str) -> None:
    talk = start(Brain(("press_keys", "cmd+shift+d")), FakeLink())
    talk.say(said)
    assert talk.link.did == []


@pytest.mark.parametrize("held_back", ["a question", "a failure"])
def test_notes_and_builds_wait_for_the_step_before_them(start, held_back: str) -> None:
    first = ("press_keys", "cmd+delete") if held_back == "a question" else ("open_app", "photoshop")
    talk = start(Brain(first, ("message_build", "ship it")), FakeLink())
    reply = talk.say("press command delete and tell the logo build to ship it")
    assert "planner" not in talk.brain.asked and talk.link.did == []
    if held_back == "a question":
        assert reply.reply == "Press command delete in Mail?"
        talk.say("yes")
    assert NOT_DONE in talk.brain.told[-1] and "ship it" in talk.brain.told[-1]


def test_steps_that_a_single_order_does_not_have_are_a_guess(start) -> None:
    """The model copied the calls of the example in its own instructions."""
    talk = start(Brain(("press_keys", "cmd+w"), ("open_app", "notes"), action="press return, send the message"), FakeLink())
    assert talk.say("okay send").reply == "Press return in Mail?" and talk.link.did == []


@pytest.mark.parametrize("calls", [(("set_volume", "0"),), ()], ids=["the sound", "no tool"])
def test_what_ippoko_cannot_do_is_not_turned_into_something_else(start, calls: tuple) -> None:
    beyond = "turn Wi-Fi, Bluetooth, notifications or do not disturb on or off"
    talk = start(Brain(*calls, action=beyond), FakeLink())
    talk.say("turn off the wifi")
    assert talk.link.did == [] and "no action fit it and nothing was done" in talk.brain.told[0]


@pytest.mark.parametrize(("keys", "pressed"), [("command k", "cmd+k"), ("cmd shift 4", "cmd+shift+4"), ("down arrow", "down"), ("esc", "escape")])
def test_keys_they_name_are_pressed_as_said(start, keys: str, pressed: str) -> None:
    talk = start(Brain(("press_keys", keys), action="find a word on the page"), FakeLink())
    talk.say(f"press {keys}")
    assert talk.link.did == [("press_keys", pressed)]


@pytest.mark.parametrize(
    ("action", "question"),
    [
        ("press return, send the message", "Press return in Mail?"),
        ("delete what is selected, put it in the trash", "Press command delete in Mail?"),
    ],
)
def test_an_everyday_action_that_sends_or_deletes_waits_for_a_yes(start, action: str, question: str) -> None:
    talk = start(Brain(action=action), FakeLink())
    assert talk.say("send it off").reply == question and talk.link.did == []


def test_many_apps_are_quit_only_when_they_named_them(start) -> None:
    apps = ("Mail", "Spotify", "Notes", "Calendar")
    talk = start(Brain(*(("quit_app", app) for app in apps)), FakeLink(running=apps))
    talk.say("close everything")
    assert talk.link.did == [] and "that would quit 4 apps" in talk.brain.told[0]
    talk.say("close mail, spotify, notes and calendar")
    assert talk.link.did == [("quit_app", f"test.{app}") for app in apps]


def test_an_order_for_something_else_is_not_turned_into_an_everyday_action(start) -> None:
    talk = start(Brain(("quit_app", "spotify"), action="close this tab or window"), FakeLink())
    talk.say("close spotify")
    assert talk.link.did == [("quit_app", "test.Spotify")]


@pytest.mark.parametrize(("said", "spec"), [("half", "*0.5"), ("0.5", "*0.5"), ("double", "*2"), ("mute", "0"), ("up", "up")])
def test_a_volume_said_in_words_is_understood(start, monkeypatch: pytest.MonkeyPatch, said: str, spec: str) -> None:
    made: list[str] = []
    monkeypatch.setattr(hub_mod, "adjust_macos_volume", lambda volume: made.append(volume) or (50, 25))
    start(Brain(("set_volume", said)), FakeLink()).say("change the volume")
    assert made == [spec]


def test_a_running_player_is_told_directly(start, monkeypatch: pytest.MonkeyPatch) -> None:
    told: list[str] = []
    monkeypatch.setattr(control_mod, "control_player", lambda action: told.append(action) or ("Spotify", True))
    talk = start(Brain(("media", "pause")), FakeLink())
    report = talk.hub.mac.handle("pause the music", "")
    assert told == ["pause"] and talk.link.did == [] and report.lines == ("Told Spotify: pause.",) and report.silent


def test_a_spoken_volume_change_is_made_once_and_replaces_the_saved_wake_volume(start, monkeypatch: pytest.MonkeyPatch) -> None:
    made: list[str] = []
    monkeypatch.setattr(hub_mod, "adjust_macos_volume", lambda spec: made.append(spec) or (50, 30))
    brain = Brain(("set_volume", "30"), ("change_records", "remember I like it quiet"))
    brain.plan = '{"volume":"30"}'
    talk = start(brain, FakeLink())
    cleared: list[bool] = []
    talk.hub.memory.clear_saved_wake_volume = lambda: cleared.append(True)
    reply = talk.say("set it to thirty and remember i like it quiet")
    assert made == ["30"] and cleared == [True]
    assert reply.volume == "30" and reply.volume_applied, "the daemon must not change it again"


@pytest.mark.parametrize(("hour", "planned"), [(17, False), (8, True)], ids=["in the evening", "while the alarm rings"])
def test_the_planner_hears_an_order_done_on_screen_only_while_the_alarm_rings(
    start, monkeypatch: pytest.MonkeyPatch, hour: int, planned: bool
) -> None:
    monkeypatch.setattr(hub_mod, "in_wake_window", wake_schedule.in_wake_window)
    talk = start(Brain(("mouse", 'Click the "Reply" button'), button="Reply"), FakeLink())
    assert talk.hub.memory.load_state().awake_confirmed_date is None, "they never said they were up today"
    assert talk.hub.send("click reply", now=NOW.replace(hour=hour)).silent
    assert ("planner" in talk.brain.asked) is planned


def test_saying_youre_up_in_an_order_still_ends_the_alarm(start, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hub_mod, "in_wake_window", lambda *_a: True)
    brain = Brain(("media", "play"))
    brain.plan = '{"awake_confirmed":true}'
    brain.judge_awake = lambda _text: True
    assert start(brain, FakeLink()).say("i'm up, play some music").awake_confirmed is True


# --- Buttons --------------------------------------------------------------------------------------


def test_nothing_is_clicked_when_nothing_on_the_screen_fits(start) -> None:
    talk = start(Brain(("mouse", 'Click the "Archive" button')), FakeLink())
    talk.say("archive it")
    assert talk.link.did == [] and "Nothing on the screen in Mail fits that" in talk.brain.told[0]


@pytest.mark.parametrize(("room", "pointed"), [("", True), ("too small", False)], ids=["the pointer model runs here", "too small for it"])
def test_an_icon_with_no_name_in_an_app_that_names_its_buttons_is_left_to_the_pointer_model(
    start, monkeypatch: pytest.MonkeyPatch, room: str, pointed: bool
) -> None:
    sent: list[str] = []
    talk = start(Brain(("mouse", "Click the x on the Gmail tab"), wants="no"), FakeLink(make_screen("Reply", app="Google Chrome")))
    monkeypatch.setattr(cu, "unavailable_reason", lambda _cfg: room)
    monkeypatch.setattr(cu, "run", lambda instruction, _cfg: sent.append(instruction) or f'Did "{instruction}" on the screen.')
    reply = talk.say("click the x on the gmail tab")
    assert talk.link.did == [] and sent == (["Click the x on the Gmail tab"] if pointed else [])
    assert reply.silent is pointed
    if not pointed:
        assert "Nothing on the screen in Google Chrome fits that, so nothing was clicked." in talk.brain.told[0]


def test_a_dangerous_button_they_asked_for_waits_for_a_yes(start) -> None:
    talk = start(Brain(("mouse", 'Click the "Delete" button'), button="Delete"), FakeLink())
    question = talk.say("delete this email")
    assert question.reply == 'Press "Delete"?' and question.listen_control.listen_mode == "confirm"
    assert talk.link.did == [] and talk.brain.told == [], "the question is said word for word, not written by the chat model"
    talk.brain.asked.clear()
    reply = talk.say("yeah do it")
    assert reply.reply == "" and reply.silent and talk.brain.told == [], "the click is the answer"
    assert talk.link.did == [("click", "Delete", "click")]
    assert talk.brain.asked == ["reply"], "the answer is not an order of its own"
    assert any("Press \\\"Delete\\\"?" in m["content"] for m in talk.hub._history), "the chat model knows what was asked"


def test_after_a_yes_done_on_screen_a_short_order_still_looks_at_the_screen(start) -> None:
    talk = start(Brain(("mouse", 'Click the "Delete" button'), button="Delete"), FakeLink())
    talk.say("delete this email")
    talk.say("yeah do it")
    talk.brain.calls, talk.brain.button = (), "Reply"
    reply = talk.say("answer this one")
    assert talk.link.did == [("click", "Delete", "click"), ("click", "Reply", "click")], "the question was answered, not still open"
    assert reply.silent and talk.brain.told == []


def test_the_model_can_call_a_button_dangerous_that_no_list_names(start) -> None:
    link = FakeLink(make_screen("Yes, go"))
    talk = start(Brain(("mouse", 'Click the "Yes, go" button'), button="Yes, go", danger="danger"), link)
    assert talk.say("click yes go").reply == 'Press "Yes, go"?' and link.did == []


def test_a_dangerous_button_they_did_not_ask_for_is_held_back(start) -> None:
    talk = start(Brain(("mouse", "Click the second one"), button="Delete", wants="no"), FakeLink())
    talk.say("favorite the second one")
    assert talk.link.did == []
    assert 'the closest match in Mail was the "Delete" button' in talk.brain.told[0]
    talk.say("yes")
    assert "reply" not in talk.brain.asked, "nothing was asked, so a yes answers nothing"


def test_a_right_click_only_opens_a_menu_so_it_never_asks(start) -> None:
    talk = start(Brain(("mouse", 'Right-click the "Delete" button'), button="Delete"), FakeLink())
    talk.say("right click delete")
    assert talk.link.did == [("click", "Delete", "right")]


def test_an_order_no_tool_fits_presses_the_button_that_does_it(start) -> None:
    talk = start(Brain(button="Reply"), FakeLink())
    talk.say("answer this one")
    assert talk.link.did == [("click", "Reply", "click")] and "planner" not in talk.brain.asked
    talk.brain.button = "Delete"
    assert talk.say("get rid of this one").reply == 'Press "Delete"?'


@pytest.mark.parametrize(
    "link", [FakeLink(), FakeLink(make_screen("", app="Figma")), FakeLink(read_screen=MacError.NO_PERMISSION)],
    ids=["no button fits", "no names to pick from", "the screen can't be read"],
)
def test_an_order_nothing_fits_goes_to_the_planner(start, link: FakeLink) -> None:
    talk = start(Brain(), link)
    talk.say("i finished the resume, check it off")
    assert link.did == [] and talk.brain.asked == ["gate", "tools", "planner"] and "screen" not in talk.brain.told[0]
    assert "nothing was done" in talk.brain.told[0], "or the chat model would say it did it"


def test_the_chat_model_is_not_told_nothing_was_done_when_the_planner_did_it(start) -> None:
    talk = start(Brain(other="save"), FakeLink())
    talk.brain.plan = '{"file_updates":[{"file":"memory","action":"add","text":"Ana likes tea"}]}'
    talk.say("remember that ana likes tea")
    assert "Saved:" in talk.brain.told[0] and "nothing was done" not in talk.brain.told[0]


@pytest.mark.parametrize(
    ("before", "said", "calls", "words"),
    [
        ("", "answer ana", [("mouse", 'Click the "Reply" button')], ("answer ana",)),
        ("Want me to press Reply?", "yeah do it", [("mouse", 'Click the "Reply" button')], ('Click the "Reply" button',)),
        ("What next?", "go and answer ana", [("mouse", 'Click the "Reply" button')], ("go and answer ana",)),
        ("", "answer ana and turn it up", [("mouse", 'Click the "Reply" button'), ("media", "play")],
         ("answer ana and turn it up", 'Click the "Reply" button')),
    ],
    ids=["an order of its own", "a yes to an offer", "its own order after a question", "one part of two"],
)
def test_the_button_is_looked_for_by_the_words_that_say_most(start, before: str, said: str, calls: list, words: tuple[str, ...]) -> None:
    talk = start(Brain(*calls, button="Reply"), FakeLink())
    if before:
        talk.hub._history = [{"role": "user", "content": "hm"}, {"role": "assistant", "content": json.dumps({"speak": before})}]
    talk.say(said)
    assert talk.brain.looked_for == {f"They say: {each}" for each in words}


def test_the_tool_picker_hears_which_control_fits_and_may_choose_it(start) -> None:
    talk = start(Brain(("mouse", "Click that"), button="Reply"), FakeLink())
    talk.say("answer this one")
    assert talk.brain.ordered.startswith("answer this one\n\n[The closest match on the screen is button 'Reply'.")
    assert talk.link.did == [("click", "Reply", "click")]
    talk.brain.button = ""
    talk.say("close this tab")
    assert talk.brain.ordered == 'Recent Mac actions:\n- (just now) User: "answer this one" -> Clicked the "Reply" button in Mail.\n\nclose this tab'


def test_a_button_that_fits_gives_way_to_what_they_meant_instead(start) -> None:
    talk = start(Brain(("quit_app", "spotify"), button="Reply"), FakeLink())
    talk.say("close spotify")
    assert talk.link.did == [("quit_app", "test.Spotify")]
    talk.brain.calls = (("mouse", "Scroll down"),)
    talk.say("scroll down")
    assert talk.link.did[1:] == [("scroll", "down")]


def test_an_unreadable_tool_call_does_not_lose_the_button(start) -> None:
    talk = start(Brain(("fly", "to the moon"), button="Reply"), FakeLink())
    talk.say("answer this one")
    assert talk.link.did == [("click", "Reply", "click")]


# --- What was just done ----------------------------------------------------------------------------

JUST_DONE = 'Recent Mac actions:\n- (just now) User: "click reply" -> Clicked the "Reply" button in Mail.'


def test_what_was_just_done_on_the_mac_explains_a_follow_up(start) -> None:
    talk = start(Brain(("mouse", 'Click the "Reply" button'), button="Reply"), FakeLink(make_screen("Reply", "Forward")))
    talk.say("click reply")
    talk.brain.calls, talk.brain.button = (("mouse", "Click the other one"),), "Forward"
    assert talk.say("the other one").silent
    assert talk.brain.heard[-1] == f"{JUST_DONE}\nUser: the other one"
    assert talk.brain.ordered.startswith(f"{JUST_DONE}\n\nthe other one")
    assert f"{JUST_DONE}\nThey say: the other one" in talk.brain.looked_for
    assert talk.link.did == [("click", "Reply", "click"), ("click", "Forward", "click")]


def test_a_click_by_gesture_also_hears_what_was_just_done(start) -> None:
    talk = start(Brain(("mouse", 'Click the "Reply" button'), button="Reply"), FakeLink(make_screen("Reply", "Forward")))
    talk.say("click reply")
    talk.brain.calls = (("mouse", 'Click the "Forward" button'), ("type_text", "hi"))
    talk.brain.button = "Forward"
    talk.say("forward it and type hi")
    assert f'{JUST_DONE}\nThey say: Click the "Forward" button' in talk.brain.looked_for


def test_recent_mac_actions_show_their_age_and_clear_on_reset(start) -> None:
    talk = start(Brain(("mouse", 'Click the "Reply" button'), button="Reply"), FakeLink())
    talk.say("click reply")
    talk.clock.now += 185
    talk.say("the other one")
    assert '(3m ago) User: "click reply"' in talk.brain.heard[-1]
    talk.hub.reset()
    talk.brain.looked_for.clear()
    talk.say("the other one")
    assert talk.brain.heard[-1] == "User: the other one" and "Recent" not in talk.brain.ordered
    assert talk.brain.looked_for == {"They say: the other one"}


# --- The answer to a question -----------------------------------------------------------------------


@pytest.fixture()
def asked(start) -> SimpleNamespace:
    """A conversation in which Ippoko just asked `Press "Delete"?`."""
    talk = start(Brain(("mouse", 'Click the "Delete" button'), button="Delete"), FakeLink())
    assert talk.say("delete this email").reply == 'Press "Delete"?'
    return talk


@pytest.mark.parametrize(
    "now",
    [
        make_screen("Reply", "Send", snapshot=2),
        make_screen("Reply", "Send", "Delete", window="Another email", snapshot=2),
        make_screen("Reply", "Send", "Delete", app="Notes", window="Inbox", snapshot=2),
        make_screen("Delete", "Send", "Delete", snapshot=2),
        make_screen("Reply", "Send", "Delete", snapshot=2, texts=(Text("Contract with Ana", Box(200, 182, 120, 16)),)),
    ],
    ids=["the button is gone", "another window", "another app", "two of them now", "it is next to something else"],
)
def test_a_yes_does_nothing_once_the_screen_changed(asked: SimpleNamespace, now) -> None:
    asked.link.screen = now
    asked.say("yes")
    assert asked.link.did == [] and "The screen changed after the question, so nothing was done." in asked.brain.told[0]


def test_a_yes_still_works_when_only_other_things_changed(asked: SimpleNamespace) -> None:
    asked.link.screen = make_screen("Reply", "Send", "Delete", "New message", snapshot=2)
    asked.say("yes")
    assert asked.link.did == [("click", "Delete", "click")]


def test_a_no_drops_it(asked: SimpleNamespace) -> None:
    asked.brain.answers["reply"] = "no"
    asked.say("no, leave it")
    assert asked.link.did == [] and "they said no, so it was not done" in asked.brain.told[0]
    asked.brain.answers.update(reply="yes", gate="chat")
    asked.say("yes")
    assert asked.link.did == []


@pytest.mark.parametrize("judged", ["other", "", "yesterday"])
def test_anything_else_is_a_new_turn_and_the_question_is_gone(asked: SimpleNamespace, judged: str) -> None:
    asked.brain.answers["reply"] = judged
    asked.brain.button = "Reply"
    asked.say("click reply")
    assert asked.link.did == [("click", "Reply", "click")]
    asked.brain.answers.update(reply="yes", gate="chat")
    asked.say("yes")
    assert asked.link.did == [("click", "Reply", "click")]


def test_a_late_yes_answers_nothing(asked: SimpleNamespace) -> None:
    asked.clock.now += control_mod.QUESTION_LASTS_S
    asked.brain.answers["gate"] = "chat"
    asked.say("yes")
    assert asked.link.did == [] and "reply" not in asked.brain.asked


@pytest.mark.parametrize(
    "interrupt",
    [
        lambda talk: talk.say("[PROACTIVE EVENT — SPEAK ALOUD TO USER]\nAsk how it goes."),
        lambda talk: talk.hub.reset(),
        lambda talk: talk.hub.mac.drop_question(unless="Want to take a break?"),
    ],
    ids=["a check-in spoke", "a new conversation", "something else was said aloud"],
)
def test_a_yes_to_something_else_is_not_a_yes_to_the_question(asked: SimpleNamespace, interrupt) -> None:
    interrupt(asked)
    asked.brain.answers["gate"] = "chat"
    asked.say("yes")
    assert asked.link.did == []


def _take_it_back(d: IppokoDaemon) -> None:
    d.local_brain.classify_turn_control.return_value = "cancel"
    say_turn(d, "never mind")
    d.local_brain.classify_turn_control.return_value = "pass"


def _cancel_a_turn(d: IppokoDaemon) -> None:
    """Right-click on the orb while the answer is on its way."""
    respond, d._respond = d._respond, MagicMock(side_effect=TurnCancelled())
    say_turn(d, "and the next one")
    d._respond = respond


@pytest.mark.parametrize(
    ("meanwhile", "clicked"),
    [
        (lambda _d: None, True),
        (lambda d: d._speak_with_optional_barge_in("Want to take a break?"), False),
        (lambda d: d._close_session(), False),
        (lambda d: d._go_quiet("told to"), False),
        (_take_it_back, False),
        (_cancel_a_turn, False),
    ],
    ids=["nothing", "a check-in is said aloud", "the reply window closed", "standby", "they took it back", "cancelled from the orb"],
)
def test_the_question_lives_as_long_as_the_conversation_about_it(daemon_env, start, meanwhile, clicked: bool) -> None:
    d, brain, link = daemon_env.d, Brain(("mouse", 'Click the "Delete" button'), button="Delete"), FakeLink()
    d._speak_with_optional_barge_in = IppokoDaemon._speak_with_optional_barge_in.__get__(d)
    d.registry, d._on_spoken, d._on_reply = ThreadRegistry(d.config), MagicMock(), MagicMock()
    d.t3 = T3CodeClient(d.config, daemon_env.memory, d.registry, local_brain=brain)
    d.t3._local_hub = LocalVoiceHub(d.config, daemon_env.memory, d.registry, brain, link)
    d.t3.prewarm_local_hub = d.t3.prepare_mac_control = MagicMock()
    say_turn(d, "delete this email")
    assert d._last_assistant_line == 'Press "Delete"?' and link.did == []
    meanwhile(d)
    brain.answers["gate"] = "chat"
    say_turn(d, "yes, go ahead and do it")  # a bare "yes" outside a conversation is dropped earlier
    assert link.did == ([("click", "Delete", "click")] if clicked else [])


def test_an_order_done_on_screen_is_not_spoken_and_what_was_said_meanwhile_is_next(daemon_env) -> None:
    d, brain, link = daemon_env.d, Brain(("mouse", 'Click the "Reply" button'), button="Reply"), FakeLink()
    d.registry, d._on_spoken, d._on_reply = ThreadRegistry(d.config), MagicMock(), MagicMock()
    d.t3 = T3CodeClient(d.config, daemon_env.memory, d.registry, local_brain=brain)
    d.t3._local_hub = LocalVoiceHub(d.config, daemon_env.memory, d.registry, brain, link)
    d._last_assistant_line, d._vad = "What next?", lambda _: 1.0
    for _ in range(8):
        d._audio_queue.put(frame(0.2))  # "and archive it", while the click was being made
    meanwhile = d._hub_turn("click reply", "test", None)
    assert link.did == [("click", "Reply", "click")] and brain.told == []
    d._speak_with_optional_barge_in.assert_not_called()
    d._on_reply.assert_not_called()
    assert d._last_assistant_line == "" and d._in_session, "the reply window stays open for the next order"
    assert meanwhile is not None and meanwhile.size == 8 * FRAME_SAMPLES


@pytest.mark.parametrize(
    ("keys", "judged", "question"),
    [("cmd+delete", "safe", "Press command delete in Mail?"), ("cmd+return", "danger", "Press command return in Mail?")],
)
def test_keys_that_delete_or_send_wait_for_a_yes(start, keys: str, judged: str, question: str) -> None:
    talk = start(Brain(("press_keys", keys), keys=judged), FakeLink())
    assert talk.say(f"press {keys}").reply == question and talk.link.did == []
    talk.say("yes")
    assert talk.link.did == [("press_keys", keys)]


def test_a_menu_command_they_did_not_name_gives_way_to_the_list_of_everyday_actions(start) -> None:
    beyond = "turn Wi-Fi, Bluetooth, notifications or do not disturb on or off"
    talk = start(Brain(("menu", "System Preferences..."), action=beyond), FakeLink())
    talk.say("turn off the wifi")
    assert talk.link.did == []
    talk.brain.calls, talk.brain.action = (("menu", "New Private Window"),), "open a new window"
    talk.say("open a new private window")
    assert talk.link.did == [("menu", "New Private Window")], "they said its name"


def test_a_menu_command_that_cannot_be_undone_waits_for_a_yes(start) -> None:
    talk = start(Brain(("menu", "Empty Trash"), wants="no"), FakeLink())
    assert talk.say("use the menu to empty trash").reply == 'Use menu "Empty Trash" in Mail?' and talk.link.did == []
    talk.say("yes")
    assert talk.link.did == [("menu", "Empty Trash")]
    talk.say("tidy up")
    assert talk.link.did == [("menu", "Empty Trash")] and talk.hub.mac._asking is None, "they never asked for that"


def test_a_yes_to_a_menu_command_does_nothing_in_another_window(start) -> None:
    talk = start(Brain(("menu", "Empty Trash")), FakeLink())
    talk.say("empty trash")
    talk.link.screen = make_screen("Reply", window="Another email", snapshot=2)
    talk.say("yes")
    assert talk.link.did == []


# --- Words that are only in the picture ----------------------------------------------------------------

UNNAMED = make_screen("", "", app="Figma")


def _shows(link: FakeLink, *texts: str) -> FakeLink:
    link.ocr_texts = list(texts)
    return link


@pytest.mark.parametrize("screen", [UNNAMED, make_screen("Reply", app="Figma")], ids=["no button has a name", "none of the names fits"])
@pytest.mark.parametrize(("gesture", "kind"), [("Click", "click"), ("Double-click", "double"), ("Right-click", "right")])
def test_words_on_the_screen_are_clicked_on_a_mac_too_small_for_the_pointer_model(start, screen, gesture: str, kind: str) -> None:
    talk = start(Brain(("mouse", f'{gesture} the "Share" button in Figma'), button="Share"), _shows(FakeLink(screen), "Share"))
    assert talk.say("the share button").silent
    assert talk.link.did == [("ocr_click", "Share", kind)]


def test_words_are_read_only_after_no_button_fits_and_before_the_pointer_model(start, pointed: list[str]) -> None:
    talk = start(Brain(("mouse", 'Click the "Reply" button'), button="Reply"), _shows(FakeLink(), "Reply"))
    talk.say("click reply")
    assert talk.link.did == [("click", "Reply", "click")]
    talk.link.screen = make_screen("Other")
    talk.say("click reply")
    assert talk.link.did[1:] == [("ocr_click", "Reply", "click")] and pointed == []


@pytest.mark.parametrize("error", [MacError.NOT_FOUND, MacLinkError(MacError.NO_PERMISSION, "screen_recording")])
def test_the_pointer_model_takes_over_when_no_such_words_are_read(start, pointed: list[str], error) -> None:
    talk = start(Brain(("mouse", "Click the red circle"), wants="no"), FakeLink(UNNAMED, read_ocr=error))
    assert talk.say("click the red circle").silent
    assert pointed == ["Click the red circle"] and talk.link.did == []


def test_the_pointer_model_takes_over_when_model_picks_no_ocr_label(start, pointed: list[str]) -> None:
    talk = start(Brain(("mouse", "Click the red circle"), button="", wants="no"), _shows(FakeLink(UNNAMED), "Share", "Cancel"))
    assert talk.say("click the red circle").silent
    assert pointed == ["Click the red circle"] and talk.link.did == []


@pytest.mark.parametrize("error", [MacError.FAILED, MacError.NO_ANSWER])
def test_a_click_the_app_refused_or_left_unanswered_is_not_tried_again_by_the_pointer_model(start, pointed: list[str], error) -> None:
    talk = start(Brain(("mouse", 'Click the "Share" button'), button="Share", wants="no"), _shows(FakeLink(UNNAMED, click=error), "Share"))
    assert not talk.say("click share").silent
    assert pointed == [], "never retry a refused or indeterminate click"


def test_without_screen_recording_a_small_mac_says_what_to_turn_on(start) -> None:
    link = FakeLink(UNNAMED, read_ocr=MacLinkError(MacError.NO_PERMISSION, "screen_recording"))
    talk = start(Brain(("mouse", 'Click the "Share" button'), button="Share"), link)
    talk.say("click share")
    assert cu.blocked_line(("screen_recording",)) in talk.brain.told[0]


def test_dangerous_words_wait_for_a_yes_unless_it_only_opens_a_menu(start) -> None:
    talk = start(Brain(("mouse", 'Click the "Delete" button'), button="Delete"), _shows(FakeLink(UNNAMED), "Delete"))
    assert talk.say("delete it").reply == 'Press "Delete"?' and talk.link.did == []
    talk.say("yes")
    assert talk.link.did == [("ocr_click", "Delete", "click")]
    talk.brain.calls = (("mouse", 'Right-click the "Delete" button'),)
    talk.say("right click delete")
    assert talk.link.did[1:] == [("ocr_click", "Delete", "right")]


def test_dangerous_words_they_did_not_ask_for_are_held_back(start, pointed: list[str]) -> None:
    talk = start(Brain(("mouse", 'Click the "Delete" button'), button="Delete", wants="no"), _shows(FakeLink(UNNAMED), "Delete"))
    talk.say("favorite the second one")
    assert talk.link.did == [] and pointed == [] and talk.hub.mac._asking is None


def test_a_yes_to_dangerous_words_does_nothing_in_another_window(start, pointed: list[str]) -> None:
    talk = start(Brain(("mouse", 'Click the "Delete" button'), button="Delete"), _shows(FakeLink(UNNAMED), "Delete"))
    talk.say("delete it")
    talk.link.screen = make_screen("", "", app="Figma", window="Another file", snapshot=2)
    talk.say("yes")
    assert talk.link.did == [] and pointed == []


def test_a_yes_to_dangerous_words_does_nothing_if_label_disappeared(start, pointed: list[str]) -> None:
    talk = start(Brain(("mouse", 'Click the "Delete" button'), button="Delete"), _shows(FakeLink(UNNAMED), "Delete"))
    talk.say("delete it")
    assert pointed == []
    talk.link.ocr_texts = []
    talk.say("yes")
    assert talk.link.did == [] and pointed == []


def test_a_failed_mac_order_skips_screen_checkin_before_replying(start, monkeypatch: pytest.MonkeyPatch) -> None:
    looked: list[str] = []
    talk = start(Brain(("mouse", 'Click the "Disconnect" button in Surfshark'), wants="no"), FakeLink(UNNAMED))
    talk.hub._context_need = lambda *_a, **_kw: (True, True)
    talk.hub._look_at_screens = lambda *_a, **_kw: looked.append("screen") or "screen description"
    monkeypatch.setattr(cu, "unavailable_reason", lambda _cfg: "")
    monkeypatch.setattr(cu, "run", lambda *_a: (_ for _ in ()).throw(NotDone('Stopped "Disconnect" because the user moved the mouse.')))
    talk.say("click disconnect")
    assert looked == []
    assert "moved the mouse" in talk.brain.told[0]


# --- Several parts ----------------------------------------------------------------------------------


@pytest.mark.parametrize("first", [("press_keys", "cmd+a"), ("open_url", "https://example.com")], ids=["keys", "a page"])
def test_the_next_part_waits_until_the_screen_holds_still(start, first: tuple[str, str]) -> None:
    steps = Brain(first, ("type_text", "hi"))
    talk = start(steps, FakeLink())
    talk.say("press command a, then type hi")
    assert len(talk.link.settles) == 1 and talk.clock.now == 0, "no fixed wait, and none after the last part"
    for error in (MacLinkError(MacError.NO_PERMISSION, "screen_recording"), MacError.FAILED, MacError.NO_ANSWER):
        blind = start(steps, FakeLink(wait_settle=error))
        blind.say("press command a, then type hi")
        assert blind.clock.now == (2.0 if first[0] == "open_url" else 0.4)
        assert blind.link.did == talk.link.did, "it goes on all the same"


def test_a_page_gets_longer_to_hold_still_than_a_click(start) -> None:
    talk = start(Brain(("press_keys", "cmd+a"), ("open_url", "https://example.com"), ("type_text", "hi")), FakeLink())
    talk.say("press command a, then open example and type hi")
    keys, page = talk.link.settles
    assert keys < page


def test_open_app_waits_for_a_cold_window_before_clicking_inside_it(start) -> None:
    link = FakeLink()
    no_window_left = [2]
    orig_read = link.read_screen

    def read_screen():
        if link.screen.app == "Notes" and no_window_left[0] > 0:
            no_window_left[0] -= 1
            raise MacLinkError(MacError.NO_WINDOW)
        return orig_read()

    link.read_screen = read_screen
    talk = start(Brain(("open_app", "notes"), ("mouse", 'Click "New"'), button="New"), link)
    reply = talk.say("open notes and click new")
    assert reply.silent and no_window_left[0] == 0
    assert link.did == [("open_app", "test.Notes"), ("click", "New", "click")]
    assert link.settles == [2500]


def test_open_app_follows_up_on_the_new_window_when_the_order_is_not_done(start) -> None:
    link = FakeLink()
    brain = Brain(("open_app", "notes"), button="New")
    verdicts = iter(("more", "done"))
    orig_classify = brain.classify_setting
    brain.classify_setting = lambda s, t, **kw: next(verdicts, "done") if s == ORDER_COMPLETE_PROMPT else orig_classify(s, t, **kw)
    talk = start(brain, link)
    reply = talk.say("make a new note in notes")
    assert reply.silent
    assert link.did == [("open_app", "test.Notes"), ("click", "New", "click")]
    assert link.settles == [2500]


def test_multi_step_search_and_select_completes_across_rounds(start) -> None:
    link = FakeLink(make_screen("Search", app="Chrome", window="YouTube"))
    orig_press = link.press_keys

    def press_keys(combo: str) -> None:
        orig_press(combo)
        if combo == "return":
            link.screen = make_screen("OpenAI Skydive Announcement", app="Chrome", window="OpenAI Skydive - YouTube", snapshot=2)

    link.press_keys = press_keys
    brain = Brain(("open_url", "https://www.youtube.com"), button="Search", wants="no")
    rounds = [
        ("more", (("mouse", "Click Search"),), "Search"),
        ("more", (("type_text", "OpenAI Skydive"), ("press_keys", "return")), ""),
        ("more", (("mouse", "Click OpenAI Skydive Announcement"),), "OpenAI Skydive Announcement"),
        ("done", (), ""),
    ]
    orig_classify = brain.classify_setting

    def classify(system: str, text: str, **kw: object) -> str:
        if system == ORDER_COMPLETE_PROMPT:
            verdict, next_calls, next_button = rounds.pop(0)
            brain.calls, brain.button = next_calls, next_button
            return verdict
        return orig_classify(system, text, **kw)

    brain.classify_setting = classify
    talk = start(brain, link)
    reply = talk.say("find the OpenAI Skydive announcement video on YouTube")
    assert reply.silent
    assert link.did == [
        ("open_url", "https://www.youtube.com"),
        ("click", "Search", "click"),
        ("type_text", "OpenAI Skydive"),
        ("press_keys", "return"),
        ("click", "OpenAI Skydive Announcement", "click"),
    ]


def test_media_for_a_website_focuses_the_tab_and_clicks_play_instead_of_spotify(start, monkeypatch: pytest.MonkeyPatch) -> None:
    spotify_calls: list[str] = []
    monkeypatch.setattr(control_mod, "control_player", lambda action: spotify_calls.append(action) or ("Spotify", True))
    link = FakeLink(make_screen("Play", app="Chrome"))
    talk = start(Brain(("media", "play", "https://www.youtube.com"), button="Play"), link)
    reply = talk.say("resume youtube playback")
    assert reply.silent
    assert spotify_calls == []
    assert link.did == [("open_url", "https://www.youtube.com"), ("click", "Play", "click")]
    assert link.settles == [2500]


def test_media_with_spotify_target_still_controls_spotify(start, monkeypatch: pytest.MonkeyPatch) -> None:
    spotify_calls: list[str] = []
    monkeypatch.setattr(control_mod, "control_player", lambda action: spotify_calls.append(action) or ("Spotify", True))
    talk = start(Brain(("media", "pause", "Spotify")), FakeLink())
    assert talk.say("pause the music").silent
    assert spotify_calls == ["pause"] and talk.link.did == []


def test_media_for_an_unopened_website_reports_not_open_instead_of_opening_homepage(start) -> None:
    link = FakeLink(open_url_reuse=MacError.NOT_FOUND)
    talk = start(Brain(("media", "play", "https://www.youtube.com")), link)
    reply = talk.say("resume youtube")
    assert not reply.silent and reply.mac_failed
    assert link.did == []
    assert "youtube.com isn't open" in talk.brain.told[0]




def test_the_parts_are_done_in_order_without_a_word(start) -> None:
    talk = start(Brain(("quit_app", "spotify"), ("open_app", "notes"), ("type_text", "buy milk")), FakeLink())
    reply = talk.say("close spotify, open notes and type buy milk")
    assert talk.link.did == [("quit_app", "test.Spotify"), ("open_app", "test.Notes"), ("type_text", "buy milk")]
    assert reply.reply == "" and reply.silent and talk.brain.told == []


def test_after_a_part_that_failed_the_rest_is_left_and_said_so(start) -> None:
    talk = start(Brain(("open_app", "notes"), ("quit_app", "spotify"), ("type_text", "buy milk")), FakeLink(quit_app=MacError.STILL_OPEN))
    talk.say("open notes, close spotify and type buy milk")
    assert talk.link.did == [("open_app", "test.Notes")]
    told = talk.brain.told[0]
    assert "Couldn't quit spotify: it is still open" in told
    assert f'{NOT_DONE}: type "buy milk".' in told


def test_after_a_question_the_rest_is_left_and_said_so(start) -> None:
    talk = start(Brain(("mouse", 'Click the "Delete" button'), ("quit_app", "mail"), button="Delete"), FakeLink())
    assert talk.say("delete this and close mail").reply == 'Press "Delete"?'
    talk.say("yes")
    assert talk.link.did == [("click", "Delete", "click")] and f"{NOT_DONE}: quit mail." in talk.brain.told[0]


def test_a_question_about_what_an_order_brings_up_is_answered_once_it_is_up(start) -> None:
    talk = start(Brain(("open_app", "calendar"), ("answer", "my next event")), FakeLink())
    reply = talk.say("open my calendar and tell me my next event")
    assert talk.link.did == [("open_app", "test.Calendar")]
    assert not reply.silent and reply.reply == "There you go." and "planner" in talk.brain.asked
    assert "Opened Calendar." in talk.brain.told[0]


def test_a_question_is_not_answered_from_the_old_app_when_the_new_one_never_came_up(start) -> None:
    link = FakeLink()
    link.open_app = lambda bundle: link.did.append(("open_app", bundle))  # it launches, and stays behind Mail
    talk = start(Brain(("open_app", "calendar"), ("answer", "my next event")), link)
    talk.say("open my calendar and tell me my next event")
    assert "it didn't come to the front" in talk.brain.told[0]
    assert f'{NOT_DONE}: answer "my next event".' in talk.brain.told[0]


def test_text_is_not_typed_into_the_old_app_when_the_new_one_never_came_up(start) -> None:
    link = FakeLink()
    link.open_app = lambda bundle: link.did.append(("open_app", bundle))  # it launches, and stays behind Mail
    talk = start(Brain(("open_app", "notes"), ("type_text", "buy milk")), link)
    talk.say("open notes and type buy milk")
    assert link.did == [("open_app", "test.Notes")] and "it didn't come to the front" in talk.brain.told[0]


# --- When Ippoko.app can't help ---------------------------------------------------------------------


def test_without_the_permission_it_says_where_to_turn_it_on(start) -> None:
    talk = start(Brain(("mouse", 'Click the "Reply" button'), button="Reply"), FakeLink(read_screen=MacError.NO_PERMISSION))
    talk.say("click reply")
    assert cu.blocked_line(("accessibility",)) in talk.brain.told[0]


@pytest.mark.parametrize(
    ("macos", "name"), [("26.4", "Accessibility"), ("27.0", "Device Control and Data Access"), ("27.2.1", "Device Control and Data Access")]
)
def test_the_permission_is_called_what_this_macos_calls_it(macos: str, name: str) -> None:
    assert cu.accessibility_name(macos) == name


def test_with_no_app_connected_the_pointer_still_works_and_the_rest_says_so(start, pointed: list[str]) -> None:
    gone = dict.fromkeys(("apps", "read_screen", "scroll", "click"), MacError.NO_ANSWER)
    talk = start(Brain(("mouse", "Click the red circle"), wants="no"), FakeLink(**gone))
    assert talk.say("click the red circle").silent
    assert pointed == ["Click the red circle"]
    talk.brain.calls = (("quit_app", "spotify"),)
    talk.say("close spotify")
    assert talk.link.did == [] and "Couldn't quit spotify: Ippoko.app didn't answer." in talk.brain.told[0]


def test_an_app_without_button_names_is_left_to_the_pointer_model(start, pointed: list[str]) -> None:
    talk = start(Brain(("mouse", "Double click the red circle"), wants="no"), FakeLink(UNNAMED))
    assert talk.say("double click the red circle").silent
    assert pointed == ["Double-click the red circle"]


def test_a_mac_too_small_for_the_pointer_model_says_why_nothing_was_clicked(start) -> None:
    talk = start(Brain(("mouse", "Click the red circle")), FakeLink(UNNAMED))
    talk.say("click the red circle")
    assert "Figma doesn't share its button names with Ippoko" in talk.brain.told[0]


@pytest.mark.parametrize(
    ("gesture", "wants"), [("Drag the report into the trash", "no"), ("Click the paper plane", "yes")], ids=["to the trash", "to send"]
)
def test_the_pointer_model_waits_for_a_yes_before_what_cannot_be_undone(start, pointed: list[str], gesture: str, wants: str) -> None:
    talk = start(Brain(("mouse", gesture), wants=wants), FakeLink(UNNAMED))
    assert talk.say("do that").reply == f"{gesture}?" and pointed == []
    talk.say("yes")
    assert pointed == [gesture]


def test_a_pointer_gesture_that_failed_ends_the_order(start, monkeypatch: pytest.MonkeyPatch, pointed: list[str]) -> None:
    def fail(_instruction: str, _cfg: IppokoConfig) -> str:
        raise NotDone("It isn't there.")

    monkeypatch.setattr(cu, "run", fail)
    talk = start(Brain(("mouse", "Click the red circle"), ("type_text", "hi"), wants="no"), FakeLink(UNNAMED))
    talk.say("click the red circle and type hi")
    assert talk.link.did == [] and "It isn't there." in talk.brain.told[0] and NOT_DONE in talk.brain.told[0]


def test_an_unreadable_answer_from_the_model_leaves_the_turn_to_the_planner(start) -> None:
    brain = Brain()
    talk = start(brain, FakeLink())
    brain.calls = (("fly", "to the moon"),)
    assert talk.say("fly me to the moon").reply == "There you go."
    assert talk.link.did == [] and brain.asked == ["gate", "tools", "planner"]


# --- Getting ready while they talk ---------------------------------------------------------------------


def test_preparing_reads_ahead_and_stops_when_the_turn_begins(start) -> None:
    brain = Brain(gate="chat")
    talk = start(brain, FakeLink())
    read: list[str] = []

    def warm(_prompt: str, *, cache_key: str, stop: Callable[[], bool], tools: object = None) -> None:
        if not stop():
            read.append(cache_key)
        if cache_key == NUMBER_CACHE:
            talk.say("hello")

    brain.warm = warm
    talk.hub.mac.prepare()
    assert read == [GATE_PROMPT, ACTIONS_PROMPT, TOOLS_CACHE, NUMBER_CACHE]


# --- Music players ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("action", "running", "playing", "told"),
    [
        ("play", (), "", None),
        ("play", ("Music",), "", "Music"),
        ("next", ("Spotify", "Music"), "Apple Music", "Music"),
        ("next", ("Spotify", "Music"), "Spotify", "Spotify"),
        ("pause", ("Spotify",), "", None),
        ("next", ("Spotify", "Music"), "", None),
    ],
)
def test_the_player_that_plays_is_told_and_otherwise_the_video_is_meant(
    monkeypatch: pytest.MonkeyPatch, action: str, running: tuple[str, ...], playing: str, told: str | None
) -> None:
    scripts: list[str] = []
    monkeypatch.setattr(music, "_is_running", lambda process: process in running)
    monkeypatch.setattr(music, "get_now_playing", lambda: music.NowPlaying(playing=bool(playing), app=playing))
    monkeypatch.setattr(music, "run_osascript", lambda script: scripts.append(script) or "")
    assert music.control_player(action) == (told and (told, True))
    assert scripts == ([f'tell application "{told}" to {"next track" if action == "next" else action}'] if told else [])


# --- Small parts ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("spoken", "found"),
    [
        ("spotify", ["Spotify"]),
        ("the notes app", ["Notes"]),
        ("chrome", ["Google Chrome"]),
        ("vs code", []),
        ("visual studio", ["Visual Studio Code"]),
        ("discort", ["Discord"]),
        ("apple mail", ["Mail"]),
        ("photoshop", []),
        ("", []),
    ],
)
def test_a_spoken_name_finds_its_app(spoken: str, found: list[str]) -> None:
    assert [app.name for app in match_app(spoken, INSTALLED)] == found


def test_of_two_equal_apps_the_running_one_is_meant_and_else_neither() -> None:
    zoom, rooms = App("Zoom Workplace", "a"), App("Zoom Rooms", "b")
    assert match_app("zoom", (zoom, rooms)) == (zoom, rooms)
    assert match_app("zoom", (zoom, rooms), running=(rooms,)) == (rooms,)


@pytest.mark.parametrize(
    ("instruction", "read"),
    [
        ('click the "Send" button.', 'Click the "Send" button'),
        ("double click the photos folder", "Double-click the photos folder"),
        ("Right click the trash", "Right-click the trash"),
        ('Click the "Scroll to top" link', 'Click the "Scroll to top" link'),
        ("Click Save, then drag it away", None),
        ("Press the Send button", None),
        ("Click", None),
    ],
)
def test_one_gesture_is_read_in_the_pointer_models_wording(instruction: str, read: str | None) -> None:
    gesture = read_gesture(instruction)
    assert (gesture and gesture.text) == read


@pytest.mark.parametrize(("gesture", "direction"), [("Scroll down a bit", "down"), ('Scroll down until "Reviews" is visible', ""),
                                                     ("Scroll down to the footer", ""), ("Scroll to the bottom", "bottom"), ("Scroll вниз", "")])
def test_only_a_scroll_with_no_target_is_a_plain_one(gesture: str, direction: str) -> None:
    assert read_gesture(gesture).plain_scroll == direction


@pytest.mark.parametrize("label", ["Delete", "Send", "Place order", "Pay $274", "Empty Trash", "Cancel subscription", "Cancel meeting", "Yes, delete it"])
def test_buttons_that_finish_something_are_known_without_the_model(label: str) -> None:
    assert guard.is_listed(label)


@pytest.mark.parametrize("label", ["Clear search", "Order history", "Comments (3)", "Sent", "Cancel", "Release notes", "Trash", "Settings"])
def test_buttons_that_only_sound_like_it_are_left_to_the_model(label: str) -> None:
    assert not guard.is_listed(label)


@pytest.mark.parametrize(
    ("label", "asks"),
    [("Cancel", False), ("No, cancel", False), ("No thanks", False), ("Not now", False), ("Close my account", True), ("No, delete it", True), ("Cancel and delete", True)],
)
def test_only_a_plain_way_out_skips_the_danger_question(label: str, asks: bool) -> None:
    screen = make_screen(label)
    assert guard.is_dangerous(Brain(danger="danger"), guard.look_around(list_controls(screen)[0], screen)) is asks


def test_the_question_says_which_of_several_and_what_a_bare_ok_is_about() -> None:
    rows = tuple(Text(name, Box(200, 102 + 40 * i, 120, 16)) for i, name in enumerate(("Contract", "Invoice")))
    several = make_screen("Delete", "Delete", texts=rows)
    second = list_controls(several)[1]
    assert guard.click_question(second, guard.look_around(second, several)) == 'Press "Delete", the 2nd of 2, next to "Invoice"?'
    dialog = make_screen("OK", texts=(Text("Delete 4 files for good?", Box(60, 60, 160, 16)),))
    ok = list_controls(dialog)[0]
    assert guard.click_question(ok, guard.look_around(ok, dialog)) == 'It says "Delete 4 files for good?". Press "OK"?'


@pytest.mark.parametrize("cut_off", ['<tool_call>\n{"name": "quit_app", "argum', '<tool_call>{"name": "quit_app", "arguments": {}}</tool_call>'])
def test_half_an_answer_is_no_order(cut_off: str) -> None:
    with pytest.raises(ValueError, match="unreadable"):
        parse_calls(f'<tool_call>{{"name": "open_app", "arguments": {{"name": "Notes"}}}}</tool_call>\n{cut_off}')


def test_no_order_puts_private_words_in_the_log(start, caplog: pytest.LogCaptureFixture) -> None:
    talk = start(Brain(("type_text", "my secret"), ("open_url", "https://secret.example"), ("mouse", "Click secret"), button="secret"),
                 FakeLink(make_screen("secret", window="secret window")))
    with caplog.at_level("INFO"):
        assert talk.say("do all that").silent
        assert len(talk.link.did) == 3
        talk.say("and the other secret one")
    assert not [r for r in caplog.records if r.name in ("ippoko.mac", "ippoko.local_hub") and re.search("secret", r.getMessage())]

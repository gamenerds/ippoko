"""Whether the user ordered something, and which tools carry it out. The tools model picks; `control.py` acts."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from ippoko.local_llm import CLASSIFIER_SLOT
from ippoko.mac.link import Apps

if TYPE_CHECKING:
    from ippoko.local_llm import LocalBrain

GATE_PROMPT = """You are the first listener of a Mac voice assistant. Decide whether the user's last message (speech recognition, may be garbled) orders the assistant to do something, or is just talk. Reply with exactly one word:

do      they order the assistant to act now: anything on this computer (apps, windows, tabs, websites, files, sound, music, typing, the screen), change their goals, schedule, memory or how a word is said, or have something coded, made or passed to a coding agent; or they say one of their goals is done
chat    everything else: questions, opinions, stories, jokes, feelings, complaints, what they did or are about to do themselves, telling the assistant to stop or wait

Only a specific order or request to the assistant counts. A complaint, question, wish or remark is chat, even when it names an app, a button, the sound or a goal and even when an action would help: do not guess what they might want.
If one message has both a complaint and an order, it is do.
Repeating, rephrasing or insisting on an earlier order is still do.
Recent Mac actions, when listed, are what the assistant just did on this computer. A short follow-up that corrects or continues one of them is do, even with no verb.

User: bring up my email -> do
User: my email app is so slow -> chat
User: my email app is so slow, restart it -> do
User: get that window out of my way -> do
User: i'm about to close this window -> chat
User: should i restart my mac -> chat
User: where did that window go -> chat
User: i always open the wrong folder -> chat
User: remember my sister's birthday is in may -> do
User: what did i plan for today -> chat
User: make a landing page for my game -> do
User: how is the landing page going -> chat
User: scroll down a bit -> do
User: type see you at noon -> do
User: write running a bit late -> do
User: i have to write an essay -> chat
Recent Mac actions:
- User: "go to the gmail tab" -> Clicked the "Gmail" tab in Chrome.
User: the other one -> do
Recent Mac actions:
- User: "write a new email" -> Clicked the "Compose" button in Chrome.
User: to sam at example dot com -> do"""

TOOLS_RULES = """You turn the user's order to a Mac voice assistant (speech recognition, may be garbled) into tool calls. You only choose the tools; other programs carry them out, and the one behind `mouse` sees the screen and finds its target by itself. So always call a tool for an order, and never say you can't.

Call one tool for EACH part of the order, all in this one reply, in the order the user said them: "close Mail and open Maps" is two calls. Prefer a direct tool; use `mouse` for buttons, links, tabs, files and anything else on the screen. Add nothing that was not ordered. Every order has a tool, however short it is. Only if the message is no order at all, such as a complaint or a question, call none and reply: chat

To fill in a form, search box or message (recipient, subject, body, search query), call `mouse` to click each field, `type_text` to type into it, and `press_keys` with `return` to submit a search, one call per step in order. Do not stop after the first click.

Recent Mac actions, when listed above the order, were already done: never repeat them. Continue from what was already done, or use them to tell what a short follow-up means, such as "the other one", "and to sam", or "I meant the Calendar app"."""

ORDER_COMPLETE_PROMPT = """A user gave a spoken order to a Mac assistant, and the assistant carried out some steps so far. Did those steps already finish the user's entire order, or is there still another step left to do on the screen? Reply with exactly one word: done or more.

Order: open Notes
Done so far: Opened Notes. -> done
Order: click Reply
Done so far: Clicked the "Reply" button in Mail. -> done
Order: type hello there
Done so far: Typed "hello there". -> done
Order: open Calendar and switch to week view
Done so far: Opened Calendar. -> more
Order: search for pasta recipes on Wikipedia
Done so far: Opened wikipedia.org in the browser. -> more
Order: search for pasta recipes on Wikipedia
Done so far: Opened wikipedia.org in the browser. Clicked the "Search" field in Google Chrome. -> more
Order: search for pasta recipes on Wikipedia
Done so far: Opened wikipedia.org in the browser. Clicked the "Search" field in Google Chrome. Typed "pasta recipes". Pressed return in Google Chrome. -> done
Order: find the pasta recipe article on Wikipedia
Done so far: Opened wikipedia.org in the browser. Clicked the "Search" field in Google Chrome. Typed "pasta recipes". Pressed return in Google Chrome. -> more
Order: find the pasta recipe article on Wikipedia
Done so far: Opened wikipedia.org in the browser. Clicked the "Search" field in Google Chrome. Typed "pasta recipes". Pressed return in Google Chrome. Clicked the "Pasta" link in Google Chrome. -> done"""

TOOLS_CACHE = "mac-tools"
MEDIA_ACTIONS = ("play", "pause", "next", "previous")
_LAST_LINE_CHARS = 300
_CONTROL_CHARS = 130
_ON_SCREEN = (
    "[The closest match on the screen is {}. Call `mouse` if that does what they said. But a new blank tab, or closing, reopening "
    "or minimizing a whole tab or window, is `press_keys`; going to a tab that is already open, such as the Gmail tab, is `mouse`; "
    "and an app they name is opened or quit with `open_app` or `quit_app`.]"
)


class Tool(StrEnum):
    OPEN_APP = "open_app"
    QUIT_APP = "quit_app"
    OPEN_URL = "open_url"
    PRESS_KEYS = "press_keys"
    TYPE_TEXT = "type_text"
    SET_VOLUME = "set_volume"
    MEDIA = "media"
    MOUSE = "mouse"
    MENU = "menu"
    NOTES = "change_records"  # called "notes", it drew orders about the Notes app, the calendar and typing
    START_BUILD = "start_build"
    MESSAGE_BUILD = "message_build"
    ANSWER = "answer"


HUB_TOOLS = frozenset((Tool.NOTES, Tool.START_BUILD, Tool.MESSAGE_BUILD, Tool.ANSWER))  # the hub's planner carries these out


@dataclass(frozen=True)
class Call:
    tool: Tool
    value: str  # primary argument
    target: str = ""  # optional secondary argument, e.g. website url for `media`


def _tool(tool: Tool, description: str, argument: str, meaning: str, values: tuple[str, ...] = ()) -> dict[str, Any]:
    about = {"type": "string", "description": meaning, **({"enum": list(values)} if values else {})}
    parameters = {"type": "object", "properties": {argument: about}, "required": [argument]}
    return {"type": "function", "function": {"name": tool.value, "description": description, "parameters": parameters}}


TOOL_SCHEMAS = [
    _tool(
        Tool.OPEN_APP,
        "Open or show an app, or bring it to the front if it is already running. Prefer a dedicated installed app that matches the task over System Settings.",
        "name",
        "The app's name",
    ),
    _tool(Tool.QUIT_APP, "Quit a whole app. Not for a single tab or window.", "name", "The app's name"),
    _tool(Tool.OPEN_URL, "Open a website or focus its already-open tab in the default browser, such as Gmail or Reddit.", "url", "Full https:// address"),
    _tool(
        Tool.PRESS_KEYS,
        "Press a standard macOS keyboard shortcut in the front app, for anything that has one: a new blank tab, closing a tab, "
        "reopening a closed tab, windows, undo, copy, screenshots. Not for going to a tab that is already open, such as the Gmail "
        "tab: click that tab with `mouse`.",
        "keys",
        "The right shortcut for exactly that, such as cmd+w, cmd+shift+t to reopen a closed tab, or cmd+[ to go back a page",
    ),
    _tool(Tool.TYPE_TEXT, "Type text where the cursor is.", "text", "Exactly what to type"),
    _tool(
        Tool.SET_VOLUME, "Change the Mac's sound volume.", "change",
        "up (a bit louder), down (a bit quieter), max, mute, *2 (double), *0.5 (half), +50%, -30%, or an exact level from 0 to 100",
    ),
    {
        "type": "function",
        "function": {
            "name": Tool.MEDIA.value,
            "description": "Control music or video playback (play, pause, next or previous).",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "description": "play, pause, next or previous", "enum": list(MEDIA_ACTIONS)},
                    "on": {
                        "type": "string",
                        "description": '"player" for Spotify, Apple Music or general music, OR the full https:// address when the user named a website',
                    },
                },
                "required": ["action", "on"],
            },
        },
    },
    _tool(
        Tool.MOUSE,
        "Click, double-click, right-click, drag or scroll something visible on the screen. One gesture per call.",
        "gesture",
        'The whole gesture with its target, such as: Click the "Send" button / Drag the "Report" file to the "Work" folder / '
        'Scroll down until "Reviews" is visible / Scroll to the bottom',
    ),
    _tool(
        Tool.MENU,
        'Use a command from the menu bar of the front app by its name, such as "Export as PDF", "New Incognito Window" or "Show Sidebar".',
        "item",
        "The command's name as the menu bar shows it",
    ),
    _tool(
        Tool.NOTES,
        "Add, change or remove one of the user's goals, schedule blocks, remembered facts or word pronunciations.",
        "request",
        "The change, in full",
    ),
    _tool(Tool.START_BUILD, "Have a coding agent write, fix or build software.", "task", "What to build or fix"),
    _tool(Tool.MESSAGE_BUILD, "Pass a message to a coding agent that is already working.", "message", "The message"),
    _tool(
        Tool.ANSWER,
        "Also answer a question or read/tell the user something from the screen after any other steps finish (for example, "
        "'open Calendar and tell me my next event').",
        "question",
        "What the user wants answered",
    ),
]


# The tool for an argument that only one has: the model sometimes calls `type_text` "type".
_BY_ARGUMENT = {
    argument: Tool(tool["function"]["name"])
    for tool in TOOL_SCHEMAS
    if (argument := tool["function"]["parameters"]["required"][0]) != "name"  # opening and quitting an app both take one
}


def is_order(brain: LocalBrain, said: str, last_line: str, recent: str = "") -> bool:
    """`recent` lists what was just done on the Mac, so a follow-up such as "the other one" reads as an order."""
    heard = f"Assistant: {last_line[-_LAST_LINE_CHARS:]}\nUser: {said}" if last_line else f"User: {said}"
    heard = f"{recent}\n{heard}" if recent else heard
    return brain.classify_setting(GATE_PROMPT, heard, max_tokens=4).lower().startswith("do")


def is_order_incomplete(brain: LocalBrain, said: str, done_so_far: str) -> bool:
    """Whether `said` still has an unfinished step after `done_so_far` opened an app or website."""
    return brain.classify_setting(ORDER_COMPLETE_PROMPT, f"Order: {said}\nDone so far: {done_so_far}", max_tokens=3).lower().startswith("more")


def tools_prompt(apps: Apps | None, projects: str, purposes: Mapping[str, str] | None = None) -> str:
    if apps is None:
        app_block = ""
    else:
        running = ", ".join(app.name for app in apps.running)
        seen: set[str] = set()
        installed_items: list[str] = []
        tags = purposes or {}
        for app in apps.installed:
            if app.bundle in seen or app.bundle.startswith("com.apple."):
                continue
            seen.add(app.bundle)
            purpose = tags.get(app.bundle, "")
            show_purpose = purpose and purpose.lower() != app.name.lower()
            installed_items.append(f"{app.name} ({purpose})" if show_purpose else app.name)
        installed = f"Installed apps: {', '.join(installed_items)}.\n" if installed_items else ""
        windows = f"Visible windows: {' | '.join(apps.windows)}.\n" if apps.windows else ""
        tabs = (
            "Open browser tabs: "
            + " | ".join(f"{t.title} [{t.host}]" if t.title else t.host for t in apps.tabs)
            + ".\n"
            if apps.tabs
            else ""
        )
        app_block = f"Front app: {apps.front}. Running: {running}.\n{windows}{tabs}{installed}"
    return f"{TOOLS_RULES}\n\n{app_block}The user's software projects (code to build or fix, not apps to open): {projects}."


def pick_tools(
    brain: LocalBrain,
    said: str,
    last_line: str,
    apps: Apps | None,
    projects: str,
    on_screen: str = "",
    recent: str = "",
    purposes: Mapping[str, str] | None = None,
) -> list[Call]:
    """
    One call per part of the order, in its order; none when the model sees no order. `on_screen` is the control in the front
    window that fits what they said best: without it, "back to the inbox" becomes cmd+w. `recent` lists what was just done on
    the Mac: without it, "I meant the Calendar app" after a click in Chrome has nothing to correct.
    """
    order = f"{said}\n\n{_ON_SCREEN.format(on_screen[:_CONTROL_CHARS])}" if on_screen else said
    messages = [
        {"role": "system", "content": tools_prompt(apps, projects, purposes)},
        *([{"role": "assistant", "content": last_line[-_LAST_LINE_CHARS:]}] if last_line else []),
        {"role": "user", "content": f"{recent}\n\n{order}" if recent else order},
    ]
    answer = brain.chat(
        messages, max_tokens=200, temperature=0.0, cache_key=TOOLS_CACHE, slot=CLASSIFIER_SLOT, tools=TOOL_SCHEMAS
    )
    return parse_calls(answer or "")


def parse_calls(answer: str) -> list[Call]:
    """The answer's `<tool_call>` blocks. Raises `ValueError` when one can't be read: half an order is not carried out."""
    calls = []
    for block in re.findall(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", answer, re.DOTALL):
        try:
            call = json.loads(block)
            args = call["arguments"]
            if not isinstance(args, dict) or not args:
                raise ValueError("empty arguments")
            name = call["name"]
            if name == Tool.MEDIA.value and "action" in args:
                raw_target = str(args.get("on") or args.get("website") or args.get("url") or "").strip()
                target = "" if raw_target.lower() == "player" else raw_target
                calls.append(Call(Tool.MEDIA, str(args["action"]).strip(), target))
            else:
                ((argument, value),) = args.items()
                calls.append(Call(Tool(name) if name in Tool else _BY_ARGUMENT[argument], str(value).strip()))
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"unreadable tool call ({type(exc).__name__})") from exc
    return calls

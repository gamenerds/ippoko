"""Does what the user orders on their Mac, and asks before anything that deletes, sends or pays."""

from __future__ import annotations

import logging
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from ippoko import computer_use
from ippoko.audio import canonical_volume_spec
from ippoko.cancel import check_cancelled
from ippoko.computer_use import NotDone
from ippoko.config import IppokoConfig
from ippoko.mac import guard
from ippoko.mac.actions import ACTIONS_PROMPT, is_listed_key, names_keys, pick_action, read_combo
from ippoko.mac.app_catalog import AppCatalog
from ippoko.mac.apps import match_app
from ippoko.mac.danger_prompt import DANGER_PROMPT
from ippoko.mac.gesture import Gesture, read_gesture
from ippoko.mac.guard import Answer, Spot
from ippoko.mac.link import App, Apps, ClickKind, MacError, MacLink, MacLinkError, Screen
from ippoko.mac.pick import COPY_CACHE, NUMBER_CACHE, copy_prompt, number_prompt, pick
from ippoko.mac.screen_list import Line, list_controls
from ippoko.mac.tools import (
    GATE_PROMPT,
    HUB_TOOLS,
    MEDIA_ACTIONS,
    TOOL_SCHEMAS,
    TOOLS_CACHE,
    Call,
    Tool,
    is_order,
    is_order_incomplete,
    pick_tools,
    tools_prompt,
)
from ippoko.music import control_player

if TYPE_CHECKING:
    from ippoko.local_llm import LocalBrain

log = logging.getLogger("ippoko.mac")

QUESTION_LASTS_S = 60
_ANSWER_WORDS = 3  # so few words after a question, such as "yeah do it", answer it and name nothing on the screen
_MANY_QUITS = 3  # "close everything" lists every app that runs
_SOUND = re.compile(r"\b(?:volume|sound|loud\w*|quiet\w*)\b", re.IGNORECASE)
_CLICK = re.compile(r"\b(?:click|tap|drag)\b", re.IGNORECASE)
_FRONT = re.compile(r"\b(?:it|this|that|these|those|one)\b", re.IGNORECASE)  # what they are looking at
_DICTATION = re.compile(r"\W*(?:(?:ok|okay|please|now)\W+)*(?:(type)(?: in| out)?|write(?: down| out)?(?! (?:in|into|on|to|under)\b))\W+(.+)", re.IGNORECASE | re.DOTALL)
_JOINS = re.compile(r"[,;]|\b(?:and|then|also|plus|after|before)\b", re.IGNORECASE)  # between the parts of an order
FRONT_WAIT_S = 5.0  # an app that was just opened has this long to come to the front and show a window before the next step
_SETTLE_MAX_MS = {Tool.OPEN_URL: 2500, Tool.OPEN_APP: 2500}  # the screen has this long to hold still before the next step reads it
_SETTLE_DEFAULT_MAX_MS = 800
_SETTLE_S = {Tool.OPEN_URL: 2.0, Tool.OPEN_APP: 1.5}  # the wait when the app can't see the screen; a page or cold app needs longer than a click
_SETTLE_DEFAULT_S = 0.4
_MAX_FOLLOWUPS = 5  # bounded observe-then-act rounds (e.g. open -> click search -> type -> enter -> click result)
_CONTINUABLE = frozenset((Tool.OPEN_APP, Tool.OPEN_URL, Tool.MOUSE, Tool.TYPE_TEXT, Tool.PRESS_KEYS, Tool.MENU))
_RECENT_CHARS = 200

_WHY = {
    MacError.NO_WINDOW: "the app in front shows no window",
    MacError.CHANGED: "the screen changed in the meantime",
    MacError.COVERED: "another window is on top of it",
    MacError.NO_FIELD: "the cursor isn't in a text field",
    MacError.NOT_FOUND: "macOS doesn't know that one",
    MacError.STILL_OPEN: "it is still open, perhaps asking about unsaved work",
    MacError.FAILED: "macOS refused",
    MacError.NO_ANSWER: "Ippoko.app didn't answer",
}
_TRY = {
    Tool.OPEN_APP: "open {}",
    Tool.QUIT_APP: "quit {}",
    Tool.OPEN_URL: "open {}",
    Tool.PRESS_KEYS: "press {}",
    Tool.TYPE_TEXT: 'type "{}"',
    Tool.SET_VOLUME: "set the volume to {}",
    Tool.MEDIA: "tell the music to {}",
    Tool.MOUSE: "{}",
    Tool.MENU: 'use menu "{}"',
    Tool.NOTES: "{}",
    Tool.START_BUILD: "have this built: {}",
    Tool.MESSAGE_BUILD: 'pass on "{}"',
    Tool.ANSWER: 'answer "{}"',
}
_CLICKED = {ClickKind.CLICK: "Clicked", ClickKind.DOUBLE: "Double-clicked", ClickKind.RIGHT: "Right-clicked"}
_MEDIA_BUTTON = {"play": 'Click the "Play" button', "pause": 'Click the "Pause" button', "next": 'Click the "Next" button', "previous": 'Click the "Previous" button'}


@dataclass(frozen=True)
class Place:
    app: str
    bundle: str
    window: str


@dataclass(frozen=True)
class Press:
    """Click this control, if it is still the same one in the same surroundings."""

    line: str
    spot: Spot
    kind: ClickKind
    from_ocr: bool = False


@dataclass(frozen=True)
class Keys:
    combo: str


@dataclass(frozen=True)
class Quit:
    app: App


@dataclass(frozen=True)
class Point:
    """Let the pointer model do this gesture."""

    gesture: Gesture


@dataclass(frozen=True)
class Menu:
    item: str


type Act = Press | Keys | Quit | Point | Menu


@dataclass(frozen=True)
class Asking:
    """The open question: only a yes to it, in time and at the same place, does `act`."""

    question: str
    act: Act
    place: Place | None  # None when no Ippoko.app is connected to say
    until: float
    left: tuple[Call, ...] = ()  # the parts of the order after this one


@dataclass(frozen=True)
class Report:
    """What became of an order."""

    lines: tuple[str, ...] = ()  # one per step, for the chat model to speak from
    question: str = ""  # to say word for word instead of a reply
    volume: str = ""  # the volume change that was made
    ask_planner: bool = False  # whether the hub's planner still has to look at what they said
    unmet: bool = False  # an order that nothing here fits
    silent: bool = False  # it was all done on screen, with nothing left to say
    failed: bool = False  # a Mac step failed, timed out, or was stopped partway


class MacControl:
    def __init__(
        self,
        config: IppokoConfig,
        brain: LocalBrain,
        link: MacLink,
        *,
        set_volume: Callable[[str], str],
        projects: Callable[[], str],
        on_status: Callable[[str], None] = lambda _s: None,
        clock: Callable[[], float] = time.monotonic,
        pause: Callable[[float], None] = time.sleep,
    ) -> None:
        self._config, self._brain, self._link = config, brain, link
        self._set_volume, self._projects, self._on_status = set_volume, projects, on_status
        self._clock, self._pause = clock, pause
        self._asking: Asking | None = None
        self._recent: deque[tuple[float, str, str]] = deque(maxlen=4)  # (when, what they said, what was done); never logged
        self._turn_began = threading.Event()
        self._preparing = threading.Lock()
        self._catalog = AppCatalog(config, brain)

    # --- Ahead of the order ------------------------------------------------------------------------

    def warm_app_catalog(self) -> None:
        """Tag any newly installed apps in the background once the utility model is ready."""
        if (apps := self._apps()) is not None:
            self._catalog.refresh_async(apps.installed, stop=self._turn_began.is_set)

    def prepare(self) -> None:
        """Read what the next order will need into the tools model's cache while the user still talks. Stops once a turn begins."""
        if not self._preparing.acquire(blocking=False):
            return
        try:
            self._turn_began.clear()
            apps, stop = self._apps(), self._turn_began.is_set
            if apps is not None:
                self._catalog.refresh_async(apps.installed, stop=stop)
            self._brain.warm(GATE_PROMPT, cache_key=GATE_PROMPT, stop=stop)
            self._brain.warm(ACTIONS_PROMPT, cache_key=ACTIONS_PROMPT, stop=stop)
            self._brain.warm(
                tools_prompt(apps, self._projects(), self._catalog.snapshot()),
                cache_key=TOOLS_CACHE,
                stop=stop,
                tools=TOOL_SCHEMAS,
            )
            screen = self._link.read_screen()
            if screen.labelled:
                lines = list_controls(screen)
                self._brain.warm(number_prompt(lines), cache_key=NUMBER_CACHE, stop=stop)
                self._brain.warm(copy_prompt(lines), cache_key=COPY_CACHE, stop=stop)
                self._brain.warm(DANGER_PROMPT, cache_key=DANGER_PROMPT, stop=stop)
        except MacLinkError as exc:
            log.debug("Nothing to prepare for: %s", exc.error.value)
        finally:
            self._preparing.release()

    # --- The open question -------------------------------------------------------------------------

    def drop_question(self, *, unless: str = "") -> None:
        if (asking := self._asking) is not None and asking.question != unless:
            self._asking = None

    def _answer(self, said: str) -> Report | None:
        """Settle the open question with what they said next. None when there was none, or they said something else."""
        asking, self._asking = self._asking, None
        if asking is None or self._clock() >= asking.until:
            return None
        answer = guard.read_answer(self._brain, asking.question, said, self._config.assistant.name)
        log.info("Answer to the open question: %s", answer.value)
        if answer is Answer.OTHER:
            return None
        if answer is Answer.NO:
            return Report((f'Asked "{asking.question}" and they said no, so it was not done.', *_left_undone(asking.left)))
        line, done = self._attempt(lambda: self._carry_out(asking), "do what they said yes to")
        return Report((line, *_left_undone(asking.left)), silent=done and not asking.left, failed=not done)

    def _carry_out(self, asking: Asking) -> str:
        changed = "The screen changed after the question, so nothing was done."
        if asking.place is None:
            here, screen = None, None
        else:
            here, screen = self._look()
        if here != asking.place:
            raise NotDone(changed)
        match asking.act:
            case Point(gesture):
                return computer_use.run(gesture.text, self._config)
            case Keys(combo):
                return self._press_keys(combo, here.app)
            case Quit(app):
                return self._quit(app)
            case Menu(item):
                return self._use_menu(item, here.app)
            case Press(text, spot, kind, from_ocr):
                target_screen = self._link.read_ocr() if from_ocr else screen
                if target_screen is None:
                    raise NotDone(changed)
                for line in list_controls(target_screen):
                    if line.text == text and guard.look_around(line, target_screen) == spot:
                        return self._click(target_screen, line, kind)
                raise NotDone(changed)

    # --- What was just done -----------------------------------------------------------------------

    def clear_recent(self) -> None:
        self._recent.clear()

    def _recent_note(self) -> str:
        """Last few Mac actions with their age, so the models judge whether a follow-up refers to them; empty when none."""
        if not self._recent:
            return ""
        now = self._clock()
        lines = [f'- ({_age(now - at)}) User: "{said}" -> {done}' for at, said, done in self._recent]
        return "Recent Mac actions:\n" + "\n".join(lines)

    # --- Orders ------------------------------------------------------------------------------------

    def handle(self, said: str, last_line: str) -> Report:
        """Do what they ordered, after `last_line` from the assistant. May raise before anything was done, never after."""
        report = self._handle(said, last_line)
        if report.lines:
            self._recent.append((self._clock(), said[:_RECENT_CHARS], " ".join(report.lines)[:_RECENT_CHARS]))
        return report

    def _handle(self, said: str, last_line: str) -> Report:
        self._turn_began.set()
        if (settled := self._answer(said)) is not None:
            return settled
        recent = self._recent_note()
        if not is_order(self._brain, said, last_line, recent):
            log.info("Order or talk: talk")
            return Report(ask_planner=True)
        calls, fits = self._decide(said, last_line, recent)
        log.info("Order or talk: order for %s", ", ".join(call.tool.value for call in calls) or ("a button" if fits else "no tool"))
        if fits is not None and (kind := _click_meant(calls)) is not None:
            report = self._press_for(said, *fits, kind)
            if report.silent:
                return self._continue_order(said, list(report.lines), report.volume, Tool.MOUSE, None, Call(Tool.MOUSE, fits[1].text))
            return report
        steps = [call for call in calls if call.tool not in HUB_TOOLS]
        unnamed = [call for call in steps if call.tool is Tool.QUIT_APP and _is_guess(call, said)]
        if len(unnamed) > _MANY_QUITS:
            return Report((f"Nothing was done: that would quit {len(unnamed)} apps. Ask which ones they mean.",))
        if not calls:
            return Report(ask_planner=True, unmet=True)
        return self._run(steps, tuple(call for call in calls if call.tool in HUB_TOOLS), said)

    def _decide(self, said: str, last_line: str, recent: str) -> tuple[list[Call], tuple[Screen, Line] | None]:
        """The tool calls for an order, and the control in front of them that fits it best."""
        fits = self._find_on_screen(said, last_line, recent)
        try:
            on_screen = fits[1].text if fits else ""
            calls = pick_tools(
                self._brain, said, last_line, self._apps(), self._projects(), on_screen, recent, purposes=self._catalog.snapshot()
            )
        except ValueError as exc:  # it says nothing against the button or an everyday action
            log.info("Tools: %s", exc)
            calls = []
        if text := _dictated(calls, said):
            return [Call(Tool.TYPE_TEXT, text)], fits
        if _may_be_everyday(calls, said, fits is not None):
            calls = _settle(calls, pick_action(self._brain, said))
        return calls, fits

    def _find_on_screen(self, said: str, last_line: str, recent: str) -> tuple[Screen, Line] | None:
        """The front window and the control in it that fits their words best, if one does."""
        if last_line.rstrip().endswith("?") and len(said.split()) <= _ANSWER_WORDS:
            return None
        try:
            _, screen = self._look()
        except MacLinkError as exc:
            log.debug("No screen to look at: %s", exc.error.value)
            return None
        if screen is None or not screen.labelled or (line := pick(self._brain, list_controls(screen), said, recent)) is None:
            return None
        return screen, line

    def _press_for(self, said: str, screen: Screen, line: Line, kind: ClickKind) -> Report:
        check_cancelled()
        outcome, done = self._attempt(lambda: self._press(screen, line, kind, said), "click that")
        if isinstance(outcome, Asking):
            return self._open_question(outcome)
        log.info("Button for the order: %s", "pressed" if done else "not pressed")
        return Report((outcome,), silent=done, failed=not done)

    def _open_question(self, asking: Asking) -> Report:
        self._asking = asking
        return Report(question=asking.question)

    def _run(self, steps: list[Call], for_planner: tuple[Call, ...], said: str, *, allow_followup: bool = True) -> Report:
        """Do the steps in order, then leave the planner its part. After one that failed or needs a yes, all the rest is left undone."""
        lines: list[str] = []
        volume = ""
        reads_screen = any(call.tool is Tool.ANSWER for call in for_planner)  # the answer needs what the steps brought up
        last_opened_app: App | None = None
        for i, call in enumerate(steps):
            check_cancelled()
            more, left = i + 1 < len(steps) or reads_screen, (*steps[i + 1 :], *for_planner)
            if call.tool is Tool.OPEN_APP:
                outcome, done, last_opened_app = self._open_app_step(call.value, more=more)
            else:
                outcome, done = self._attempt(lambda call=call, more=more: self._do(call, said, more=more), _TRY[call.tool].format(call.value))
            if isinstance(outcome, Asking):
                log.info("Step %d of %d (%s): asked first", i + 1, len(steps), call.tool.value)
                return replace(self._open_question(replace(outcome, left=left)), volume=volume)
            log.info("Step %d of %d (%s): %s", i + 1, len(steps), call.tool.value, "done" if done else "not done")
            lines.append(outcome)
            if not done:
                return Report((*lines, *_left_undone(left)), volume=volume, failed=True)
            if call.tool is Tool.SET_VOLUME:
                volume = _volume_spec(call.value)
            if more:
                self._settle(call.tool, call)
        if allow_followup and not for_planner and steps and steps[-1].tool in _CONTINUABLE:
            return self._continue_order(said, lines, volume, steps[-1].tool, last_opened_app, steps[-1], initial_steps=steps)
        return Report(tuple(lines), volume=volume, ask_planner=bool(for_planner), silent=not for_planner)

    def _open_app_step(self, value: str, *, more: bool) -> tuple[str, bool, App | None]:
        opened: list[App] = []

        def run() -> str:
            apps = self._link.apps()
            app = _the_one(value, match_app(value, (*apps.running, *apps.installed), apps.running), "opened")
            self._on_status(f"Opening {app.name}...")
            self._link.open_app(app.bundle)
            opened.append(app)
            if more:
                self._on_status(f"Waiting for {app.name}...")
                self._wait_for_front(app)
            return f"Opened {app.name}."

        outcome, done = self._attempt(run, _TRY[Tool.OPEN_APP].format(value))
        return str(outcome), done, (opened[0] if opened else None)

    def _continue_order(
        self,
        said: str,
        lines: list[str],
        volume: str,
        last_tool: Tool,
        last_opened_app: App | None,
        last_call: Call | None = None,
        initial_steps: list[Call] = (),
    ) -> Report:
        """Observe the updated screen and carry out remaining steps of `said`, up to `_MAX_FOLLOWUPS` rounds."""
        opened_apps: set[str] = {c.value.lower() for c in initial_steps if c.tool is Tool.OPEN_APP}
        if last_opened_app is not None:
            opened_apps.add(last_opened_app.name.lower())
        opened_urls: set[str] = {c.value.lower().rstrip("/") for c in initial_steps if c.tool is Tool.OPEN_URL}
        typed_texts: set[str] = {c.value.lower() for c in initial_steps if c.tool is Tool.TYPE_TEXT}
        clicked_controls: set[tuple[str, str, str]] = set()
        if last_tool is Tool.MOUSE and last_call is not None:
            clicked_controls.add(("", "", last_call.value))

        for _ in range(_MAX_FOLLOWUPS):
            check_cancelled()
            done_summary = " ".join(lines)
            if not is_order_incomplete(self._brain, said, done_summary):
                break
            log.info("Order continues after %s", last_tool.value)
            if last_tool is Tool.OPEN_APP and last_opened_app is not None:
                self._on_status(f"Waiting for {last_opened_app.name}...")
                wait_outcome, wait_ok = self._attempt(lambda: self._wait_for_front(last_opened_app), f"wait for {last_opened_app.name}")
                if not wait_ok:
                    return Report((*lines, str(wait_outcome)), volume=volume, failed=True)
            self._settle(last_tool, last_call)
            step_recent = f'Recent Mac actions:\n- (just now) User: "{said}" -> {done_summary}'
            fits = self._find_on_screen(said, "", step_recent)
            if fits is not None and (
                (fits[0].app, fits[0].window, fits[1].text) in clicked_controls
                or (fits[1].control.kind == "field" and f'Clicked {_called(fits[1])} in {fits[0].app}.' in lines)
            ):
                fits = None
            on_screen = fits[1].text if fits else ""
            try:
                next_calls = pick_tools(
                    self._brain, said, "", self._apps(), self._projects(), on_screen, step_recent, purposes=self._catalog.snapshot()
                )
            except ValueError as exc:
                log.info("Follow-up tools: %s", exc)
                next_calls = []
            next_calls = [
                c for c in next_calls
                if not (c.tool is Tool.OPEN_APP and c.value.lower() in opened_apps)
                and not (c.tool is Tool.OPEN_URL and c.value.lower().rstrip("/") in opened_urls)
                and not (c.tool is Tool.TYPE_TEXT and c.value.lower() in typed_texts)
            ]
            if fits is not None and (kind := _click_meant(next_calls)) is not None:
                click_report = self._press_for(said, *fits, kind)
                if click_report.question:
                    return replace(click_report, volume=volume)
                lines.extend(click_report.lines)
                if click_report.failed:
                    return replace(click_report, lines=tuple(lines), volume=volume)
                clicked_controls.add((fits[0].app, fits[0].window, fits[1].text))
                last_tool, last_opened_app, last_call = Tool.MOUSE, None, Call(Tool.MOUSE, fits[1].text)
                continue
            next_steps = [c for c in next_calls if c.tool not in HUB_TOOLS]
            next_planner = tuple(c for c in next_calls if c.tool in HUB_TOOLS)
            if not next_steps and not next_planner:
                break
            if len(next_steps) == 1 and next_steps[0] == last_call and not next_planner:
                break
            for c in next_steps:
                if c.tool is Tool.OPEN_APP:
                    opened_apps.add(c.value.lower())
                elif c.tool is Tool.OPEN_URL:
                    opened_urls.add(c.value.lower().rstrip("/"))
                elif c.tool is Tool.TYPE_TEXT:
                    typed_texts.add(c.value.lower())
            follow = self._run(next_steps, next_planner, said, allow_followup=False)
            volume = follow.volume or volume
            if follow.question:
                return replace(follow, volume=volume)
            lines.extend(follow.lines)
            if follow.failed or follow.ask_planner:
                return replace(follow, lines=tuple(lines), volume=volume)
            last_call = next_steps[-1]
            last_tool = last_call.tool
            last_opened_app = None
            if last_tool not in _CONTINUABLE:
                break
        return Report(tuple(lines), volume=volume, silent=True)

    def _settle(self, tool: Tool, call: Call | None = None) -> None:
        """Wait for what `tool` did to show, so the next step doesn't read the old screen."""
        submits = tool is Tool.PRESS_KEYS and call is not None and read_combo(call.value) == "return"
        max_ms = 2500 if submits else _SETTLE_MAX_MS.get(tool, _SETTLE_DEFAULT_MAX_MS)
        fallback_s = 1.5 if submits else _SETTLE_S.get(tool, _SETTLE_DEFAULT_S)
        try:
            self._link.wait_settle(max_ms)
        except MacLinkError as exc:
            log.debug("Can't see the screen settle: %s", exc.error.value)
            self._pause(fallback_s)

    def _attempt[T](self, step: Callable[[], T], what: str) -> tuple[T | str, bool]:
        """What a step returned and True, or the line that says why it didn't happen and False."""
        try:
            return step(), True
        except NotDone as exc:
            return str(exc), False
        except MacLinkError as exc:
            log.info("Ippoko.app answered %s", exc.error.value)
            if exc.error is MacError.NO_PERMISSION:
                return computer_use.blocked_line(("screen_recording" if exc.detail == "screen_recording" else "accessibility",)), False
            return f"Couldn't {what}: {_WHY[exc.error]}.", False
        except Exception as exc:
            log.warning("A step failed (%s)", type(exc).__name__)
            return f"Couldn't {what}: something went wrong.", False

    def _do(self, call: Call, said: str, *, more: bool) -> str | Asking:
        """`more`: another step follows, and needs this one to have taken effect."""
        value = call.value
        match call.tool:
            case Tool.OPEN_APP:
                apps = self._link.apps()
                app = _the_one(value, match_app(value, (*apps.running, *apps.installed), apps.running), "opened")
                self._link.open_app(app.bundle)
                if more:
                    self._wait_for_front(app)
                return f"Opened {app.name}."
            case Tool.QUIT_APP:
                apps = self._link.apps()
                if not (found := match_app(value, apps.running)) and (closed := match_app(value, apps.installed)):
                    raise NotDone(f"{closed[0].name} isn't open, so there was nothing to quit.")
                app = _the_one(value, found, "quit")
                if _is_guess(replace(call, value=app.name), said):
                    here, _ = self._look()
                    return self._ask(f"Quit {app.name}?", Quit(app), here)
                return self._quit(app)
            case Tool.OPEN_URL:
                address = urlsplit(value)
                if address.scheme not in ("http", "https") or not address.hostname:
                    raise NotDone("That isn't a web address, so nothing was opened.")
                self._on_status("Opening website...")
                self._link.open_url(value)
                return f"Opened {address.hostname.removeprefix('www.')} in the browser."
            case Tool.PRESS_KEYS:
                combo = read_combo(value)
                named = names_keys(said, combo)
                if not is_listed_key(combo) and not named:
                    raise NotDone("Ippoko doesn't know the shortcut for that, so no key was pressed.")
                if combo == "cmd+q" and not named and "quit" not in _words(said):
                    here, _ = self._look()
                    return self._ask(f"Quit {here.app}?", Keys(combo), here)
                front = self._link.apps().front
                sends = combo == "return" and not named and guard.wants(self._brain, said)  # "send it"
                if sends or guard.keys_are_dangerous(self._brain, combo, front):
                    here, _ = self._look()
                    return self._ask(guard.keys_question(combo, here.app), Keys(combo), here)
                return self._press_keys(combo, front)
            case Tool.TYPE_TEXT:
                self._on_status("Typing...")
                self._link.type_text(" ".join(value.splitlines()))  # a line break would send a chat message
                return f'Typed "{value}".'
            case Tool.SET_VOLUME:
                spec = _volume_spec(value)
                if not spec:
                    raise NotDone(f'"{value}" isn\'t a volume, so the volume stayed as it was.')
                return self._set_volume(spec)
            case Tool.MEDIA:
                return self._control_media(value, call.target, said)
            case Tool.MOUSE:
                self._on_status("Clicking on screen...")
                return self._use_mouse(value, said)
            case Tool.MENU:
                self._on_status("Using menu...")
                spot = Spot(value, "menu item", (), ())
                if not guard.is_dangerous(self._brain, spot):
                    return self._use_menu(value, self._link.apps().front)
                if not self._asked_for(said, spot):
                    raise NotDone(f'The menu command "{value}" can\'t be taken back, and they didn\'t clearly ask for that, so nothing was done.')
                here, _ = self._look()
                return self._ask(f'Use menu "{value}" in {here.app}?', Menu(value), here)
        raise AssertionError(call.tool)

    def _control_media(self, action: str, target: str = "", said: str = "") -> str | Asking:
        action = "next" if action == "skip" else action  # the model repeats "skip this song"
        if action not in MEDIA_ACTIONS:
            raise NotDone("That isn't something a music player can do, so nothing changed.")
        self._on_status("Controlling playback...")
        if target and target.lower() not in ("player", "spotify", "music", "apple music"):
            url = target if "://" in target else (f"https://{target}" if "." in target and " " not in target else "")
            address = urlsplit(url) if url else None
            if address and address.scheme in ("http", "https") and address.hostname:
                site = address.hostname.removeprefix("www.")
                try:
                    self._link.open_url(url, reuse_only=True)
                except MacLinkError as exc:
                    if exc.error is MacError.NOT_FOUND:
                        raise NotDone(f"{site} isn't open in the browser, so there's nothing to {action}.") from None
                    raise
                self._settle(Tool.OPEN_URL)
                return self._use_mouse(_MEDIA_BUTTON[action], said)
            apps = self._apps()
            if apps is not None and (found := match_app(target, (*apps.running, *apps.installed), apps.running)):
                app = found[0]
                self._on_status(f"Opening {app.name}...")
                self._link.open_app(app.bundle)
                self._wait_for_front(app)
                self._settle(Tool.OPEN_APP)
                return self._use_mouse(_MEDIA_BUTTON[action], said)
            raise NotDone(f"Couldn't find {target} to {action} it, so nothing changed.")
        if (player := control_player(action)) is None:
            self._link.media("play" if action == "pause" else action)  # the play key also pauses
            return f"Pressed the {'play and pause' if action in ('play', 'pause') else action} media key."
        app, took_it = player
        if not took_it:
            raise NotDone(f"{app} didn't take the command, so the music is as it was.")
        return f"Told {app}: {action}."

    # --- The mouse ---------------------------------------------------------------------------------

    def _use_mouse(self, instruction: str, said: str) -> str | Asking:
        gesture = read_gesture(instruction)
        if gesture is None:
            raise NotDone("Couldn't tell which one thing to click, drag or scroll, so nothing was done.")
        if gesture.plain_scroll:
            try:
                self._link.scroll(gesture.plain_scroll)
                return f"Scrolled {'to the ' if gesture.plain_scroll in ('top', 'bottom') else ''}{gesture.plain_scroll}."
            except MacLinkError as exc:
                if exc.error is not MacError.NO_ANSWER:
                    raise
        try:
            here, screen = self._look()
        except MacLinkError as exc:
            if exc.error is not MacError.NO_ANSWER:
                raise
            here, screen = None, None
        if gesture.click is not None and screen is not None and screen.labelled:
            line = pick(self._brain, list_controls(screen), gesture.text, self._recent_note())
            check_cancelled()
            if line is not None:
                return self._press(screen, line, gesture.click, said)
        if gesture.click is not None and here is not None and (ocr := self._read_ocr()) is not None and ocr.labelled:
            line = pick(self._brain, list_controls(ocr), gesture.text, self._recent_note())
            check_cancelled()
            if line is not None:
                return self._press(ocr, line, gesture.click, said, from_ocr=True)
        if gesture.click is not None and screen is not None and screen.labelled and computer_use.unavailable_reason(self._config):
            raise NotDone(f"Nothing on the screen in {screen.app} fits that, so nothing was clicked.")
        return self._point(gesture, here, said)  # such as an icon with no name

    def _read_ocr(self) -> Screen | None:
        """Vision OCR labels of the front window, or None when unavailable and the pointer model can try."""
        try:
            return self._link.read_ocr()
        except MacLinkError as exc:
            if exc.error is MacError.NO_PERMISSION and computer_use.unavailable_reason(self._config):
                raise  # nothing else here can find it, so they should hear what to turn on
            if exc.error not in (MacError.NOT_FOUND, MacError.NO_WINDOW, MacError.NO_PERMISSION):
                raise
            log.info("No OCR text to read: %s", exc.error.value)
            return None

    def _press(self, screen: Screen, line: Line, kind: ClickKind, said: str, *, from_ocr: bool = False) -> str | Asking:
        """Click it, or ask first when that can't be taken back."""
        spot = guard.look_around(line, screen)
        if kind is ClickKind.RIGHT or not guard.is_dangerous(self._brain, spot):
            return self._click(screen, line, kind)
        if self._asked_for(said, spot):
            return self._ask(guard.click_question(line, spot), Press(line.text, spot, kind, from_ocr=from_ocr), _place(screen))
        raise NotDone(
            f"Nothing was clicked: the closest match in {screen.app} was {_called(line)}, which can't be taken back, and they didn't "
            "clearly ask for that."
        )

    def _click(self, screen: Screen, line: Line, kind: ClickKind) -> str:
        self._on_status(f"Clicking in {screen.app}...")
        self._link.click(screen.snapshot, line.control.id, kind)
        return f"{_CLICKED[kind]} {_called(line)} in {screen.app}."

    def _point(self, gesture: Gesture, here: Place | None, said: str) -> str | Asking:
        if computer_use.unavailable_reason(self._config):
            where = here.app if here is not None else "The app in front"
            raise NotDone(
                f"Nothing was clicked: {where} doesn't share its button names with Ippoko, and this Mac has too little memory for "
                "the model that finds them by eye."
                if gesture.click
                else "Nothing was done: this Mac has too little memory for the model that drags and scrolls to things."
            )
        can_undo = gesture.click is ClickKind.RIGHT or gesture.verb == "Scroll"
        if not can_undo and (re.search(r"\b(?:trash|bin)\b", gesture.text, re.IGNORECASE) or guard.wants(self._brain, said)):
            return self._ask(f"{gesture.text}?", Point(gesture), here)
        return computer_use.run(gesture.text, self._config)

    # --- Helpers -----------------------------------------------------------------------------------

    def _asked_for(self, said: str, spot: Spot) -> bool:
        return guard.names(said, spot) or guard.wants(self._brain, said)

    def _ask(self, question: str, act: Act, place: Place | None) -> Asking:
        return Asking(question, act, place, self._clock() + QUESTION_LASTS_S)

    def _quit(self, app: App) -> str:
        self._link.quit_app(app.bundle)
        return f"Quit {app.name}."

    def _use_menu(self, item: str, app: str) -> str:
        return f'Used "{self._link.menu(item)}" in {app}.'

    def _press_keys(self, combo: str, app: str) -> str:
        self._link.press_keys(combo)
        return f"Pressed {combo} in {app}."

    def _look(self) -> tuple[Place, Screen | None]:
        """Where the user is, and the front window when there is one."""
        try:
            screen = self._link.read_screen()
            return _place(screen), screen
        except MacLinkError as exc:
            if exc.error is not MacError.NO_WINDOW:
                raise
            return Place(self._link.apps().front, "", ""), None

    def _apps(self) -> Apps | None:
        """None when no Ippoko.app is there to ask."""
        try:
            return self._link.apps()
        except MacLinkError as exc:
            log.debug("No list of apps: %s", exc.error.value)
            return None

    def _wait_for_front(self, app: App) -> None:
        deadline = self._clock() + FRONT_WAIT_S
        while self._link.apps().front != app.name:
            if self._clock() >= deadline:
                raise NotDone(f"Opened {app.name}, but it didn't come to the front.")
            self._pause(0.1)
        # A cold-launched app can become frontmost before its window appears.
        while self._clock() < deadline:
            try:
                if self._link.read_screen().app == app.name:
                    return
            except MacLinkError as exc:
                if exc.error is not MacError.NO_WINDOW:
                    return
            self._pause(0.15)


def _click_meant(calls: list[Call]) -> ClickKind | None:
    """How to click the control that fits the order, when a click is all of it; None when the order is for something else."""
    if not calls:  # the model may see no tool for "sort by date"
        return ClickKind.CLICK
    if len(calls) > 1 or calls[0].tool is not Tool.MOUSE:
        return None
    gesture = read_gesture(calls[0].value)
    return ClickKind.CLICK if gesture is None else gesture.click


def _dictated(calls: list[Call], said: str) -> str:
    """The text after "type" or "write" when the model took it for an order of its own, as in "type copy that, see you soon"."""
    if (found := _DICTATION.fullmatch(said)) is None:
        return ""
    tools = {call.tool for call in calls}
    if found[1]:
        elsewhere = {Tool.OPEN_APP, Tool.OPEN_URL, Tool.MOUSE}  # "type hello in Slack" goes there first
        misread = Tool.TYPE_TEXT not in tools or (not _JOINS.search(said) and not tools <= {Tool.TYPE_TEXT, *elsewhere})
    else:  # "write" may also be about a note, code or a button such as "Write a review"
        misread = bool(tools) and tools <= {Tool.PRESS_KEYS, Tool.SET_VOLUME, Tool.MEDIA, Tool.QUIT_APP}
    return found[2] if misread else ""


def _may_be_everyday(calls: list[Call], said: str, fits: bool) -> bool:
    """Whether the list of everyday actions should have a say: no tool was found, or one the model tends to make up."""
    if _DICTATION.fullmatch(said):
        return False
    if len(calls) != 1:  # for "okay send", the model may copy the two calls of its own example
        return not calls or (not _JOINS.search(said) and all(_is_guess(call, said) for call in calls))
    match calls[0].tool:
        case Tool.MEDIA:
            return not calls[0].target
        case Tool.SET_VOLUME:
            return not _SOUND.search(said)
        case Tool.TYPE_TEXT:
            return True
        case Tool.QUIT_APP:
            return _is_guess(calls[0], said) and bool(_FRONT.search(said))
        case Tool.PRESS_KEYS | Tool.MENU:
            return _is_guess(calls[0], said)
        case Tool.MOUSE:
            gesture = read_gesture(calls[0].value)
            if gesture is None or gesture.click is not None:
                return not fits and not _CLICK.search(said)
            return gesture.verb == "Scroll" and (gesture.target.isdisjoint(_words(said)) or "scroll" not in said.lower())
    return False


def _is_guess(call: Call, said: str) -> bool:
    """Keys, an app or a menu command that they didn't name."""
    if call.tool is Tool.PRESS_KEYS:
        return not names_keys(said, read_combo(call.value))
    if call.tool is Tool.MENU:
        return not _words(call.value) <= _words(said)
    return call.tool in (Tool.QUIT_APP, Tool.OPEN_APP) and _words(call.value).isdisjoint(_words(said))


def _settle(calls: list[Call], everyday: list[Call] | None) -> list[Call]:
    """The calls to make, given what the list of everyday actions says."""
    if everyday is None:
        return [] if any(call.tool is Tool.PRESS_KEYS for call in calls) else calls  # a shortcut it recalled is a guess
    tools = [call.tool for call in calls]
    same = tools in ([Tool.SET_VOLUME], [Tool.MEDIA]) and tools == [call.tool for call in everyday]
    return calls if same else everyday  # the model's own call says how loud


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def _place(screen: Screen) -> Place:
    return Place(screen.app, screen.bundle, screen.window)


def _the_one(spoken: str, found: tuple[App, ...], done: str) -> App:
    if len(found) == 1:
        return found[0]
    if found:
        raise NotDone(f'"{spoken}" could be {" or ".join(app.name for app in found)}, so nothing was {done}. Ask which one they mean.')
    raise NotDone(f'No app called "{spoken}" was found on this Mac, so nothing was {done}.')


def _volume_spec(change: str) -> str:
    if re.fullmatch(r"0?\.\d+", change):  # the model's "in half"
        change = f"*{change}"
    return canonical_volume_spec({"mute": "0", "half": "*0.5", "double": "*2"}.get(change.lower(), change))


def _called(line: Line) -> str:
    return f'the "{line.name[:80]}" {line.control.kind}' if line.name else f"the {line.control.kind}"


def _age(seconds: float) -> str:
    s = max(0, int(seconds))
    if s < 5:
        return "just now"
    if s < 60:
        return f"{s}s ago"
    if s < 3600:
        return f"{s // 60}m ago"
    return f"{s // 3600}h ago"


def _left_undone(left: tuple[Call, ...]) -> list[str]:
    if not left:
        return []
    return [f"The rest of the order was not done: {', then '.join(_TRY[call.tool].format(call.value) for call in left)}."]

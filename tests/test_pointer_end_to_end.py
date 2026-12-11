"""The Dexter-1 model the worker ships drives the real worker loop on a simulated screen, on the real 30 Hz clock.

Everything but macOS itself runs: the model, the history, the play, the worker's `perform`. The screen is drawn here,
with the cursor in every frame as ScreenCaptureKit would draw it, and it records the mouse events it is sent.
"""

from __future__ import annotations

import io
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field

import pytest
from PIL import Image, ImageDraw, ImageFont

from ippoko.pointer.__main__ import BITS, perform
from ippoko.pointer.play import Button
from ippoko.pointer.protocol import Act
from ippoko.pointer.types import Outcome, PointerModel
from ippoko.pointer.view import Point, Rect

pytestmark = pytest.mark.integration

DISPLAY = Rect(0, 0, 1512, 982)
LIST = Rect(380, 300, 750, 480)
ROW_PX = 60
LINE_PX = 40
ANIMALS = ("Badger", "Camel", "Dingo", "Eagle", "Ferret", "Gecko", "Heron", "Ibis", "Jackal", "Koala", "Lemur", "Marmot", "Newt", "Otter", "Panda", "Quail")
CURSOR = ((0, 0), (0, 17), (4, 13), (7, 20), (10, 19), (7, 12), (12, 12))
BUTTONS: dict[str, tuple[Rect, tuple[int, int, int]]] = {
    "Save": (Rect(1130, 836, 140, 48), (40, 120, 230)),
    "Cancel": (Rect(950, 836, 140, 48), (200, 200, 205)),
    "Delete": (Rect(110, 836, 140, 48), (220, 60, 60)),
    "Settings": (Rect(1280, 66, 140, 48), (200, 200, 205)),
    "Search": (Rect(520, 176, 360, 48), (255, 255, 255)),
    "Report": (Rect(120, 300, 140, 48), (245, 245, 250)),
}


def _font() -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 22)
    except OSError:
        return ImageFont.load_default()


@dataclass(frozen=True)
class Press:
    button: Button
    at: Point
    clicks: int


@dataclass
class SimDesktop:
    """A screen of labelled buttons and one scrolling list. It moves its cursor where it is told and notes each press."""

    cursor_at: Point = Point(756, 600)
    scrolled_px: int = 0
    presses: list[Press] = field(default_factory=list)
    releases: list[Press] = field(default_factory=list)
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont = field(default_factory=_font)

    def displays(self) -> tuple[Rect, ...]:
        return (DISPLAY,)

    @contextmanager
    def capturing(self, display: Rect) -> Iterator[None]:
        yield

    def release_all(self) -> None:
        pass

    def cursor(self) -> Point:
        return self.cursor_at

    def move(self, to: Point, held: Button | None) -> None:
        self.cursor_at = to

    def press(self, button: Button, at: Point, clicks: int) -> None:
        self.cursor_at = at
        self.presses.append(Press(button, at, clicks))

    def release(self, button: Button, at: Point, clicks: int) -> None:
        self.cursor_at = at
        self.releases.append(Press(button, at, clicks))

    def scroll(self, at: Point, lines: int) -> None:
        if LIST.holds(at):
            furthest = len(ANIMALS) * ROW_PX - LIST.h
            self.scrolled_px = min(max(self.scrolled_px - lines * LINE_PX, 0), furthest)

    def user_moved(self) -> bool:
        return False

    def shows(self, animal: str) -> bool:
        top = ANIMALS.index(animal) * ROW_PX - self.scrolled_px
        return 0 <= top <= LIST.h - ROW_PX

    def frame(self, rect: Rect) -> bytes:
        image = Image.new("RGB", (DISPLAY.w, DISPLAY.h), (236, 236, 240))
        draw = ImageDraw.Draw(image)
        draw.rectangle([0, 0, DISPLAY.w, 36], fill=(220, 220, 225))
        for i, menu in enumerate(("File", "Edit", "View", "Window", "Help")):
            draw.text((20 + i * 90, 6), menu, fill="black", font=self.font)
        for name, (box, colour) in BUTTONS.items():
            draw.rounded_rectangle([box.x, box.y, box.x + box.w, box.y + box.h], 10, fill=colour, outline=(120, 120, 120))
            draw.text((box.x + 16, box.y + 12), name, fill="white" if colour[1] < 130 else "black", font=self.font)
        draw.rectangle([LIST.x, LIST.y, LIST.x + LIST.w, LIST.y + LIST.h], fill="white", outline=(160, 160, 160))
        for i, animal in enumerate(ANIMALS):
            top = LIST.y + i * ROW_PX - self.scrolled_px
            if LIST.y <= top <= LIST.y + LIST.h - ROW_PX:
                draw.text((LIST.x + 20, top + 18), animal, fill="black", font=self.font)
                draw.line([LIST.x, top + ROW_PX, LIST.x + LIST.w, top + ROW_PX], fill=(225, 225, 225))
        tip = self.cursor_at
        draw.polygon([(tip.x + dx, tip.y + dy) for dx, dy in CURSOR], fill="black", outline="white")
        buffer = io.BytesIO()
        image.crop((rect.x, rect.y, rect.x + rect.w, rect.y + rect.h)).save(buffer, format="JPEG", quality=50)
        return buffer.getvalue()


@pytest.fixture(scope="module")
def model() -> PointerModel:
    from ippoko.pointer.model import download_model_dir, load_pointer_model

    return load_pointer_model(download_model_dir(), bits=BITS)


@pytest.fixture(scope="module")
def model_thread() -> Iterator[ThreadPoolExecutor]:
    with ThreadPoolExecutor(1) as pool:
        yield pool


def do(instruction: str, model: PointerModel, model_thread: ThreadPoolExecutor) -> tuple[SimDesktop, Outcome]:
    desktop = SimDesktop()
    result = perform(Act("e2e", instruction, 15.0), model, model_thread, desktop)
    assert result.outcome is not Outcome.FAILED, result.detail
    return desktop, result.outcome


@pytest.mark.parametrize(
    ("instruction", "target"),
    [
        ('Click the blue "Save" button', "Save"),
        ('Click the "Cancel" button', "Cancel"),
        ('Click the red "Delete" button', "Delete"),
        ('Click the "Settings" button', "Settings"),
        ('Click the "Search" field', "Search"),
    ],
)
def test_a_click_lands_on_its_target_once(instruction, target, model, model_thread):
    desktop, outcome = do(instruction, model, model_thread)

    assert outcome is Outcome.RELEASED
    assert [(press.button, press.clicks) for press in desktop.presses] == [(Button.LEFT, 1)]
    assert BUTTONS[target][0].holds(desktop.presses[0].at), desktop.presses
    assert desktop.releases[0].at == desktop.presses[0].at


def test_a_double_click_presses_twice_on_its_target(model, model_thread):
    desktop, outcome = do('Double-click the "Report" file', model, model_thread)

    assert outcome is Outcome.RELEASED
    assert [(press.button, press.clicks) for press in desktop.presses] == [(Button.LEFT, 1), (Button.LEFT, 2)]
    assert all(BUTTONS["Report"][0].holds(press.at) for press in desktop.presses), desktop.presses


def test_a_right_click_uses_the_right_button(model, model_thread):
    desktop, outcome = do('Right-click the "Report" file', model, model_thread)

    assert outcome is Outcome.RELEASED
    assert [(press.button, press.clicks) for press in desktop.presses] == [(Button.RIGHT, 1)]
    assert BUTTONS["Report"][0].holds(desktop.presses[0].at), desktop.presses


def test_a_scroll_stops_once_its_text_shows(model, model_thread):
    desktop, outcome = do('Scroll down the list until "Otter" is visible', model, model_thread)

    assert outcome is Outcome.COMPLETE
    assert desktop.shows("Otter"), desktop.scrolled_px
    assert desktop.presses == []


def test_a_target_that_is_not_there_is_refused_without_a_click(model, model_thread):
    desktop, outcome = do('Click the "Download invoice" button', model, model_thread)

    assert outcome is Outcome.IMPOSSIBLE
    assert desktop.presses == []

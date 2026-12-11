"""The seam between the model and the loop that drives it. Same shapes as upstream Dexter's `Fire` and `FireResult`."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Protocol

import numpy as np

MODEL_REPO = "SteelmanLabs/Dexter-1-0.8B"


@dataclass(frozen=True)
class Fire:
    """One model step's input, as upstream's history window hands it over."""

    jpegs: list[bytes]  # [earlier, newest], each the capture rect's size, cursor drawn in
    states: list[list[float]]  # 60 rows of [x, y, left, right, scroll], oldest first, buttons already placed
    times: list[float]  # seconds on the loop's clock, one per state row
    task: str  # "Device: pc. Screen: WxH. Task: <instruction>"


@dataclass(frozen=True)
class FireResult:
    actions: np.ndarray  # 4 rows of [x, y, left, right, scroll], 33 ms apart
    pointer_xy: tuple[float, float]  # the target, 0..1 of the capture rect
    task_status: tuple[float, float, float]  # in progress, complete, impossible


class PointerModel(Protocol):
    def fire(self, fire: Fire) -> FireResult: ...


class ModelLoader(Protocol):
    """`ippoko.pointer.model.load_pointer_model` has this shape. `bits` quantizes the backbone's linear layers."""

    def __call__(self, model_dir: Path, *, bits: int | None = None) -> PointerModel: ...


class Outcome(StrEnum):
    """How one spoken instruction ended."""

    RELEASED = "released"  # the gesture's button came up, or its scroll was sent: the normal end
    COMPLETE = "complete"  # the model said the task is done
    IMPOSSIBLE = "impossible"  # the model said it can't be done on this screen
    TIMED_OUT = "timed_out"
    TAKEN_OVER = "taken_over"  # the user moved the mouse, so we let go
    FAILED = "failed"

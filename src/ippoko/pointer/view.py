# Ported from Steelman Labs' Dexter (Apache-2.0): server/src/dexter_model/episode.py, server/src/dexter_server/session.py
"""Where on screen the model looks: a capture rect whose image lands on a grid the model was compiled for.

Frames are one pixel per screen point, so a rect in points is also the frame's size in pixels.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Point:
    x: int
    y: int


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    w: int
    h: int

    def holds(self, point: Point) -> bool:
        return self.x <= point.x < self.x + self.w and self.y <= point.y < self.y + self.h


@dataclass(frozen=True)
class GridSpec:
    factor: int
    min_pixels: int
    max_pixels: int


Size = tuple[int, int]  # width, height

# The checkpoint's image processor: patch 16 x merge 2, shortest edge 65536, max_image_pixels 518400.
SPEC = GridSpec(32, 65536, 518400)
# Upstream's server compiles the grids of these capture sizes and fits every view onto one of them.
CAPTURE_SIZES: tuple[Size, ...] = ((1366, 768), (1280, 800), (1512, 982), (1024, 768))


class ViewNotServed(RuntimeError):
    pass


def smart_resize(height: int, width: int, spec: GridSpec) -> tuple[int, int]:
    """transformers' Qwen2-VL `smart_resize`, which the model's image processor runs on every frame."""
    if max(height, width) / min(height, width) > 200:
        raise ValueError(f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}")
    h_bar = round(height / spec.factor) * spec.factor
    w_bar = round(width / spec.factor) * spec.factor
    if h_bar * w_bar > spec.max_pixels:
        beta = math.sqrt((height * width) / spec.max_pixels)
        h_bar = max(spec.factor, math.floor(height / beta / spec.factor) * spec.factor)
        w_bar = max(spec.factor, math.floor(width / beta / spec.factor) * spec.factor)
    elif h_bar * w_bar < spec.min_pixels:
        beta = math.sqrt(spec.min_pixels / (height * width))
        h_bar = math.ceil(height * beta / spec.factor) * spec.factor
        w_bar = math.ceil(width * beta / spec.factor) * spec.factor
    return h_bar, w_bar


def native_grid(width: int, height: int, spec: GridSpec = SPEC) -> Size:
    grid_h, grid_w = smart_resize(height, width, spec)
    return grid_w, grid_h


SERVED: tuple[Size, ...] = tuple(sorted({native_grid(w, h) for w, h in CAPTURE_SIZES}))


def fit_view(display: Rect, served: Collection[Size] = SERVED) -> Rect:
    """The capture rect for a whole display: the display itself when its grid is served, else the largest crop
    (or smallest grow) of it that is, centered."""
    return fit_rect(display, display, served)


def fit_rect(wanted: Rect, display: Rect, served: Collection[Size] = SERVED, spec: GridSpec = SPEC) -> Rect:
    if native_grid(wanted.w, wanted.h, spec) in served:
        return wanted
    if not served:
        raise ValueError("no compiled grid to fit a capture to")
    size = _largest_crop_or_smallest_grow(wanted.w, wanted.h, served, spec, (display.w, display.h))
    if size is None:
        raise ViewNotServed(
            f"a {wanted.w}x{wanted.h} capture fits none of the served grids "
            f"{', '.join(f'{w}x{h}' for w, h in served)}, inside a {display.w}x{display.h} display"
        )
    return _place_centered(size, wanted, display)


def display_under(point: Point, displays: Sequence[Rect]) -> Rect:
    """The display the cursor is on, else the first (the main display)."""
    return next((display for display in displays if display.holds(point)), displays[0])


def _largest_crop_or_smallest_grow(width: int, height: int, grids: Collection[Size], spec: GridSpec, room: Size) -> Size | None:
    crops = [crop for grid in grids if (crop := _largest_crop(width, height, grid, spec))]
    if crops:
        return max(crops, key=_area)
    grows = [grow for grid in grids if (grow := _smallest_grow(width, height, grid, spec, room))]
    return min(grows, key=_area) if grows else None


def _largest_crop(width: int, height: int, grid: Size, spec: GridSpec) -> Size | None:
    best = None
    for crop_h in range(height, grid[1] - spec.factor // 2 - 1, -1):
        narrowest, widest = _landing_widths(crop_h, grid, spec)
        widest = min(width, widest)
        if best is not None and widest * crop_h <= _area(best):
            break
        crop_w = next((w for w in range(widest, narrowest - 1, -1) if native_grid(w, crop_h, spec) == grid), None)
        if crop_w is not None and (best is None or crop_w * crop_h > _area(best)):
            best = (crop_w, crop_h)
    return best


def _smallest_grow(width: int, height: int, grid: Size, spec: GridSpec, room: Size) -> Size | None:
    best = None
    for grow_h in range(height, room[1] + 1):
        narrowest, widest = _landing_widths(grow_h, grid, spec)
        narrowest = max(width, narrowest)
        if best is not None and narrowest * grow_h >= _area(best):
            break
        grow_w = next((w for w in range(narrowest, min(widest, room[0]) + 1) if native_grid(w, grow_h, spec) == grid), None)
        if grow_w is not None and (best is None or grow_w * grow_h < _area(best)):
            best = (grow_w, grow_h)
    return best


def _landing_widths(height: int, grid: Size, spec: GridSpec) -> tuple[int, int]:
    slack = spec.factor / grid[0] + spec.factor / grid[1]
    exact = height * grid[0] / grid[1]
    return max(1, math.floor(exact * (1 - slack))), math.ceil(exact * (1 + slack))


def _area(size: Size) -> int:
    return size[0] * size[1]


def _place_centered(size: Size, rect: Rect, display: Rect) -> Rect:
    width, height = size
    if width > display.w or height > display.h:
        raise ViewNotServed(f"a {width}x{height} capture does not fit the {display.w}x{display.h} display")
    x = rect.x + (rect.w - width) // 2
    y = rect.y + (rect.h - height) // 2
    x = min(max(x, display.x), display.x + display.w - width)
    y = min(max(y, display.y), display.y + display.h - height)
    return Rect(x, y, width, height)

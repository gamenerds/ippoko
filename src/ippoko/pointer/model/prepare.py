# Ported from Steelman Labs' Dexter (Apache-2.0): server/src/dexter_model/prefix.py, server/src/dexter_model/episode.py, server/src/dexter_model/inference.py, server/src/dexter_server/mlx_runner.py
"""A fire to the backbone's inputs: the prefix of prompt, frame, fovea, cursor history and head tokens, laid out for one row."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ippoko.pointer.model.checkpoint import NORM_EPS, Checkpoint
from ippoko.pointer.model.dexter_mlx.backbone import PrefixInputs
from ippoko.pointer.model.images import F32, crop_fovea, decode_jpeg, normalize, patchify, resize_uint8
from ippoko.pointer.types import Fire
from ippoko.pointer.view import native_grid

TEXT, STATE, FOVEA, HEAD, FRAME = 0, 1, 2, 4, 5
SEGMENTS = {"TEXT": TEXT, "STATE": STATE, "FOVEA": FOVEA, "HEAD": HEAD, "FRAME": FRAME}
FRAMES_PER_FIRE = 2
TIMESTAMP_FORMAT = "<{:.2f} seconds>"

Grid = tuple[int, int]  # (rows, columns) of merged patch tokens
Tokenize = Callable[[str], list[int]]


@dataclass(frozen=True)
class Prepared:
    inputs: PrefixInputs
    image_positions: np.ndarray  # (L, 2) float32 centre of each image token, 0..1 of the frame; zero off images
    image_sizes: np.ndarray  # (L, 2) float32 size of each image token; zero off images
    prompt_length: int  # the prompt is the prefix's first tokens
    state: np.ndarray  # (rows, 5) float32 normalized cursor history
    source_wh: np.ndarray  # (2,) float32 the frame's size before resizing


def prepare(checkpoint: Checkpoint, encode_prompt: Tokenize, encode_timestamp: Tokenize, fire: Fire) -> Prepared:
    frames = read_frames(checkpoint, fire)
    states = np.asarray(fire.states, dtype=F32)
    source = np.stack(frames if frames[0].shape == frames[1].shape else [frames[1], frames[1]])
    height, width = source.shape[-2:]
    source_wh = np.array([width, height], dtype=F32)
    grid_w, grid_h = native_grid(width, height, checkpoint.grid)
    resized = resize_uint8(source, grid_h, grid_w)
    fovea = crop_fovea(source[-1], states[-1, :2], checkpoint.fovea_crop_px, checkpoint.fovea_render_px)
    state = (states - np.asarray(checkpoint.state_mean, dtype=F32)) / (np.asarray(checkpoint.state_std, dtype=F32) + F32(NORM_EPS))
    task = fire.task if fire.task.endswith("\n") else fire.task + "\n"
    prompt = encode_prompt(task)
    layout = lay_out(
        checkpoint,
        prompt,
        (grid_h // checkpoint.grid.factor, grid_w // checkpoint.grid.factor),
        fovea.box,
        (state[:, :2] + 1) / 2,
        timestamps(fire.times),
        encode_timestamp,
    )
    vision = checkpoint.vision
    inputs = PrefixInputs(
        token_ids=np.asarray(layout.token_ids, dtype=np.int64)[None],
        projection_state=encode_pixels(checkpoint, state, source_wh)[None],
        frame=patchify(normalize(resized, checkpoint.pixel_mean, checkpoint.pixel_std), vision.patch, vision.temporal_patch, vision.merge),
        fovea=patchify(normalize(fovea.pixels, checkpoint.pixel_mean, checkpoint.pixel_std)[None], vision.patch, vision.temporal_patch, vision.merge),
        segment=layout.segment[None],
        index=layout.index[None],
        pad_masks=np.ones((1, len(layout.segment)), dtype=bool),
        positions=layout.positions[:, None],
        segments=SEGMENTS,
    )
    return Prepared(inputs, layout.image_positions, layout.image_sizes, len(prompt), state, source_wh)


def read_frames(checkpoint: Checkpoint, fire: Fire) -> list[np.ndarray]:
    if len(fire.jpegs) != FRAMES_PER_FIRE:
        raise ValueError(f"{len(fire.jpegs)} frames, the model reads {FRAMES_PER_FIRE}")
    rows = (checkpoint.history_rows, len(checkpoint.state_mean))
    if np.shape(fire.states) != rows or len(fire.times) != rows[0]:
        raise ValueError(f"states {np.shape(fire.states)} at {len(fire.times)} times, the model reads {rows}")
    frames = [decode_jpeg(jpeg) for jpeg in fire.jpegs]
    for frame in frames:
        grid = native_grid(frame.shape[2], frame.shape[1], checkpoint.grid)
        if grid not in checkpoint.served_grids:
            served = " ".join(f"{w}x{h}" for w, h in sorted(checkpoint.served_grids))
            raise ValueError(f"a {frame.shape[2]}x{frame.shape[1]} frame lands on grid {grid[0]}x{grid[1]}, which is not served; have {served}")
    return frames


def timestamps(times: list[float]) -> list[float]:
    """Each row's age past the oldest row, through upstream's float32 round trip."""
    since_newest = (np.asarray(times, dtype=F32).astype(np.float64) - np.float64(F32(times[-1]))).astype(F32)
    return (since_newest - since_newest[0]).tolist()


def encode_pixels(checkpoint: Checkpoint, values: np.ndarray, source_wh: np.ndarray) -> np.ndarray:
    """Normalized cursor x, y to standardized screen pixels, the coordinates the backbone and the step expert work in."""
    out = values.copy()
    out[..., :2] = ((values[..., :2] + 1) * F32(0.5) * source_wh - np.asarray(checkpoint.pixel_mean_xy, dtype=F32)) / F32(checkpoint.pixel_scale_px)
    return out


def decode_pixels(checkpoint: Checkpoint, values: np.ndarray, source_wh: np.ndarray) -> np.ndarray:
    out = values.copy()
    out[..., :2] = (values[..., :2] * F32(checkpoint.pixel_scale_px) + np.asarray(checkpoint.pixel_mean_xy, dtype=F32)) / source_wh * F32(2) - F32(1)
    return out


@dataclass(frozen=True)
class Layout:
    token_ids: list[int]
    segment: np.ndarray  # (L,) which source each slot reads
    index: np.ndarray  # (L,) the row it reads in that source
    positions: np.ndarray  # (3, L) m-RoPE positions
    image_positions: np.ndarray
    image_sizes: np.ndarray


@dataclass(frozen=True)
class Span:
    """An image's place in the prefix: the position its patches count from, and its token grid."""

    start: int
    grid: Grid

    def position(self, row_col: np.ndarray) -> np.ndarray:
        return np.stack([np.full(len(row_col), self.start), self.start + row_col[:, 0], self.start + row_col[:, 1]])


def lay_out(
    checkpoint: Checkpoint, prompt: list[int], frame_grid: Grid, fovea_box: np.ndarray, cursors: np.ndarray, ages: list[float], encode_timestamp: Tokenize
) -> Layout:
    """Prompt, frame, fovea, one state slot per history row with a timestamp every chunk, then the head tokens.

    The fovea's and the states' positions are those of the frame patch under them, so the backbone sees where they are.
    """
    builder = _Builder()
    builder.text(prompt)
    frame = builder.image_group(checkpoint, FRAME, frame_grid, np.array([0, 0, 1, 1], dtype=F32))
    builder.image_group(checkpoint, FOVEA, checkpoint.fovea_grid, fovea_box, inside=frame)
    rows = len(cursors)
    for row in range(rows):
        before_newest = rows - 1 - row
        if before_newest and (before_newest - checkpoint.action_offset) % checkpoint.chunk_size == 0:
            builder.text(encode_timestamp(TIMESTAMP_FORMAT.format(ages[row])))
        builder.append(STATE, np.array([row]), frame.position(patch_under(cursors[row][None], frame.grid)))
    builder.sequential(HEAD, checkpoint.head_tokens)
    return builder.finish()


class _Builder:
    def __init__(self) -> None:
        self.token_ids: list[int] = []
        self.parts: list[tuple[int, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]] = []
        self.pos = 0

    def text(self, ids: list[int]) -> None:
        start = len(self.token_ids)
        self.token_ids.extend(ids)
        self.sequential(TEXT, len(ids), first=start)

    def sequential(self, segment: int, count: int, first: int = 0) -> None:
        self.append(segment, np.arange(first, first + count), np.broadcast_to(np.arange(self.pos, self.pos + count), (3, count)))
        self.pos += count

    def image_group(self, checkpoint: Checkpoint, segment: int, grid: Grid, box: np.ndarray, inside: Span | None = None) -> Span:
        self.text([checkpoint.vision_start_id])
        span = Span(self.pos, grid)
        centres, sizes = patch_geometry(grid, box)
        positions = vision_block(self.pos, grid) if inside is None else inside.position(patch_under(centres, inside.grid))
        self.append(segment, np.arange(len(centres)), positions, centres, sizes)
        self.pos += max(grid)
        self.text([checkpoint.vision_end_id])
        return span

    def append(self, segment: int, index: np.ndarray, positions: np.ndarray, centres: np.ndarray | None = None, sizes: np.ndarray | None = None) -> None:
        self.parts.append((segment, index, positions, centres, sizes))

    def finish(self) -> Layout:
        image_positions, image_sizes = [], []
        for _, index, _, centres, sizes in self.parts:
            image_positions.append(np.zeros((len(index), 2), dtype=F32) if centres is None else centres)
            image_sizes.append(np.zeros((len(index), 2), dtype=F32) if sizes is None else sizes)
        return Layout(
            token_ids=self.token_ids,
            segment=np.concatenate([np.full(len(index), segment, dtype=np.int64) for segment, index, *_ in self.parts]),
            index=np.concatenate([index for _, index, *_ in self.parts]).astype(np.int64),
            positions=np.concatenate([positions for _, _, positions, *_ in self.parts], axis=1).astype(np.int64),
            image_positions=np.concatenate(image_positions),
            image_sizes=np.concatenate(image_sizes),
        )


def vision_block(start: int, grid: Grid) -> np.ndarray:
    rows, cols = np.divmod(np.arange(grid[0] * grid[1]), grid[1])
    return np.stack([np.full(len(rows), start), start + rows, start + cols])


def patch_geometry(grid: Grid, box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each patch token's centre and size in frame units, for an image covering `box` (x, y, w, h) of the frame."""
    rows, cols = np.divmod(np.arange(grid[0] * grid[1]), grid[1])
    xy = np.stack([cols, rows], axis=1).astype(F32)
    size = box[2:] / np.array([grid[1], grid[0]], dtype=F32)
    return box[:2] + (xy + F32(0.5)) * size, np.broadcast_to(size, xy.shape).copy()


def patch_under(points: np.ndarray, grid: Grid) -> np.ndarray:
    """(n, 2) frame-unit x, y to the (row, column) of the patch token under each."""
    columns_rows = np.array([grid[1], grid[0]])
    column_row = np.floor(np.clip(points.astype(F32), 0, 1) * columns_rows.astype(F32)).astype(np.int64)
    return np.minimum(column_row, columns_rows - 1)[:, ::-1]

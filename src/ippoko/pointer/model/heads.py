# Ported from Steelman Labs' Dexter (Apache-2.0): server/src/dexter_model/policy.py, server/src/dexter_model/inference.py
"""The heads on the backbone's last hidden states, in numpy float32: where to point, what gesture to play, and whether the task is done."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

import numpy as np
from safetensors import safe_open

from ippoko.pointer.model.checkpoint import Checkpoint
from ippoko.pointer.model.images import F32
from ippoko.pointer.model.prepare import FOVEA, Prepared, decode_pixels, encode_pixels
from ippoko.pointer.types import FireResult

LAYER_NORM_EPS = 1e-5
NEIGHBOURHOOD_PATCHES = 1.5
PRESSED, RELEASED = F32(1.0), F32(-1.0)  # a button in normalized row units
SCROLL_UP, SCROLL_DOWN = F32(1.0), F32(-3.0)
LEFT, SCROLL = 2, 4  # columns of a row
SECOND_PRESS_ROW = 2


class Gesture(IntEnum):
    UP = 0
    HOLD = 1
    CLICK = 2
    DOUBLE_CLICK = 3
    RIGHT_CLICK = 4
    SCROLL_UP = 5
    SCROLL_DOWN = 6


NOT_WHILE_LEFT_HELD = (Gesture.RIGHT_CLICK, Gesture.SCROLL_UP, Gesture.SCROLL_DOWN)
PARAMETERS = {
    "query": "model.pointer_head.query",
    "key": "model.pointer_head.key",
    "prompt_query": "model.pointer_head.prompt_query",
    "status": "model.task_status_head.projection",
    "gesture": "model.step_expert.projection",
}


@dataclass(frozen=True)
class Linear:
    weight: np.ndarray
    bias: np.ndarray

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return x @ self.weight.T + self.bias


@dataclass(frozen=True)
class Heads:
    query: Linear  # pointer: the action tokens' query
    key: Linear  # pointer: each image token, with its position
    prompt_query: Linear  # pointer: one more query per prompt token
    status: Linear  # in progress, complete, impossible
    gesture: Linear  # a Gesture per step


def load_heads(weights_file: Path) -> Heads:
    with safe_open(str(weights_file), framework="np") as tensors:
        return Heads(
            **{
                name: Linear(tensors.get_tensor(f"{prefix}.weight").astype(F32), tensors.get_tensor(f"{prefix}.bias").astype(F32))
                for name, prefix in PARAMETERS.items()
            }
        )


def read_heads(heads: Heads, checkpoint: Checkpoint, prepared: Prepared, hidden: np.ndarray) -> FireResult:
    """`hidden` is the backbone's (L, hidden) float32 output for the prepared prefix."""
    end = len(hidden)
    actions_at = end - checkpoint.action_tokens
    status_vector = hidden[actions_at - checkpoint.status_tokens : actions_at].reshape(-1)
    action_vector = hidden[actions_at:].reshape(-1)
    pointer = point(heads, prepared, hidden, action_vector)
    status = heads.status(status_vector)
    gesture = heads.gesture(action_vector)
    if not (np.isfinite(pointer).all() and np.isfinite(status).all() and np.isfinite(gesture).all()):
        raise ValueError("inference produced nonfinite auxiliary predictions")
    actions = play_step(checkpoint, pointer, gesture, prepared.state, prepared.source_wh)
    return FireResult(actions, tuple(pointer.clip(0, 1).tolist()), tuple(softmax(status).tolist()))


def play_step(checkpoint: Checkpoint, pointer: np.ndarray, gesture_logits: np.ndarray, state: np.ndarray, source_wh: np.ndarray) -> np.ndarray:
    """The step expert's chunk in row units: every row at the target, the gesture's buttons and scroll on its rows."""
    raw = decode_pixels(checkpoint, step_rows(checkpoint, pointer, gesture_logits, state, source_wh), source_wh)
    if not np.isfinite(raw).all():
        raise ValueError("the model returned a non-finite chunk")
    actions = raw * np.asarray(checkpoint.action_std, dtype=F32) + np.asarray(checkpoint.action_mean, dtype=F32)
    clamped = actions.clip(0, 1)
    clamped[:, SCROLL] = actions[:, SCROLL].clip(-1, 1)
    return clamped


def point(heads: Heads, prepared: Prepared, hidden: np.ndarray, action_vector: np.ndarray) -> np.ndarray:
    """The pointer head: scores every image token, picks the frame's best, and refines it inside the fovea when the fovea covers it."""
    image = (prepared.image_sizes > 0).all(-1)
    crop = image & (prepared.inputs.segment[0] == FOVEA)
    full = image & ~crop
    query = heads.query(layer_norm(action_vector))
    images = layer_norm(np.where(image[:, None], hidden, F32(0)))
    positions = np.where(image[:, None], prepared.image_positions, F32(0))
    keys = heads.key(np.concatenate([images, positions], axis=-1))
    queries = np.concatenate([query[None], heads.prompt_query(layer_norm(hidden[: prepared.prompt_length]))])
    scores = logsumexp(queries @ keys.T / F32(math.sqrt(keys.shape[-1])))
    heatmap = np.where(image, scores, F32(-np.inf))
    sizes = prepared.image_sizes
    best = int(np.argmax(np.where(full, heatmap, F32(-np.inf))))
    centre, size = positions[best], sizes[best]
    nearby = crop & near(positions, size, centre)
    mask = nearby if inside_crop(positions, sizes, crop, centre) and nearby.any() else full
    return soft_argmax(np.where(mask, heatmap, F32(-np.inf)), positions, sizes, mask)


def near(positions: np.ndarray, size: np.ndarray, centre: np.ndarray) -> np.ndarray:
    return (np.abs(positions - centre) <= F32(NEIGHBOURHOOD_PATCHES) * size).all(-1)


def inside_crop(positions: np.ndarray, sizes: np.ndarray, crop: np.ndarray, target: np.ndarray) -> bool:
    half = sizes / F32(2)
    low = np.where(crop[:, None], positions - half, F32(np.inf)).min(0)
    high = np.where(crop[:, None], positions + half, F32(-np.inf)).max(0)
    return bool(((target >= low) & (target < high)).all())


def soft_argmax(heatmap: np.ndarray, positions: np.ndarray, sizes: np.ndarray, mask: np.ndarray) -> np.ndarray:
    best = int(np.argmax(heatmap))
    centre, size = positions[best], sizes[best]
    same_scale = (sizes == size).all(-1)
    weights = softmax(np.where(near(positions, size, centre) & same_scale & mask, heatmap, F32(-np.inf)))
    return (weights[:, None] * positions).sum(0)


def step_rows(checkpoint: Checkpoint, pointer: np.ndarray, gesture_logits: np.ndarray, state: np.ndarray, source_wh: np.ndarray) -> np.ndarray:
    """The chunk in standardized pixels, as the step expert hands it on."""
    rows = checkpoint.chunk_size
    left_held = state[-1, LEFT] > 0
    logits = gesture_logits.copy()
    if left_held:
        logits[list(NOT_WHILE_LEFT_HELD)] = -np.inf
    gesture = Gesture(int(np.argmax(logits)))
    row = np.arange(rows)
    first = row == 0
    left = (
        (gesture == Gesture.HOLD)
        | (first & ((gesture != Gesture.UP) | left_held))
        | ((gesture == Gesture.DOUBLE_CLICK) & (row == SECOND_PRESS_ROW))
    ) & (gesture not in NOT_WHILE_LEFT_HELD)
    right = (gesture == Gesture.RIGHT_CLICK) & first
    scroll = np.full(rows, RELEASED)
    scroll[first & (gesture == Gesture.SCROLL_UP)] = SCROLL_UP
    scroll[first & (gesture == Gesture.SCROLL_DOWN)] = SCROLL_DOWN
    cursor = np.broadcast_to(F32(2) * pointer.clip(0, 1) - F32(1), (rows, 2))
    buttons = np.where(np.stack([left, right], axis=-1), PRESSED, RELEASED)
    return encode_pixels(checkpoint, np.concatenate([cursor, buttons, scroll[:, None]], axis=-1).astype(F32), source_wh)


def layer_norm(x: np.ndarray) -> np.ndarray:
    mean = x.mean(-1, keepdims=True)
    centred = x - mean
    return centred / np.sqrt((centred * centred).mean(-1, keepdims=True) + F32(LAYER_NORM_EPS))


def logsumexp(x: np.ndarray) -> np.ndarray:
    top = x.max(0)
    return np.log(np.exp(x - top).sum(0)) + top


def softmax(x: np.ndarray) -> np.ndarray:
    shifted = np.exp(x - x.max())
    return shifted / shifted.sum()

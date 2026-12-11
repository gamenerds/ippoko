# Ported from Steelman Labs' Dexter (Apache-2.0): server/src/dexter_model/episode.py, server/src/dexter_model/prefix.py
"""Pixel work on one fire's frames, bit for bit with upstream's torch and torchvision on CPU."""

from __future__ import annotations

import functools
import io
import math
from dataclasses import dataclass

import mlx.core as mx
import numpy as np
from PIL import Image

from ippoko.pointer.model.dexter_mlx.backbone import Image as Patches

F32 = np.float32


@dataclass(frozen=True)
class GridSpec:
    factor: int
    min_pixels: int
    max_pixels: int


def decode_jpeg(data: bytes) -> np.ndarray:
    """(3, H, W) uint8."""
    try:
        with Image.open(io.BytesIO(data), formats=["JPEG"]) as image:
            return np.ascontiguousarray(np.array(image.convert("RGB")).transpose(2, 0, 1))
    except OSError as error:
        raise ValueError(f"a frame is no JPEG: {error}") from error


def native_grid(width: int, height: int, spec: GridSpec) -> tuple[int, int]:
    """Qwen2-VL's smart_resize: the (width, height) the backbone sees a frame at."""
    factor = spec.factor
    if max(height, width) / min(height, width) > 200:
        raise ValueError(f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}")
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > spec.max_pixels:
        beta = math.sqrt((height * width) / spec.max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < spec.min_pixels:
        beta = math.sqrt(spec.min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return w_bar, h_bar


RESAMPLE = """
    uint index = thread_position_in_grid.x;
    uint inner = index % INNER;
    uint i = (index / INNER) % OUT;
    uint base = (index / (INNER * OUT)) * IN * INNER + inner;
    int start = first[i];
    const device float* w = weights + i * TAPS;
    float sum = static_cast<float>(source[base + start * INNER]) * w[0];
    for (int tap = 1; tap < TAPS; ++tap) {
        sum = fma(static_cast<float>(source[base + min(start + tap, IN - 1) * INNER]), w[tap], sum);
    }
    out[index] = sum;
"""


def resize_uint8(frames: np.ndarray, height: int, width: int) -> np.ndarray:
    """torchvision's antialiased bilinear resize of uint8 frames (..., H, W) on a CPU without AVX2: float32, then round half to even."""
    if frames.shape[-2:] == (height, width):
        return frames
    out = _resample(mx.array(frames), width, axis=-1)
    out = _resample(out, height, axis=-2)
    return np.rint(np.array(out)).astype(np.uint8)


def _resample(values: mx.array, size: int, axis: int) -> mx.array:
    """One pass of ATen's separable _upsample_bilinear2d_aa. Its compiled inner sum fuses each multiply-add; Metal's fma rounds the same."""
    first, weights = _taps(values.shape[axis], size)
    inner = math.prod(values.shape[axis:][1:])
    shape = (*values.shape[:axis % values.ndim], size, *values.shape[axis:][1:])
    [out] = _resample_kernel()(
        inputs=[values, mx.array(first.astype(np.int32)), mx.array(weights)],
        template=[("IN", values.shape[axis]), ("OUT", size), ("INNER", inner), ("TAPS", weights.shape[1])],
        grid=(math.prod(shape), 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[shape],
        output_dtypes=[mx.float32],
    )
    return out


@functools.cache
def _resample_kernel():
    return mx.fast.metal_kernel(name="ippoko_resample_aa", input_names=["source", "first", "weights"], output_names=["out"], source=RESAMPLE)


@functools.cache
def _taps(input_size: int, output_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Per output pixel: its first source pixel and its normalized float32 weights, zero past its last tap."""
    scale = F32(F32(input_size) / F32(output_size))
    support = scale if scale >= 1.0 else F32(1.0)
    invscale = F32(1.0 / np.float64(scale)) if scale >= 1.0 else F32(1.0)
    most = math.ceil(support) * 2 + 1
    center = (np.float64(scale) * (np.arange(output_size) + 0.5)).astype(F32)
    first = np.maximum(((center - support).astype(np.float64) + 0.5).astype(np.int64), 0)
    count = np.minimum(((center + support).astype(np.float64) + 0.5).astype(np.int64), input_size) - first
    count = np.clip(count, 0, most)
    weights = np.zeros((output_size, most), dtype=F32)
    total = np.zeros(output_size, dtype=F32)
    for tap in range(most):
        x = (((first + tap).astype(F32) - center).astype(np.float64) + 0.5) * np.float64(invscale)
        x = np.abs(x.astype(F32))
        w = np.where((x < 1.0) & (tap < count), (1.0 - x.astype(np.float64)).astype(F32), F32(0.0))
        weights[:, tap] = w
        total = (total + w).astype(F32)
    nonzero = total != 0
    weights[nonzero] = weights[nonzero] / total[nonzero, None]
    return first, weights


@dataclass(frozen=True)
class Fovea:
    pixels: np.ndarray  # (3, render, render) uint8
    box: np.ndarray  # (4,) float32: x, y, w, h of the crop, 0..1 of the frame


def crop_fovea(frame: np.ndarray, cursor: np.ndarray, crop: int, render: int) -> Fovea:
    """The square around the cursor, clamped inside the frame, rendered larger. The frame is at least `crop` on each side."""
    height, width = frame.shape[-2:]
    scale = np.array([width, height], dtype=F32)
    center = np.rint(cursor.astype(F32) * scale).astype(np.int64)
    slack = np.array([width - crop, height - crop])
    origin = np.clip(center - crop // 2, np.minimum(slack, 0), np.maximum(slack, 0))
    box = np.concatenate([origin / scale, (F32(1) / scale) * F32(crop)]).astype(F32)  # torch takes int / tensor as reciprocal times int
    x0, y0 = origin.tolist()
    return Fovea(resize_uint8(frame[:, y0 : y0 + crop, x0 : x0 + crop], render, render), box)


def normalize(frames: np.ndarray, mean: tuple[float, ...], std: tuple[float, ...]) -> np.ndarray:
    """uint8 (..., 3, H, W) to the vision tower's float32 range."""
    unit = frames.astype(F32) / F32(255.0)
    shape = (-1, 1, 1)
    return (unit - np.asarray(mean, dtype=F32).reshape(shape)) / np.asarray(std, dtype=F32).reshape(shape)


def patchify(pixels: np.ndarray, patch: int, temporal: int, merge: int) -> Patches:
    """(T, 3, H, W) with T 1 or `temporal`, in the merge-grouped patch order the vision tower reads."""
    _, channels, height, width = pixels.shape
    grid_h, grid_w = height // patch, width // patch
    grouped = np.broadcast_to(pixels, (temporal, channels, height, width)).reshape(
        temporal, channels, grid_h // merge, merge, patch, grid_w // merge, merge, patch
    )
    flat = grouped.transpose(2, 5, 3, 6, 1, 0, 4, 7).reshape(grid_h * grid_w, channels * temporal * patch * patch)
    return Patches(np.ascontiguousarray(flat), grid_h, grid_w)

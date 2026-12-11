# Ported from Steelman Labs' Dexter (Apache-2.0): server/src/dexter_server/runner.py, server/src/dexter_server/config.py, server/src/dexter_model/policy.py
"""The published checkpoint's files, read once into one frozen config. Anything that would take a path we did not port is refused here."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from huggingface_hub import snapshot_download
from safetensors.numpy import load_file

from ippoko.pointer.model.dexter_mlx.decoder import TextShape
from ippoko.pointer.model.dexter_mlx.vision import VisionShape
from ippoko.pointer.types import MODEL_REPO
from ippoko.pointer.view import CAPTURE_SIZES, SPEC, GridSpec, native_grid

CONFIG = Path("pretrained_model/config.json")
WEIGHTS = Path("pretrained_model/model.safetensors")
STATS = Path("pretrained_model/policy_preprocessor_step_5_normalizer_processor.safetensors")
VLM_CONFIG = Path("processor/config.json")
PIXEL_CONFIG = Path("processor/preprocessor_config.json")
TOKENIZER = Path("processor/tokenizer.json")
FILES = (CONFIG, WEIGHTS, STATS, VLM_CONFIG, PIXEL_CONFIG, TOKENIZER)

ROW_WIDTH = 5  # x, y, left, right, scroll
MIN_STEP_ROWS = 4  # a double click plays over four rows
DEFAULT_MAX_IMAGE_PIXELS = 1920 * 1080
NORM_EPS = 1e-8
CURSOR_NORM = 0.5

# Config values we serve, beside upstream's default for a key the file leaves out. Another value takes a branch we did not port.
SHIPPED = {
    "action_expert": ("step", "step"),
    "vlm_backbone": ("qwen3_5", "qwen3_5"),
    "coordinate_space": ("pixels", "pixels"),
    "prefix_layout": (2, 2),
    "history_pos_embed": (True, True),
    "include_instruction_age": (False, False),
    "pointer_global_first": (False, True),
    "enable_pointer_head": (False, True),
    "enable_task_status_head": (False, True),
    "enable_intent_token": (False, True),
    "max_lm_image_tokens": (None, None),
    "resize_imgs_with_padding": (None, None),
    "add_image_special_tokens": (False, False),
    "load_vlm_weights": (False, False),
    "num_vlm_layers": (-1, -1),
    "history_stride": (None, 1),
    "action_dim": (ROW_WIDTH, ROW_WIDTH),
}


class ModelDirError(Exception):
    pass


@dataclass(frozen=True)
class Checkpoint:
    text: TextShape
    vision: VisionShape
    vision_start_id: int
    vision_end_id: int
    grid: GridSpec  # how a frame is sized for the backbone
    served_grids: frozenset[tuple[int, int]]  # (width, height) grids of CAPTURE_SIZES
    pixel_mean: tuple[float, float, float]
    pixel_std: tuple[float, float, float]
    history_rows: int
    chunk_size: int
    action_offset: int
    fovea_crop_px: int
    fovea_render_px: int
    pixel_mean_xy: tuple[float, float]
    pixel_scale_px: float
    state_mean: tuple[float, ...]
    state_std: tuple[float, ...]
    action_mean: tuple[float, ...]
    action_std: tuple[float, ...]
    status_tokens: int  # head tokens the task status reads, before the action tokens
    action_tokens: int  # head tokens the pointer and the gesture both read, last in the prefix

    @property
    def head_tokens(self) -> int:
        return self.status_tokens + self.action_tokens

    @property
    def fovea_grid(self) -> tuple[int, int]:
        side = self.fovea_render_px // self.grid.factor
        return side, side


def download_model_dir() -> Path:
    return require_model_dir(Path(snapshot_download(repo_id=MODEL_REPO, allow_patterns=[str(path) for path in FILES])))


def require_model_dir(model_dir: Path) -> Path:
    missing = [str(path) for path in FILES if not (model_dir / path).is_file()]
    if missing:
        raise ModelDirError(f"{model_dir} is not a model directory, it lacks {', '.join(missing)}")
    return model_dir


def read_checkpoint(model_dir: Path) -> Checkpoint:
    require_model_dir(model_dir)
    config = json.loads((model_dir / CONFIG).read_text())
    vlm = json.loads((model_dir / VLM_CONFIG).read_text())
    pixels = json.loads((model_dir / PIXEL_CONFIG).read_text())
    stats = load_file(str(model_dir / STATS))
    refuse_unported(config)
    factor = pixels["patch_size"] * pixels["merge_size"]
    grid = GridSpec(
        factor,
        pixels["size"]["shortest_edge"],
        min(pixels["size"]["longest_edge"], config.get("max_image_pixels") or DEFAULT_MAX_IMAGE_PIXELS),
    )
    checkpoint = Checkpoint(
        text=TextShape.read(SimpleNamespace(**vlm["text_config"]), config.get("num_vlm_layers", -1)),
        vision=VisionShape.read(SimpleNamespace(**vlm["vision_config"])),
        vision_start_id=vlm["vision_start_token_id"],
        vision_end_id=vlm["vision_end_token_id"],
        grid=grid,
        served_grids=frozenset(native_grid(width, height, grid) for width, height in CAPTURE_SIZES),
        pixel_mean=tuple(pixels["image_mean"]),
        pixel_std=tuple(pixels["image_std"]),
        history_rows=config.get("n_history_cursor_states", 1),
        chunk_size=config["chunk_size"],
        action_offset=config["action_offset"],
        fovea_crop_px=config["fovea_crop_px"],
        fovea_render_px=config["fovea_render_px"],
        pixel_mean_xy=tuple(config["pixel_mean_xy"]),
        pixel_scale_px=float(config["pixel_scale_px"]),
        state_mean=tuple(stats["observation.state.mean"].tolist()),
        state_std=tuple(stats["observation.state.std"].tolist()),
        action_mean=tuple(stats["action.mean"].tolist()),
        action_std=tuple(stats["action.std"].tolist()),
        status_tokens=config.get("status_token_count", 1),
        action_tokens=config["shared_action_token_count"],
    )
    refuse_unserved(checkpoint)
    return checkpoint


def refuse_unported(config: dict) -> None:
    wrong = [
        f"{name} {config.get(name, default)!r}, expected {want!r}"
        for name, (default, want) in SHIPPED.items()
        if config.get(name, default) != want
    ]
    if config.get("shared_action_token_count") is None:
        wrong.append("shared_action_token_count null, expected a count")
    if config.get("fovea_crop_px") is None or config.get("fovea_render_px") is None:
        wrong.append("no fovea, expected fovea_crop_px and fovea_render_px")
    if config.get("input_frame_stride_ms", 0) <= 0:
        wrong.append("input_frame_stride_ms must be positive")
    if wrong:
        raise ValueError("this checkpoint takes a path the port does not serve: " + "; ".join(wrong))


def refuse_unserved(checkpoint: Checkpoint) -> None:
    wrong = []
    if checkpoint.grid != SPEC:
        wrong.append(f"frames are sized by {checkpoint.grid}, and the loop fits its captures to {SPEC}")
    if checkpoint.chunk_size < MIN_STEP_ROWS:
        wrong.append(f"chunk_size {checkpoint.chunk_size} < {MIN_STEP_ROWS}")
    if checkpoint.action_offset < 1:
        wrong.append(f"action_offset {checkpoint.action_offset} < 1")
    if checkpoint.fovea_render_px % checkpoint.grid.factor:
        wrong.append(f"fovea_render_px {checkpoint.fovea_render_px} is not a multiple of {checkpoint.grid.factor}")
    if min(checkpoint.status_tokens, checkpoint.action_tokens) < 1:
        wrong.append("status_token_count and shared_action_token_count must be positive")
    if min(min(size) for size in CAPTURE_SIZES) < checkpoint.fovea_crop_px:
        wrong.append(f"a capture size is smaller than the {checkpoint.fovea_crop_px} px fovea")
    for name, values in (("state", (checkpoint.state_mean, checkpoint.state_std)), ("action", (checkpoint.action_mean, checkpoint.action_std))):
        if any(len(stat) != ROW_WIDTH for stat in values):
            wrong.append(f"{name} stats are not {ROW_WIDTH} wide")
        elif any(stat[:2] != (CURSOR_NORM, CURSOR_NORM) for stat in values):
            wrong.append(f"{name} x and y are not normalized by mean and std {CURSOR_NORM}")
    if wrong:
        raise ValueError("this checkpoint takes a path the port does not serve: " + "; ".join(wrong))

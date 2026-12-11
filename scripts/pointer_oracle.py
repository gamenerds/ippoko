"""Record upstream Dexter's MLX bf16 runner on many fires, as the oracle for ippoko.pointer.model.

Run in upstream's own environment, which has torch:
    cd <dexter-src>/server && HF_HUB_OFFLINE=1 uv run python <ippoko>/scripts/pointer_oracle.py <out_dir>
Then point the parity test at it: IPPOKO_POINTER_ORACLE=<out_dir> uv run pytest -m integration tests/test_pointer_model_parity.py
<out_dir>/small holds what tests/fixtures/pointer commits: upstream's three parity fires, their outputs, a step decode table and a resize.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import torch
from dexter_model.episode import SOURCE_SCREEN_WH, decode_jpeg_chw
from dexter_model.inference import HostCopy, decode_steps, read_outputs, require_step_pointer, select_outputs
from dexter_model.prefix import assemble_prefix_batch, count_head_slots, count_layout_tokens
from dexter_server.config import CAPTURE_SIZES
from dexter_server.mlx_runner import MlxRunner
from dexter_server.runner import Fire, download_model_dir
from PIL import Image, ImageDraw, ImageFont
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2 import functional as tvf

ROWS = 60
FRAME_S = 1 / 30
JPEG_QUALITY = 85


@dataclass(frozen=True)
class Case:
    name: str
    size: tuple[int, int]
    instruction: str
    cursor: tuple[float, float]  # where the newest row puts it, 0..1
    history: str
    clock: float = 512.25
    earlier_size: tuple[int, int] | None = None


def draw_screen(width: int, height: int, seed: int) -> tuple[Image.Image, dict[str, tuple[float, float]]]:
    rng = np.random.default_rng(seed)
    image = Image.new("RGB", (width, height), tuple(int(v) for v in rng.integers(225, 245, 3)))
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 20)
    except OSError:
        font = ImageFont.load_default()
    draw.rectangle([0, 0, width, 30], fill=(215, 215, 220))
    for i, menu in enumerate(["File", "Edit", "View", "Window", "Help"]):
        draw.text((16 + i * 80, 5), menu, fill="black", font=font)
    names = ["Save", "Cancel", "Delete", "Settings", "Notes", "Report.pdf", "Photo", "Trash", "Send", "Search"]
    targets = {}
    for name in names:
        w, h = int(rng.integers(90, 220)), int(rng.integers(30, 56))
        x, y = int(rng.integers(10, width - w - 10)), int(rng.integers(40, height - h - 10))
        fill = tuple(int(v) for v in rng.integers(40, 255, 3))
        draw.rounded_rectangle([x, y, x + w, y + h], 8, fill=fill, outline=(110, 110, 110))
        draw.text((x + 10, y + h // 2 - 10), name, fill="white" if sum(fill) < 380 else "black", font=font)
        targets[name] = ((x + w / 2) / width, (y + h / 2) / height)
    targets["document"] = (0.5, 0.54)
    draw.rectangle([width // 4, height // 3, width * 3 // 4, height * 3 // 4], fill="white", outline=(150, 150, 150))
    for line in range(6):
        draw.text((width // 4 + 14, height // 3 + 14 + line * 28), f"Line {line} of a document", fill=(40, 40, 40), font=font)
    return image, targets


def draw_cursor(image: Image.Image, xy: tuple[float, float]) -> Image.Image:
    out = image.copy()
    x, y = xy[0] * image.width, xy[1] * image.height
    ImageDraw.Draw(out).polygon([(x, y), (x, y + 18), (x + 5, y + 14), (x + 9, y + 22), (x + 12, y + 21), (x + 8, y + 13), (x + 14, y + 13)], fill="black", outline="white")
    return out


def to_jpeg(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=JPEG_QUALITY)
    return buffer.getvalue()


def history(case: Case, rng: np.random.Generator) -> tuple[list[list[float]], list[float]]:
    end = np.asarray(case.cursor)
    start = np.clip(end + rng.uniform(-0.3, 0.3, 2), 0.0, 1.0)
    path = start + (end - start) * np.clip(np.linspace(-0.2, 1.0, ROWS), 0.0, 1.0)[:, None]
    states = np.zeros((ROWS, 5))
    states[:, :2] = path
    dts = np.full(ROWS - 1, FRAME_S)
    if case.history == "steady":
        states[:, :2] = end
    elif case.history == "drag":
        states[-18:, 2] = 1.0
    elif case.history == "held":
        states[:, 2] = 1.0
        states[:, :2] = end
    elif case.history == "clicked":
        states[-12:-9, 2] = 1.0
        states[-12:, :2] = end
    elif case.history == "right_clicked":
        states[-10:-8, 3] = 1.0
        states[-10:, :2] = end
    elif case.history == "scrolled":
        states[-14, 4] = -1.0
        states[-7, 4] = 1.0
    elif case.history == "early":
        distinct = int(rng.integers(3, 12))
        states[: ROWS - distinct] = states[ROWS - distinct]
        dts[: ROWS - distinct] = 0.0
    elif case.history == "uneven":
        dts = rng.uniform(0.012, 0.09, ROWS - 1)
        dts[int(rng.integers(5, 50))] = 0.45
    times = case.clock + np.concatenate([[0.0], np.cumsum(dts)])
    return states.astype(np.float32).tolist(), times.tolist()


def make_cases() -> list[Case]:
    sizes = [(size.width, size.height) for size in CAPTURE_SIZES]
    plans = [
        ('Click the "Save" button', (0.5, 0.5), "steady", 512.25),
        ('Right-click the "Notes" folder', (0.012, 0.018), "moving", 3.0),
        ('Double-click the "Report.pdf" file', (0.991, 0.986), "uneven", 86400.123),
        ('Drag the "Photo" file to the "Trash"', (0.37, 0.61), "drag", 1500.5),
        ("Scroll down in the document", (0.52, 0.47), "early", 0.0),
        ("Scroll up in the document", (0.66, 0.33), "scrolled", 7777.77),
        ('Click the "Send" button', (0.81, 0.12), "clicked", 42.0),
    ]
    cases = [
        Case(f"{w}x{h}_{i}_{plan[2]}", (w, h), *plan)
        for w, h in sizes
        for i, plan in enumerate(plans)
    ]
    cases += [
        Case("1280x800_held_right_click", (1280, 800), 'Right-click the "Delete" button', (0.25, 0.75), "held", 99.0),
        Case("1366x768_held_scroll", (1366, 768), "Scroll down", (0.6, 0.4), "held", 99.0),
        Case("1024x768_after_right_click", (1024, 768), 'Click the "Settings" button', (0.3, 0.2), "right_clicked", 5.5),
        Case("1512x982_resized_earlier", (1512, 982), 'Click the "Cancel" button', (0.4, 0.6), "moving", 250.0, earlier_size=(1280, 800)),
    ]
    return cases


def synthetic_fire(case: Case, seed: int) -> Fire:
    rng = np.random.default_rng(seed)
    states, times = history(case, rng)
    screen, _ = draw_screen(*case.size, seed)
    newest = to_jpeg(draw_cursor(screen, case.cursor))
    earlier_xy = tuple(states[max(0, ROWS - 7)][:2])
    if case.earlier_size is None:
        earlier = to_jpeg(draw_cursor(screen, earlier_xy))
    else:
        earlier = to_jpeg(draw_cursor(draw_screen(*case.earlier_size, seed)[0], earlier_xy))
    task = f"Device: pc. Screen: {case.size[0]}x{case.size[1]}. Task: {case.instruction}"
    return Fire([earlier, newest], states, times, times[0], task)


GESTURES = [
    ('Click the "Save" button', "Save"),
    ('Double-click the "Report.pdf" file', "Report.pdf"),
    ('Right-click the "Notes" folder', "Notes"),
    ("Scroll down in the document", "document"),
    ('Drag the "Photo" file onto the "Trash"', "Photo"),
]


def closed_loop(runner: MlxRunner, size: tuple[int, int], instruction: str, target: str, seed: int, steps: int = 6) -> list[Fire]:
    """Start on the target and let the model act, as the mouse loop would, until it presses or scrolls."""
    screen, targets = draw_screen(*size, seed)
    x, y = targets[target]
    states = [[x, y, 0.0, 0.0, 0.0] for _ in range(ROWS)]
    times = (300.0 + np.arange(ROWS) * FRAME_S).tolist()
    task = f"Device: pc. Screen: {size[0]}x{size[1]}. Task: {instruction}"
    fires = []
    for _ in range(steps):
        newest = to_jpeg(draw_cursor(screen, tuple(states[-1][:2])))
        earlier = to_jpeg(draw_cursor(screen, tuple(states[-7][:2])))
        fire = Fire([earlier, newest], states[-ROWS:], times[-ROWS:], times[-ROWS], task)
        fires.append(fire)
        actions = np.asarray(runner.run(fire).actions)
        states += actions.astype(np.float32).tolist()
        times += [times[-1] + FRAME_S * (k + 1) for k in range(len(actions))]
        if target != "Photo" and np.any(actions[:, 2:] != 0):
            break
    return fires


def parity_fire(path: Path) -> Fire:
    raw = np.load(path, allow_pickle=True)
    return Fire(list(raw["JPEGS"][0]), raw["STATES"][0].tolist(), raw["OBS_TIMES"][0].tolist(), float(raw["INSTRUCTION_START"][0, 0]), raw["TASK"][0, 0].decode())


def record(runner: MlxRunner, fire: Fire) -> dict[str, np.ndarray]:
    prepared = runner.prepare(fire)
    inputs, batch, layout = prepared.inputs, prepared.batch, prepared.layout
    outputs = runner.backbone.encode_prefix(inputs)
    prefix = assemble_prefix_batch(layout, torch.from_numpy(outputs.embeds), count_layout_tokens(layout), count_head_slots(layout))
    with torch.inference_mode():
        auxiliary = runner.heads.predict_heads(torch.from_numpy(outputs.hidden), prefix)
        require_step_pointer(auxiliary)
        x_t = decode_steps(runner.heads, auxiliary, prepared.state, batch.get(SOURCE_SCREEN_WH))
        selected = select_outputs(runner.model_config, x_t, batch, runner.action_stats, auxiliary)
    actions, raw, pointer, status = read_outputs(HostCopy.start(selected).wait())
    served = runner.run(fire)
    if not (np.array_equal(served.actions, actions[0]) and served.pointer_xy == tuple(pointer[0].tolist()) and served.task_status == tuple(status[0].tolist())):
        raise AssertionError("the step-by-step replay differs from MlxRunner.run")
    decoded = [decode_jpeg_chw(jpeg).numpy() for jpeg in fire.jpegs]
    return {
        "jpegs": np.array(fire.jpegs, dtype=object),
        "states": np.asarray(fire.states, dtype=np.float32),
        "times": np.asarray(fire.times, dtype=np.float64),
        "task": np.array(fire.task),
        "decoded_sha256": np.array([hashlib.sha256(np.ascontiguousarray(frame).tobytes()).hexdigest() for frame in decoded]),
        "frames_uint8": batch["observation.images.front"][0].numpy(),
        "fovea_uint8": batch["fovea"][0].numpy(),
        "fovea_box": batch["fovea_box"][0].numpy(),
        "source_wh": batch[SOURCE_SCREEN_WH][0].numpy(),
        "state": prepared.state[0].numpy(),
        "token_ids": inputs.token_ids,
        "projection_state": inputs.projection_state,
        "frame_patches": inputs.frame.patches,
        "frame_grid": np.array([inputs.frame.height, inputs.frame.width]),
        "fovea_patches": inputs.fovea.patches,
        "fovea_grid": np.array([inputs.fovea.height, inputs.fovea.width]),
        "segment": inputs.segment,
        "index": inputs.index,
        "pad_masks": inputs.pad_masks,
        "positions": inputs.positions,
        "image_positions": layout.image_positions.numpy(),
        "image_sizes": layout.image_sizes.numpy(),
        "prompt_length": layout.prompt_lengths.numpy(),
        "hidden": outputs.hidden,
        "heatmap": auxiliary.pointer.heatmap.float().numpy(),
        "pointer_raw": auxiliary.pointer.xy.float().numpy(),
        "status_logits": auxiliary.status.float().numpy(),
        "gesture_logits": auxiliary.gesture.float().numpy(),
        "actions": actions[0],
        "raw": raw[0],
        "pointer_xy": pointer[0],
        "task_status": status[0],
    }


def step_decode_table(runner: MlxRunner) -> list[dict]:
    """Upstream's step decode for every gesture, with the left button up and held, at every capture size."""
    table = []
    for size in CAPTURE_SIZES:
        wh = torch.tensor([[float(size.width), float(size.height)]])
        for held in (False, True):
            for gesture in range(7):
                for xy in ((0.25, 0.75), (1.2, -0.1)):
                    logits = torch.full((1, 7), -5.0)
                    logits[0, gesture], logits[0, (gesture + 1) % 7] = 5.0, 4.0
                    state = torch.zeros(1, ROWS, 5)
                    state[:, -1, 2] = 1.0 if held else -1.0
                    pointer = SimpleNamespace(xy=torch.tensor([xy]))
                    auxiliary = SimpleNamespace(pointer=pointer, gesture=logits, status=torch.zeros(1, 3))
                    x_t = decode_steps(runner.heads, auxiliary, state, wh)
                    actions = select_outputs(runner.model_config, x_t, {SOURCE_SCREEN_WH: wh}, runner.action_stats, auxiliary)["actions"]
                    table.append({"size": [size.width, size.height], "left_held": held, "logits": logits[0].tolist(), "pointer_xy": list(xy), "actions": actions[0].tolist()})
    return table


def resize_sample() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(7)
    frames = rng.integers(0, 256, (2, 3, 45, 70), dtype=np.uint8)
    crop = rng.integers(0, 256, (3, 20, 20), dtype=np.uint8)
    return {
        "frames": frames,
        "frames_resized": tvf.resize(torch.from_numpy(frames), [29, 41], InterpolationMode.BILINEAR, antialias=True).numpy(),
        "crop": crop,
        "crop_resized": tvf.resize(torch.from_numpy(crop), [60, 60], InterpolationMode.BILINEAR, antialias=True).numpy(),
    }


def write_small_fixtures(out: Path, parity: Path, dumps: dict[str, dict], runner: MlxRunner) -> None:
    out.mkdir(exist_ok=True)
    expected = {}
    for path in sorted(parity.glob("fire_*.npz")):
        (out / path.name).write_bytes(path.read_bytes())
        dump = dumps[f"parity_{path.stem}"]
        expected[path.stem] = {key: dump[key].tolist() for key in ("token_ids", "pointer_xy", "task_status", "actions")}
    (out / "expected.json").write_text(json.dumps(expected))
    (out / "step_decode.json").write_text(json.dumps(step_decode_table(runner)))
    np.savez_compressed(out / "resize.npz", **resize_sample())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--fixtures", type=Path, default=Path("tests/fixtures/parity"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runner = MlxRunner.load(download_model_dir(), mx.bfloat16, CAPTURE_SIZES)
    fires = {f"parity_{path.stem}": parity_fire(path) for path in sorted(args.fixtures.glob("fire_*.npz"))}
    fires |= {case.name: synthetic_fire(case, seed) for seed, case in enumerate(make_cases())}
    for seed, (size, (instruction, target)) in enumerate(((s.width, s.height), g) for s in CAPTURE_SIZES for g in GESTURES):
        for step, fire in enumerate(closed_loop(runner, size, instruction, target, 100 + seed)):
            fires[f"loop_{size[0]}x{size[1]}_{target}_{step}"] = fire
    manifest = []
    parity_dumps = {}
    for name, fire in fires.items():
        dump = record(runner, fire)
        if name.startswith("parity_"):
            parity_dumps[name] = dump
        np.savez_compressed(args.out / f"{name}.npz", **dump)
        width, height = dump["source_wh"]
        gesture = int(np.argmax(dump["gesture_logits"][0]))
        manifest.append({"name": name, "task": fire.task, "pointer_px": [float(dump["pointer_xy"][0] * width), float(dump["pointer_xy"][1] * height)], "status": dump["task_status"].tolist(), "gesture_argmax": gesture, "tokens": int(dump["segment"].shape[1])})
        print(f"{name:40} tokens={manifest[-1]['tokens']:5} gesture={gesture} pointer=({manifest[-1]['pointer_px'][0]:.1f},{manifest[-1]['pointer_px'][1]:.1f}) status={np.round(dump['task_status'], 3)}")
        assert math.isfinite(manifest[-1]["pointer_px"][0])
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    write_small_fixtures(args.out / "small", args.fixtures, parity_dumps, runner)


if __name__ == "__main__":
    main()

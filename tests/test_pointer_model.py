import io
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ippoko.pointer.model.checkpoint import ModelDirError, read_checkpoint
from ippoko.pointer.model.heads import play_step
from ippoko.pointer.model.images import resize_uint8
from ippoko.pointer.model.prepare import prepare
from ippoko.pointer.types import Fire

FIXTURES = Path(__file__).parent / "fixtures" / "pointer"


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    """The published checkpoint's small files, with empty stand-ins for the weights and the tokenizer."""
    shutil.copytree(FIXTURES / "model", tmp_path, dirs_exist_ok=True)
    (tmp_path / "pretrained_model" / "model.safetensors").touch()
    (tmp_path / "processor" / "tokenizer.json").touch()
    return tmp_path


def edit_config(model_dir: Path, **changes) -> None:
    path = model_dir / "pretrained_model" / "config.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | changes))


def test_the_published_checkpoint_serves_the_four_capture_sizes(model_dir):
    checkpoint = read_checkpoint(model_dir)

    assert checkpoint.served_grids == {(960, 512), (896, 544), (864, 576), (800, 608)}
    assert (checkpoint.history_rows, checkpoint.chunk_size, checkpoint.head_tokens) == (60, 4, 4)


@pytest.mark.parametrize(
    "change",
    [
        {"action_expert": "flow"},
        {"coordinate_space": "unit"},
        {"prefix_layout": 1},
        {"pointer_global_first": False},
        {"include_instruction_age": True},
        {"history_pos_embed": False},
        {"fovea_crop_px": None, "fovea_render_px": None},
        {"shared_action_token_count": None},
        {"max_lm_image_tokens": 256},
        {"chunk_size": 2},
    ],
    ids=lambda change: next(iter(change)),
)
def test_a_checkpoint_that_takes_an_unported_path_is_refused_at_load(model_dir, change):
    edit_config(model_dir, **change)

    with pytest.raises(ValueError, match="does not serve"):
        read_checkpoint(model_dir)


def test_a_directory_without_the_checkpoint_files_is_refused(tmp_path):
    with pytest.raises(ModelDirError, match="model.safetensors"):
        read_checkpoint(tmp_path)


def test_every_gesture_plays_the_rows_upstream_plays(model_dir):
    checkpoint = read_checkpoint(model_dir)
    table = json.loads((FIXTURES / "step_decode.json").read_text())

    for row in table:
        state = np.zeros((60, 5), dtype=np.float32)
        state[-1, 2] = 1.0 if row["left_held"] else -1.0
        actions = play_step(
            checkpoint,
            np.asarray(row["pointer_xy"], dtype=np.float32),
            np.asarray(row["logits"], dtype=np.float32),
            state,
            np.asarray(row["size"], dtype=np.float32),
        )
        np.testing.assert_array_equal(actions, np.asarray(row["actions"], dtype=np.float32), err_msg=json.dumps(row))
    assert {int(np.argmax(row["logits"])) for row in table} == set(range(7))


def test_frames_resize_bit_for_bit_as_upstreams_torchvision():
    sample = np.load(FIXTURES / "resize.npz")

    np.testing.assert_array_equal(resize_uint8(sample["frames"], 29, 41), sample["frames_resized"])
    np.testing.assert_array_equal(resize_uint8(sample["crop"], 60, 60), sample["crop_resized"])


def test_a_frame_on_a_grid_the_checkpoint_does_not_serve_is_refused(model_dir):
    buffer = io.BytesIO()
    Image.new("RGB", (640, 400)).save(buffer, format="JPEG")
    fire = Fire([buffer.getvalue()] * 2, [[0.5, 0.5, 0.0, 0.0, 0.0]] * 60, [0.0] * 60, "Device: pc. Screen: 640x400. Task: Click")

    with pytest.raises(ValueError, match="not served"):
        prepare(read_checkpoint(model_dir), _never, _never, fire)


def _never(text: str) -> list[int]:
    raise AssertionError(f"tokenized {text!r} for a fire that should be refused first")

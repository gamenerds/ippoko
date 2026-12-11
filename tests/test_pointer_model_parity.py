"""The port against upstream Dexter's MLX bf16 runner. Needs the weights; the full oracle comes from scripts/pointer_oracle.py."""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
from mlx.utils import tree_flatten

from ippoko.pointer.model import download_model_dir, load_pointer_model
from ippoko.pointer.model.heads import read_heads
from ippoko.pointer.model.prepare import prepare
from ippoko.pointer.types import Fire, FireResult

pytestmark = pytest.mark.integration

FIXTURES = Path(__file__).parent / "fixtures" / "pointer"
PARITY = ("fire_0", "fire_1", "fire_2")
POINTER_PX = 0.5
STATUS_PROBABILITY = 0.02
INPUT_TOLERANCE = 1e-4
ORACLE = os.environ.get("IPPOKO_POINTER_ORACLE")
ORACLE_CASES = sorted(Path(ORACLE).glob("*.npz")) if ORACLE else []
FORBIDDEN = ("torch", "transformers", "lerobot")
WORD_TABLE_VALUES = 248320 * 1024  # about 500 MB if it were loaded


def parity_fire(path: Path) -> Fire:
    raw = np.load(path, allow_pickle=True)
    return Fire(list(raw["JPEGS"][0]), raw["STATES"][0].tolist(), raw["OBS_TIMES"][0].tolist(), raw["TASK"][0, 0].decode())


def oracle_fire(case) -> Fire:
    return Fire(list(case["jpegs"]), case["states"].tolist(), case["times"].tolist(), str(case["task"]))


def assert_acts_as_upstream(got: FireResult, pointer_xy, task_status, actions, frame_wh) -> None:
    gap_px = np.abs(np.asarray(got.pointer_xy) - np.asarray(pointer_xy)) * np.asarray(frame_wh)
    assert gap_px.max() <= POINTER_PX
    assert np.argmax(got.task_status) == np.argmax(task_status)
    np.testing.assert_allclose(got.task_status, task_status, atol=STATUS_PROBABILITY)
    np.testing.assert_array_equal(got.actions[:, 2:], np.asarray(actions, dtype=np.float32)[:, 2:])


@pytest.fixture(scope="module")
def model():
    return load_pointer_model(download_model_dir())


@pytest.mark.parametrize("name", PARITY)
def test_a_fire_acts_as_upstreams_mlx_runner(model, name):
    want = json.loads((FIXTURES / "expected.json").read_text())[name]
    fire = parity_fire(FIXTURES / f"{name}.npz")

    got = model.fire(fire)

    assert got.actions.shape == (4, 5)
    assert_acts_as_upstream(got, want["pointer_xy"], want["task_status"], want["actions"], (1280, 800))


@pytest.mark.skipif(not ORACLE, reason="set IPPOKO_POINTER_ORACLE to the output of scripts/pointer_oracle.py")
@pytest.mark.parametrize("path", ORACLE_CASES, ids=lambda path: path.stem)
def test_every_stage_matches_the_oracle(model, path):
    case = np.load(path, allow_pickle=True)

    prepared = prepare(model.checkpoint, model.encode_prompt, model.encode_timestamp, oracle_fire(case))
    inputs = prepared.inputs
    for name in ("token_ids", "segment", "index", "positions", "pad_masks"):
        np.testing.assert_array_equal(getattr(inputs, name), case[name], err_msg=name)
    assert prepared.prompt_length == int(case["prompt_length"][0])
    floats = {
        "projection_state": (inputs.projection_state, case["projection_state"]),
        "frame_patches": (inputs.frame.patches, case["frame_patches"]),
        "fovea_patches": (inputs.fovea.patches, case["fovea_patches"]),
        "image_positions": (prepared.image_positions, case["image_positions"][0]),
        "image_sizes": (prepared.image_sizes, case["image_sizes"][0]),
    }
    for name, (got, want) in floats.items():
        np.testing.assert_allclose(got, want, rtol=0, atol=INPUT_TOLERANCE, err_msg=name)
    hidden = model.backbone.encode_prefix(inputs).hidden[0]
    got = read_heads(model.heads, model.checkpoint, prepared, hidden)
    assert_acts_as_upstream(got, case["pointer_xy"], case["task_status"], case["actions"], case["source_wh"])


@pytest.mark.parametrize("bits", [4, 8])
def test_a_quantized_backbone_loads_and_fires(bits):
    quantized = load_pointer_model(download_model_dir(), bits=bits)

    got = quantized.fire(parity_fire(FIXTURES / "fire_0.npz"))

    assert got.actions.shape == (4, 5) and np.isfinite(got.actions).all()
    assert all(0 <= value <= 1 for value in got.pointer_xy)
    assert sum(got.task_status) == pytest.approx(1, abs=1e-5)


def test_the_word_table_stays_on_disk(model):
    largest = max(value.size for _, value in tree_flatten(model.backbone.parameters()))

    assert largest < WORD_TABLE_VALUES // 10


def test_loading_and_firing_never_imports_torch():
    script = textwrap.dedent(
        f"""
        import sys
        from pathlib import Path
        import numpy as np
        from ippoko.pointer.model import download_model_dir, load_pointer_model
        from ippoko.pointer.types import Fire
        raw = np.load(Path({str(FIXTURES / "fire_0.npz")!r}), allow_pickle=True)
        fire = Fire(list(raw["JPEGS"][0]), raw["STATES"][0].tolist(), raw["OBS_TIMES"][0].tolist(), raw["TASK"][0, 0].decode())
        load_pointer_model(download_model_dir()).fire(fire)
        print(sorted({{name.split(".")[0] for name in sys.modules}} & {set(FORBIDDEN)!r}))
        """
    )

    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)

    assert out.stdout.strip().splitlines()[-1] == "[]"

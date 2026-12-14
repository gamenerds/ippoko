from __future__ import annotations

import json
import threading
from pathlib import Path
from unittest.mock import MagicMock

import mlx.core as mx
import numpy as np
import onnxruntime as ort
import pytest
from openwakeword.model import Model as OWWModel

import ippoko.cli as cli_mod
import ippoko.daemon as daemon_mod
import ippoko.wake_train as wake_train
from helpers import make_daemon, make_host, wait_for
from ippoko.config import IppokoConfig
from ippoko.wake import FRAME_SAMPLES, HybridWakeDetector
from ippoko.wake_train import (
    ACAV_FEATURES,
    KOKORO_FILES,
    VALIDATION_FEATURES,
    TrainingCancelled,
    WakeModelMeta,
    custom_wake_model_path,
    delete_training_data,
    delete_wake_model,
    export_wake_mlp_onnx,
    features_dir,
    generic_hard_negatives,
    mlp_weights,
    new_wake_mlp,
    train_wake_model,
    training_data_bytes,
    wake_model_status,
)


def always_fires(path: Path) -> None:
    """An exported wake model whose output is ~1.0 for any audio."""
    weights = mlp_weights(new_wake_mlp())
    weights["w3"][:] = 0.0
    weights["b3"][:] = 20.0
    export_wake_mlp_onnx(weights, path)


def wakes_on_silence(det: HybridWakeDetector) -> bool:
    silence = np.zeros(FRAME_SAMPLES, dtype=np.float32)
    return any(det.process_frame(silence, now=100.0 + 0.08 * i) is not None for i in range(40))


def test_exported_onnx_matches_mlx_and_runs_in_openwakeword(tmp_path: Path) -> None:
    model = new_wake_mlp()
    model.eval()
    path = tmp_path / "hey_dopa.onnx"
    export_wake_mlp_onnx(mlp_weights(model), path)

    x = np.random.default_rng(0).standard_normal((4, 16, 96)).astype(np.float32)
    expected = np.array(mx.sigmoid(model(mx.array(x))).squeeze(-1))
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = np.array([sess.run(None, {"input": x[i : i + 1]})[0][0, 0] for i in range(len(x))])
    assert np.max(np.abs(got - expected)) < 1e-5

    oww = OWWModel(wakeword_model_paths=[str(path)])
    scores = [oww.predict(np.zeros(FRAME_SAMPLES, dtype=np.int16)) for _ in range(30)]
    assert set(scores[-1]) == {"hey_dopa"} and 0.0 <= scores[-1]["hey_dopa"] <= 1.0
    assert [p.name for p in tmp_path.iterdir()] == ["hey_dopa.onnx"]  # written atomically, no temp file left


def test_detector_prefers_custom_model_and_falls_back_to_pretrained(tmp_path: Path) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)

    def detector(name: str) -> HybridWakeDetector:
        return HybridWakeDetector(cfg.wake, MagicMock(), assistant_name=name, models_dir=cfg.models_dir)

    assert detector("Jarvis").has_oww_model and not wakes_on_silence(detector("Jarvis"))  # pretrained hey_jarvis
    assert not detector("Nova").has_oww_model

    always_fires(custom_wake_model_path(cfg.models_dir, "Jarvis"))
    always_fires(custom_wake_model_path(cfg.models_dir, "Nova"))
    assert wakes_on_silence(detector("Jarvis"))
    assert detector("Nova").has_oww_model and wakes_on_silence(detector("Nova"))
    assert not HybridWakeDetector(cfg.wake, MagicMock(), assistant_name="Nova").has_oww_model  # no models_dir: no custom model


# --- Training --------------------------------------------------------------------------------------------------------


@pytest.fixture()
def models_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Kokoro files present, tiny real-shaped negative features cached, and TTS replaced by tones (positives) and noise."""
    md = tmp_path / "models"
    md.mkdir()
    for f in KOKORO_FILES:
        (md / f).write_bytes(b"")
    fdir = features_dir(md)
    fdir.mkdir(parents=True)
    rng = np.random.default_rng(1)
    np.save(fdir / VALIDATION_FEATURES, rng.standard_normal((2400, 96)).astype(np.float32))  # (T, 96) frames
    np.save(fdir / ACAV_FEATURES, rng.standard_normal((500, 16, 96)).astype(np.float16))  # (N, 16, 96) windows

    def fake_synthesize(_md, positives, negatives, *, cancel, report):
        t = np.arange(12000) / 16000.0
        pos = [0.3 * np.sin(2 * np.pi * f * t).astype(np.float32) for f in (300.0, 450.0, 600.0)]
        neg = [0.1 * rng.standard_normal(12000).astype(np.float32) for _ in range(3)]
        assert positives and negatives
        return pos, neg

    monkeypatch.setattr(wake_train, "synthesize", fake_synthesize)
    return md


@pytest.mark.parametrize("tier", ["basic", "full"])
def test_train_writes_loadable_model_and_metadata(models_dir: Path, tier: str) -> None:
    stages: list[str] = []
    meta = train_wake_model(models_dir, "Lady Ada", tier, steps=(30, 20), on_progress=lambda s, d, p: stages.append(s))

    onnx = models_dir / "wake" / "hey_lady_ada.onnx"
    sess = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
    out = sess.run(None, {"input": np.zeros((1, 16, 96), np.float32)})[0]
    assert out.shape == (1, 1) and 0.0 <= out[0, 0] <= 1.0
    saved = json.loads(onnx.with_suffix(".json").read_text())
    assert saved == {"name": "Lady Ada", "tier": tier, "trained_at": meta.trained_at,
                     "holdout_fp_per_hr": meta.holdout_fp_per_hr, "onnx_bytes": onnx.stat().st_size}
    assert meta.holdout_fp_per_hr >= 0.0
    assert {"synthesizing", "extracting", "training", "evaluating"} <= set(stages)
    assert sorted(p.name for p in onnx.parent.iterdir()) == ["features", "hey_lady_ada.json", "hey_lady_ada.onnx"]


def test_cancel_mid_training_writes_nothing(models_dir: Path) -> None:
    cancel = threading.Event()

    def progress(stage: str, _detail: str, _p: float) -> None:
        if stage == "training":
            cancel.set()

    with pytest.raises(TrainingCancelled):
        train_wake_model(models_dir, "Dopa", "basic", steps=(30, 20), cancel=cancel, on_progress=progress)
    assert [p.name for p in (models_dir / "wake").iterdir()] == ["features"]


def test_train_needs_kokoro(models_dir: Path) -> None:
    (models_dir / KOKORO_FILES[0]).unlink()
    with pytest.raises(RuntimeError, match="Kokoro"):
        train_wake_model(models_dir, "Dopa", "basic", steps=(1, 1))


def test_train_rejects_features_of_the_wrong_shape(models_dir: Path) -> None:
    np.save(features_dir(models_dir) / VALIDATION_FEATURES, np.zeros((100, 32), np.float32))
    with pytest.raises(ValueError, match="openWakeWord features"):
        train_wake_model(models_dir, "Dopa", "basic", steps=(1, 1))


class FakeResponse:
    def __init__(self, body: bytes) -> None:
        self.body, self.headers = body, {"Content-Length": str(len(body))}

    def read(self, n: int) -> bytes:
        chunk, self.body = self.body[:n], self.body[n:]
        return chunk

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


def test_download_streams_to_part_file_then_renames(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    body = b"x" * (3 << 20)
    monkeypatch.setattr(wake_train, "urlopen", lambda req, timeout: FakeResponse(body))
    path = wake_train.download_features(tmp_path, "f.npy", cancel=threading.Event(), report=lambda *a: None)
    assert path.read_bytes() == body and not path.with_name("f.npy.part").exists()


def test_cancelled_download_leaves_no_part_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wake_train, "urlopen", lambda req, timeout: FakeResponse(b"x" * (3 << 20)))
    cancel = threading.Event()
    with pytest.raises(TrainingCancelled):
        wake_train.download_features(tmp_path, "f.npy", cancel=cancel, report=lambda *a: cancel.set())
    assert list(features_dir(tmp_path).iterdir()) == []


# --- Status & delete -------------------------------------------------------------------------------------------------


def test_status_none_builtin_and_custom(tmp_path: Path) -> None:
    assert wake_model_status(tmp_path, "Nova")["status"] == "none"
    assert wake_model_status(tmp_path, "Jarvis")["status"] == "builtin"
    tiers = {t["id"]: t["cached"] for t in wake_model_status(tmp_path, "Nova")["tiers"]}
    assert tiers == {"basic": False, "full": False}

    features_dir(tmp_path).mkdir(parents=True)
    np.save(features_dir(tmp_path) / VALIDATION_FEATURES, np.zeros((20, 96), np.float32))
    always_fires(custom_wake_model_path(tmp_path, "Nova"))
    meta = WakeModelMeta("Nova", "basic", "2026-12-07T10:00:00", 0.93, 0)
    custom_wake_model_path(tmp_path, "Nova").with_suffix(".json").write_text(json.dumps(meta.__dict__))
    training = {"tier": "full", "name": "Nova", "stage": "training", "detail": "", "progress": 0.5}

    status = wake_model_status(tmp_path, " Nova ", active_training=training)
    assert status["status"] == "custom" and status["name"] == "Nova"
    assert (status["tier"], status["trained_at"], status["holdout_fp_per_hr"]) == ("basic", "2026-12-07T10:00:00", 0.93)
    assert status["size_kb"] == custom_wake_model_path(tmp_path, "Nova").stat().st_size // 1024 > 0
    assert {t["id"]: t["cached"] for t in status["tiers"]} == {"basic": True, "full": False}
    assert status["training"] == training
    json.dumps(status)


def test_delete_keeps_feature_cache(tmp_path: Path) -> None:
    features_dir(tmp_path).mkdir(parents=True)
    np.save(features_dir(tmp_path) / VALIDATION_FEATURES, np.zeros((20, 96), np.float32))
    always_fires(custom_wake_model_path(tmp_path, "Dopa"))
    custom_wake_model_path(tmp_path, "Dopa").with_suffix(".json").write_text("{}")

    assert delete_wake_model(tmp_path, "Dopa")
    assert wake_model_status(tmp_path, "Dopa")["status"] == "none"
    assert [p.name for p in (tmp_path / "wake").iterdir()] == ["features"]
    assert not delete_wake_model(tmp_path, "Dopa")


def cache_training_data(models_dir: Path) -> int:
    """A trained "Hey Nova" beside cached features for both tiers; returns the features' total size."""
    fdir = features_dir(models_dir)
    fdir.mkdir(parents=True)
    for i, f in enumerate(sorted({f for t in wake_train.WAKE_TRAIN_TIERS.values() for f in t.feature_files})):
        (fdir / f).write_bytes(b"x" * (1000 + i))
    (fdir / "leftover.npy.part").write_bytes(b"x" * 7)
    always_fires(custom_wake_model_path(models_dir, "Nova"))
    custom_wake_model_path(models_dir, "Nova").with_suffix(".json").write_text("{}")
    return sum(f.stat().st_size for f in fdir.iterdir())


def test_delete_training_data_frees_features_and_keeps_the_model(tmp_path: Path) -> None:
    assert training_data_bytes(tmp_path) == 0 and delete_training_data(tmp_path) == 0
    size = cache_training_data(tmp_path)
    status = wake_model_status(tmp_path, "Nova")
    assert status["training_data_bytes"] == training_data_bytes(tmp_path) == size
    assert all(t["cached"] for t in status["tiers"])

    assert delete_training_data(tmp_path) == size
    assert sorted(p.name for p in (tmp_path / "wake").iterdir()) == ["hey_nova.json", "hey_nova.onnx"]
    status = wake_model_status(tmp_path, "Nova")
    assert status["status"] == "custom" and status["training_data_bytes"] == 0
    assert not any(t["cached"] for t in status["tiers"])
    assert delete_training_data(tmp_path) == 0


def test_cli_delete_data(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    args = cli_mod.build_parser().parse_args(["train-wake", "--delete-data"])
    cache_training_data(cfg.models_dir)
    assert args.handler(cfg, args) == 0
    assert "Freed" in capsys.readouterr().out
    assert training_data_bytes(cfg.models_dir) == 0 and custom_wake_model_path(cfg.models_dir, "Nova").exists()
    assert args.handler(cfg, args) == 0
    assert "No cached wake word training data" in capsys.readouterr().out


@pytest.mark.parametrize("name", ["Dopa", "Nova", "A", "Lady Ada", "There"])
def test_hard_negatives_never_say_the_name(name: str) -> None:
    phrases = generic_hard_negatives(name)
    words = name.lower().split()
    assert len(phrases) >= 20 and len(phrases) == len(set(phrases))
    for p in phrases:
        toks = p.lower().replace("?", "").replace(".", "").replace(",", "").split()
        assert not any(toks[i : i + len(words)] == words for i in range(len(toks))), p
    if len(words[-1]) >= 3:
        assert any(p.startswith("Hey ") and words[-1][:-1] in p.lower() for p in phrases)  # near-miss spellings


# --- Daemon & app bridge ---------------------------------------------------------------------------------------------


def wake_daemon(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.assistant.name = "Nova"
    d = make_daemon(cfg, whisper=MagicMock(), _on_changed=None)
    d.wake = d._wake_detector("Nova")
    notes: list[str] = []
    monkeypatch.setattr(daemon_mod, "send_macos_notification", lambda title, msg: notes.append(title))
    return d, notes


def test_daemon_trains_once_at_a_time_then_wakes_on_the_new_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    d, notes = wake_daemon(tmp_path, monkeypatch)
    release, calls = threading.Event(), []

    def fake_train(models_dir, name, tier, *, cancel, on_progress):
        calls.append((name, tier))
        on_progress("training", "Training (10/100 steps)", 0.1)
        release.wait(5)
        always_fires(custom_wake_model_path(models_dir, name))
        return WakeModelMeta(name, tier, "now", 0.5, 1)

    monkeypatch.setattr(daemon_mod, "train_wake_model", fake_train)
    assert not d.wake.has_oww_model
    assert d.start_wake_training("full")
    assert wait_for(lambda: (d.wake_model_info()["training"] or {}).get("stage") == "training")
    assert not d.start_wake_training("basic")
    assert d.wake_model_info()["training"]["tier"] == "full"

    release.set()
    assert wait_for(lambda: d.wake_model_info()["training"] is None)
    assert calls == [("Nova", "full")]
    assert d.wake_model_info()["status"] == "custom" and d.wake.has_oww_model and wakes_on_silence(d.wake)
    assert notes == ["Nova — Fast Wake Word Ready"]

    assert d.delete_wake_model()
    assert d.wake_model_info()["status"] == "none" and not d.wake.has_oww_model


def test_daemon_cancel_keeps_the_old_detector(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    d, notes = wake_daemon(tmp_path, monkeypatch)
    before = d.wake

    def fake_train(models_dir, name, tier, *, cancel, on_progress):
        cancel.wait(5)
        raise TrainingCancelled

    monkeypatch.setattr(daemon_mod, "train_wake_model", fake_train)
    assert not d.cancel_wake_training()
    assert d.start_wake_training()
    assert d.cancel_wake_training()
    assert wait_for(lambda: d.wake_model_info()["training"] is None)
    assert d.wake is before and notes == []
    assert d.start_wake_training()  # a finished run frees the slot
    d.cancel_wake_training()


def test_daemon_keeps_training_data_while_a_run_reads_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    d, _ = wake_daemon(tmp_path, monkeypatch)
    size = cache_training_data(d.config.models_dir)

    def fake_train(models_dir, name, tier, *, cancel, on_progress):
        cancel.wait(5)
        raise TrainingCancelled

    monkeypatch.setattr(daemon_mod, "train_wake_model", fake_train)
    assert d.start_wake_training()
    assert d.delete_wake_training_data() == 0
    assert d.wake_model_info()["training_data_bytes"] == size
    d.cancel_wake_training()
    assert wait_for(lambda: d.wake_model_info()["training"] is None)

    make_host(d.config, d)._on_message({"type": "delete_wake_training_data"})
    assert wait_for(lambda: d.wake_model_info()["training_data_bytes"] == 0)
    assert d.wake_model_info()["status"] == "custom"


def test_daemon_reports_failed_training(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    d, notes = wake_daemon(tmp_path, monkeypatch)
    done: list[bool] = []

    def fake_train(*_a, **_k):
        raise RuntimeError("Kokoro voice files are missing")

    monkeypatch.setattr(daemon_mod, "train_wake_model", fake_train)
    assert d.start_wake_training(on_done=done.append)
    assert wait_for(lambda: done == [False])
    assert notes == ["Nova — Fast Wake Word Error"] and d.wake_model_info()["training"] is None


def test_app_messages_drive_wake_training(tmp_path: Path) -> None:
    d = MagicMock()
    host = make_host(IppokoConfig(root_dir=tmp_path), d)
    host._on_message({"type": "train_wake_model", "tier": "full"})
    host._on_message({"type": "train_wake_model", "tier": "huge"})
    host._on_message({"type": "train_wake_model"})
    assert [c.args for c in d.start_wake_training.call_args_list] == [("full",), ("basic",), ("basic",)]
    host._on_message({"type": "cancel_wake_training"})
    d.cancel_wake_training.assert_called_once_with()
    host._on_message({"type": "delete_wake_model"})
    assert wait_for(lambda: d.delete_wake_model.call_count == 1)


def test_app_state_includes_wake_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.assistant.name = "Jarvis"
    assert make_host(cfg, None)._meta()["wake_model"]["status"] == "builtin"

    d, _ = wake_daemon(tmp_path, monkeypatch)
    always_fires(custom_wake_model_path(cfg.models_dir, "Nova"))
    meta = make_host(d.config, d)._meta()["wake_model"]
    assert (meta["name"], meta["status"], meta["training"]) == ("Nova", "custom", None)

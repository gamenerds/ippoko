"""Picking the speech-recognition (Whisper) model: the catalog, the app's picker messages, and switching without a stall."""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import huggingface_hub
import numpy as np
import pytest
from huggingface_hub import constants as hf_constants

import ippoko.daemon as daemon_mod
from helpers import make_daemon, make_host, wait_for
from ippoko.config import IppokoConfig, load_config, on_setting_change
from ippoko.models import SPEECH_CATALOG, speech_catalog
from ippoko.stt import WhisperEngine

BASE, SMALL, MEDIUM, LARGE = (c.id for c in SPEECH_CATALOG)


def _cache(hub: Path, repo: str) -> None:
    snapshot = hub / f"models--{repo.replace('/', '--')}" / "snapshots" / ("a" * 40)
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}")
    (snapshot / "weights.npz").write_bytes(b"w")


@pytest.fixture()
def hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = (tmp_path / "hub").resolve()
    root.mkdir()
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(root))
    return root


def test_catalog_offers_four_models_and_always_the_one_in_use() -> None:
    cfg = IppokoConfig()
    assert [c.id for c in SPEECH_CATALOG] == [
        "mlx-community/whisper-base.en-mlx", "mlx-community/whisper-small.en-mlx",
        "mlx-community/whisper-medium.en-mlx-4bit", "mlx-community/whisper-large-v3-turbo",
    ]
    assert cfg.stt.model == SMALL, "the default is unchanged"
    assert speech_catalog(cfg) == SPEECH_CATALOG
    cfg.stt.model = "someone/whisper-tiny-mlx"
    assert [(c.id, c.label) for c in speech_catalog(cfg)[4:]] == [("someone/whisper-tiny-mlx", "whisper tiny")]


def test_old_config_with_a_separate_draft_model_still_loads(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(f'[stt]\nfast_model = "{BASE}"\nmodel = "{MEDIUM}"\n', encoding="utf-8")
    assert load_config(path).stt.model == MEDIUM


def test_status_carries_the_speech_models_and_the_app_can_pick_one(hub: Path) -> None:
    _cache(hub, SMALL)
    cfg, d = IppokoConfig(root_dir=hub.parent), MagicMock()
    host = make_host(cfg, d)
    meta = host._meta()
    assert meta["speech_model"] == SMALL
    assert [(m["id"], m["downloaded"]) for m in meta["speech_models"]] == [(BASE, False), (SMALL, True), (MEDIUM, False), (LARGE, False)]
    assert meta["speech_models"][3] == {"id": LARGE, "label": "Whisper Large Turbo", "note": "most accurate", "ram_mb": 1618, "downloaded": False}

    host._on_message({"type": "set_speech_model", "id": LARGE})
    d.switch_speech_model.assert_called_once_with(SPEECH_CATALOG[3])
    host._on_message({"type": "set_speech_model", "id": "not/a-model"})
    d.switch_speech_model.assert_called_once()


def _switching_daemon(tmp_path: Path) -> tuple:
    path = tmp_path / "config.toml"
    path.write_text(f'[stt]\nmodel = "{SMALL}"\n', encoding="utf-8")
    cfg = load_config(path)
    d = make_daemon(cfg, whisper=MagicMock(), _on_changed=None)
    on_setting_change(cfg, d._on_setting_changed)
    return d, path


def test_switching_downloads_first_and_keeps_the_old_model_until_then(
    hub: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release, downloads = threading.Event(), []

    def snapshot_download(repo_id: str) -> None:
        downloads.append(repo_id)
        release.wait(3)
        _cache(hub, repo_id)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    _cache(hub, SMALL)
    d, path = _switching_daemon(tmp_path)

    d.switch_speech_model(SPEECH_CATALOG[2])
    assert wait_for(lambda: downloads == [MEDIUM])
    assert d.config.stt.model == SMALL, "still transcribing with the old model while downloading"
    release.set()
    assert wait_for(lambda: d.whisper.warmup.called)
    assert d.config.stt.model == MEDIUM and load_config(path).stt.model == MEDIUM

    d.switch_speech_model(SPEECH_CATALOG[1])
    assert wait_for(lambda: d.config.stt.model == SMALL)
    assert downloads == [MEDIUM], "a model already in the cache is not downloaded again"


def test_a_failed_download_keeps_the_old_model_and_tells_the_user(
    hub: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def offline(repo_id: str) -> None:
        raise OSError("no network")

    notices = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", offline)
    monkeypatch.setattr(daemon_mod, "send_macos_notification", lambda title, body: notices.append(body))
    d, path = _switching_daemon(tmp_path)

    d.switch_speech_model(SPEECH_CATALOG[3])
    assert wait_for(lambda: notices)
    assert "Whisper Large Turbo" in notices[0]
    assert d.config.stt.model == SMALL and load_config(path).stt.model == SMALL
    d.whisper.warmup.assert_not_called()


def test_whisper_loads_each_newly_configured_model_once(monkeypatch: pytest.MonkeyPatch) -> None:
    loaded = []
    fake = SimpleNamespace(transcribe=lambda audio, **kw: loaded.append(kw["path_or_hf_repo"]) or {"text": "", "segments": []})
    monkeypatch.setitem(sys.modules, "mlx_whisper", fake)
    engine = WhisperEngine(IppokoConfig().stt)

    engine.warmup()
    engine.warmup()
    engine.config.model = MEDIUM
    engine.warmup()
    engine.transcribe(np.zeros(16000, dtype=np.float32))
    assert loaded == [SMALL, MEDIUM, MEDIUM]

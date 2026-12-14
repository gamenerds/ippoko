"""Picking the speech-recognition model: the catalog, the app's picker messages, switching without a stall, and engines."""

from __future__ import annotations

import json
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
from helpers import make_daemon, make_host, wait_for, wake_detector
from ippoko.config import IppokoConfig, load_config, on_setting_change
from ippoko.models import SPEECH_CATALOG, is_speech_model_downloaded, speech_catalog, speech_engine_for
from ippoko.stt import WhisperEngine

BASE, SMALL, MEDIUM, TURBO, NANO_4BIT, NANO, COHERE = (c.id for c in SPEECH_CATALOG)
CHOICE = {c.id: c for c in SPEECH_CATALOG}


def _snapshot(hub: Path, repo: str) -> Path:
    snapshot = hub / f"models--{repo.replace('/', '--')}" / "snapshots" / ("a" * 40)
    snapshot.mkdir(parents=True)
    return snapshot


def _cache(hub: Path, repo: str) -> None:
    """A repo cached the way its library downloads it: mlx-whisper `weights.npz`, or mlx-audio `model.safetensors`."""
    snapshot = _snapshot(hub, repo)
    if "whisper" in repo:
        (snapshot / "config.json").write_text("{}")
        (snapshot / "weights.npz").write_bytes(b"w")
    else:
        (snapshot / "config.json").write_text(json.dumps({"model_type": "cohere_asr_v2"}))
        (snapshot / "model.safetensors").write_bytes(b"w")


@pytest.fixture()
def hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = (tmp_path / "hub").resolve()
    root.mkdir()
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(root))
    return root


def test_catalog_offers_whisper_and_opt_in_transcribe_2_and_always_the_one_in_use() -> None:
    cfg = IppokoConfig()
    assert [(c.id, c.engine) for c in SPEECH_CATALOG] == [
        ("mlx-community/whisper-base.en-mlx", "mlx_whisper"),
        ("mlx-community/whisper-small.en-mlx", "mlx_whisper"),
        ("mlx-community/whisper-medium.en-mlx-4bit", "mlx_whisper"),
        ("mlx-community/whisper-large-v3-turbo", "mlx_whisper"),
        ("nativ-community/cohere-transcribe-2.0-nano-4bit", "mlx_audio"),
        ("nativ-community/cohere-transcribe-2.0-nano-8bit", "mlx_audio"),
        ("nativ-community/cohere-transcribe-2.0-4bit", "mlx_audio"),
    ]
    assert cfg.stt.model == "mlx-community/whisper-small.en-mlx", "Whisper Small is the default"
    assert all(c.note.startswith("opt-in") for c in SPEECH_CATALOG if c.engine == "mlx_audio")
    assert speech_catalog(cfg) == SPEECH_CATALOG
    cfg.stt.model = "someone/whisper-tiny-mlx"
    assert [(c.id, c.label, c.engine) for c in speech_catalog(cfg)[7:]] == [("someone/whisper-tiny-mlx", "whisper tiny", "mlx_whisper")]
    cfg.stt.model = "someone/cohere-transcribe-2.0-nano-6bit"
    assert speech_catalog(cfg)[7].engine == "mlx_audio"


def test_an_unlisted_model_runs_on_the_library_its_cached_config_names(hub: Path) -> None:
    for repo, model_type in (("someone/asr-v2", "cohere_asr_v2"), ("someone/asr-v1", "cohere_asr"), ("someone/cohere-transcribe-ft", "whisper")):
        (_snapshot(hub, repo) / "config.json").write_text(json.dumps({"model_type": model_type}))
    assert speech_engine_for("someone/asr-v2") == "mlx_audio"
    assert speech_engine_for("someone/asr-v1") == "mlx_audio"
    assert speech_engine_for("someone/cohere-transcribe-ft") == "mlx_whisper", "the cached config wins over the name"
    assert speech_engine_for("someone/not-cached") == "mlx_whisper"
    assert speech_engine_for("someone/Cohere-Transcribe-not-cached") == "mlx_audio"
    assert speech_engine_for(BASE) == "mlx_whisper" and speech_engine_for(NANO) == "mlx_audio"


def test_both_whisper_and_mlx_audio_snapshots_count_as_downloaded(hub: Path) -> None:
    _cache(hub, BASE)
    _cache(hub, NANO)
    (_snapshot(hub, COHERE) / "config.json").write_text("{}")  # the download stopped before the weights
    shard = _snapshot(hub, "someone/sharded-asr")
    (shard / "config.json").write_text("{}")
    (shard / "model-00001-of-00002.safetensors").write_bytes(b"w")
    assert [is_speech_model_downloaded(r) for r in (BASE, NANO, COHERE, TURBO, "someone/sharded-asr")] == [True, True, False, False, False]


def test_old_config_with_a_separate_draft_model_still_loads(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(f'[stt]\nfast_model = "{BASE}"\nmodel = "{COHERE}"\n', encoding="utf-8")
    assert load_config(path).stt.model == COHERE


def test_status_carries_the_speech_models_and_the_app_can_pick_one(hub: Path) -> None:
    _cache(hub, SMALL)
    _cache(hub, NANO)
    cfg, d = IppokoConfig(root_dir=hub.parent), MagicMock()
    host = make_host(cfg, d)
    meta = host._meta()
    assert meta["speech_model"] == SMALL
    assert [(m["id"], m["downloaded"]) for m in meta["speech_models"]] == [
        (BASE, False), (SMALL, True), (MEDIUM, False), (TURBO, False), (NANO_4BIT, False), (NANO, True), (COHERE, False),
    ]
    assert meta["speech_models"][5] == {"id": NANO, "label": "Transcribe 2 Nano", "note": "opt-in, very fast & accurate in noise", "ram_mb": 565, "downloaded": True}

    host._on_message({"type": "set_speech_model", "id": TURBO})
    d.switch_speech_model.assert_called_once_with(CHOICE[TURBO])
    host._on_message({"type": "set_speech_model", "id": "not/a-model"})
    d.switch_speech_model.assert_called_once()


def _switching_daemon(tmp_path: Path) -> tuple:
    path = tmp_path / "config.toml"
    path.write_text(f'[stt]\nmodel = "{NANO}"\n', encoding="utf-8")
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
    _cache(hub, NANO)
    d, path = _switching_daemon(tmp_path)

    d.switch_speech_model(CHOICE[COHERE])
    assert wait_for(lambda: downloads == [COHERE])
    assert d.config.stt.model == NANO, "still transcribing with the old model while downloading"
    release.set()
    assert wait_for(lambda: d.whisper.warmup.called)
    assert d.config.stt.model == COHERE and load_config(path).stt.model == COHERE

    d.switch_speech_model(CHOICE[NANO])
    assert wait_for(lambda: d.config.stt.model == NANO)
    assert downloads == [COHERE], "a model already in the cache is not downloaded again"


def test_a_failed_download_keeps_the_old_model_and_tells_the_user(
    hub: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def offline(repo_id: str) -> None:
        raise OSError("no network")

    notices = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", offline)
    monkeypatch.setattr(daemon_mod, "send_macos_notification", lambda title, body: notices.append(body))
    d, path = _switching_daemon(tmp_path)

    d.switch_speech_model(CHOICE[TURBO])
    assert wait_for(lambda: notices)
    assert "Whisper Large Turbo" in notices[0]
    assert d.config.stt.model == NANO and load_config(path).stt.model == NANO
    d.whisper.warmup.assert_not_called()


class _FakeLibraries:
    """mlx-audio and mlx-whisper stand-ins that record what the engine asks of them."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, heard: str = " Uh, call mom um ") -> None:
        self.loaded: list[str] = []
        self.generated: list[dict] = []
        self.whisper_calls: list[dict] = []
        self.holder = SimpleNamespace(model=None, model_path=None)

        def load(repo: str) -> SimpleNamespace:
            self.loaded.append(repo)
            return SimpleNamespace(generate=lambda audio, **kw: self.generated.append(kw) or SimpleNamespace(text=heard))

        def transcribe(audio, **kw) -> dict:
            self.whisper_calls.append(kw)
            self.holder.model, self.holder.model_path = object(), kw["path_or_hf_repo"]
            return {"text": " Hey Mika.", "segments": []}

        monkeypatch.setitem(sys.modules, "mlx_audio.stt", SimpleNamespace(load=load))
        monkeypatch.setitem(sys.modules, "mlx_whisper", SimpleNamespace(transcribe=transcribe))
        monkeypatch.setitem(sys.modules, "mlx_whisper.transcribe", SimpleNamespace(ModelHolder=self.holder))


def _stt(model: str):
    stt = IppokoConfig().stt
    stt.model = model
    return stt


def test_transcribe_2_hears_verbatim_english_and_ignores_the_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    libs = _FakeLibraries(monkeypatch)
    engine = WhisperEngine(_stt(NANO))

    assert engine.supports_initial_prompt is False
    assert engine.transcribe(np.zeros(16000, dtype=np.float32), initial_prompt="Hey Mika. Mika.") == "Uh, call mom um"
    assert libs.generated == [{"language": "en", "transcript_mode": "verbatim", "word_timestamps": False}]
    assert libs.whisper_calls == []


def test_transcribe_2_silence_hallucinations_come_back_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    _FakeLibraries(monkeypatch, heard=" Thank you. ")
    assert WhisperEngine(_stt(NANO)).transcribe(np.zeros(16000, dtype=np.float32)) == ""


def test_each_newly_configured_model_loads_once_and_the_other_library_lets_go(monkeypatch: pytest.MonkeyPatch) -> None:
    libs = _FakeLibraries(monkeypatch)
    engine = WhisperEngine(_stt(NANO))
    audio = np.zeros(16000, dtype=np.float32)

    engine.warmup()
    engine.warmup()
    engine.transcribe(audio)
    assert libs.loaded == [NANO]

    engine.config.model = TURBO
    assert engine.supports_initial_prompt is True
    assert engine.transcribe(audio, initial_prompt="Hey Mika. Mika.") == "Hey Mika."
    assert [(c["path_or_hf_repo"], c.get("initial_prompt")) for c in libs.whisper_calls] == [(TURBO, "Hey Mika. Mika.")]
    assert libs.holder.model_path == TURBO

    engine.config.model = COHERE
    engine.warmup()
    assert libs.holder.model is None and libs.holder.model_path is None, "Whisper's weights are released for Transcribe 2"
    engine.config.model = NANO
    engine.transcribe(audio)
    assert libs.loaded == [NANO, COHERE, NANO], "a model dropped for another one loads again when picked again"


def test_wake_without_a_prompted_pass_when_the_engine_ignores_prompts() -> None:
    """Transcribe 2 ignores initial_prompt, so a second pass would hear the same words and only cost time."""
    for unprompted, wakes in (("Mika.", True), ("Meeka, go quiet.", True), ("Makeup.", False), ("I have to call Mike later.", False)):
        det, whisper = wake_detector("Mika.", unprompted)
        whisper.supports_initial_prompt = False
        event = det._check_speech_buffer(100.0, keep_buffer=True)
        assert (event is not None, whisper.transcribe.call_count) == (wakes, 1), unprompted


def test_picking_a_second_model_wins_over_an_earlier_slow_download_and_dedupes(
    hub: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release_large, downloads = threading.Event(), []

    def snapshot_download(repo_id: str) -> None:
        downloads.append(repo_id)
        if repo_id == TURBO:
            release_large.wait(3)
        _cache(hub, repo_id)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    _cache(hub, NANO)
    _cache(hub, COHERE)
    d, path = _switching_daemon(tmp_path)

    d.switch_speech_model(CHOICE[TURBO])  # slow
    assert wait_for(lambda: downloads == [TURBO])
    d.switch_speech_model(CHOICE[TURBO])  # duplicate click while downloading
    d.switch_speech_model(CHOICE[COHERE])  # already cached
    assert wait_for(lambda: d.config.stt.model == COHERE)
    host = make_host(d.config, d)
    assert next(m for m in host._meta()["speech_models"] if m["id"] == TURBO)["downloaded"] is False

    release_large.set()
    assert wait_for(lambda: TURBO not in d._speech_downloading)
    assert d.config.stt.model == COHERE and load_config(path).stt.model == COHERE
    assert downloads == [TURBO], "a duplicate pick does not start a second download"
    assert next(m for m in host._meta()["speech_models"] if m["id"] == TURBO)["downloaded"] is True


def test_state_pushes_cache_speech_model_scan_until_model_changes(
    hub: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ippoko.native_host as native_host_mod

    scans = 0
    real_check = native_host_mod.is_speech_model_downloaded

    def counting_check(repo_id: str) -> bool:
        nonlocal scans
        scans += 1
        return real_check(repo_id)

    monkeypatch.setattr(native_host_mod, "is_speech_model_downloaded", counting_check)
    cfg = IppokoConfig(root_dir=hub.parent)
    host = make_host(cfg, MagicMock())

    host._meta()
    first = scans
    host._meta()
    assert scans == first, "repeated state pushes reuse cached download flags"

    cfg.stt.model = COHERE
    host._meta()
    assert scans > first, "changing the configured model refreshes the cache"


def test_download_speech_model_keeps_active_model_and_notifies_when_ready(
    hub: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ippoko.native_host as native_host_mod

    release, notices, sent = threading.Event(), [], []

    def snapshot_download(repo_id: str) -> None:
        release.wait(3)
        _cache(hub, repo_id)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    monkeypatch.setattr(native_host_mod, "send_macos_notification", lambda title, body: notices.append((title, body)))
    _cache(hub, NANO)
    d, path = _switching_daemon(tmp_path)
    host = make_host(d.config, d)
    host.bridge.send = sent.append

    host._on_message({"type": "download_speech_model", "id": TURBO})
    assert wait_for(lambda: host._meta()["speech_downloading"] == [TURBO])
    assert d.config.stt.model == NANO

    release.set()
    assert wait_for(lambda: any(m.get("type") == "model_downloaded" for m in sent))
    assert d.config.stt.model == NANO and load_config(path).stt.model == NANO, "downloading alone never switches the active model"
    assert host._meta()["speech_downloading"] == []
    assert next(m for m in host._meta()["speech_models"] if m["id"] == TURBO)["downloaded"] is True
    assert len(notices) == 1
    assert {"type": "model_downloaded", "kind": "speech", "id": TURBO, "label": "Whisper Large Turbo"} in sent


def test_download_local_model_keeps_active_model_and_notifies_when_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ippoko.native_host as native_host_mod
    from ippoko.models import local_catalog

    notices, sent, downloaded = [], [], []
    monkeypatch.setattr(native_host_mod, "send_macos_notification", lambda title, body: notices.append((title, body)))
    cfg = IppokoConfig(root_dir=tmp_path)
    d = make_daemon(cfg, _on_changed=None)
    d.local_brain.download_model.side_effect = lambda choice: downloaded.append(choice.id)
    host = make_host(cfg, d)
    host.bridge.send = sent.append
    choice = local_catalog(cfg)[1]

    host._on_message({"type": "download_local_model", "id": choice.id})
    assert wait_for(lambda: any(m.get("type") == "model_downloaded" for m in sent))
    assert downloaded == [choice.id]
    assert cfg.local_llm.model != choice.id, "downloading a local model keeps the active one loaded"
    assert len(notices) == 1
    assert {"type": "model_downloaded", "kind": "local", "id": choice.id, "label": choice.label} in sent

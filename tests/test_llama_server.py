"""Local model catalog, the managed llama-server backend, and live switching between local models."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from huggingface_hub import constants as hf_constants

import ippoko.daemon as daemon_mod
import ippoko.local_llm as local_llm_mod
import ippoko.models as models_mod
from helpers import make_daemon, make_host, wait_for
from ippoko.config import IppokoConfig, load_config, on_setting_change, sync_from_disk
from ippoko.daemon import DaemonState
from ippoko.local_llm import LocalBrain
from ippoko.models import (
    LOCAL_CATALOG,
    LocalModelChoice,
    current_local_model,
    find_local_model,
    resolve_local_model,
    set_local_model,
)

QWEN4, QWEN8, MISTRAL24, LLAMA8, QWEN14, QWEN30 = (c.id for c in LOCAL_CATALOG)
def test_local_catalog_lookup_resolve_and_persist(tmp_path: Path) -> None:
    assert [c.engine for c in LOCAL_CATALOG] == ["mlx"] * 6
    assert [c.vision for c in LOCAL_CATALOG] == [True, True, True, False, False, False]
    assert find_local_model(MISTRAL24).repo == MISTRAL24
    assert find_local_model("someone/else") is None

    assert resolve_local_model("mistral").id == MISTRAL24
    assert resolve_local_model("llama").id == LLAMA8
    assert resolve_local_model("qwen 14b").id == QWEN14
    assert resolve_local_model("qwen 30b").id == QWEN30
    assert resolve_local_model("Qwen 8B").id == QWEN8
    assert resolve_local_model("4b").id == QWEN4
    assert resolve_local_model("qwen") is None, "ambiguous across Qwen sizes"
    assert resolve_local_model("nonsense") is None

    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(f'[local_llm]\nmodel = "{QWEN4}"\n', encoding="utf-8")
    cfg = load_config(str(cfg_path))
    assert current_local_model(cfg).id == QWEN4
    assert set_local_model(cfg, find_local_model(MISTRAL24)) is True
    assert set_local_model(cfg, find_local_model(MISTRAL24)) is False
    assert current_local_model(load_config(str(cfg_path))).id == MISTRAL24, "survives a restart"

    cfg.local_llm.model = "my-org/custom-mlx"
    custom = current_local_model(cfg)
    assert (custom.id, custom.engine, custom.repo) == ("my-org/custom-mlx", "mlx", "my-org/custom-mlx")


def test_reload_clears_a_previous_load_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.local_llm.model = MISTRAL24
    brain = LocalBrain(cfg)
    loads: list[str] = []

    def fake_mlx_load(repo: str, **_kw) -> tuple[object, object, MagicMock]:
        loads.append(repo)
        if repo in (QWEN4, MISTRAL24):
            raise RuntimeError("not downloaded")
        return object(), object(), MagicMock()

    monkeypatch.setattr(brain, "_load_mlx", fake_mlx_load)
    monkeypatch.setattr(brain, "_chat_unlocked", lambda *_a, **_kw: "OK")
    assert brain.warmup() is False and brain.warmup() is False
    assert loads == [QWEN4, MISTRAL24], "warmup does not retry a failed load"
    cfg.local_llm.model = QWEN8
    assert brain.reload() is True and brain.warmup() is True


def test_mlx_chat_forwards_repetition_penalty(monkeypatch: pytest.MonkeyPatch) -> None:
    import mlx_vlm

    seen: list[dict] = []
    monkeypatch.setattr(mlx_vlm, "generate", lambda *a, **kw: seen.append(kw) or MagicMock(text="ok"))
    brain = LocalBrain(IppokoConfig())
    brain._model, brain._processor = object(), object()
    brain._tokenizer = MagicMock(apply_chat_template=MagicMock(return_value="<prompt>"))
    brain.chat([{"role": "user", "content": "hi"}], repetition_penalty=1.15)
    assert seen[-1]["repetition_penalty"] == 1.15 and seen[-1]["repetition_context_size"] == 512
    brain.chat([{"role": "user", "content": "hi"}])
    assert "repetition_penalty" not in seen[-1]


def test_native_host_lists_reports_and_switches_local_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    d = MagicMock()
    host = make_host(cfg, d)
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    host._send_model_catalog()
    payload = host.bridge.send.call_args[0][0]
    assert payload["type"] == "model_catalog"
    assert [m["id"] for m in payload["local_models"]] == [QWEN4, LLAMA8, QWEN8, QWEN14, MISTRAL24, QWEN30]
    assert payload["local_models"][4] == {"id": MISTRAL24, "label": "Mistral Small 3.2 24B", "note": "", "quality": "good", "engine": "mlx",
                                          "size_bytes": 0, "ram_gb": 15, "min_ram_gb": 29, "downloaded": False, "is_utility": False}
    assert host._meta()["local_model"] == QWEN4

    host._on_message({"type": "set_local_model", "id": MISTRAL24})
    d.switch_local_model.assert_called_once_with(find_local_model(MISTRAL24))
    host._on_message({"type": "set_local_model", "id": "not/a-model"})
    d.switch_local_model.assert_called_once()


def test_app_always_lists_the_model_in_use(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.local_llm.model = "someone/My-Chat-Model-4bit"
    host = make_host(cfg, MagicMock())
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    host._send_model_catalog()
    listed = host.bridge.send.call_args[0][0]["local_models"]
    assert [m["id"] for m in listed] == [QWEN4, LLAMA8, QWEN8, QWEN14, MISTRAL24, QWEN30, cfg.local_llm.model]
    assert listed[-1]["label"] == "My Model"


def test_custom_models_get_readable_names_and_ram(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.local_llm.model_choices = ["My Pick (Spicy) = a/Some-Long-Repo-4bit", "b/Foo-Small-3.2-24B-Instruct-2506-MLX-mixed_3_4", "c/Offline-12B-mlx-4Bit"]
    cfg.local_llm.model = "a/Some-Long-Repo-4bit"
    host = make_host(cfg, MagicMock())
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr(models_mod, "_download_sizes", {})
    repos = {"a/Some-Long-Repo-4bit": 8_900_000_000, "b/Foo-Small-3.2-24B-Instruct-2506-MLX-mixed_3_4": 11_800_000_000}

    def model_info(_api, repo: str, **_kw):  # noqa: ANN001, ANN202
        if repo not in repos:
            raise OSError("offline")
        return SimpleNamespace(siblings=[SimpleNamespace(rfilename="m.safetensors", size=repos[repo]), SimpleNamespace(rfilename="demo.mp4", size=10**10)])

    monkeypatch.setattr("huggingface_hub.HfApi.model_info", model_info)
    host._refresh_local_models()
    rows = [(m["label"], m["note"], m["ram_gb"]) for m in host.bridge.send.call_args[0][0]["local_models"]]
    assert rows == [("Qwen3-VL 4B", "always loaded", 5), ("My Pick", "Spicy", 11), ("Foo Small 3.2 24B", "", 14), ("Offline 12B", "", 0)]
    assert current_local_model(cfg).label == "My Pick"


def test_app_sees_download_progress_until_it_ends(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    hub = tmp_path / "hub"
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(hub))
    monkeypatch.setattr(models_mod, "_download_sizes", {QWEN8: 500})
    partial = hub / f"models--{QWEN8.replace('/', '--')}" / "blobs"
    partial.mkdir(parents=True)
    (partial / "x.incomplete").write_bytes(b"w" * 120)
    brain = LocalBrain(cfg)
    host = make_host(cfg, MagicMock(local_brain=brain))

    def download(_repo: str, *, local_files_only: bool = False) -> Path:
        if local_files_only:
            raise FileNotFoundError
        assert host._report_download("") == QWEN8
        raise OSError("connection lost")

    monkeypatch.setattr("mlx_vlm.utils.get_model_path", download)
    with pytest.raises(OSError, match="connection lost"):
        brain._load_mlx(QWEN8)
    host.bridge.send.assert_called_once_with({"type": "local_model_download", "id": QWEN8, "size_bytes": 120, "total_bytes": 500})
    assert host._report_download(QWEN8) == ""
    assert [c.args[0]["type"] for c in host.bridge.send.call_args_list[1:]] == ["local_model_download", "model_catalog"]
    assert host.bridge.send.call_args_list[1].args[0]["id"] == ""


def test_chat_quality_follows_model_size() -> None:
    names = ["Qwen3-VL 4B", "Qwen3-VL 8B", "Foo 12B R1", "Qwen3 14B", "Mistral Small 3.2 24B", "Qwen3 30B-A3B MoE", "Mystery"]
    ratings = [models_mod.chat_quality(LocalModelChoice(id="a/b", label=n, engine="mlx", repo="a/b")) for n in names]
    assert ratings == ["bad", "less bad", "decent", "decent", "good", "good", ""]
    assert models_mod.chat_quality(LocalModelChoice(id="a/b", label="Mine", engine="mlx", repo="a/Foo-12B-4bit")) == "decent"


def test_a_partial_snapshot_does_not_count_as_downloaded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A folder with only a README made Ippoko skip the download and fail to load the model."""
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(tmp_path))
    choice = find_local_model(QWEN8)
    snapshot = tmp_path / f"models--{QWEN8.replace('/', '--')}" / "snapshots" / "abc"
    snapshot.mkdir(parents=True)
    monkeypatch.setattr("mlx_vlm.utils.get_model_path", lambda *_a, **_k: snapshot)

    def cached() -> bool:
        assert models_mod.is_downloaded(choice) == (local_llm_mod.cached_mlx_snapshot(QWEN8) is not None)
        return models_mod.is_downloaded(choice)

    (snapshot / "README.md").write_text("hi")
    assert not cached()
    (snapshot / "config.json").write_text("{}")
    assert not cached()
    (snapshot / "model-00001-of-00002.safetensors").write_bytes(b"w")
    assert not cached(), "one shard is still missing"
    (snapshot / "model-00002-of-00002.safetensors").write_bytes(b"w")
    assert cached()

    for shard in snapshot.glob("*.safetensors"):
        shard.unlink()
    (snapshot / "model.safetensors").write_bytes(b"w")
    (snapshot / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors"}}))
    assert cached(), "Qwen3-VL 4B's index names shards its repo doesn't have"


def test_model_choices_replace_the_built_in_list(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text('[local_llm]\nmodel = "a/One"\nmodel_choices = ["a/One", "b/Two"]\n', encoding="utf-8")
    cfg = load_config(str(cfg_path))
    d = MagicMock()
    host = make_host(cfg, d)
    hub = tmp_path / "hub"
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(hub))
    (hub / "models--b--Two").mkdir(parents=True)
    (hub / "models--b--Two" / "w").write_bytes(b"w" * 70)
    host._send_model_catalog()
    listed = host.bridge.send.call_args[0][0]["local_models"]
    assert [(m["id"], m["size_bytes"]) for m in listed] == [(QWEN4, 0), ("a/One", 0), ("b/Two", 70)]

    host._on_message({"type": "set_local_model", "id": "b/Two"})
    assert d.switch_local_model.call_args[0][0].repo == "b/Two"
    host._on_message({"type": "delete_local_model", "id": "b/Two"})
    assert wait_for(lambda: not (hub / "models--b--Two").exists())


@pytest.fixture()
def switch_daemon(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("IPPOKO_HOME", str(tmp_path))
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(f'[local_llm]\nmodel = "{QWEN4}"\n', encoding="utf-8")
    cfg = load_config(str(cfg_path))
    states: list[tuple[DaemonState, str]] = []
    d = make_daemon(cfg, _on_changed=None, _on_state=lambda s, detail: states.append((s, detail)))
    d.local_brain.reload.return_value = True
    on_setting_change(cfg, d._on_setting_changed)
    sync_from_disk(cfg)  # snapshot what is on disk, as the running daemon does
    return cfg, cfg_path, d, states


def test_app_switch_reloads_once_and_returns_to_listening(switch_daemon, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, cfg_path, d, states = switch_daemon
    monkeypatch.setattr(daemon_mod, "is_local_model_cached", lambda _c: True)
    assert d.switch_local_model(find_local_model(MISTRAL24)) is True
    assert wait_for(lambda: states[-1][0] == DaemonState.IDLE)
    assert d.local_brain.reload.call_count == 1
    d.t3.reset_thread.assert_called_once()
    d.t3.invalidate_local_hub_cache.assert_called_once()
    d.t3.prewarm_local_hub.assert_called_once_with(background=True)
    short = find_local_model(MISTRAL24).label
    assert (DaemonState.STARTING, f"Warming up {short}...") in states
    assert MISTRAL24 in cfg_path.read_text(encoding="utf-8")
    assert sync_from_disk(cfg) is False, "our own write is not seen as an external edit"
    assert d.switch_local_model(find_local_model(MISTRAL24)) is False
    assert d.local_brain.reload.call_count == 1


def test_app_switch_to_uncached_model_shows_downloading_then_warming(
    switch_daemon, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, _cfg_path, d, states = switch_daemon
    monkeypatch.setattr(daemon_mod, "is_local_model_cached", lambda _c: False)

    def fake_reload(*, on_phase=None) -> bool:
        if on_phase:
            on_phase("downloading")
            on_phase("warming")
        return True

    d.local_brain.reload.side_effect = fake_reload
    assert d.switch_local_model(find_local_model(LLAMA8)) is True
    assert wait_for(lambda: states[-1][0] == DaemonState.IDLE)
    short = find_local_model(LLAMA8).label
    dl_idx = states.index((DaemonState.DOWNLOADING, f"Downloading {short}..."))
    warm_idx = states.index((DaemonState.STARTING, f"Warming up {short}..."))
    assert dl_idx < warm_idx < len(states) - 1


def test_external_config_edit_reloads_and_failure_notifies(switch_daemon, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, cfg_path, d, states = switch_daemon
    notes: list[str] = []
    monkeypatch.setattr(daemon_mod, "send_macos_notification", lambda title, msg, *a: notes.append(msg))
    d.local_brain.reload.return_value = False
    cfg_path.write_text(f'[local_llm]\nmodel = "{QWEN8}"\n', encoding="utf-8")
    os.utime(cfg_path, (1, 1))
    assert sync_from_disk(cfg) is True
    assert wait_for(lambda: bool(notes)) and wait_for(lambda: states[-1][0] == DaemonState.IDLE)
    assert d.local_brain.reload.call_count == 1 and "Qwen3-VL 8B" in notes[0]
    d.t3.prewarm_local_hub.assert_not_called()


def test_daemon_stop_shuts_down_the_local_model() -> None:
    d = make_daemon(scheduler=MagicMock(), watcher=MagicMock(), _file_watch=None, _caffeinate_proc=None)
    d.stop()
    d.local_brain.close.assert_called_once()


def test_text_only_mlx_model_gets_fallback_chat_template_when_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mlx_vlm
    import mlx_vlm.utils

    class BareTokenizer:
        chat_template = None

        def apply_chat_template(self, messages, **_kw) -> str:
            assert self.chat_template is not None
            return "[INST] hi [/INST]"

    tok = BareTokenizer()
    phases: list[str] = []
    monkeypatch.setattr(local_llm_mod, "cached_mlx_snapshot", lambda _repo: None)
    monkeypatch.setattr(mlx_vlm.utils, "get_model_path", lambda _repo: tmp_path)
    monkeypatch.setattr(mlx_vlm, "load", lambda _repo: (object(), tok))
    monkeypatch.setattr(mlx_vlm, "generate", lambda *a, **kw: MagicMock(text="OK"))
    cfg = IppokoConfig()
    cfg.local_llm.model = QWEN14
    brain = LocalBrain(cfg)
    assert brain.warmup(on_phase=phases.append) is True
    assert phases == ["downloading", "warming"]
    assert brain._tokenizer is tok and "[INST]" in tok.chat_template


def test_cached_mlx_snapshot_uses_get_model_path_local_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import mlx_vlm.utils

    assert local_llm_mod.cached_mlx_snapshot(str(tmp_path)) == tmp_path

    seen: list[tuple[str, bool]] = []

    def fake_get_model_path(repo: str, *, local_files_only: bool = False, **_kw) -> Path:
        seen.append((repo, local_files_only))
        if repo == "org/missing":
            raise FileNotFoundError("not cached")
        return tmp_path

    monkeypatch.setattr(mlx_vlm.utils, "get_model_path", fake_get_model_path)
    assert local_llm_mod.cached_mlx_snapshot("org/missing") is None
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors").write_bytes(b"w")
    assert local_llm_mod.cached_mlx_snapshot("org/cached") == tmp_path
    assert seen == [("org/missing", True), ("org/cached", True)]


def test_cached_mlx_model_skips_downloading_phase(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import mlx_vlm
    import mlx_vlm.utils

    tok = MagicMock(chat_template="{{ bos_token }}")
    tok.apply_chat_template.return_value = "hi"
    phases: list[str] = []
    monkeypatch.setattr(local_llm_mod, "cached_mlx_snapshot", lambda _repo: tmp_path)
    monkeypatch.setattr(mlx_vlm.utils, "get_model_path", lambda _repo: (_ for _ in ()).throw(AssertionError("should not download")))
    loaded_paths: list[str] = []
    monkeypatch.setattr(mlx_vlm, "load", lambda path: (loaded_paths.append(path), (object(), tok))[1])
    monkeypatch.setattr(mlx_vlm, "generate", lambda *a, **kw: MagicMock(text="OK"))
    cfg = IppokoConfig()
    cfg.local_llm.model = LLAMA8
    brain = LocalBrain(cfg)
    assert brain.warmup(on_phase=phases.append) is True
    assert phases == ["warming"] and loaded_paths == [str(tmp_path), str(tmp_path)]

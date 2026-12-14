"""First-run setup wizard and idempotent config.toml bootstrapping."""

from __future__ import annotations

from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

from ippoko import CODE_ROOT
from ippoko.config import DEFAULT_SPEECH_MODEL, IppokoConfig, ensure_config_file, load_config
from ippoko.models import LOCAL_CATALOG, UTILITY_MODEL
from ippoko.ram import BYTES_PER_GIB, SystemMemory
from ippoko.setup_wizard import run_setup
from ippoko.smart_turn import SMART_TURN_FILENAME
from ippoko.tts import resolve_voice_settings


def _fake_hf_cache(cache_dir: Path, repo: str, size: int) -> None:
    blob = cache_dir / f"models--{repo.replace('/', '--')}" / "blobs" / "weights"
    blob.parent.mkdir(parents=True, exist_ok=True)
    blob.write_bytes(b"x" * size)


def test_ensure_config_file_is_idempotent(tmp_path: Path) -> None:
    cfg = IppokoConfig(root_dir=tmp_path, config_file=tmp_path / "config.toml")
    path, created = ensure_config_file(cfg)
    assert created is True and path == tmp_path / "config.toml" and path.exists()
    assert path.read_text() == (CODE_ROOT / "config.example.toml").read_text(), "seeded from the code, written to the data home"

    path.write_text('[assistant]\nname = "Nova"\n', encoding="utf-8")
    path2, created2 = ensure_config_file(cfg)
    assert created2 is False and path2 == path
    assert load_config(path).assistant.name == "Nova"


@pytest.mark.parametrize(("tts_section", "spec"), [
    ("", "af_bella"),
    ('voice_preset = ""', "af_bella"),
    ('voice_preset = "ippoko"', "bm_george"),
    ('voice_preset = "cozy"', "af_heart"),
    ('kokoro_voice = "am_michael"', "am_michael"),
])
def test_playful_is_only_the_default_voice(tmp_path: Path, tts_section: str, spec: str) -> None:
    path = tmp_path / "config.toml"
    path.write_text(f"[tts]\n{tts_section}\n", encoding="utf-8")
    assert resolve_voice_settings(load_config(path))[0] == spec


def test_setup_downloads_missing_base_and_selected_model(tmp_path: Path) -> None:
    cache = tmp_path / "hf-cache"
    cache.mkdir()
    cfg = IppokoConfig(root_dir=tmp_path, config_file=tmp_path / "config.toml")

    kokoro_calls: list[Path] = []
    smart_turn_calls: list[Path] = []
    hf_calls: list[str] = []
    buf = StringIO()
    rc = run_setup(
        cfg,
        console=Console(file=buf, force_terminal=False, width=160),
        model="8b",
        yes=True,
        build_native=False,
        cache_dir=cache,
        system_memory=SystemMemory(32 * BYTES_PER_GIB),  # CI runners have 7 GB, too little for the 8B model
        download_kokoro_fn=lambda c: kokoro_calls.append(c.models_dir),
        download_smart_turn_fn=lambda c: smart_turn_calls.append(c.models_dir),
        download_hf_fn=hf_calls.append,
    )
    assert rc == 0
    assert (tmp_path / "config.toml").exists()
    assert load_config(tmp_path / "config.toml").local_llm.model == LOCAL_CATALOG[1].id
    assert len(kokoro_calls) == 1
    assert len(smart_turn_calls) == 1
    assert hf_calls == [cfg.stt.model, UTILITY_MODEL, LOCAL_CATALOG[1].id]
    text = buf.getvalue()
    assert "Base Assets" in text and "Smart Turn" in text and "Total Disk" in text and "GB" in text


def test_setup_skips_already_cached_assets_and_accepts_custom_repo(tmp_path: Path) -> None:
    cache = tmp_path / "hf-cache"
    cfg = IppokoConfig(root_dir=tmp_path, config_file=tmp_path / "config.toml")
    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    (cfg.models_dir / "kokoro-v1.0.onnx").write_bytes(b"k" * 100)
    (cfg.models_dir / "voices-v1.0.bin").write_bytes(b"v" * 100)
    (cfg.models_dir / SMART_TURN_FILENAME).write_bytes(b"s" * 100)
    _fake_hf_cache(cache, cfg.stt.model, 500)
    _fake_hf_cache(cache, UTILITY_MODEL, 3000)

    kokoro_calls: list[Path] = []
    smart_turn_calls: list[Path] = []
    hf_calls: list[str] = []
    confirm_prompts: list[str] = []
    rc = run_setup(
        cfg,
        console=Console(file=StringIO(), force_terminal=False, width=160),
        prompt_fn=lambda *_a, **_kw: "custom-org/my-mlx-model",
        confirm_fn=lambda msg, **_kw: confirm_prompts.append(msg) or True,
        build_native=False,
        cache_dir=cache,
        system_memory=SystemMemory(32 * BYTES_PER_GIB),  # keeps the cached default speech model on 7 GB CI runners
        download_kokoro_fn=lambda c: kokoro_calls.append(c.models_dir),
        download_smart_turn_fn=lambda c: smart_turn_calls.append(c.models_dir),
        download_hf_fn=hf_calls.append,
    )
    assert rc == 0
    assert kokoro_calls == []
    assert smart_turn_calls == []
    assert hf_calls == ["custom-org/my-mlx-model"]
    assert confirm_prompts and "custom model" in confirm_prompts[0]
    assert load_config(tmp_path / "config.toml").local_llm.model == "custom-org/my-mlx-model"


def test_setup_no_download_only_writes_config(tmp_path: Path) -> None:
    cfg = IppokoConfig(root_dir=tmp_path, config_file=tmp_path / "config.toml")
    hf_calls: list[str] = []
    rc = run_setup(
        cfg,
        console=Console(file=StringIO(), force_terminal=False, width=160),
        model="4b",
        yes=True,
        no_download=True,
        build_native=False,
        cache_dir=tmp_path / "empty",
        download_hf_fn=hf_calls.append,
    )
    assert rc == 0 and hf_calls == []
    assert load_config(tmp_path / "config.toml").local_llm.model == UTILITY_MODEL


def test_setup_enter_keeps_a_custom_model(tmp_path: Path) -> None:
    cfg = IppokoConfig(root_dir=tmp_path, config_file=tmp_path / "config.toml")
    cfg.local_llm.model = "someone/My-Chat-Model-4bit"
    buf = StringIO()
    rc = run_setup(
        cfg, console=Console(file=buf, force_terminal=False, width=200), no_download=True, build_native=False,
        cache_dir=tmp_path / "hf-cache", prompt_fn=lambda *_a, default, **_k: default,
    )
    assert rc == 0
    assert load_config(tmp_path / "config.toml").local_llm.model == "someone/My-Chat-Model-4bit"
    row = next(line for line in buf.getvalue().splitlines() if "My Model" in line)
    assert "current" in row and "0.00 GB" not in row


def _setup_speech(tmp_path: Path, mac_gb: int) -> tuple[str, list[str]]:
    cfg = IppokoConfig(root_dir=tmp_path, config_file=tmp_path / "config.toml")
    hf_calls: list[str] = []
    rc = run_setup(
        cfg, console=Console(file=StringIO(), force_terminal=False, width=160), model="4b", yes=True, build_native=False,
        cache_dir=tmp_path / "hf-cache", system_memory=SystemMemory(mac_gb * BYTES_PER_GIB),
        download_kokoro_fn=lambda _c: None, download_smart_turn_fn=lambda _c: None, download_hf_fn=hf_calls.append,
    )
    assert rc == 0
    return load_config(tmp_path / "config.toml").stt.model, hf_calls


@pytest.mark.parametrize(("mac_gb", "speech"), [
    (8, "mlx-community/whisper-base.en-mlx"),
    (16, DEFAULT_SPEECH_MODEL),
    (32, DEFAULT_SPEECH_MODEL),
])
def test_fresh_setup_writes_and_downloads_the_speech_model_for_this_macs_ram(tmp_path: Path, mac_gb: int, speech: str) -> None:
    written, hf_calls = _setup_speech(tmp_path, mac_gb)
    assert written == speech
    assert hf_calls == [speech, UTILITY_MODEL]


def test_setup_keeps_the_speech_model_of_an_existing_config(tmp_path: Path) -> None:
    (tmp_path / "config.toml").write_text((CODE_ROOT / "config.example.toml").read_text(), encoding="utf-8")
    written, hf_calls = _setup_speech(tmp_path, 8)
    assert written == DEFAULT_SPEECH_MODEL
    assert hf_calls == [DEFAULT_SPEECH_MODEL, UTILITY_MODEL]

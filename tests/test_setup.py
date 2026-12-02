"""First-run setup wizard and idempotent config.toml bootstrapping."""

from __future__ import annotations

from io import StringIO
from pathlib import Path

from rich.console import Console

from ippoko.config import IppokoConfig, ensure_config_file, load_config
from ippoko.models import LOCAL_CATALOG, UTILITY_MODEL
from ippoko.setup_wizard import run_setup


def _seed_example(root: Path) -> None:
    example = Path(__file__).resolve().parents[1] / "config.example.toml"
    (root / "config.example.toml").write_text(example.read_text(encoding="utf-8"), encoding="utf-8")


def _fake_hf_cache(cache_dir: Path, repo: str, size: int) -> None:
    blob = cache_dir / f"models--{repo.replace('/', '--')}" / "blobs" / "weights"
    blob.parent.mkdir(parents=True, exist_ok=True)
    blob.write_bytes(b"x" * size)


def test_ensure_config_file_is_idempotent(tmp_path: Path) -> None:
    _seed_example(tmp_path)
    cfg = IppokoConfig(root_dir=tmp_path, config_file=tmp_path / "config.toml")
    path, created = ensure_config_file(cfg)
    assert created is True and path == tmp_path / "config.toml" and path.exists()

    path.write_text('[assistant]\nname = "Nova"\n', encoding="utf-8")
    path2, created2 = ensure_config_file(cfg)
    assert created2 is False and path2 == path
    assert load_config(path).assistant.name == "Nova"


def test_setup_downloads_missing_base_and_selected_model(tmp_path: Path) -> None:
    _seed_example(tmp_path)
    cache = tmp_path / "hf-cache"
    cache.mkdir()
    cfg = IppokoConfig(root_dir=tmp_path, config_file=tmp_path / "config.toml")

    kokoro_calls: list[Path] = []
    hf_calls: list[str] = []
    buf = StringIO()
    rc = run_setup(
        cfg,
        console=Console(file=buf, force_terminal=False, width=160),
        model="8b",
        yes=True,
        build_native=False,
        cache_dir=cache,
        download_kokoro_fn=lambda c: kokoro_calls.append(c.models_dir),
        download_hf_fn=hf_calls.append,
    )
    assert rc == 0
    assert (tmp_path / "config.toml").exists()
    assert load_config(tmp_path / "config.toml").local_llm.model == LOCAL_CATALOG[1].id
    assert len(kokoro_calls) == 1
    assert hf_calls == [cfg.stt.model, UTILITY_MODEL, LOCAL_CATALOG[1].id]
    text = buf.getvalue()
    assert "Base Assets" in text and "Total Disk" in text and "GB" in text


def test_setup_skips_already_cached_assets_and_accepts_custom_repo(tmp_path: Path) -> None:
    _seed_example(tmp_path)
    cache = tmp_path / "hf-cache"
    cfg = IppokoConfig(root_dir=tmp_path, config_file=tmp_path / "config.toml")
    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    (cfg.models_dir / "kokoro-v1.0.onnx").write_bytes(b"k" * 100)
    (cfg.models_dir / "voices-v1.0.bin").write_bytes(b"v" * 100)
    _fake_hf_cache(cache, cfg.stt.model, 500)
    _fake_hf_cache(cache, UTILITY_MODEL, 3000)

    kokoro_calls: list[Path] = []
    hf_calls: list[str] = []
    confirm_prompts: list[str] = []
    rc = run_setup(
        cfg,
        console=Console(file=StringIO(), force_terminal=False, width=160),
        prompt_fn=lambda *_a, **_kw: "custom-org/my-mlx-model",
        confirm_fn=lambda msg, **_kw: confirm_prompts.append(msg) or True,
        build_native=False,
        cache_dir=cache,
        download_kokoro_fn=lambda c: kokoro_calls.append(c.models_dir),
        download_hf_fn=hf_calls.append,
    )
    assert rc == 0
    assert kokoro_calls == []
    assert hf_calls == ["custom-org/my-mlx-model"]
    assert confirm_prompts and "custom model" in confirm_prompts[0]
    assert load_config(tmp_path / "config.toml").local_llm.model == "custom-org/my-mlx-model"


def test_setup_no_download_only_writes_config(tmp_path: Path) -> None:
    _seed_example(tmp_path)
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

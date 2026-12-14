"""Interactive and scriptable first-run setup: config.toml, base voice assets, conversational model, and native app."""

from __future__ import annotations

import shutil
import subprocess
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.table import Table

from ippoko import CODE_ROOT
from ippoko.config import DEFAULT_SPEECH_MODEL, IppokoConfig, ensure_config_file, update_toml_value
from ippoko.local_llm import cached_mlx_snapshot
from ippoko.models import (
    UTILITY_MODEL,
    LocalModelChoice,
    current_local_model,
    find_local_model,
    is_speech_model_downloaded,
    local_catalog,
    repo_disk_size,
    resolve_local_model,
)
from ippoko.ram import (
    FitStatus,
    LocalModelFit,
    SystemMemory,
    assess_local_model_fit,
    default_speech_model,
    effective_ram_gb,
    read_system_memory,
    speech_ram_mb_for,
    utility_model_ram_gb,
)
from ippoko.smart_turn import SMART_TURN_EST_GB, download_smart_turn_model, smart_turn_model_path
from ippoko.tts import KOKORO_MODEL_URL, KOKORO_VOICES_URL

KOKORO_EST_GB = 0.34
UTILITY_EST_GB = 3.11


@dataclass(frozen=True)
class AssetStatus:
    name: str
    kind: str  # "kokoro" | "smart_turn" | "hf"
    target: str  # repo id, "kokoro", or "smart_turn"
    est_gb: float
    cached_bytes: int

    @property
    def cached(self) -> bool:
        return self.cached_bytes > 0

    @property
    def download_gb(self) -> float:
        return 0.0 if self.cached else self.est_gb

    @property
    def disk_gb(self) -> float:
        return round(self.cached_bytes / 1e9, 2) if self.cached else self.est_gb


def _kokoro_cached_bytes(config: IppokoConfig) -> int:
    files = (config.models_dir / "kokoro-v1.0.onnx", config.models_dir / "voices-v1.0.bin")
    if all(p.is_file() and p.stat().st_size > 0 for p in files):
        return sum(p.stat().st_size for p in files)
    return 0


def _smart_turn_cached_bytes(config: IppokoConfig) -> int:
    path = smart_turn_model_path(config)
    return path.stat().st_size if path.is_file() and path.stat().st_size > 0 else 0


def _hf_cached_bytes(repo: str, cache_dir: Path | str | None = None) -> int:
    if cache_dir is None and cached_mlx_snapshot(repo) is None:
        return 0
    return repo_disk_size(repo, cache_dir=cache_dir)


def _speech_cached_bytes(repo: str, cache_dir: Path | str | None = None) -> int:
    """Whisper snapshots hold `weights.*`, not the `*.safetensors` that `cached_mlx_snapshot` looks for."""
    if cache_dir is None and not is_speech_model_downloaded(repo):
        return 0
    return repo_disk_size(repo, cache_dir=cache_dir)


def base_assets(config: IppokoConfig, *, cache_dir: Path | str | None = None) -> list[AssetStatus]:
    stt_repo = config.stt.model
    assets = [
        AssetStatus("Kokoro neural TTS", "kokoro", "kokoro", KOKORO_EST_GB, _kokoro_cached_bytes(config)),
    ]
    if config.smart_turn.enabled:
        assets.append(
            AssetStatus(
                "Smart Turn v3 (acoustic turn-end)",
                "smart_turn",
                "smart_turn",
                SMART_TURN_EST_GB,
                _smart_turn_cached_bytes(config),
            )
        )
    assets.extend([
        AssetStatus(
            f"Speech STT ({stt_repo.split('/')[-1]})", "hf", stt_repo, speech_ram_mb_for(stt_repo) / 1000.0, _speech_cached_bytes(stt_repo, cache_dir)
        ),
        AssetStatus("Qwen3-VL 4B (turn-gate, tools & vision)", "hf", UTILITY_MODEL, UTILITY_EST_GB, _hf_cached_bytes(UTILITY_MODEL, cache_dir)),
    ])
    return assets


def download_kokoro(config: IppokoConfig) -> None:
    config.models_dir.mkdir(parents=True, exist_ok=True)
    for filename, url in (("kokoro-v1.0.onnx", KOKORO_MODEL_URL), ("voices-v1.0.bin", KOKORO_VOICES_URL)):
        dest = config.models_dir / filename
        if dest.is_file() and dest.stat().st_size > 0:
            continue
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dest)


def download_smart_turn(config: IppokoConfig) -> None:
    download_smart_turn_model(smart_turn_model_path(config))


def download_hf_repo(repo: str) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=repo)


def _fmt_gb(gb: float) -> str:
    return f"{gb:.1f} GB" if gb >= 1.0 else f"{gb:.2f} GB"


def _resolve_model_arg(query: str) -> LocalModelChoice:
    if found := find_local_model(query) or resolve_local_model(query):
        return found
    return LocalModelChoice(id=query, label=query, engine="mlx", repo=query)


def _model_table(
    choices: tuple[LocalModelChoice, ...],
    base_total_gb: float,
    base_download_gb: float,
    current_id: str,
    cached_sizes: dict[str, int],
    fits: dict[str, LocalModelFit],
    util_ram_gb: int,
) -> Table:
    table = Table(title="Conversational Local Models (MLX · Apple Silicon)")
    for col in ("#", "Model", "Vision", "Est. RAM", "Model Size", "Total Disk (incl. Base)", "Status"):
        table.add_column(col)
    for idx, choice in enumerate(choices, start=1):
        is_base = choice.id == UTILITY_MODEL
        cached_b = cached_sizes.get(choice.id, 0)
        extra_disk = 0.0 if is_base else (round(cached_b / 1e9, 2) if cached_b else choice.disk_gb)
        extra_dl = 0.0 if (is_base or cached_b) else choice.disk_gb
        total_disk = base_total_gb + extra_disk
        ram_gb = effective_ram_gb(choice, disk_bytes=cached_b)
        ram_note = f"~{ram_gb} GB" if is_base and ram_gb else f"~{ram_gb + util_ram_gb} GB (w/ util)" if ram_gb else "unknown"
        status_parts = []
        if choice.id == current_id:
            status_parts.append("current")
        if fits[choice.id].status == FitStatus.BLOCKED_TOTAL_RAM:
            status_parts.append(f"[red]needs {fits[choice.id].min_total_gb}+ GB RAM[/red]")
        if is_base:
            status_parts.append("included in base")
        elif cached_b:
            status_parts.append(f"cached ({_fmt_gb(cached_b / 1e9)})")
        else:
            status_parts.append(f"+{_fmt_gb(extra_dl)} download" if extra_dl else "not downloaded")
        name = choice.label
        table.add_row(
            str(idx),
            name,
            "unknown" if not ram_gb else "yes" if choice.vision else "via util",
            ram_note,
            "0 GB extra" if is_base else _fmt_gb(extra_disk) if extra_disk else "unknown",
            f"{_fmt_gb(total_disk)} ({_fmt_gb(base_download_gb + extra_dl)} to download)",
            ", ".join(status_parts),
        )
    return table


def _fit(
    config: IppokoConfig,
    choice: LocalModelChoice,
    current: LocalModelChoice,
    memory: SystemMemory,
    *,
    util_ram_gb: int,
    disk_bytes: int = 0,
) -> LocalModelFit:
    return assess_local_model_fit(
        effective_ram_gb(choice, disk_bytes=disk_bytes), candidate_is_utility=choice.id == UTILITY_MODEL,
        current_ram_gb=effective_ram_gb(current), current_is_utility=current.id == UTILITY_MODEL,
        memory=memory, utility_ram_gb=util_ram_gb, speech_ram_mb=speech_ram_mb_for(config.stt.model),
    )


def _explain_fit(out: Console, choice: LocalModelChoice, fit: LocalModelFit, *, util_ram_gb: int, disk_bytes: int = 0) -> None:
    if fit.status == FitStatus.BLOCKED_TOTAL_RAM:
        ram_gb = effective_ram_gb(choice, disk_bytes=disk_bytes)
        util_part = f"~{util_ram_gb} GB tools & vision" if util_ram_gb > 0 else "tools & vision"
        out.print(
            f"[red]{choice.label} needs a Mac with at least {fit.min_total_gb} GB RAM (~{ram_gb} GB model + {util_part} + "
            f"speech, macOS and your apps); this Mac has {fit.total_ram_gb:.0f} GB. Pick a smaller model.[/red]"
        )
    elif fit.status == FitStatus.WARN_LOW_AVAILABLE:
        out.print(
            f"[yellow]{choice.label} needs ~{fit.additional_gb} GB more RAM, and only ~{fit.available_ram_gb or 0:.1f} GB is free "
            "right now. Close other apps first, or your Mac may slow down or fail to load it.[/yellow]"
        )


def run_setup(
    config: IppokoConfig,
    *,
    console: Console | None = None,
    model: str | None = None,
    yes: bool = False,
    no_download: bool = False,
    build_native: bool | None = None,
    cache_dir: Path | str | None = None,
    download_kokoro_fn: Callable[[IppokoConfig], None] = download_kokoro,
    download_smart_turn_fn: Callable[[IppokoConfig], None] = download_smart_turn,
    download_hf_fn: Callable[[str], None] = download_hf_repo,
    build_native_fn: Callable[[Path], int] | None = None,
    prompt_fn: Callable[..., str] = Prompt.ask,
    confirm_fn: Callable[..., bool] = Confirm.ask,
    system_memory: SystemMemory | None = None,
) -> int:
    out = console or Console()
    memory = system_memory or read_system_memory()
    cfg_path, created = ensure_config_file(config)
    if created and config.stt.model == DEFAULT_SPEECH_MODEL:
        recommended_stt = default_speech_model(memory)
        if recommended_stt != config.stt.model:
            config.stt.model = recommended_stt
            update_toml_value(cfg_path, "stt", "model", recommended_stt)
    out.print(
        Panel(
            f"[bold]Config:[/bold] {cfg_path} ({'created from config.example.toml' if created else 'existing'})\n"
            f"[bold]Models dir:[/bold] {config.models_dir}\n"
            f"[bold]Data dir:[/bold] {config.data_dir}",
            title="Ippoko Setup",
            border_style="blue",
        )
    )

    assets = base_assets(config, cache_dir=cache_dir)
    base_total_gb = sum(a.disk_gb for a in assets)
    base_dl_gb = sum(a.download_gb for a in assets)

    base_table = Table(title="Base Assets (Required for Local Voice)")
    for col in ("Component", "Disk Size", "Status"):
        base_table.add_column(col)
    for asset in assets:
        status = f"[green]cached ({_fmt_gb(asset.disk_gb)})[/green]" if asset.cached else f"[yellow]needs download (~{_fmt_gb(asset.est_gb)})[/yellow]"
        base_table.add_row(asset.name, _fmt_gb(asset.disk_gb), status)
    out.print(base_table)
    out.print(f"[dim]Base footprint: ~{_fmt_gb(base_total_gb)} total (~{_fmt_gb(base_dl_gb)} to download).[/dim]\n")

    choices = local_catalog(config)
    cached_sizes = {c.id: _hf_cached_bytes(c.repo, cache_dir) for c in choices}
    current = current_local_model(config)
    util_ram_gb = utility_model_ram_gb(UTILITY_MODEL, disk_bytes=cached_sizes.get(UTILITY_MODEL, 0))
    fits = {c.id: _fit(config, c, current, memory, util_ram_gb=util_ram_gb, disk_bytes=cached_sizes.get(c.id, 0)) for c in choices}
    out.print(_model_table(choices, base_total_gb, base_dl_gb, current.id, cached_sizes, fits, util_ram_gb))

    if model or yes:
        chosen = _resolve_model_arg(model.strip()) if model else current
        disk_b = cached_sizes.get(chosen.id, 0)
        fit = _fit(config, chosen, current, memory, util_ram_gb=util_ram_gb, disk_bytes=disk_b)
        _explain_fit(out, chosen, fit, util_ram_gb=util_ram_gb, disk_bytes=disk_b)
        if fit.status == FitStatus.BLOCKED_TOTAL_RAM:
            return 1
    else:
        default_idx = next((str(i) for i, c in enumerate(choices, 1) if c.id == current.id), "1")
        while True:
            raw = prompt_fn(
                f"Choose conversational model [1-{len(choices)} or Hugging Face MLX repo ID]",
                default=default_idx,
            ).strip()
            chosen = choices[int(raw) - 1] if raw.isdigit() and 1 <= int(raw) <= len(choices) else _resolve_model_arg(raw)
            disk_b = cached_sizes.get(chosen.id, 0)
            fit = _fit(config, chosen, current, memory, util_ram_gb=util_ram_gb, disk_bytes=disk_b)
            _explain_fit(out, chosen, fit, util_ram_gb=util_ram_gb, disk_bytes=disk_b)
            if fit.status == FitStatus.OK or (
                fit.status == FitStatus.WARN_LOW_AVAILABLE and confirm_fn("Continue with this model anyway?", default=False)
            ):
                break

    update_toml_value(cfg_path, "local_llm", "model", chosen.id)
    config.local_llm.model = chosen.id
    out.print(f"[green]Selected conversational model:[/green] [bold]{chosen.id}[/bold]")

    needs_chat_dl = chosen.id != UTILITY_MODEL and _hf_cached_bytes(chosen.repo, cache_dir) == 0
    needs_any_dl = any(not a.cached for a in assets) or needs_chat_dl
    extra_dl_gb = chosen.disk_gb if needs_chat_dl else 0.0
    total_dl_gb = base_dl_gb + extra_dl_gb

    if not no_download:
        dl_label = (
            f"~{_fmt_gb(total_dl_gb)} + custom model"
            if (needs_chat_dl and chosen.disk_gb == 0.0)
            else f"~{_fmt_gb(total_dl_gb)} total"
        )
        should_dl = True if (yes or not needs_any_dl) else confirm_fn(
            f"Download missing models now ({dl_label})?", default=True
        )
        if should_dl:
            for asset in assets:
                if asset.cached:
                    continue
                with out.status(f"Downloading {asset.name}..."):
                    if asset.kind == "kokoro":
                        download_kokoro_fn(config)
                    elif asset.kind == "smart_turn":
                        download_smart_turn_fn(config)
                    else:
                        download_hf_fn(asset.target)
                out.print(f"[green]Ready:[/green] {asset.name}")
            if needs_chat_dl:
                with out.status(f"Downloading {chosen.id}..."):
                    download_hf_fn(chosen.repo)
                out.print(f"[green]Ready:[/green] {chosen.id}")
            if not needs_any_dl:
                out.print("[green]All selected models are already cached on this Mac.[/green]")

    app_bin = CODE_ROOT / "native" / "Ippoko.app" / "Contents" / "MacOS" / "IppokoApp"
    build_script = CODE_ROOT / "native" / "build_app.sh"
    want_build = build_native
    if want_build is None and build_script.exists() and shutil.which("swift"):
        want_build = not app_bin.exists() if yes else confirm_fn(
            "Build native macOS app (native/Ippoko.app with hardware echo cancellation)?", default=not app_bin.exists()
        )
    if want_build and build_script.exists():
        runner = build_native_fn or (lambda root: subprocess.run(["zsh", str(root / "native" / "build_app.sh")], check=False).returncode)
        rc = runner(CODE_ROOT)
        if rc != 0:
            out.print("[red]Native build failed; you can retry later with `zsh native/build_app.sh`.[/red]")
            return 1

    out.print(
        "\n[bold green]Setup complete.[/bold green]\n"
        "Next steps:\n"
        "  • Start in your terminal:      [cyan]uv run ippoko run[/cyan]\n"
        "  • Install macOS menu bar app:  [cyan]uv run ippoko service install --native[/cyan]\n"
        "  • Rename or pick a voice:      [cyan]uv run ippoko rename Nova --voice cozy[/cyan]"
    )
    return 0

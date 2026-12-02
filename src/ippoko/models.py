from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ippoko.config import IppokoConfig, set_settings


@dataclass(frozen=True)
class ModelChoice:
    provider: str
    model: str
    label: str
    provider_label: str
    aliases: tuple[str, ...] = ()

    @property
    def key(self) -> str:
        return f"{self.provider}/{self.model}"


EFFORT_OPTION: dict[str, tuple[str, tuple[str, ...]]] = {
    "claudeAgent": ("effort", ("low", "medium", "high", "xhigh", "max")),
    "codex": ("reasoningEffort", ("low", "medium", "high", "xhigh", "max")),
    "antigravity": ("thought_level", ("low", "medium", "high")),
    "opencode": ("variant", ("low", "high", "max")),
}

CATALOG: tuple[ModelChoice, ...] = (
    ModelChoice("claudeAgent", "claude-sonnet-5-5", "Claude Sonnet 5.5", "Claude", ("sonnet", "claude sonnet")),
    ModelChoice("claudeAgent", "claude-opus-5-5", "Claude Opus 5.5", "Claude", ("opus", "claude opus")),
    ModelChoice("claudeAgent", "claude-haiku-5-5", "Claude Haiku 5.5", "Claude", ("haiku", "claude haiku")),
    ModelChoice("claudeAgent", "claude-fable-5-2", "Claude Fable 5.2", "Claude", ("fable", "claude fable")),
    ModelChoice("codex", "gpt-6.2-sol", "GPT-6.2 Sol", "OpenAI Codex", ("sol", "gpt sol")),
    ModelChoice("codex", "gpt-6.2-astra", "GPT-6.2 Astra", "OpenAI Codex", ("astra", "gpt astra")),
    ModelChoice("codex", "gpt-6.1-terra", "GPT-6.1 Terra", "OpenAI Codex", ("terra", "gpt terra")),
    ModelChoice("antigravity_gemini", "gemini-4-neon", "Gemini 4 Neon", "Gemini", ("gemini", "neon", "gemini neon")),
    ModelChoice("antigravity_gemini", "gemini-4-carbon", "Gemini 4 Carbon", "Gemini", ("carbon", "gemini carbon")),
    ModelChoice("antigravity_gemini", "gemini-4-argon", "Gemini 4 Argon", "Gemini", ("argon", "gemini argon")),
    ModelChoice("opencode", "deepseek/deepseek-v4-pro", "DeepSeek V4 Pro", "OpenCode", ("deepseek",)),
)


def driver_of(provider: str) -> str:
    return "antigravity" if provider.startswith("antigravity") else provider


def effort_option(provider: str, level: str) -> str | None:
    spec = EFFORT_OPTION.get(driver_of(provider))
    if not spec or not level:
        return None
    option_id, allowed = spec
    if level not in allowed:
        level = "high" if level in ("xhigh", "max", "ultra", "ultrathink") and "high" in allowed else allowed[0]
    return f"{option_id}={level}"


def find(provider: str, model: str) -> ModelChoice | None:
    return next((c for c in CATALOG if c.provider == provider and c.model == model), None)


def current(config: IppokoConfig) -> ModelChoice:
    t3 = config.t3
    return find(t3.provider, t3.model) or ModelChoice(t3.provider, t3.model, t3.model, t3.provider)


def resolve(query: str) -> ModelChoice | None:
    q = query.strip().lower()
    if not q:
        return None
    for c in CATALOG:
        if q in (c.key.lower(), c.model.lower(), c.label.lower()) or q in c.aliases:
            return c
    words = re.findall(r"[a-z0-9.]+", q)
    haystacks = {c: f"{c.label} {c.model} {' '.join(c.aliases)}".lower() for c in CATALOG}
    matches = [c for c, text in haystacks.items() if words and all(w in text for w in words)]
    return matches[0] if len(matches) == 1 else None


def set_model(config: IppokoConfig, choice: ModelChoice) -> bool:
    changes = [("t3", "provider", choice.provider), ("t3", "model", choice.model)]
    return set_settings(config, changes, source="model switch")


# Always loaded for tools, turn-taking and screenshots, whichever model the user picked to talk to.
UTILITY_MODEL = "mlx-community/Qwen3-VL-4B-Instruct-4bit"
VISION_FALLBACK_MODEL = UTILITY_MODEL


@dataclass(frozen=True)
class LocalModelChoice:
    id: str
    label: str
    engine: Literal["mlx", "llama_cpp"]
    repo: str
    vision: bool = True
    disk_gb: float = 0.0
    ram_gb: int = 0
    gguf_file: str = ""
    mmproj_file: str = ""
    draft_file: str = ""
    spec_type: str = ""
    reasoning_effort: str = ""
    aliases: tuple[str, ...] = ()


LOCAL_CATALOG: tuple[LocalModelChoice, ...] = (
    LocalModelChoice(
        id=UTILITY_MODEL,
        label="Qwen3-VL 4B (MLX · ~5 GB RAM)",
        engine="mlx",
        repo=UTILITY_MODEL,
        disk_gb=3.1,
        ram_gb=5,
        aliases=("qwen 4b", "qwen4b", "4b"),
    ),
    LocalModelChoice(
        id="mlx-community/Qwen3-VL-8B-Instruct-4bit",
        label="Qwen3-VL 8B (MLX · ~8 GB RAM)",
        engine="mlx",
        repo="mlx-community/Qwen3-VL-8B-Instruct-4bit",
        disk_gb=5.8,
        ram_gb=8,
        aliases=("qwen 8b", "qwen8b", "8b"),
    ),
    LocalModelChoice(
        id="mlx-community/Mistral-Small-3.2-24B-Instruct-2506-4bit",
        label="Mistral Small 3.2 24B (MLX · ~15 GB RAM)",
        engine="mlx",
        repo="mlx-community/Mistral-Small-3.2-24B-Instruct-2506-4bit",
        disk_gb=13.3,
        ram_gb=15,
        aliases=("mistral", "mistral 24b", "mistral small", "24b"),
    ),
    LocalModelChoice(
        id="mlx-community/Llama-3.1-8B-Instruct-4bit",
        label="Llama 3.1 8B (MLX · ~7 GB RAM)",
        engine="mlx",
        repo="mlx-community/Llama-3.1-8B-Instruct-4bit",
        vision=False,
        disk_gb=4.5,
        ram_gb=7,
        aliases=("llama", "llama 8b", "llama 3.1"),
    ),
    LocalModelChoice(
        id="mlx-community/Qwen3-14B-4bit",
        label="Qwen3 14B (MLX · ~10 GB RAM)",
        engine="mlx",
        repo="mlx-community/Qwen3-14B-4bit",
        vision=False,
        disk_gb=8.3,
        ram_gb=10,
        aliases=("qwen 14b", "qwen14b", "14b"),
    ),
    LocalModelChoice(
        id="mlx-community/Qwen3-30B-A3B-4bit",
        label="Qwen3 30B-A3B MoE (MLX · ~19 GB RAM)",
        engine="mlx",
        repo="mlx-community/Qwen3-30B-A3B-4bit",
        vision=False,
        disk_gb=17.2,
        ram_gb=19,
        aliases=("qwen 30b", "qwen30b", "30b", "moe"),
    ),
)


def find_local_model(model_id: str) -> LocalModelChoice | None:
    return next((c for c in LOCAL_CATALOG if c.id == model_id), None)


def current_local_model(config: IppokoConfig) -> LocalModelChoice:
    m = config.local_llm.model
    return find_local_model(m) or LocalModelChoice(id=m, label=m, engine="mlx", repo=m)


def _hf_cache_dir(cache_dir: Path | str | None = None) -> Path:
    from huggingface_hub import constants

    return Path(cache_dir or constants.HF_HUB_CACHE).resolve()


def _repo_dir(choice: LocalModelChoice | str, cache_root: Path) -> Path:
    repo = choice if isinstance(choice, str) else choice.repo
    return cache_root / f"models--{repo.replace('/', '--')}"


def repo_disk_size(repo: str, cache_dir: Path | str | None = None) -> int:
    root = _hf_cache_dir(cache_dir)
    return sum(_cached_files(_repo_dir(repo, root)).values())


def _cached_files(repo_dir: Path) -> dict[Path, int]:
    """
    Each real file of a cached repo and its size, partial downloads included. Weights are often links into the cache's
    shared `blobs/` folder, so links count as their target, once, as long as it is inside the cache.
    """
    files: dict[Path, int] = {}
    for path in (Path(folder, name) for folder, _, names in os.walk(repo_dir) for name in names):
        try:
            real = path.resolve(strict=True)
            if real.is_file() and real.is_relative_to(repo_dir.parent):
                files[real] = real.stat().st_size
        except OSError:
            continue  # a dangling link, or a download that just renamed its file
    return files


def local_model_disk_sizes(cache_dir: Path | str | None = None) -> dict[str, int]:
    root = _hf_cache_dir(cache_dir)
    return {c.id: sum(_cached_files(_repo_dir(c, root)).values()) for c in LOCAL_CATALOG}


def delete_local_model_cache(choice: LocalModelChoice, *, cache_dir: Path | str | None = None) -> int:
    """Delete a model's downloaded files; the bytes freed (files another cached repo still uses are kept)."""
    from huggingface_hub.utils import DeleteCacheStrategy

    root = _hf_cache_dir(cache_dir)
    repo_dir = _repo_dir(choice, root).resolve()
    if repo_dir.parent != root or not repo_dir.name.startswith("models--") or not repo_dir.is_dir():
        return 0
    before = _cached_files(repo_dir)
    # Not shutil.rmtree: the weights live in the shared `blobs/` folder, and only this also drops the unused ones there.
    DeleteCacheStrategy(
        expected_freed_size=0, blobs=frozenset(), refs=frozenset(), repos=frozenset({repo_dir}), snapshots=frozenset(), cache_dir=root
    ).execute()
    return sum(size for path, size in before.items() if not path.exists())


def resolve_local_model(query: str) -> LocalModelChoice | None:
    q = query.strip().lower()
    if not q:
        return None
    for c in LOCAL_CATALOG:
        if q in (c.id.lower(), c.label.lower()) or q in c.aliases:
            return c
    words = re.findall(r"[a-z0-9.]+", q)
    haystacks = {c: f"{c.label} {c.id} {' '.join(c.aliases)}".lower() for c in LOCAL_CATALOG}
    matches = [c for c, text in haystacks.items() if words and all(w in text for w in words)]
    return matches[0] if len(matches) == 1 else None


def set_local_model(config: IppokoConfig, choice: LocalModelChoice, *, source: str = "local model switch") -> bool:
    return set_settings(config, [("local_llm", "model", choice.id)], source=source)


def is_quota_error(message: str) -> bool:
    m = message.lower()
    return any(k in m for k in ("quota", "usage limit", "rate limit", "out of credits", "insufficient credit", "billing"))

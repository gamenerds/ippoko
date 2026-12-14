from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ippoko.config import DEFAULT_SPEECH_MODEL, IppokoConfig, set_settings

log = logging.getLogger("ippoko.models")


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
    note: str = ""  # shown in parentheses after the label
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
        label="Qwen3-VL 4B",
        note="always loaded",
        engine="mlx",
        repo=UTILITY_MODEL,
        disk_gb=3.1,
        ram_gb=5,
        aliases=("qwen 4b", "qwen4b", "4b"),
    ),
    LocalModelChoice(
        id="mlx-community/Qwen3-VL-8B-Instruct-4bit",
        label="Qwen3-VL 8B",
        engine="mlx",
        repo="mlx-community/Qwen3-VL-8B-Instruct-4bit",
        disk_gb=5.8,
        ram_gb=8,
        aliases=("qwen 8b", "qwen8b", "8b"),
    ),
    LocalModelChoice(
        id="mlx-community/Mistral-Small-3.2-24B-Instruct-2506-4bit",
        label="Mistral Small 3.2 24B",
        engine="mlx",
        repo="mlx-community/Mistral-Small-3.2-24B-Instruct-2506-4bit",
        disk_gb=13.3,
        ram_gb=15,
        aliases=("mistral", "mistral 24b", "mistral small", "24b"),
    ),
    LocalModelChoice(
        id="mlx-community/Llama-3.1-8B-Instruct-4bit",
        label="Llama 3.1 8B",
        engine="mlx",
        repo="mlx-community/Llama-3.1-8B-Instruct-4bit",
        vision=False,
        disk_gb=4.5,
        ram_gb=7,
        aliases=("llama", "llama 8b", "llama 3.1"),
    ),
    LocalModelChoice(
        id="mlx-community/Qwen3-14B-4bit",
        label="Qwen3 14B",
        engine="mlx",
        repo="mlx-community/Qwen3-14B-4bit",
        vision=False,
        disk_gb=8.3,
        ram_gb=10,
        aliases=("qwen 14b", "qwen14b", "14b"),
    ),
    LocalModelChoice(
        id="mlx-community/Qwen3-30B-A3B-4bit",
        label="Qwen3 30B-A3B MoE",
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


_REPO_NOISE = re.compile(r"(?i)[-_](instruct|it|chat|mlx|optiq|dwq|hf|[bf]+p?16|q\d|\d-?bit|2[3-9](0[1-9]|1[0-2])|mixed(_\d)*)(?=[-_]|$)")


def _repo_name(repo: str) -> str:
    """A readable name for a repo: "org/Foo-12B-Instruct-mlx-4Bit" -> "Foo 12B"."""
    return re.sub(r"[-_]+", " ", _REPO_NOISE.sub("", repo.split("/")[-1])).strip()


def _model_choices(config: IppokoConfig) -> dict[str, str]:
    """Repo ID -> name for each `model_choices` entry, written as "repo", "Name = repo" or "Name (note) = repo"."""
    entries = (entry.rpartition("=") for entry in config.local_llm.model_choices)
    return {repo.strip(): name.strip() for name, _, repo in entries}


def _local_model(config: IppokoConfig, model_id: str) -> LocalModelChoice:
    if built_in := find_local_model(model_id):
        return built_in
    name, _, note = (_model_choices(config).get(model_id) or _repo_name(model_id)).partition("(")
    return LocalModelChoice(id=model_id, label=name.strip(), note=note.strip(" )"), engine="mlx", repo=model_id)


def chat_quality(choice: LocalModelChoice) -> str:
    """A rough rating for conversation, from the parameter count in the model's name ("" = no count there)."""
    size = re.search(r"(?i)\b(\d+(?:\.\d+)?)B\b", choice.label) or re.search(r"(?i)\b(\d+(?:\.\d+)?)B\b", choice.repo)
    if not size:
        return ""
    billions = float(size[1])
    return "bad" if billions < 7 else "less bad" if billions < 12 else "decent" if billions < 20 else "good"


def current_local_model(config: IppokoConfig) -> LocalModelChoice:
    return _local_model(config, config.local_llm.model)


def local_catalog(config: IppokoConfig) -> tuple[LocalModelChoice, ...]:
    """The models to offer: the user's `model_choices` or the built-in list, always with the utility model and the one in use."""
    ids = _model_choices(config) or [c.id for c in LOCAL_CATALOG]
    return tuple(_local_model(config, i) for i in dict.fromkeys((UTILITY_MODEL, *ids, config.local_llm.model)))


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


_download_sizes: dict[str, int] = {}
_MLX_FILES = (".json", ".jsonl", ".safetensors", ".py", ".model", ".tiktoken", ".txt", ".jinja")  # what mlx_vlm downloads


def known_download_size(repo: str) -> int:
    return _download_sizes.get(repo, 0)


def fetch_download_size(repo: str) -> int:
    """Total bytes of an MLX repo's download, asked from Hugging Face once; 0 when it can't be reached."""
    if repo not in _download_sizes:
        from huggingface_hub import HfApi

        try:
            files = HfApi().model_info(repo, files_metadata=True, timeout=5).siblings or []
        except Exception as exc:
            log.debug("No download size for %s: %s", repo, exc)
            return 0
        _download_sizes[repo] = sum(f.size or 0 for f in files if f.rfilename.endswith(_MLX_FILES))
    return _download_sizes[repo]


def local_model_disk_sizes(choices: Iterable[LocalModelChoice], cache_dir: Path | str | None = None) -> dict[str, int]:
    root = _hf_cache_dir(cache_dir)
    return {c.id: sum(_cached_files(_repo_dir(c, root)).values()) for c in choices}


def is_complete_mlx_snapshot(path: Path) -> bool:
    """Whether a snapshot folder can be loaded; huggingface_hub also calls one with a lone README "cached"."""
    if not (path / "config.json").is_file():
        return False
    # Judged by file names, as "model-00001-of-00002.safetensors": some repos ship an index that names shards they don't have.
    names = [f.name for f in path.glob("*.safetensors") if f.is_file()]
    totals = [int(m[1]) for name in names if (m := re.search(r"-of-(\d+)\.safetensors$", name))]
    return bool(names) and len(totals) >= max(totals, default=0)


def is_downloaded(choice: LocalModelChoice, cache_dir: Path | str | None = None) -> bool:
    repo_dir = _repo_dir(choice, _hf_cache_dir(cache_dir))
    if choice.engine == "llama_cpp":
        return any(repo_dir.glob(f"snapshots/*/{choice.gguf_file}"))
    return any(is_complete_mlx_snapshot(p) for p in repo_dir.glob("snapshots/*"))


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


SpeechEngine = Literal["mlx_audio", "mlx_whisper"]


@dataclass(frozen=True)
class SpeechModelChoice:
    id: str  # Hugging Face repo of an MLX speech-recognition model
    label: str
    note: str = ""
    ram_mb: int = 0  # 0 = unknown
    engine: SpeechEngine = "mlx_whisper"


SPEECH_CATALOG: tuple[SpeechModelChoice, ...] = (
    SpeechModelChoice("mlx-community/whisper-base.en-mlx", "Whisper Base", "lightest, default on 8 GB Macs", 146, engine="mlx_whisper"),
    SpeechModelChoice(DEFAULT_SPEECH_MODEL, "Whisper Small", "fast", 484, engine="mlx_whisper"),
    SpeechModelChoice("mlx-community/whisper-medium.en-mlx-4bit", "Whisper Medium", "accurate, half the mistakes in noise", 515, engine="mlx_whisper"),
    SpeechModelChoice("mlx-community/whisper-large-v3-turbo", "Whisper Large Turbo", "Whisper multilingual, accurate", 1618, engine="mlx_whisper"),
    SpeechModelChoice(
        "nativ-community/cohere-transcribe-2.0-nano-4bit", "Transcribe 2 Nano 4-bit", "opt-in, very fast & low RAM", 365, engine="mlx_audio"
    ),
    SpeechModelChoice(
        "nativ-community/cohere-transcribe-2.0-nano-8bit", "Transcribe 2 Nano", "opt-in, very fast & accurate in noise", 565, engine="mlx_audio"
    ),
    SpeechModelChoice(
        "nativ-community/cohere-transcribe-2.0-4bit", "Transcribe 2 (2B)", "opt-in, highest accuracy in noise & accents", 1624, engine="mlx_audio"
    ),
)
_SPEECH_ENGINE_BY_MODEL_TYPE: dict[str, SpeechEngine] = {"cohere_asr_v2": "mlx_audio", "cohere_asr": "mlx_audio", "whisper": "mlx_whisper"}


def _speech_snapshots(repo: str, cache_dir: Path | str | None = None) -> list[Path]:
    if Path(repo).is_dir():
        return [Path(repo)]
    return list(_repo_dir(repo, _hf_cache_dir(cache_dir)).glob("snapshots/*"))


def speech_engine_for(repo: str, *, cache_dir: Path | str | None = None) -> SpeechEngine:
    """Which library runs a speech model: its catalog entry, else the `model_type` its cached config names, else its name."""
    if known := next((c for c in SPEECH_CATALOG if c.id == repo), None):
        return known.engine
    for snapshot in _speech_snapshots(repo, cache_dir):
        try:
            model_type = json.loads((snapshot / "config.json").read_text()).get("model_type")
        except (OSError, ValueError, AttributeError):
            continue
        if engine := _SPEECH_ENGINE_BY_MODEL_TYPE.get(model_type):
            return engine
    return "mlx_audio" if "cohere-transcribe" in repo.lower() else "mlx_whisper"


def speech_catalog(config: IppokoConfig) -> tuple[SpeechModelChoice, ...]:
    """The speech models to offer: the built-in list, plus the one in use when it is not on it."""
    current = config.stt.model
    if any(c.id == current for c in SPEECH_CATALOG):
        return SPEECH_CATALOG
    return (*SPEECH_CATALOG, SpeechModelChoice(current, _repo_name(current), engine=speech_engine_for(current)))


def is_speech_model_downloaded(repo: str, cache_dir: Path | str | None = None) -> bool:
    """An mlx-whisper snapshot (`weights.npz` or `weights.safetensors`) or a complete mlx-audio safetensors snapshot."""
    if Path(repo).is_dir():
        return True
    return any(
        ((p / "config.json").is_file() and any(p.glob("weights.*"))) or is_complete_mlx_snapshot(p)
        for p in _speech_snapshots(repo, cache_dir)
    )


def download_speech_model(repo: str) -> None:
    if not is_speech_model_downloaded(repo):
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id=repo)


def is_quota_error(message: str) -> bool:
    m = message.lower()
    return any(k in m for k in ("quota", "usage limit", "rate limit", "out of credits", "insufficient credit", "billing"))

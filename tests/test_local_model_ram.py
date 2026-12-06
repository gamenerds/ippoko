"""Local voice models that can't fit this Mac's RAM are refused; ones that fit but lack free RAM right now ask first."""

from __future__ import annotations

from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from huggingface_hub import constants as hf_constants
from rich.console import Console

from helpers import make_host, wait_for
from ippoko.config import IppokoConfig, load_config
from ippoko.models import UTILITY_MODEL, find_local_model
from ippoko.ram import BYTES_PER_GIB, FitStatus, SystemMemory, assess_local_model_fit, speech_ram_mb_for, utility_model_ram_gb
from ippoko.setup_wizard import run_setup

QWEN4 = UTILITY_MODEL
QWEN8 = "mlx-community/Qwen3-VL-8B-Instruct-4bit"
LLAMA8 = "mlx-community/Llama-3.1-8B-Instruct-4bit"
QWEN14 = "mlx-community/Qwen3-14B-4bit"
MISTRAL24 = "mlx-community/Mistral-Small-3.2-24B-Instruct-2506-4bit"
QWEN30 = "mlx-community/Qwen3-30B-A3B-4bit"
WHISPER_SMALL = "mlx-community/whisper-small.en-mlx"
WHISPER_LARGE = "mlx-community/whisper-large-v3-turbo"


def gib(n: float) -> int:
    return int(n * BYTES_PER_GIB)


def fit(model_id: str, *, total_gb: float, free_gb: float | None = None, current: str = QWEN4, speech: str = WHISPER_SMALL):
    candidate, active = find_local_model(model_id), find_local_model(current)
    return assess_local_model_fit(
        candidate.ram_gb, candidate_is_utility=model_id == UTILITY_MODEL,
        current_ram_gb=active.ram_gb, current_is_utility=current == UTILITY_MODEL,
        memory=SystemMemory(gib(total_gb), None if free_gb is None else gib(free_gb)), speech_ram_mb=speech_ram_mb_for(speech),
    )


# Macs each model needs, with Whisper Small: utility model, model, speech and 8 GB for macOS, a browser and a coding agent.
FITS_ON = {
    QWEN4: {16, 24, 32, 36, 48},
    LLAMA8: {24, 32, 36, 48},
    QWEN8: {24, 32, 36, 48},
    QWEN14: {24, 32, 36, 48},
    MISTRAL24: {32, 36, 48},
    QWEN30: {36, 48},
}


@pytest.mark.parametrize("mac_gb", [16, 24, 32, 36, 48])
@pytest.mark.parametrize("model_id", list(FITS_ON))
def test_models_too_big_for_the_mac_are_blocked(model_id: str, mac_gb: int) -> None:
    result = fit(model_id, total_gb=mac_gb)
    expected = FitStatus.OK if mac_gb in FITS_ON[model_id] else FitStatus.BLOCKED_TOTAL_RAM
    assert result.status == expected


def test_blocked_models_say_how_much_ram_they_need() -> None:
    assert fit(MISTRAL24, total_gb=24).min_total_gb == 29
    assert fit(QWEN30, total_gb=32).min_total_gb == 33
    assert fit(QWEN4, total_gb=8, free_gb=0.5).status == FitStatus.OK, "the tools & vision model always runs"


def test_a_bigger_speech_model_needs_a_bigger_mac() -> None:
    assert fit(QWEN14, total_gb=24, speech=WHISPER_SMALL).status == FitStatus.OK
    blocked = fit(QWEN14, total_gb=24, speech=WHISPER_LARGE)
    assert blocked.status == FitStatus.BLOCKED_TOTAL_RAM and blocked.min_total_gb == 25


def test_always_on_utility_model_size_is_not_hardcoded() -> None:
    bigger_util = assess_local_model_fit(
        15, candidate_is_utility=False, current_ram_gb=8, current_is_utility=True,
        memory=SystemMemory(gib(32)), utility_ram_gb=8, speech_ram_mb=speech_ram_mb_for(WHISPER_SMALL),
    )
    assert bigger_util.status == FitStatus.OK and bigger_util.min_total_gb == 32
    smaller_util = assess_local_model_fit(
        15, candidate_is_utility=False, current_ram_gb=2, current_is_utility=True,
        memory=SystemMemory(gib(26)), utility_ram_gb=2, speech_ram_mb=speech_ram_mb_for(WHISPER_SMALL),
    )
    assert smaller_util.status == FitStatus.OK and smaller_util.min_total_gb == 26
    assert utility_model_ram_gb("custom/tiny-util-4bit", disk_bytes=2_000_000_000) == 4


def test_a_model_of_unknown_size_is_allowed_until_sized() -> None:
    unknown = assess_local_model_fit(0, candidate_is_utility=False, current_ram_gb=5, current_is_utility=True, memory=SystemMemory(gib(8), gib(1)))
    assert unknown.status == FitStatus.OK


@pytest.mark.parametrize(("current", "free_gb", "status", "additional"), [
    (QWEN4, 5, FitStatus.WARN_LOW_AVAILABLE, 15),  # the utility model stays loaded, so the whole 15 GB is new
    (QWEN8, 5, FitStatus.WARN_LOW_AVAILABLE, 7),  # the 8B model's 8 GB is given back
    (QWEN8, 12, FitStatus.OK, 7),
])
def test_switching_up_warns_when_free_ram_is_short(current: str, free_gb: float, status: FitStatus, additional: int) -> None:
    result = fit(MISTRAL24, total_gb=36, free_gb=free_gb, current=current)
    assert (result.status, result.additional_gb) == (status, additional)


@pytest.mark.parametrize("smaller", [QWEN8, QWEN4])
def test_switching_down_never_warns(smaller: str) -> None:
    assert fit(smaller, total_gb=36, free_gb=1, current=MISTRAL24).status == FitStatus.OK


# --- The backend refuses what the Mac can't hold ---------------------------------------------------------------


def _host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mac_gb: int):
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    cfg, d = IppokoConfig(root_dir=tmp_path), MagicMock()
    cfg.stt.model = WHISPER_SMALL
    host = make_host(cfg, d, _system_memory=SystemMemory(gib(mac_gb)))
    sent: list[dict] = []
    host.bridge.send = sent.append
    return host, d, sent


def _min_ram(sent: list[dict]) -> dict[str, int]:
    catalog = [m for m in sent if m["type"] == "model_catalog"][-1]
    return {m["id"]: m["min_ram_gb"] for m in catalog["local_models"]}


def test_the_app_is_told_the_ram_each_model_needs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    host, _d, sent = _host(tmp_path, monkeypatch, 24)
    host._send_model_catalog()
    assert _min_ram(sent) == {QWEN4: 0, LLAMA8: 21, QWEN8: 22, QWEN14: 24, MISTRAL24: 29, QWEN30: 33}


def test_the_backend_refuses_a_model_too_big_for_this_mac(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    host, d, sent = _host(tmp_path, monkeypatch, 24)
    host._on_message({"type": "set_local_model", "id": MISTRAL24})
    host._on_message({"type": "download_local_model", "id": MISTRAL24})
    d.switch_local_model.assert_not_called()
    d.download_local_model.assert_not_called()
    assert host.config.local_llm.model == UTILITY_MODEL
    assert wait_for(lambda: any(m["type"] == "model_catalog" for m in sent)), "the app's selection is put back"


def test_the_backend_allows_a_model_this_mac_can_hold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    host, d, _sent = _host(tmp_path, monkeypatch, 32)
    host._on_message({"type": "set_local_model", "id": MISTRAL24})
    host._on_message({"type": "download_local_model", "id": MISTRAL24})
    d.switch_local_model.assert_called_once_with(find_local_model(MISTRAL24))
    assert d.download_local_model.call_args[0][0] == find_local_model(MISTRAL24)


def test_switching_speech_models_updates_the_ram_each_model_needs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    host, _d, sent = _host(tmp_path, monkeypatch, 24)
    host._send_model_catalog()
    assert _min_ram(sent)[QWEN14] == 24
    host.config.stt.model = WHISPER_LARGE
    host._push_state()
    assert wait_for(lambda: _min_ram(sent)[QWEN14] == 25)


# --- Setup refuses what the Mac can't hold, and asks when free RAM is short ------------------------------------


def _setup(tmp_path: Path, mac_gb: int, free_gb: float | None = None, **kw):
    cfg = IppokoConfig(root_dir=tmp_path, config_file=tmp_path / "config.toml")
    out, downloads = StringIO(), []
    rc = run_setup(
        cfg, console=Console(file=out, force_terminal=False, width=220), build_native=False, cache_dir=tmp_path / "hub",
        download_kokoro_fn=lambda _c: None, download_smart_turn_fn=lambda _c: None, download_hf_fn=downloads.append,
        system_memory=SystemMemory(gib(mac_gb), None if free_gb is None else gib(free_gb)), **kw,
    )
    return rc, out.getvalue(), downloads


def test_setup_refuses_a_model_too_big_for_this_mac(tmp_path: Path) -> None:
    rc, text, downloads = _setup(tmp_path, 24, model="24b", yes=True)
    assert rc == 1
    assert downloads == []
    assert load_config(tmp_path / "config.toml").local_llm.model == UTILITY_MODEL
    assert "at least 29 GB RAM" in " ".join(text.split())
    row = next(line for line in text.splitlines() if "Mistral" in line)
    assert "needs 29+ GB RAM" in row


def test_setup_asks_again_after_a_model_too_big_for_this_mac(tmp_path: Path) -> None:
    answers = iter(["mistral", "8b"])
    rc, _text, _downloads = _setup(tmp_path, 24, free_gb=20, no_download=True, prompt_fn=lambda *_a, **_k: next(answers))
    assert rc == 0
    assert load_config(tmp_path / "config.toml").local_llm.model == QWEN8


@pytest.mark.parametrize(("confirm", "chosen"), [(True, MISTRAL24), (False, UTILITY_MODEL)])
def test_setup_asks_before_a_model_short_on_free_ram(tmp_path: Path, confirm: bool, chosen: str) -> None:
    answers, asked = iter(["mistral", "4b"]), []
    rc, text, _downloads = _setup(
        tmp_path, 36, free_gb=5, no_download=True, prompt_fn=lambda *_a, **_k: next(answers),
        confirm_fn=lambda msg, **_k: asked.append(msg) or confirm,
    )
    assert rc == 0
    assert asked == ["Continue with this model anyway?"]
    assert "~15 GB more RAM" in text
    assert load_config(tmp_path / "config.toml").local_llm.model == chosen

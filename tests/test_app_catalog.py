"""Installed app purpose tagging, disk caching, and prompt formatting."""

from __future__ import annotations

import json
import plistlib
from pathlib import Path

from ippoko.config import IppokoConfig
from ippoko.mac.app_catalog import AppCatalog, _read_bundle_hints
from ippoko.mac.link import App, Apps, BrowserTab
from ippoko.mac.tools import tools_prompt


class FakeTagBrain:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[str] = []

    def chat(self, messages: list[dict], **_kw: object) -> str:
        self.calls.append(messages[-1]["content"])
        return self._responses.pop(0) if self._responses else "{}"


def test_app_catalog_tags_unseen_apps_persists_and_reuses_cache(tmp_path: Path) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    apps = (
        App("Surfshark", "com.surfshark.vpnclient"),
        App("Hex", "anomaly.hex"),
        App("Notes", "com.apple.Notes"),
    )
    brain = FakeTagBrain([json.dumps({
        "com.surfshark.vpnclient": "VPN",
        "anomaly.hex": "voice dictation",
        "com.apple.Notes": "notes",
    })])
    hints = {"anomaly.hex": "Hex uses your microphone for private local dictation."}
    catalog = AppCatalog(cfg, brain, hint_reader=lambda: hints)

    assert catalog.tag_missing(apps) == 3
    assert len(brain.calls) == 1
    assert "private local dictation" in brain.calls[0]
    assert catalog.snapshot() == {
        "com.surfshark.vpnclient": "VPN",
        "anomaly.hex": "voice dictation",
        "com.apple.Notes": "notes",
    }

    # A fresh catalog loads the cached purposes from disk without calling the model again.
    brain2 = FakeTagBrain([])
    reloaded = AppCatalog(cfg, brain2, hint_reader=lambda: {})
    assert reloaded.tag_missing(apps) == 0
    assert brain2.calls == []
    assert reloaded.snapshot()["com.surfshark.vpnclient"] == "VPN"


def test_app_catalog_stops_cleanly_between_batches_and_keeps_progress(tmp_path: Path) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    apps = tuple(App(f"App{i}", f"com.example.app{i}") for i in range(20))
    first_batch = {f"com.example.app{i}": f"tool {i}" for i in range(15)}
    brain = FakeTagBrain([f"```json\n{json.dumps(first_batch)}\n```", "{}"])
    catalog = AppCatalog(cfg, brain, hint_reader=lambda: {})

    calls = 0

    def stop() -> bool:
        nonlocal calls
        calls += 1
        return calls > 2  # allow initial check + batch 1, stop before batch 2

    assert catalog.tag_missing(apps, stop=stop) == 15
    assert len(brain.calls) == 1
    assert len(AppCatalog(cfg, FakeTagBrain([]), hint_reader=lambda: {}).snapshot()) == 15


def test_read_bundle_hints_reads_category_and_usage_description(tmp_path: Path) -> None:
    app_dir = tmp_path / "Hex.app" / "Contents"
    app_dir.mkdir(parents=True)
    plist = {
        "CFBundleIdentifier": "anomaly.hex",
        "LSApplicationCategoryType": "public.app-category.productivity",
        "NSMicrophoneUsageDescription": "Hex uses your microphone for local dictation.",
    }
    (app_dir / "Info.plist").write_bytes(plistlib.dumps(plist))
    hints = _read_bundle_hints((tmp_path,))
    assert hints["anomaly.hex"] == "category: productivity; mic: Hex uses your microphone for local dictation."


def test_tools_prompt_lists_installed_apps_with_purposes_and_deduplicates() -> None:
    apps = Apps(
        front="Google Chrome",
        running=(App("Google Chrome", "com.google.Chrome"),),
        installed=(
            App("Surfshark", "com.surfshark.vpnclient"),
            App("Surfshark", "com.surfshark.vpnclient"),
            App("Hex", "anomaly.hex"),
            App("Discord", "com.hnc.Discord"),
            App("Notes", "com.apple.Notes"),
        ),
        windows=("Surfshark: Surfshark", "Google Chrome: Did OpenAI solve computer use? - YouTube"),
        tabs=(BrowserTab("Did OpenAI solve computer use?", "youtube.com"),),
    )
    prompt = tools_prompt(
        apps,
        "ippoko",
        purposes={
            "com.surfshark.vpnclient": "VPN",
            "anomaly.hex": "voice dictation",
            "com.hnc.Discord": "Discord",
            "com.apple.Notes": "notes",
        },
    )
    assert "Visible windows: Surfshark: Surfshark | Google Chrome: Did OpenAI solve computer use? - YouTube." in prompt
    assert "Open browser tabs: Did OpenAI solve computer use? [youtube.com]." in prompt
    assert "Installed apps: Surfshark (VPN), Hex (voice dictation), Discord." in prompt
    assert "Notes (notes)" not in prompt

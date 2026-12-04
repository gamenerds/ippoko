"""memory.md and the logs hold "{assistant_name}"; the current name is filled in on reading and said in every message."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

from ippoko.cli import _NamelessFormatter
from ippoko.config import IppokoConfig, hide_name
from ippoko.local_hub import apply_file_updates
from ippoko.memory import MemoryStore
from ippoko.memory_tidy import tidy_memory
from ippoko.registry import ThreadRegistry
from ippoko.wake import WakeLog

NOW = datetime(2026, 12, 3, 10, 0)
PLACEHOLDER = "{assistant_name}"  # the format of saved files, not wording


def _named(tmp_path: Path, name: str) -> IppokoConfig:
    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.assistant.name = name
    return cfg


def test_memory_follows_a_rename(tmp_path: Path) -> None:
    cfg = _named(tmp_path, "Mika")
    mem, reg = MemoryStore(cfg), ThreadRegistry(cfg)

    def update(**item: str) -> None:
        apply_file_updates([{"file": "memory", **item}], cfg, mem, reg, now=NOW)

    def saved() -> str:
        return cfg.memory_path.read_text(encoding="utf-8")

    update(action="add", text="note-1 Mika mika")
    once = saved()
    update(action="add", text="note-1 Mika mika")
    assert saved() == once, "a note that has the name is still recognised as a duplicate"
    assert "note-1" in once and "mika" not in once.lower()

    cfg.assistant.name = "Dopa"
    context = mem.build_context_header(NOW, include_full_files=True)
    assert "note-1 Dopa Dopa" in context and "mika" not in context.lower() and PLACEHOLDER not in context

    update(action="replace", match="note-1 Dopa", text="note-2 Dopa")
    assert "note-2" in saved() and "note-1" not in saved() and "Dopa" not in saved()


def test_every_message_carries_the_current_name(tmp_path: Path) -> None:
    cfg = _named(tmp_path, "Mika")
    mem = MemoryStore(cfg)
    assert "Mika" in mem.build_context_header(NOW, include_full_files=False)
    cfg.assistant.name = "Dopa"
    header = mem.build_context_header(NOW, include_full_files=False)
    assert "Dopa" in header and "Mika" not in header


def test_tidy_keeps_the_name_out_of_the_file_and_its_backup(tmp_path: Path) -> None:
    cfg = _named(tmp_path, "Dopa")
    MemoryStore(cfg)
    cfg.memory_path.write_text(f"# M\n\n- {PLACEHOLDER} x\n- {PLACEHOLDER} x\n", encoding="utf-8")
    result = tidy_memory(cfg, now=NOW)
    tidied = cfg.memory_path.read_text(encoding="utf-8")
    assert tidied.count(PLACEHOLDER) == 1 and "Dopa" not in tidied
    assert "Dopa" not in result.backup.read_text(encoding="utf-8")


def test_logs_leave_out_the_name_except_for_a_rename(tmp_path: Path) -> None:
    cfg = _named(tmp_path, "Dopa")

    def line(msg: str, *args: object) -> str:
        return _NamelessFormatter(cfg).format(logging.LogRecord("ippoko", logging.INFO, "", 0, msg, args, None))

    assert "Dopa" not in line("%s x", "Dopa")
    rename = line("Setting %s.%s: %r -> %r (%s)", "assistant", "name", "Mika", "Dopa", "voice")
    assert "Mika" in rename and "Dopa" in rename
    wake_log = tmp_path / "wake.jsonl"
    WakeLog(wake_log, clean=lambda s: hide_name(cfg, s)).record(heard="x Dopa")
    assert PLACEHOLDER in wake_log.read_text(encoding="utf-8") and "Dopa" not in wake_log.read_text(encoding="utf-8")


def test_the_app_keeps_its_name_when_the_assistant_shares_it(tmp_path: Path) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.assistant.name = "Ippoko"
    assert hide_name(cfg, "ippoko.bridge: Reconnected to Ippoko.app") == "ippoko.bridge: Reconnected to Ippoko.app"


def test_other_words_that_contain_the_name_stay(tmp_path: Path) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    text = "Dopa, check L-dopa and ~/code/dopa/config.toml. Thanks dopa."
    assert hide_name(cfg, text) == "{assistant_name}, check L-dopa and ~/code/dopa/config.toml. Thanks {assistant_name}."

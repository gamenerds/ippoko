from __future__ import annotations

import argparse
import os
import queue
import stat
import subprocess
import sys
import threading
import tomllib
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

import ippoko.cli as cli_mod
import ippoko.config as config_mod
import ippoko.daemon as daemon_mod
import ippoko.scheduler as scheduler_mod
from helpers import make_daemon, make_host, make_scheduler, say_turn, wait_for
from ippoko.bridge import NativeBridge
from ippoko.cancel import TurnCancelled, cancellable, run_cancellable
from ippoko.config import (
    IppokoConfig,
    load_config,
    on_setting_change,
    set_setting,
    sync_from_disk,
    update_toml_value,
    write_atomic,
)
from ippoko.daemon import DaemonState, IppokoDaemon
from ippoko.local_hub import LocalVoiceHub
from ippoko.local_llm import CLASSIFIER_SLOT, HUB_SLOT, MAX_PROMPT_STATES, LocalBrain
from ippoko.memory import MemoryStore
from ippoko.models import CATALOG, LOCAL_CATALOG, UTILITY_MODEL, find_local_model
from ippoko.registry import ThreadRegistry, TrackedThread
from ippoko.router import ProjectMatch, route_utterance
from ippoko.t3_client import T3CodeClient, T3Reply
from ippoko.tts import SpeechSynthesizer
from ippoko.voice_settings import switch_model

NOW = datetime(2026, 12, 6, 7, 10)
QWEN8 = LOCAL_CATALOG[1].id


def _script(path: Path, body: str) -> Path:
    path.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


class ScriptedHubBrain:
    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)

    def chat(self, _messages, **_kw) -> str:  # noqa: ANN001, ANN003
        return self.replies.pop(0)


def _escalating_client(tmp_path: Path) -> tuple[T3CodeClient, ThreadRegistry]:
    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.projects = {"ippoko": str(tmp_path)}
    reg = ThreadRegistry(cfg)
    promise = '{"speak":"On it, spinning up a build!","listen_mode":"conversation","escalate_build":{"task":"Fix mic bug","project":"ippoko"}}'
    return T3CodeClient(cfg, MemoryStore(cfg), reg, local_brain=ScriptedHubBrain(promise)), reg


def test_a_failed_build_launch_is_admitted_and_not_counted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client, reg = _escalating_client(tmp_path)
    monkeypatch.setattr(client, "_run_t3_cli", MagicMock(side_effect=RuntimeError("T3 Code CLI not found")))
    reply = client.send_hub_message("Fix the mic bug in Ippoko", now=NOW)
    assert reply.launched_async is False
    assert reply.reply and reply.reply != "On it, spinning up a build!", "never say aloud that a build started"
    assert reg.load_usage(NOW).high_turns == 0
    assert reg.list_threads(include_hub=False) == []


def test_a_launched_build_is_counted_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client, reg = _escalating_client(tmp_path)
    monkeypatch.setattr(client, "_run_t3_cli", lambda *_a, **_kw: T3Reply("thread:b1", "Build launched", "running"))
    reply = client.send_hub_message("Fix the mic bug in Ippoko", now=NOW)
    assert reply.launched_async is True and reg.load_usage(NOW).high_turns == 1


def test_a_launched_build_is_not_denied_when_it_cannot_be_tracked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client, reg = _escalating_client(tmp_path)
    launches = MagicMock(return_value=T3Reply("thread:b1", "Build launched", "running"))
    monkeypatch.setattr(client, "_run_t3_cli", launches)
    monkeypatch.setattr(reg, "register_thread", MagicMock(side_effect=OSError("disk full")))
    reply = client.send_hub_message("Fix the mic bug in Ippoko", now=NOW)
    assert launches.call_count == 1
    assert reply.launched_async is True and reply.tracking_failed is True
    assert "nothing is running" not in reply.reply
    assert "T3 Code" in reply.reply and "watch it in the background" not in reply.reply and "let you know" not in reply.reply
    direct = client._spawn_build_thread(
        "Fix the mic bug", project=ProjectMatch("ippoko", str(tmp_path)), thought_level="high", async_run=True, now=NOW
    )
    assert direct.launched_async is True and direct.tracking_failed is True
    assert "T3 Code" in direct.reply and "watch it in the background" not in direct.reply


def _client(tmp_path: Path, timeout: int = 300) -> T3CodeClient:
    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.t3.timeout_seconds = timeout
    return T3CodeClient(cfg, MemoryStore(cfg), ThreadRegistry(cfg))


def test_cancelling_a_turn_kills_the_t3_cli_and_its_children(tmp_path: Path) -> None:
    pids = tmp_path / "pids"
    cli = _script(tmp_path / "t3", f'sleep 30 &\necho "$$ $!" > "{pids}"\nwait')
    client, signal, outcome = _client(tmp_path), threading.Event(), []

    def turn() -> None:
        with cancellable(signal):
            try:
                client._run_t3_cli([str(cli), "chat"], "hello", wait=True)
            except BaseException as exc:  # noqa: BLE001
                outcome.append(exc)

    worker = threading.Thread(target=turn)
    worker.start()
    assert wait_for(lambda: pids.exists() and len(pids.read_text().split()) == 2)
    shell, sleeper = map(int, pids.read_text().split())
    signal.set()
    worker.join(5)
    assert not worker.is_alive() and isinstance(outcome[0], TurnCancelled)
    assert wait_for(lambda: _gone(shell) and _gone(sleeper)), "nothing the cancelled CLI started is left running"


def test_a_cancellable_turn_times_out_and_kills_the_cli(tmp_path: Path) -> None:
    pidfile = tmp_path / "pid"
    cli = _script(tmp_path / "t3", f'echo $$ > "{pidfile}"\nexec sleep 30')
    with cancellable(threading.Event()), pytest.raises(subprocess.TimeoutExpired):
        _client(tmp_path, timeout=1)._run_t3_cli([str(cli), "chat"], "", wait=True)
    assert wait_for(lambda: _gone(int(pidfile.read_text())))


def test_a_child_that_ignores_sigterm_is_killed_after_the_cli_exits(tmp_path: Path) -> None:
    pids = tmp_path / "pids"
    cli = _script(tmp_path / "t3", f"""(trap '' TERM; while :; do sleep 0.1; done) &\necho "$$ $!" > "{pids}"\ntrap 'exit 0' TERM\nwhile :; do sleep 0.1; done""")
    client, signal, outcome = _client(tmp_path), threading.Event(), []

    def turn() -> None:
        with cancellable(signal):
            try:
                client._run_t3_cli([str(cli), "chat"], "hello", wait=True)
            except BaseException as exc:  # noqa: BLE001
                outcome.append(exc)

    worker = threading.Thread(target=turn)
    worker.start()
    assert wait_for(lambda: pids.exists() and len(pids.read_text().split()) == 2)
    shell, stubborn = map(int, pids.read_text().split())
    signal.set()
    worker.join(5)
    assert not worker.is_alive() and isinstance(outcome[0], TurnCancelled)
    assert wait_for(lambda: _gone(shell) and _gone(stubborn)), "a child that ignores SIGTERM is SIGKILLed"


def test_a_cancellable_turn_sends_all_input_and_reads_the_reply(tmp_path: Path) -> None:
    cli = _script(tmp_path / "t3", """n=$(wc -c | tr -d ' ')\nprintf '{"threadId":"t1","status":"completed","reply":"%s"}' "$n" """)
    payload = "x" * 300_000
    with cancellable(threading.Event()):
        reply = _client(tmp_path)._run_t3_cli([str(cli), "chat"], payload, wait=True)
    assert (reply.thread_id, reply.reply) == ("t1", str(len(payload)))


def test_the_t3_cli_is_found_on_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _script(bin_dir / "t3", """cat > /dev/null\necho '{"threadId":"t2","status":"completed","reply":"ok"}'""")
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    assert _client(tmp_path)._run_t3_cli(["t3", "chat"], "hi", wait=True).reply == "ok"


def test_run_cancellable_passes_on_any_exception() -> None:
    with cancellable(threading.Event()), pytest.raises(SystemExit):
        run_cancellable(lambda: sys.exit(3))


def _bridge(ack: bool) -> tuple[NativeBridge, list[dict]]:
    bridge, sent = NativeBridge("unused-a", "unused-c"), []
    bridge._link_up.set()

    def send(payload: dict) -> None:
        sent.append(payload)
        if ack and payload["type"] == "play_pcm":
            bridge._handle({"type": "playback_done", "id": payload["id"]})

    bridge.send = send
    return bridge, sent


def _clips(n: int) -> list[tuple[np.ndarray, int]]:
    return [(np.zeros(10, dtype=np.float32), 1000)] * n


def test_chimes_nobody_waits_for_leave_nothing_behind() -> None:
    bridge, sent = _bridge(ack=True)
    for _ in range(50):
        bridge.play_clips(_clips(1), blocking=False)
    assert len(sent) == 50
    assert bridge._done_ids == set() and bridge._tracked_ids == set()


def test_blocking_playback_returns_once_played_and_forgets_every_clip() -> None:
    bridge, sent = _bridge(ack=True)
    bridge.play_clips(_clips(5))
    assert [m["type"] for m in sent] == ["play_pcm"] * 5, "played to the end: no stop_playback"
    assert bridge._done_ids == set() and bridge._tracked_ids == set()


def test_a_clip_reported_after_its_wait_gave_up_is_not_kept() -> None:
    bridge, _ = _bridge(ack=False)
    pid = bridge.enqueue_pcm(np.zeros(10, dtype=np.float32), 1000)
    assert bridge.wait_done(pid, timeout=0.05) is False
    bridge._handle({"type": "playback_done", "id": pid})
    assert bridge._done_ids == set()


def _fake_mlx(monkeypatch: pytest.MonkeyPatch) -> tuple[LocalBrain, list[object]]:
    import mlx_vlm

    states: list[object] = []
    monkeypatch.setattr(mlx_vlm, "generate", lambda *_a, prompt_cache_state=None, **_kw: states.append(prompt_cache_state)
                        or SimpleNamespace(text="ok"))
    monkeypatch.setattr(LocalBrain, "_free_mlx_memory", staticmethod(lambda: None))
    brain = LocalBrain(IppokoConfig())
    brain._model, brain._processor = object(), object()
    brain._tokenizer = MagicMock(apply_chat_template=MagicMock(return_value="<prompt>"))
    return brain, states


def _ask(brain: LocalBrain, key: str, slot: int) -> None:
    brain.chat([{"role": "user", "content": "hi"}], cache_key=key, slot=slot)


def test_the_hub_keeps_only_its_current_system_prompt_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    brain, states = _fake_mlx(monkeypatch)
    for persona in ("named Mika", "named Dopa", "named Mika"):
        _ask(brain, persona, HUB_SLOT)
    _ask(brain, "named Mika", HUB_SLOT)
    assert states[2] is not states[0], "an older prompt's cache was dropped when the prompt changed"
    assert states[3] is states[2], "the current prompt's cache is reused"
    assert len(brain._prompt_states) == 1


def test_tool_prompt_caches_are_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    brain, states = _fake_mlx(monkeypatch)
    brain._util_model, brain._util_processor, brain._util_tokenizer = brain._model, brain._processor, brain._tokenizer
    for i in range(MAX_PROMPT_STATES * 3):
        _ask(brain, f"tool prompt {i}", CLASSIFIER_SLOT)
    assert len(brain._util_prompt_states) == MAX_PROMPT_STATES
    _ask(brain, f"tool prompt {MAX_PROMPT_STATES * 3 - 1}", CLASSIFIER_SLOT)
    assert states[-1] is states[-2], "recent prompts stay cached"


def test_invalidating_the_hub_frees_its_prompt_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    brain, states = _fake_mlx(monkeypatch)
    freed = []
    monkeypatch.setattr(LocalBrain, "_free_mlx_memory", staticmethod(lambda: freed.append(True)))
    cfg = IppokoConfig(root_dir=tmp_path)
    hub = LocalVoiceHub(cfg, MemoryStore(cfg), ThreadRegistry(cfg), brain)
    _ask(brain, "old persona", HUB_SLOT)
    hub.invalidate_warm_cache()
    assert brain._prompt_states == {} and freed == [True]
    _ask(brain, "old persona", HUB_SLOT)
    assert states[1] is not states[0]


def test_concurrent_atomic_writes_never_collide(tmp_path: Path) -> None:
    target, errors = tmp_path / "state.json", []
    texts = [f"writer {i}\n" * 2000 for i in range(16)]

    def write(text: str) -> None:
        try:
            for _ in range(20):
                write_atomic(target, text)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    workers = [threading.Thread(target=write, args=(t,)) for t in texts]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    assert errors == []
    assert target.read_text(encoding="utf-8") in texts
    assert [p.name for p in tmp_path.iterdir()] == ["state.json"], "no temp file left behind"


def test_a_failed_atomic_write_leaves_the_file_and_no_temp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "goals.md"
    target.write_text("before", encoding="utf-8")
    monkeypatch.setattr(os, "replace", MagicMock(side_effect=OSError("disk full")))
    with pytest.raises(OSError):
        write_atomic(target, "after")
    assert target.read_text(encoding="utf-8") == "before"
    assert [p.name for p in tmp_path.iterdir()] == ["goals.md"]


def test_a_section_header_with_a_comment_is_updated_in_place(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text('[local_llm]  # the chat model\nmodel = "a"\n\n[music] # comments\nenabled = true\n', encoding="utf-8")
    update_toml_value(path, "local_llm", "model", "b")
    update_toml_value(path, "music", "enabled", False)
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    assert data["local_llm"] == {"model": "b"} and data["music"] == {"enabled": False}


def test_a_multiline_array_is_replaced_whole(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        '[activity]\nprivate_apps = [\n  "1Password",\n  "Messages",\n]\nkeep_days = 14\n\n[updates]\nenabled = true\n',
        encoding="utf-8",
    )
    update_toml_value(path, "activity", "private_apps", ["Mail"])
    update_toml_value(path, "activity", "keep_days", 7)
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    assert data == {"activity": {"private_apps": ["Mail"], "keep_days": 7}, "updates": {"enabled": True}}


def test_a_header_inside_a_multiline_string_is_not_a_section(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    persona = 'Be terse.\n[conversation] # example\nmode = "always_on"\n'
    path.write_text(f'[assistant]\ncustom_persona = """\n{persona}"""\n\n[conversation]\nmode = "always_on"\n', encoding="utf-8")
    update_toml_value(path, "conversation", "mode", "wake_word")
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    assert data == {"assistant": {"custom_persona": persona}, "conversation": {"mode": "wake_word"}}


@pytest.mark.parametrize(
    "content",
    [
        f'[local_llm]\n"model" = "{QWEN8}"\n',
        f"['local_llm']\n'model' = \"{QWEN8}\"\n",
        f'local_llm.model = "{QWEN8}"\n',
    ],
)
def test_quoted_and_dotted_toml_keys_are_updated_without_corrupting_config(tmp_path: Path, content: str) -> None:
    path = tmp_path / "config.toml"
    path.write_text(content, encoding="utf-8")
    cfg = load_config(str(path))
    assert set_setting(cfg, "local_llm", "model", UTILITY_MODEL, expected=QWEN8) is True
    assert tomllib.loads(path.read_text(encoding="utf-8"))["local_llm"]["model"] == UTILITY_MODEL


def test_guarded_write_refuses_to_corrupt_an_inline_table(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    raw = f'local_llm = {{ model = "{QWEN8}" }}\n'
    path.write_text(raw, encoding="utf-8")
    cfg = load_config(str(path))
    assert set_setting(cfg, "local_llm", "model", UTILITY_MODEL, expected=QWEN8) is False
    assert path.read_text(encoding="utf-8") == raw
    assert tomllib.loads(path.read_text(encoding="utf-8"))["local_llm"]["model"] == QWEN8


def test_concurrent_registry_updates_are_never_lost(tmp_path: Path) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    ThreadRegistry(cfg)

    def work(i: int) -> None:
        reg = ThreadRegistry(cfg)
        for _ in range(10):
            reg.record_usage("local", now=NOW)
        reg.append_context_note(f"note {i}", now=NOW)

    workers = [threading.Thread(target=work, args=(i,)) for i in range(20)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    reg = ThreadRegistry(cfg)
    assert reg.load_usage(NOW).local_turns == 200
    notes = {ln.split("] ", 1)[1] for ln in reg.read_rolling_context().splitlines() if ln.startswith("- [")}
    assert notes == {f"note {i}" for i in range(20)}


@pytest.fixture()
def model_daemon(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    monkeypatch.setenv("IPPOKO_HOME", str(tmp_path))
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(f'[local_llm]\nmodel = "{UTILITY_MODEL}"\n', encoding="utf-8")
    cfg = load_config(str(cfg_path))
    notes: list[str] = []
    monkeypatch.setattr(daemon_mod, "send_macos_notification", lambda _title, msg, *a: notes.append(msg))
    monkeypatch.setattr(daemon_mod, "is_local_model_cached", lambda _c: True)
    d = make_daemon(cfg, _on_changed=None, _on_state=lambda *_a: None)
    on_setting_change(cfg, d._on_setting_changed)
    sync_from_disk(cfg)
    return SimpleNamespace(cfg=cfg, path=cfg_path, d=d, notes=notes)


def _join_local_reloads() -> None:
    for thread in threading.enumerate():
        if thread.name == "local-model-reload":
            thread.join(5)


@pytest.mark.parametrize(("utility_answers", "settled"), [(True, UTILITY_MODEL), (False, QWEN8)])
def test_a_model_that_fails_to_load_leaves_settings_naming_what_runs(
    model_daemon: SimpleNamespace, utility_answers: bool, settled: str
) -> None:
    cfg, d = model_daemon.cfg, model_daemon.d
    set_setting(cfg, "local_llm", "model", LOCAL_CATALOG[2].id, source="test")
    assert wait_for(lambda: d.local_brain.reload.call_count == 1)
    _join_local_reloads()
    d.local_brain.reset_mock()
    d.local_brain.reload.return_value = False
    d.local_brain._loaded = utility_answers  # reload unloads the previous model; only the utility fallback can be left
    assert d.switch_local_model(find_local_model(QWEN8)) is True
    assert wait_for(lambda: bool(model_daemon.notes))
    _join_local_reloads()
    assert cfg.local_llm.model == settled
    assert load_config(str(model_daemon.path)).local_llm.model == settled
    assert d.local_brain.reload.call_count == 1, "putting the setting back loads nothing"


def test_a_slow_failed_switch_does_not_undo_a_newer_one(model_daemon: SimpleNamespace) -> None:
    cfg, d = model_daemon.cfg, model_daemon.d
    slow, newer = QWEN8, LOCAL_CATALOG[2].id
    started, release = threading.Event(), threading.Event()

    def reload(**_kw: object) -> bool:
        if cfg.local_llm.model == slow:
            started.set()
            release.wait(5)
            return False
        return True

    d.local_brain.reload.side_effect = reload
    d.local_brain._loaded = True
    assert d.switch_local_model(find_local_model(slow)) is True
    assert started.wait(3)
    assert d.switch_local_model(find_local_model(newer)) is True
    assert wait_for(lambda: d.local_brain.reload.call_count == 2)
    release.set()
    _join_local_reloads()
    assert cfg.local_llm.model == newer
    assert load_config(str(model_daemon.path)).local_llm.model == newer
    assert model_daemon.notes == [], "no error for a model the user already switched away from"


def test_a_failed_reload_revert_does_not_overwrite_a_newer_selection(model_daemon: SimpleNamespace) -> None:
    cfg, d = model_daemon.cfg, model_daemon.d
    slow, newer = QWEN8, LOCAL_CATALOG[2].id
    d.local_brain._loaded = True
    set_setting(cfg, "local_llm", "model", slow, source="test")
    _join_local_reloads()
    entered = threading.Event()

    def revert() -> None:
        entered.set()
        d._revert_failed_local_model(slow)

    with config_mod._lock:
        worker = threading.Thread(target=revert)
        worker.start()
        assert entered.wait(2)
        set_setting(cfg, "local_llm", "model", newer, source="app")
    worker.join(5)
    _join_local_reloads()
    assert not worker.is_alive()
    assert cfg.local_llm.model == newer
    assert load_config(str(model_daemon.path)).local_llm.model == newer


def test_a_failed_reload_revert_does_not_overwrite_a_newer_config_toml_edit(
    model_daemon: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, d = model_daemon.cfg, model_daemon.d
    slow, newer = QWEN8, LOCAL_CATALOG[2].id
    d.local_brain._loaded = True
    set_setting(cfg, "local_llm", "model", slow, source="test")
    _join_local_reloads()
    model_daemon.path.write_text(f'[local_llm]\nmodel = "{newer}"\n', encoding="utf-8")
    d._revert_failed_local_model(slow)
    assert load_config(str(model_daemon.path)).local_llm.model == newer

    # Also protect against an edit landing after the guard read config.toml and before replace.
    model_daemon.path.write_text(f'[local_llm]\nmodel = "{slow}"\n', encoding="utf-8")
    orig_parse = config_mod._values_from_toml

    def parse_then_external_edit(text: str) -> dict[tuple[str, str], object]:
        parsed = orig_parse(text)
        model_daemon.path.write_text(f'[local_llm]\nmodel = "{newer}"\n', encoding="utf-8")
        return parsed

    monkeypatch.setattr(config_mod, "_values_from_toml", parse_then_external_edit)
    d._revert_failed_local_model(slow)
    assert load_config(str(model_daemon.path)).local_llm.model == newer
    assert cfg.local_llm.model == slow
    assert [p.name for p in model_daemon.path.parent.iterdir() if p.name.endswith(".tmp")] == []


def test_an_edit_immediately_after_fallback_replace_is_seen_by_sync_from_disk(
    model_daemon: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, d = model_daemon.cfg, model_daemon.d
    slow, newer = QWEN8, LOCAL_CATALOG[2].id
    d.local_brain._loaded = True
    set_setting(cfg, "local_llm", "model", slow, source="test")
    _join_local_reloads()
    real_replace = os.replace
    injected = False

    def replace_then_external_edit(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        nonlocal injected
        real_replace(src, dst)
        if not injected and Path(dst) == model_daemon.path:
            injected = True
            model_daemon.path.write_text(f'[local_llm]\nmodel = "{newer}"\n', encoding="utf-8")

    monkeypatch.setattr(os, "replace", replace_then_external_edit)
    d._revert_failed_local_model(slow)
    assert injected and cfg.local_llm.model == UTILITY_MODEL
    assert sync_from_disk(cfg) is True
    assert cfg.local_llm.model == newer
    _join_local_reloads()


def test_switching_the_build_model_keeps_the_local_hub_conversation(tmp_path: Path) -> None:
    cfg, reset = IppokoConfig(root_dir=tmp_path), MagicMock()
    first, second = [c for c in CATALOG if (c.provider, c.model) != (cfg.t3.provider, cfg.t3.model)][:2]
    assert cfg.uses_local_hub and switch_model(cfg, first, reset) is True
    reset.assert_not_called()
    cfg.routing.hub_backend = "cloud"
    assert switch_model(cfg, second, reset) is True
    reset.assert_called_once()


@pytest.fixture()
def home(tmp_path: Path) -> SimpleNamespace:
    cfg = IppokoConfig(root_dir=tmp_path)
    return SimpleNamespace(cfg=cfg, memory=MemoryStore(cfg), registry=ThreadRegistry(cfg))


def test_asking_for_time_to_do_something_is_not_a_snooze(home: SimpleNamespace) -> None:
    for text in ("give me 5 minutes to explain this bug", "give me 10 minutes to finish the email"):
        assert home.memory.detect_snooze_intent(text, now=NOW) is None
    assert home.memory.load_state().snoozed_until is None
    assert home.memory.detect_snooze_intent("give me 10 more minutes to sleep", now=NOW) == "snoozed:10"


def test_once_awake_only_an_explicit_snooze_counts(home: SimpleNamespace) -> None:
    home.memory.confirm_awake(now=NOW)
    assert home.memory.detect_snooze_intent("give me 10 more minutes", now=NOW) is None
    assert home.memory.load_state().snoozed_until is None
    assert home.memory.detect_snooze_intent("snooze 10 minutes", now=NOW) == "snoozed:10"
    assert home.memory.load_state().snoozed_until == (NOW + timedelta(minutes=10)).isoformat(timespec="seconds")


def test_a_snooze_seen_without_persist_is_not_saved(home: SimpleNamespace) -> None:
    assert home.memory.detect_snooze_intent("give me 10 more minutes", now=NOW, persist=False) == "snoozed:10"
    assert home.memory.load_state().snoozed_until is None


def _track(registry: ThreadRegistry, thread_id: str, title: str) -> None:
    registry.register_thread(TrackedThread(thread_id, title, role="build", project_name="ippoko", thought_level="high"))


def test_a_dry_run_route_changes_nothing_on_disk(home: SimpleNamespace) -> None:
    _track(home.registry, "t-orb", "Build: fix the orb")
    home.registry.set_focus("t-orb", now=NOW)
    for text in ("give me 10 more minutes", "back to dopa", "tell the last build add a test too"):
        route_utterance(text, home.cfg, home.memory, home.registry, now=NOW, dry_run=True)
    assert home.memory.load_state().snoozed_until is None and home.registry.get_focus(now=NOW).thread_id == "t-orb"
    route_utterance("back to dopa", home.cfg, home.memory, home.registry, now=NOW)
    assert home.registry.get_focus(now=NOW) is None, "a real route still returns to the hub"


def test_ippoko_route_is_a_dry_run(home: SimpleNamespace) -> None:
    home.cfg.local_llm.enabled = False
    _track(home.registry, "t-orb", "Build: fix the orb")
    home.registry.set_focus("t-orb")
    for text in ("give me 10 more minutes", "back to dopa"):
        cli_mod._cmd_route(home.cfg, argparse.Namespace(message=text.split()))
    assert home.memory.load_state().snoozed_until is None and home.registry.get_focus().thread_id == "t-orb"


@pytest.mark.parametrize("said", [
    "Focus on Chrome", "Focus on my email tab", "Focus on the first tab", "focus on the Gmail tab in Chrome",
    "Switch to Chrome", "Switch to web app",
])
def test_a_focus_phrase_goes_to_the_model_and_never_locks_onto_a_thread(home: SimpleNamespace, said: str) -> None:
    _track(home.registry, "t-unchained", "Open First Unchained Thread")
    _track(home.registry, "t-checkins", "Ground Check-Ins in Screen Activity")
    decision = route_utterance(said, home.cfg, home.memory, home.registry, now=NOW)
    assert (decision.action, decision.tier) == ("hub_chat", "low")
    assert home.registry.get_focus(now=NOW) is None


def test_a_thread_query_needs_more_than_an_incidental_word(home: SimpleNamespace) -> None:
    _track(home.registry, "t-unchained", "Open First Unchained Thread")
    _track(home.registry, "t-checkins", "Ground Check-Ins in Screen Activity")
    _track(home.registry, "t-orb", "Build: fix the orb")
    home.registry.register_thread(TrackedThread("t-jobs", "Build: tailor resume", role="build", project_name="job-search"))
    find = home.registry.find_thread_by_query
    assert find("first tab") is None and find("Gmail tab in Chrome") is None and find("the") is None
    for query, thread_id in (("Open First Unchained", "t-unchained"), ("unchained first", "t-unchained"),
                             ("fix the orb", "t-orb"), ("orb fix", "t-orb"), ("orb", "t-orb"),
                             ("job-search", "t-jobs"), ("resume", "t-jobs")):
        assert (found := find(query)) is not None and found.thread_id == thread_id, query


def test_back_to_main_only_leaves_a_thread_that_is_focused(home: SimpleNamespace) -> None:
    _track(home.registry, "t-orb", "Build: fix the orb")
    assert route_utterance("back to main", home.cfg, home.memory, home.registry, now=NOW).action == "hub_chat"
    home.registry.set_focus("t-orb", now=NOW)
    assert route_utterance("back to main", home.cfg, home.memory, home.registry, now=NOW).tier == "local"
    assert home.registry.get_focus(now=NOW) is None


def test_a_dry_run_route_keeps_an_expired_focus_on_disk(home: SimpleNamespace) -> None:
    _track(home.registry, "t-orb", "Build: fix the orb")
    home.registry.set_focus("t-orb", now=NOW)
    before = home.cfg.threads_path.read_text(encoding="utf-8")
    later = NOW + timedelta(minutes=home.cfg.routing.focus_auto_return_minutes + 1)
    route_utterance("how's it going", home.cfg, home.memory, home.registry, now=later, dry_run=True)
    route_utterance("thread status", home.cfg, home.memory, home.registry, now=later, dry_run=True)
    assert home.cfg.threads_path.read_text(encoding="utf-8") == before
    assert home.registry.get_focus(now=NOW).thread_id == "t-orb"


def test_ippoko_route_thread_status_keeps_an_expired_focus_on_disk(home: SimpleNamespace) -> None:
    home.cfg.local_llm.enabled = False
    _track(home.registry, "t-orb", "Build: fix the orb")
    expired = datetime.now() - timedelta(minutes=home.cfg.routing.focus_auto_return_minutes + 5)
    home.registry.set_focus("t-orb", now=expired)
    before = home.cfg.threads_path.read_text(encoding="utf-8")
    cli_mod._cmd_route(home.cfg, argparse.Namespace(message=["thread", "status"]))
    assert home.cfg.threads_path.read_text(encoding="utf-8") == before
    assert home.registry.get_focus(now=expired).thread_id == "t-orb"


def test_a_long_snooze_is_saved_by_the_daemon_not_the_router(daemon_env) -> None:  # noqa: ANN001
    d, cfg, memory = daemon_env.d, daemon_env.cfg, daemon_env.memory
    long_snooze = "ugh give me 10 more minutes I was up so late fixing that stupid build last night"
    route_utterance(long_snooze, cfg, memory, ThreadRegistry(cfg))
    assert memory.load_state().snoozed_until is None
    d.registry = ThreadRegistry(cfg)
    d.t3.execute_route.return_value = T3Reply("hub", "Fine, ten more.", "completed")
    say_turn(d, long_snooze)
    assert memory.load_state().snoozed_until is not None


def test_goals_readout_skips_done_items_and_template_hints(home: SimpleNamespace) -> None:
    home.cfg.goals_path.write_text(
        "# My Goals\n\n## Why It Matters\n- (Why these goals matter to you, in your own words.)\n"
        "## Today\n- [x] Ship the release\n- [X] Call the bank\n- [ ] Edit my resume\n- Go for a run\n"
        "- [ ] (Finish the migration)\n",
        encoding="utf-8",
    )
    reply = route_utterance("read my goals", home.cfg, home.memory, home.registry, now=NOW).local_reply
    assert "Edit my resume" in reply and "Go for a run" in reply and "Finish the migration" in reply
    assert "Ship the release" not in reply and "Call the bank" not in reply and "Why these goals" not in reply


@pytest.mark.parametrize(("day", "listed"), [(NOW.date(), True), (NOW.date() - timedelta(days=1), False)])
def test_only_todays_schedule_is_read_as_today(home: SimpleNamespace, day, listed: bool) -> None:  # noqa: ANN001
    home.cfg.schedule_path.write_text(
        f'{{"date": "{day.isoformat()}", "blocks": [{{"time": "09:00", "title": "Dentist"}}]}}', encoding="utf-8"
    )
    reply = route_utterance("what's on my schedule", home.cfg, home.memory, home.registry, now=NOW).local_reply
    assert ("Dentist" in reply) is listed


def _alarm_daemon(cfg: IppokoConfig, **attrs: object) -> IppokoDaemon:
    return make_daemon(cfg, memory=MemoryStore(cfg), _play=MagicMock(), _set_idle_state=lambda: None, **{"_muted": True, **attrs})


def test_im_awake_from_the_app_stops_the_alarm_and_gives_back_the_volume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    d = _alarm_daemon(cfg)
    with d.memory.edit_state() as state:
        state.wake_saved_volume, state.wake_set_volume = 20, 70
    volume = SimpleNamespace(now=70)
    monkeypatch.setattr(scheduler_mod, "get_macos_volume", lambda: volume.now)
    monkeypatch.setattr(scheduler_mod, "set_macos_volume", lambda v: setattr(volume, "now", v))
    host = make_host(cfg, d)
    d._speak_with_optional_barge_in = lambda _text: host._on_message({"type": "confirm_awake"})
    d._handle_proactive("Good morning! Time to get up.", listen_after=False, chime="wake_alarm")
    assert d.memory.is_awake_confirmed()
    d.tts.stop.assert_called()
    assert volume.now == 20


def test_im_awake_leaves_other_speech_alone(tmp_path: Path) -> None:
    d = _alarm_daemon(IppokoConfig(root_dir=tmp_path))
    d._speak_with_optional_barge_in = lambda _text: d.confirm_awake()
    d._handle_proactive("Your build finished.", listen_after=False, chime="chime")
    d.confirm_awake()
    assert d.memory.is_awake_confirmed()
    d.tts.stop.assert_not_called()


def test_an_alarm_queued_before_im_awake_stays_silent(tmp_path: Path) -> None:
    spoken: list[str] = []
    d = _alarm_daemon(IppokoConfig(root_dir=tmp_path), _speak_with_optional_barge_in=spoken.append)
    d._proactive_queue = queue.Queue()
    d._proactive_queue.put(("Wake up!", True, "wake_alarm"))
    d.confirm_awake()
    text, listen_after, chime = d._proactive_queue.get_nowait()
    assert d._handle_proactive(text, listen_after=listen_after, chime=chime) is None
    d._play.assert_not_called()
    assert spoken == []


def test_im_awake_right_before_tts_speak_keeps_the_alarm_silent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.tts.engine = "say"
    cfg.conversation.barge_in_enabled = False
    said: list[list[str]] = []
    monkeypatch.setattr(subprocess, "Popen", lambda args, *a, **k: said.append(list(args)) or MagicMock())
    tts = SpeechSynthesizer(cfg)
    inside_speak = threading.Event()
    orig_pronounce = tts._pronounce
    tts._pronounce = lambda text: inside_speak.set() or orig_pronounce(text)
    d = _alarm_daemon(
        cfg,
        tts=tts,
        _muted=False,
        _on_spoken=None,
        _set_state=lambda *_a: None,
        _open_session=MagicMock(),
    )
    d.registry.get_hub_thread.return_value = None
    with tts._lock:
        worker = threading.Thread(
            target=d._handle_proactive, args=("Wake up right now!",), kwargs={"listen_after": True, "chime": "wake_alarm"}
        )
        worker.start()
        assert inside_speak.wait(2)
        d.confirm_awake()
    worker.join(5)
    assert not worker.is_alive()
    assert said == []
    d._open_session.assert_not_called()


def test_im_awake_during_volume_restore_does_not_open_a_listening_window(tmp_path: Path) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    d = _alarm_daemon(
        cfg,
        _muted=False,
        _speak_with_optional_barge_in=lambda _text: None,
        _open_session=MagicMock(),
    )
    d._restore_wake_volume = lambda: d.confirm_awake() if not d.memory.is_awake_confirmed() else None
    d._handle_proactive("Time to get up!", listen_after=True, chime="wake_alarm")
    assert d.memory.is_awake_confirmed()
    d._open_session.assert_not_called()


def test_im_awake_right_as_the_alarm_opens_listening_closes_the_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    d = _alarm_daemon(cfg, _muted=False, _speak_with_optional_barge_in=lambda _text: None)
    orig_info = daemon_mod.log.info

    def confirm_on_listen_log(msg: str, *args: object) -> None:
        orig_info(msg, *args)
        if "Listening:" in msg:
            d.confirm_awake()

    monkeypatch.setattr(daemon_mod.log, "info", confirm_on_listen_log)
    d._handle_proactive("Time to get up!", listen_after=True, chime="wake_alarm")
    assert d.memory.is_awake_confirmed()
    assert not d._in_session
    assert [c.args[0] for c in d._play.call_args_list] == ["wake_alarm"]


def test_im_awake_mid_recording_does_not_push_idle_or_drop_the_turn(tmp_path: Path) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    states: list[DaemonState] = []
    d = make_daemon(
        cfg,
        memory=MemoryStore(cfg),
        _state=DaemonState.RECORDING,
        _in_session=True,
        _wake_alarm_session=True,
        _on_state=lambda st, _detail: states.append(st),
    )
    d.confirm_awake()
    assert d.memory.is_awake_confirmed()
    assert states == [] and d._state == DaemonState.RECORDING and d._in_session and not d._wake_alarm_session


def test_im_awake_still_closes_alarm_window_after_ignored_noise_turn(tmp_path: Path) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    d = make_daemon(
        cfg,
        memory=MemoryStore(cfg),
        _state=DaemonState.SESSION,
        _in_session=True,
        _wake_alarm_session=True,
        _on_changed=None,
    )
    say_turn(d, "", reason="ignored_noise")
    assert d._in_session and d._wake_alarm_session
    d.confirm_awake()
    assert d.memory.is_awake_confirmed() and not d._in_session and not d._wake_alarm_session


def test_im_awake_drops_buffered_alarm_barge_in_audio_before_starting_a_turn(tmp_path: Path) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.conversation.mode = "wake_word"
    barge_audio = np.ones(1600, dtype=np.float32)
    listen = MagicMock(side_effect=AssertionError("dismissed alarm audio must not start a turn"))
    d = _alarm_daemon(
        cfg,
        _muted=False,
        _speak_with_optional_barge_in=lambda _text: barge_audio,
        _listen_with_semantic_gate=listen,
    )
    pending = d._handle_proactive("Time to get up!", listen_after=True, chime="wake_alarm")
    assert pending is barge_audio and d._in_session
    d.confirm_awake()
    assert not d._in_session
    assert d._run_conversational_turn(prefix_audio=pending, play_ack=False, triggered_by_wake=False) is None
    listen.assert_not_called()


def test_test_morning_pester_still_plays_after_im_awake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.morning_pester.use_llm = False
    monkeypatch.setattr(scheduler_mod, "send_macos_notification", lambda *_a, **_k: None)
    monkeypatch.setattr(scheduler_mod, "ensure_wake_audible", lambda *_a, **_k: (None, None))
    spoken: list[str] = []
    d = _alarm_daemon(cfg, _speak_with_optional_barge_in=spoken.append)
    d._proactive_queue = queue.Queue()
    d.scheduler = make_scheduler(
        cfg, d.memory, on_speak_proactive=lambda text, listen, chime: d._proactive_queue.put((text, listen, chime))
    )
    d.confirm_awake()
    assert d.memory.is_awake_confirmed()
    host = make_host(cfg, d)
    host._on_message({"type": "test_pester"})
    assert wait_for(lambda: not d._proactive_queue.empty())
    text, listen_after, chime = d._proactive_queue.get_nowait()
    d._handle_proactive(text, listen_after=listen_after, chime=chime)
    d._play.assert_called_once_with("wake_alarm", blocking=True)
    assert spoken == [text]


def test_ippoko_awake_names_the_configured_alarm_time(home: SimpleNamespace, capsys: pytest.CaptureFixture[str]) -> None:
    home.cfg.morning_pester.start_hour, home.cfg.morning_pester.start_minute = 6, 45
    cli_mod._cmd_awake(home.cfg, argparse.Namespace(reset=False))
    assert home.memory.is_awake_confirmed()
    assert "6:45 AM" in capsys.readouterr().out

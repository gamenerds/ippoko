"""Computer use: the planner's `pointer` action, its judge, and the worker process that carries it out."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import ippoko.computer_use as cu
import ippoko.local_hub as hub_mod
from helpers import wait_for
from ippoko.config import IppokoConfig, load_config
from ippoko.local_hub import POINTER_JUDGE_PROMPT, LocalVoiceHub, build_tool_planner_prompt
from ippoko.memory import MemoryStore
from ippoko.native_host import NativeHost
from ippoko.pointer.protocol import PERMISSIONS
from ippoko.pointer.types import Outcome
from ippoko.ram import BYTES_PER_GIB, SystemMemory
from ippoko.registry import ThreadRegistry

FAKE_WORKER = Path(__file__).with_name("fake_pointer_worker.py")
PLENTY = SystemMemory(36 * BYTES_PER_GIB, 12 * BYTES_PER_GIB)
EIGHT_GB_MAC = SystemMemory(8 * BYTES_PER_GIB, 3 * BYTES_PER_GIB)


@pytest.fixture(autouse=True)
def roomy_mac(monkeypatch: pytest.MonkeyPatch) -> None:
    """CI runners have 7 GB; every test runs on a Mac with room for the pointer model unless it says otherwise."""
    monkeypatch.setattr(cu, "read_system_memory", lambda: PLENTY)


# --- Config -----------------------------------------------------------------------------------------


def test_computer_use_is_on_by_default() -> None:
    for cfg in (IppokoConfig(), load_config(Path(__file__).resolve().parents[1] / "config.example.toml")):
        assert (cfg.computer_use.enabled, cfg.computer_use.idle_minutes, cfg.computer_use.timeout_s) == (True, 5, 15)


def test_a_mac_too_small_for_the_pointer_model_never_offers_clicks_and_says_why(
    tmp_path: Path, clicks: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cu, "read_system_memory", lambda: EIGHT_GB_MAC)
    brain = Brain({"pointer": 'Click the "Send" button'})
    _send(tmp_path, brain)
    assert clicks == [] and brain.judged == []
    assert "pointer" not in brain.planner_prompts[0]
    reason = cu.unavailable_reason(IppokoConfig(root_dir=tmp_path))
    assert "at least 16 GB" in reason and "This Mac has 8 GB" in reason
    assert cu.unavailable_reason(IppokoConfig(root_dir=tmp_path), SystemMemory(16 * BYTES_PER_GIB)) == ""


# --- Planner and judge ------------------------------------------------------------------------------


class Brain:
    """A tools model that plans `plan` every turn, a judge that answers `judge`, and a chat model that records its prompt."""

    def __init__(self, plan: dict, judge: str = "point") -> None:
        self.plan, self.judge = json.dumps(plan), judge
        self.planner_prompts: list[str] = []
        self.judged: list[str] = []
        self.told: list[str] = []

    def plan_actions(self, system: str, _user: str) -> str:
        self.planner_prompts.append(system)
        return self.plan

    def classify_setting(self, system: str, _text: str, **_kw: object) -> str:
        self.judged.append(system)
        return self.judge

    def chat(self, messages: list[dict], **_kw: object) -> str:
        self.told.append(messages[-1]["content"])
        return '{"speak":"Done.","listen_mode":"conversation"}'


@pytest.fixture()
def clicks(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The instructions the hub hands to the worker, which answers each with a canned line."""
    sent: list[str] = []
    monkeypatch.setattr(hub_mod.computer_use, "run", lambda instruction, _cfg: sent.append(instruction) or f"Did {instruction}.")
    return sent


def _send(tmp_path: Path, brain: Brain, *, enabled: bool = True, said: str = "click the send button") -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.computer_use.enabled = enabled
    LocalVoiceHub(cfg, MemoryStore(cfg), ThreadRegistry(cfg), brain).send(said)


def test_a_planned_click_runs_before_the_reply_in_dexters_wording(tmp_path: Path, clicks: list[str]) -> None:
    brain = Brain({"pointer": 'click the "Send" button.'})
    _send(tmp_path, brain)
    assert clicks == ['Click the "Send" button']
    assert brain.judged == [POINTER_JUDGE_PROMPT]
    assert 'Did Click the "Send" button.' in brain.told[0], "the chat model replies from what happened"


@pytest.mark.parametrize(
    ("plan", "judge"),
    [({"pointer": 'Click the "Send" button'}, "chat"), ({"pointer": "Type hello into the search box"}, "point"), ({}, "point")],
    ids=["the judge says it's chat", "not a gesture Dexter knows", "no pointer planned"],
)
def test_nothing_is_clicked_unless_both_models_agree_on_one_gesture(
    tmp_path: Path, clicks: list[str], plan: dict, judge: str
) -> None:
    brain = Brain(plan, judge)
    _send(tmp_path, brain)
    assert clicks == []
    assert "Did " not in brain.told[0]


def test_turned_off_the_planner_never_hears_of_pointer_and_nothing_is_clicked(tmp_path: Path, clicks: list[str]) -> None:
    brain = Brain({"pointer": 'Click the "Send" button'})
    _send(tmp_path, brain, enabled=False)
    assert clicks == [] and brain.judged == []
    assert "pointer" not in brain.planner_prompts[0]
    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.computer_use.enabled = True
    assert "pointer" in build_tool_planner_prompt(cfg)


def test_turned_off_the_planner_prompt_is_byte_identical_to_before_computer_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(hub_mod, "_known_project_aliases", lambda _cfg: "ippoko, web app")
    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.computer_use.enabled = False
    prompt = build_tool_planner_prompt(cfg)
    assert hashlib.sha256(prompt.encode()).hexdigest() == "05263444499df55f52e2f83e59ca0c0601c39b23c39881008b7c3e5340fc293e"


# --- The Settings toggle ---------------------------------------------------------------------------


def test_the_settings_toggle_saves_the_choice_and_turning_it_off_frees_the_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("IPPOKO_HOME", str(tmp_path))
    (tmp_path / "config.toml").write_text("[assistant]\nname = 'Mika'\n")
    stopped: list[bool] = []
    monkeypatch.setattr(cu, "shutdown", lambda: stopped.append(True))
    host = NativeHost(load_config(None), "/tmp/x-audio.sock", "/tmp/x-ctrl.sock", system_memory=PLENTY)
    host.bridge.send, host.daemon = MagicMock(), MagicMock()
    assert host._meta()["computer_use"] == {"enabled": True, "unavailable": "", "min_free_gb": cu.MIN_AVAILABLE_GB}

    host._on_message({"type": "set_computer_use", "enabled": False})
    assert load_config(None).computer_use.enabled is False and host._meta()["computer_use"]["enabled"] is False
    assert wait_for(lambda: stopped == [True])

    host._on_message({"type": "set_computer_use", "enabled": True})
    assert load_config(None).computer_use.enabled is True and host._meta()["computer_use"]["enabled"] is True
    assert stopped == [True], "turning it on loads nothing until the first order"


def test_settings_hear_why_a_small_mac_cant_use_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IPPOKO_HOME", str(tmp_path))
    host = NativeHost(load_config(None), "/tmp/x-audio.sock", "/tmp/x-ctrl.sock", system_memory=EIGHT_GB_MAC)
    state = host._meta()["computer_use"]
    assert state["enabled"] is True and "This Mac has 8 GB" in state["unavailable"]


# --- The worker -------------------------------------------------------------------------------------


@pytest.fixture()
def fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cu, "RESULT_GRACE_S", 0.5)
    monkeypatch.setattr(cu, "STOP_WAIT_S", 0.5)


class Rig:
    def __init__(self, tmp_path: Path, mode: str = "ready", memory: SystemMemory = PLENTY, ready_timeout_s: float = 20) -> None:
        self.starts = tmp_path / "starts.txt"
        self.starts.touch()
        self.cfg = IppokoConfig(root_dir=tmp_path)
        self.cfg.computer_use.timeout_s = 0.5
        self.worker = cu.PointerWorker(
            [sys.executable, str(FAKE_WORKER), mode, str(self.starts)], memory=lambda: memory, ready_timeout_s=ready_timeout_s
        )

    def act(self, instruction: str) -> str:
        return self.worker.act(instruction, self.cfg)

    @property
    def pids(self) -> list[int]:
        return [int(p) for p in self.starts.read_text().split()]


@pytest.fixture()
def rig(tmp_path: Path, fast: None):
    made: list[Rig] = []

    def make(mode: str = "ready", **kw: object) -> Rig:
        made.append(Rig(tmp_path, mode, **kw))  # type: ignore[arg-type]
        return made[-1]

    yield make
    for r in made:
        r.worker.stop()


def _gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def test_every_outcome_has_a_line() -> None:
    assert set(cu.OUTCOME_LINES) == set(Outcome)
    assert set(cu.PERMISSION_NAMES) == set(PERMISSIONS)


def test_each_outcome_becomes_its_own_line_from_one_reused_worker(rig) -> None:
    r = rig()
    lines = {o: r.act(f"outcome:{o.value} no target") for o in Outcome}
    for outcome, line in lines.items():
        assert f"outcome:{outcome.value}" in line, line
    assert len(set(lines.values())) == len(Outcome)
    assert "no target" in lines[Outcome.FAILED]
    assert "0.5 seconds" in lines[Outcome.TIMED_OUT]
    assert len(r.pids) == 1, "one worker answers every instruction while it lives"


def test_low_memory_declines_without_starting_the_worker(rig) -> None:
    r = rig(memory=SystemMemory(16 * BYTES_PER_GIB, 3 * BYTES_PER_GIB))
    line = r.act('Click the "Send" button')
    assert "3.0 GB" in line and "memory" in line and "Didn't" in line
    assert r.pids == []


def test_missing_permissions_decline_and_say_where_to_grant_them(rig) -> None:
    r = rig("blocked:accessibility")
    line = r.act('Click the "Send" button')
    assert "Accessibility" in line and "Screen Recording" not in line
    assert "System Settings" in line and "Privacy & Security" in line
    assert not r.worker.running
    r.act('Click the "Send" button')
    assert len(r.pids) == 2, "asks again next time, in case they granted it"


def test_a_worker_that_exited_is_replaced(rig) -> None:
    r = rig()
    r.act("first")
    r.worker._proc.kill()  # what its own idle exit looks like from here
    r.worker._proc.wait()
    assert r.act("second") == 'Did "second" on the screen.'

    assert "stopped unexpectedly" in r.act("exit"), "it died mid-gesture"
    assert r.act("third") == 'Did "third" on the screen.'
    assert len(r.pids) == 3 and all(_gone(p) for p in r.pids[:2])


def test_a_worker_that_never_answers_is_killed(rig) -> None:
    r = rig()
    line = r.act("hang")
    assert "didn't answer" in line and "stopped" in line
    assert not r.worker.running and _gone(r.pids[0])

    s = rig("silent", ready_timeout_s=0.5)
    assert "didn't start" in s.act('Click the "Send" button')
    assert not s.worker.running and _gone(s.pids[-1])


def test_a_worker_exits_after_the_configured_idle_time_and_shutdown_closes_it_too(rig) -> None:
    r = rig()
    r.cfg.computer_use.idle_minutes = 0.01
    r.act("first")
    assert wait_for(lambda: not r.worker.running, seconds=5)
    assert _gone(r.pids[0])

    r.cfg.computer_use.idle_minutes = 5
    r.act("second")
    assert r.worker.running
    r.worker.stop()
    assert not r.worker.running and _gone(r.pids[1])


def test_a_worker_that_cannot_launch_declines(tmp_path: Path) -> None:
    worker = cu.PointerWorker([str(tmp_path / "no-such-python")], memory=lambda: PLENTY)
    assert "didn't start" in worker.act('Click the "Send" button', IppokoConfig(root_dir=tmp_path))
    assert not worker.running

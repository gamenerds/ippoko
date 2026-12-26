"""Right-clicking the orb while it says "Thinking..." drops the turn."""

from __future__ import annotations

import threading
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import ippoko.daemon as daemon_mod
from helpers import make_host, say_turn
from ippoko.cancel import TurnCancelled, cancellable, check_cancelled, run_cancellable
from ippoko.config import IppokoConfig
from ippoko.daemon import DaemonState
from ippoko.local_hub import LocalVoiceHub
from ippoko.local_llm import HUB_SLOT, LocalBrain
from ippoko.memory import MemoryStore
from ippoko.registry import ThreadRegistry
from ippoko.t3_client import EscalateBuild, T3CodeClient, T3Reply

pytestmark = pytest.mark.xdist_group("mlx_vlm")  # one worker pays for this slow import, not each

NOW = datetime(2026, 12, 1, 14, 15)


def _right_click(d) -> None:  # noqa: ANN001
    make_host(d.config, d)._on_message({"type": "cancel_listening"})


@pytest.fixture()
def cancelled_signal() -> threading.Event:
    signal = threading.Event()
    signal.set()
    return signal


# --- The turn -------------------------------------------------------------------------------------


@pytest.mark.parametrize(("in_session", "resting"), [(False, DaemonState.IDLE), (True, DaemonState.SESSION)])
def test_right_click_while_thinking_drops_the_turn(daemon_env, in_session: bool, resting: DaemonState) -> None:  # noqa: ANN001
    """Standby goes back to standby; a follow-up window that was open stays open. The next turn is answered as usual."""
    d = daemon_env.d
    d.config.conversation.mode, d._in_session, d._session_last_activity = "wake_word", in_session, 0.0

    def think(*_a, **_kw) -> T3Reply:  # noqa: ANN002, ANN003
        assert d._state == DaemonState.THINKING
        _right_click(d)
        _right_click(d)  # an impatient second click changes nothing
        return run_cancellable(lambda: time.sleep(5) or T3Reply("", "Too late.", "completed"))

    d.t3.execute_route.side_effect = think
    started = time.monotonic()
    assert say_turn(d, "How is my schedule looking?", wake=not in_session) is None
    assert time.monotonic() - started < 2
    d._speak_with_optional_barge_in.assert_not_called()
    assert (d._state, d._in_session) == (resting, in_session)
    assert time.monotonic() - d._session_last_activity < 2
    sounds = [c.args[0] for c in daemon_mod.play_sound.call_args_list]
    assert sounds.count(d.config.audio.cancel_sound) == 1

    d.t3.execute_route.side_effect = None
    d.t3.execute_route.return_value = T3Reply("", "Wide open.", "completed")
    say_turn(d, "How is my schedule looking?", wake=not in_session)
    assert d._speak_with_optional_barge_in.call_args.args[0] == "Wide open."


def test_right_click_while_settings_are_parsed_changes_nothing(daemon_env, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    d = daemon_env.d
    monkeypatch.setattr(daemon_mod, "parse_settings", lambda *_a: _right_click(d) or ["a command"])
    d._handle_settings_commands = MagicMock()
    d.local_brain.classify_turn_control.return_value = "setting"
    say_turn(d, "switch your voice to Bella")
    d._handle_settings_commands.assert_not_called()
    d.t3.execute_route.assert_not_called()


def test_right_click_during_the_final_transcription_drops_the_turn(daemon_env) -> None:  # noqa: ANN001
    d = daemon_env.d

    def listen(**_kw) -> tuple[str, str]:  # noqa: ANN003
        d._set_state(DaemonState.TRANSCRIBING)
        _right_click(d)
        return "How is my schedule looking?", "user_sent"

    say_turn(d, "")
    d._listen_with_semantic_gate = listen
    d._run_conversational_turn(prefix_audio=daemon_mod._EMPTY, play_ack=False, triggered_by_wake=False)
    d.t3.execute_route.assert_not_called()


def test_a_build_that_already_started_is_still_announced(daemon_env) -> None:  # noqa: ANN001
    d = daemon_env.d
    d.t3.execute_route.side_effect = lambda *_a, **_kw: (
        _right_click(d) or T3Reply("t1", "On it.", "running", launched_async=True)
    )
    say_turn(d, "build me a landing page")
    assert d._speak_with_optional_barge_in.call_args.args[0] == "On it."


def test_a_cancelled_hub_turn_launches_no_build(tmp_path: Path, cancelled_signal: threading.Event) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    client = T3CodeClient(cfg, MemoryStore(cfg), ThreadRegistry(cfg), local_brain=MagicMock())
    client._run_t3_cli = MagicMock()
    reply = T3Reply("", "On it.", "completed", escalate_build=EscalateBuild(project="ippoko", task="Fix the orb"))
    with cancellable(cancelled_signal), pytest.raises(TurnCancelled):
        client._maybe_escalate_from_hub(reply, now=NOW)
    client._run_t3_cli.assert_not_called()


# --- The local models -----------------------------------------------------------------------------


def test_stopping_mlx_midway_discards_its_prompt_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    import mlx_vlm

    signal, states, tokens = threading.Event(), [], []

    def generate(*_a, logits_processors=(), prompt_cache_state=None, **_kw) -> SimpleNamespace:  # noqa: ANN001, ANN002, ANN003
        states.append(prompt_cache_state)
        for i in range(5):
            for process in logits_processors:
                process(None, None)
            tokens.append(i)
            if i == 1 and len(states) == 2:
                signal.set()
        return SimpleNamespace(text="ok")

    monkeypatch.setattr(mlx_vlm, "generate", generate)
    brain = LocalBrain(IppokoConfig())
    brain._model, brain._processor = object(), object()
    brain._tokenizer = MagicMock(apply_chat_template=MagicMock(return_value="<prompt>"))

    def ask() -> str | None:
        return brain.chat([{"role": "user", "content": "hi"}], cache_key="hub", slot=HUB_SLOT)

    with cancellable(signal):
        assert ask() == "ok"
        tokens.clear()
        with pytest.raises(TurnCancelled):
            ask()
    assert tokens == [0, 1]
    assert ask() == "ok"
    assert states[0] is states[1] is not states[2]


def test_a_cancelled_reply_leaves_no_trace_in_the_hub(tmp_path: Path) -> None:
    cfg, signal = IppokoConfig(root_dir=tmp_path), threading.Event()
    brain = MagicMock()
    brain.plan_actions.return_value, brain.classify_setting.return_value = "{}", "chat"
    brain.classify_context_need.return_value = (False, False)
    brain.chat.side_effect = lambda *_a, **_kw: signal.set() or check_cancelled()
    hub = LocalVoiceHub(cfg, MemoryStore(cfg), ThreadRegistry(cfg), brain)
    hub._warm_hash = "warm"
    with cancellable(signal), pytest.raises(TurnCancelled):
        hub.send("How is my day?", now=NOW)
    assert (hub._history, hub._turn_count, hub._warm_hash) == ([], 0, "")


def test_a_turn_cancelled_while_planning_runs_no_action(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, signal = IppokoConfig(root_dir=tmp_path), threading.Event()
    brain = MagicMock()
    brain.plan_actions.side_effect = lambda *_a: signal.set() or '{"volume": "up"}'
    hub = LocalVoiceHub(cfg, MemoryStore(cfg), ThreadRegistry(cfg), brain)
    execute = MagicMock()
    monkeypatch.setattr(hub, "_execute_plan", execute)
    with cancellable(signal), pytest.raises(TurnCancelled):
        hub.send("louder", now=NOW)
    execute.assert_not_called()


def test_a_failed_generation_discards_its_prompt_cache_too(monkeypatch: pytest.MonkeyPatch) -> None:
    import mlx_vlm

    monkeypatch.setattr(mlx_vlm, "generate", MagicMock(side_effect=RuntimeError("[METAL] Insufficient Memory")))
    brain = LocalBrain(IppokoConfig())
    brain._model, brain._processor, brain._tokenizer = object(), object(), MagicMock()
    with pytest.raises(RuntimeError):
        brain.chat([{"role": "user", "content": "hi"}], cache_key="hub", slot=HUB_SLOT)
    assert "hub" not in brain._prompt_states


def test_mlx_streams_the_whole_text_so_far_and_drops_its_cache_when_stopped(monkeypatch: pytest.MonkeyPatch) -> None:
    import mlx_vlm

    states: list[object] = []
    closed: list[bool] = []

    def stream_generate(_model, _processor, prompt, *, prompt_cache_state=None, logits_processors=(), **_kw):  # noqa: ANN001, ANN003, ANN202
        assert prompt.endswith("{")
        states.append(prompt_cache_state)
        try:
            for piece in ('"speak":', ' "Hi. There', '"}'):
                for process in logits_processors:
                    process(None, None)
                yield SimpleNamespace(text=piece, is_draft=False)
            prompt_cache_state.saved = True
        finally:
            closed.append(True)

    monkeypatch.setattr(mlx_vlm, "stream_generate", stream_generate)
    brain = LocalBrain(IppokoConfig())
    brain._model, brain._processor = MagicMock(), MagicMock(clean_output=None)
    brain._tokenizer = MagicMock(apply_chat_template=MagicMock(return_value="<prompt>"))
    seen: list[str] = []

    def ask(on_text) -> str | None:  # noqa: ANN001
        return brain.chat([{"role": "user", "content": "hi"}], cache_key="hub", slot=HUB_SLOT, json_object=True, on_text=on_text)

    assert ask(seen.append) == '{"speak": "Hi. There"}'
    assert seen == ['{"speak":', '{"speak": "Hi. There', '{"speak": "Hi. There"}']
    assert states[0].saved, "run to the end, or the prompt cache is never saved"

    signal = threading.Event()
    with cancellable(signal), pytest.raises(TurnCancelled):
        ask(lambda _text: signal.set())
    assert closed == [True, True]
    ask(seen.append)
    assert states[0] is states[1] is not states[2]


# --- cancel.py ------------------------------------------------------------------------------------


def test_run_cancellable_returns_raises_and_abandons() -> None:
    signal = threading.Event()
    assert run_cancellable(lambda: threading.current_thread()) is threading.current_thread(), "no turn to cancel: a plain call"
    with cancellable(signal):
        assert run_cancellable(lambda: 7) == 7
        with pytest.raises(ValueError, match="boom"):
            run_cancellable(lambda: int("boom"))
        threading.Timer(0.1, signal.set).start()
        started = time.monotonic()
        with pytest.raises(TurnCancelled):
            run_cancellable(lambda: time.sleep(5))
        assert time.monotonic() - started < 2
    check_cancelled()


def test_cancelling_a_turn_leaves_other_threads_alone(cancelled_signal: threading.Event) -> None:
    """A check-in is written on the scheduler's thread."""
    done: list[str] = []
    with cancellable(cancelled_signal):
        checkin = threading.Thread(target=lambda: done.append(run_cancellable(lambda: "check-in")))
        checkin.start()
        checkin.join(timeout=2)
    assert done == ["check-in"]

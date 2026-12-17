"""Local Voice Hub: structured JSON output, personal data file updates, T3 build handoff, and cloud toggle."""

from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import ippoko.daemon as daemon_mod
from helpers import NO_AUDIO, FakeLocalModel, say_turn, wait_for
from ippoko.config import IppokoConfig, load_config
from ippoko.local_hub import LocalVoiceHub, apply_file_updates, build_local_hub_system_prompt, speakable
from ippoko.local_llm import HUB_SLOT, LocalBrain
from ippoko.memory import MemoryStore
from ippoko.pronounce import Pronouncer
from ippoko.registry import ThreadRegistry, TrackedThread
from ippoko.router import route_utterance
from ippoko.t3_client import T3CodeClient, T3Reply
from ippoko.voice_settings import focus_label

NOW = datetime(2026, 12, 1, 14, 15)


class FakeChatBrain:
    """Stub LocalBrain with scripted `chat()` responses (and optional `read_screen` answers)."""

    def __init__(self, replies: list[str | None], *, screens: dict[str, tuple[str, str]] | None = None) -> None:
        self.replies = list(replies)
        self.calls: list[dict] = []
        self.screens = screens or {}

    def chat(self, messages, **kwargs):
        self.calls.append({"messages": messages, **kwargs})
        return self.replies.pop(0) if self.replies else '{"speak":"Okay.","listen_mode":"conversation"}'

    def read_screen(self, path: Path) -> tuple[str, str]:
        return self.screens.get(path.name, ("", ""))


def test_apply_file_updates_covers_all_personal_data_files(tmp_path: Path) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    mem, reg = MemoryStore(cfg), ThreadRegistry(cfg)
    cfg.memory_review_path.write_text("# Memory review\n\n- [2026-11-30] Possibly outdated: old note\n", encoding="utf-8")

    applied = apply_file_updates(
        [
            {"file": "goals.md", "action": "add", "section": "today", "text": "Finish API tests"},
            {"file": "goals", "action": "add", "section": "today", "text": "Finish API tests"},  # idempotent dedupe
            {"file": "goals", "action": "add", "section": "why", "text": "Build an open-source tool I love"},
            {"file": "memory", "action": "add", "text": "Focuses better after a short walk"},
            {"file": "schedule.json", "action": "add", "time": "15:00", "title": "Deep work", "duration_min": 60, "notes": "API"},
            {"file": "schedule", "action": "add", "time": "09:30", "title": "Morning planning", "duration_min": 20},
            {"file": "context.md", "action": "add", "text": "Decided to run Voice Hub locally."},
            {"file": "pronunciations", "action": "set", "word": "Kyiv", "said": "Keev"},
            {"file": "memory_review", "action": "remove", "match": "old note"},
            {"file": "unknown_file", "action": "add", "text": "ignored"},
            "not-a-dict",
        ],
        cfg, mem, reg, now=NOW,
    )
    assert len(applied) == 8

    goals = cfg.goals_path.read_text(encoding="utf-8")
    assert goals.count("Finish API tests") == 1
    assert "- [ ] Finish API tests (2026-12-01)" in goals
    assert "- Build an open-source tool I love" in goals
    assert "(Why these goals matter" not in goals  # placeholder cleared

    assert "Focuses better after a short walk (2026-12-01)" in cfg.memory_path.read_text(encoding="utf-8")
    sched = mem.read_schedule()
    assert sched["date"] == "2026-12-01"
    assert [b["time"] for b in sched["blocks"]] == ["09:30", "15:00"]
    assert sched["blocks"][1]["duration_min"] == 60 and sched["blocks"][1]["notes"] == "API"
    assert "Decided to run Voice Hub locally." in reg.read_rolling_context()
    assert Pronouncer(cfg.pronunciations_path).user_table() == {"Kyiv": "Keev"}
    assert "old note" not in cfg.memory_review_path.read_text(encoding="utf-8")

    # Follow-up mutations: complete goal, update schedule status, replace memory, remove pronunciation
    apply_file_updates(
        [
            {"file": "goals", "action": "complete", "match": "API tests"},
            {"file": "schedule", "action": "complete", "match": "Deep work"},
            {"file": "memory", "action": "replace", "match": "short walk", "text": "Focuses best after a 10-minute walk"},
            {"file": "pronunciations", "action": "remove", "word": "Kyiv"},
        ],
        cfg, mem, reg, now=NOW,
    )
    assert "- [x] Finish API tests (2026-12-01)" in cfg.goals_path.read_text(encoding="utf-8")
    assert mem.read_schedule()["blocks"][1]["status"] == "done"
    mem_text = cfg.memory_path.read_text(encoding="utf-8")
    assert "10-minute walk" in mem_text and "short walk" not in mem_text
    assert Pronouncer(cfg.pronunciations_path).user_table() == {}


def test_local_hub_parses_full_schema_and_repairs_bad_json(tmp_path: Path) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    mem, reg = MemoryStore(cfg), ThreadRegistry(cfg)
    payload = json.dumps({
        "speak": "Got it, resting until seven.",
        "listen_mode": "extended_think",
        "session_timeout_sec": 210,
        "pause_tolerance_sec": 4.5,
        "checkin_phrase": "Still thinking?",
        "awake_confirmed": False,
        "quiet_until": "07:00",
        "screen_activity": "work",
        "volume": "+20%",
        "escalate_build": {"task": "Fix audio cutoff", "project": "ippoko"},
        "file_updates": [{"file": "context", "action": "add", "text": "User resting until 7"}],
    })
    brain = FakeChatBrain(["not json at all", payload])
    hub = LocalVoiceHub(cfg, mem, reg, brain)
    reply = hub.send("Give me until 7", now=NOW)
    assert len(brain.calls) == 2  # initial + 1 JSON repair pass
    assert reply.reply == "Got it, resting until seven."
    assert reply.listen_control.listen_mode == "extended_think"
    assert reply.listen_control.session_timeout_sec == 210
    assert abs(reply.listen_control.pause_tolerance_sec - 4.5) < 0.01
    assert reply.listen_control.checkin_phrase == "Still thinking?"
    assert reply.awake_confirmed is False
    assert reply.quiet_until == "07:00"
    assert reply.screen_activity == "work"
    assert reply.volume == "*1.2"
    assert reply.escalate_build is not None and reply.escalate_build.project == "ippoko"
    assert "User resting until 7" in reg.read_rolling_context()


def test_local_hub_rollover_compacts_into_context_and_unavailable_model_raises(tmp_path: Path) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.routing.hub_max_turns = 5
    mem, reg = MemoryStore(cfg), ThreadRegistry(cfg)
    turn_json = '{"speak":"Cool.","listen_mode":"conversation"}'
    # 5 turns fill the cap; turn 6 triggers 1 compaction call + 1 chat call
    brain = FakeChatBrain([turn_json] * 5 + ["Worked on unit tests and planned afternoon.", turn_json])
    hub = LocalVoiceHub(cfg, mem, reg, brain)
    for i in range(6):
        hub.send(f"Turn {i}", now=NOW)
    assert "Local hub summary: Worked on unit tests" in reg.read_rolling_context()
    assert reg.load_usage(NOW).hub_compactions == 1

    # When local model fails to load (returns None), raise clearly instead of leaking to cloud
    broken = LocalVoiceHub(cfg, mem, reg, FakeChatBrain([None]))
    with pytest.raises(RuntimeError, match="Local Voice Hub model is unavailable"):
        broken.send("hello", now=NOW)


def test_t3_client_uses_local_hub_by_default_and_preserves_t3_build_escalation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.projects = {"ippoko": str(tmp_path)}
    assert cfg.uses_local_hub is True
    mem, reg = MemoryStore(cfg), ThreadRegistry(cfg)
    brain = FakeChatBrain([
        '{"speak":"Hey! Ready to roll.","listen_mode":"conversation"}',
        '{"speak":"On it, spinning up a build!","listen_mode":"conversation","escalate_build":{"task":"Fix mic bug","project":"ippoko"}}',
        '{"speak":"Quick check-in!","listen_mode":"conversation","screen_activity":"work"}',
    ])
    client = T3CodeClient(cfg, mem, reg, local_brain=brain)
    t3_cli_calls: list[list[str]] = []

    def fake_t3_cli(cmd, stdin_text, *, wait=True):
        t3_cli_calls.append(cmd)
        return T3Reply(thread_id="thread:build-1", reply="Build launched", status="running")

    monkeypatch.setattr(client, "_run_t3_cli", fake_t3_cli)

    # 1. Normal Voice Hub chat: 0 T3 CLI calls, recorded as local usage
    decision = route_utterance("How are you doing?", cfg, reg, now=NOW)
    r1 = client.execute_route(decision)
    assert r1.reply == "Hey! Ready to roll." and r1.thought_level == "local"
    assert t3_cli_calls == []
    assert reg.load_usage().local_turns == 1 and reg.load_usage().low_turns == 0

    # 2. Local Voice Hub emits escalate_build -> spawns HIGH build thread in T3 Code!
    r2 = client.send_hub_message("Fix the mic bug in Ippoko", now=NOW)
    assert r2.launched_async is True
    assert len(t3_cli_calls) == 1 and "thread" in t3_cli_calls[0] and "start" in t3_cli_calls[0]
    assert reg.load_usage(NOW).high_turns == 1

    # 3. Proactive prompt (check-in / wake pester) -> runs on local hub, 0 T3 CLI calls
    r3 = client.send_proactive_prompt("Accountability check-in #1")
    assert r3.reply == "Quick check-in!" and r3.screen_activity == "work"
    assert len(t3_cli_calls) == 1  # unchanged!

    # 4. Resetting thread resets local hub conversation history too
    assert len(client._get_local_hub()._history) > 0
    client.reset_thread()
    assert client._get_local_hub()._history == []


def test_cloud_hub_code_still_works_when_explicitly_enabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.routing.hub_backend = "cloud"
    assert cfg.uses_local_hub is False
    mem, reg = MemoryStore(cfg), ThreadRegistry(cfg)
    brain = FakeChatBrain([])
    client = T3CodeClient(cfg, mem, reg, local_brain=brain)
    called: list[list[str]] = []

    def fake_t3_cli(cmd, stdin_text, *, wait=True):
        called.append(cmd)
        return T3Reply(thread_id="thread:cloud-hub", reply="Hello from cloud!", status="completed")

    monkeypatch.setattr(client, "_run_t3_cli", fake_t3_cli)
    decision = route_utterance("Hey there", cfg, reg, now=NOW)
    reply = client.execute_route(decision)
    assert reply.reply == "Hello from cloud!" and reply.thread_id == "thread:cloud-hub"
    assert len(called) == 1 and brain.calls == []
    assert reg.load_usage().low_turns == 1


def test_daemon_reports_local_hub_error_without_blaming_t3_code(daemon_env, monkeypatch: pytest.MonkeyPatch) -> None:
    d, cfg, *_ = daemon_env
    cfg.routing.hub_backend = "local"
    notes: list[tuple[str, str]] = []
    monkeypatch.setattr(daemon_mod, "send_macos_notification", lambda title, msg: notes.append((title, msg)))
    d.t3.execute_route.side_effect = RuntimeError("Local Voice Hub model is unavailable")
    say_turn(d, "How is my schedule looking?")
    spoken = d._speak_with_optional_barge_in.call_args[0][0]
    assert "local model" in spoken.lower() and "t3 code" not in spoken.lower()
    assert notes and "Local Model Error" in notes[0][0]


def test_config_example_defaults_to_local_voice_hub() -> None:
    example = Path(__file__).resolve().parents[1] / "config.example.toml"
    cfg = load_config(example)
    assert cfg.routing.hub_backend == "local" and cfg.uses_local_hub is True
    assert cfg.morning_pester.use_llm is True and cfg.checkin.use_llm is True
    assert focus_label(None, cfg) == "Voice Hub (LOCAL)"
    cfg.routing.hub_backend = "cloud"
    assert focus_label(None, cfg) == "Voice Hub (LOW)"


@pytest.mark.integration
def test_local_voice_hub_real_model(tmp_path: Path) -> None:
    """Real Qwen3-VL-4B-Instruct-4bit: structured JSON, personal file updates, quiet_until & escalate_build."""
    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.assistant.name, cfg.assistant.personality = "Mika", "blunt_friend"
    cfg.projects = {"ippoko": "~/code/ippoko"}
    brain = LocalBrain(cfg)
    if not brain.warmup():
        pytest.skip("local MLX model unavailable")
    mem, reg = MemoryStore(cfg), ThreadRegistry(cfg)
    hub = LocalVoiceHub(cfg, mem, reg, brain)

    r_chat = hub.send("Hey Mika, how's it going?", now=NOW)
    assert r_chat.reply and r_chat.listen_control.listen_mode in ("conversation", "extended_think", "confirm")
    assert r_chat.escalate_build is None

    r_files = hub.send("Add a goal for today to ship the release notes, and pronounce Kyiv as Keev.", now=NOW)
    assert r_files.reply
    assert "release notes" in cfg.goals_path.read_text(encoding="utf-8").lower()
    assert Pronouncer(cfg.pronunciations_path).user_table().get("Kyiv") == "Keev"

    r_build = hub.send("Can you fix the bug in Ippoko where the microphone cuts me off?", now=NOW)
    assert r_build.escalate_build is not None
    assert "ippoko" in (r_build.escalate_build.project or r_build.escalate_build.task).lower()


def _hub(tmp_path: Path, replies: list[str | None] | None = None) -> tuple[LocalVoiceHub, FakeChatBrain]:
    cfg = IppokoConfig(root_dir=tmp_path)
    brain = FakeChatBrain(replies or [])
    return LocalVoiceHub(cfg, MemoryStore(cfg), ThreadRegistry(cfg), brain), brain


def test_prewarm_loads_the_prompt_the_next_turn_sends_and_only_once(tmp_path: Path) -> None:
    hub, brain = _hub(tmp_path)
    assert hub.prewarm(now=NOW) is True
    assert hub.prewarm(now=NOW.replace(hour=15)) is False, "the clock is not part of the cached prompt"
    assert len(brain.calls) == 1
    assert (brain.calls[0]["max_tokens"], brain.calls[0]["slot"]) == (1, 0)
    assert hub._history == [] and hub._turn_count == 0

    hub.send("hey", now=NOW)
    assert brain.calls[1]["messages"][0] == brain.calls[0]["messages"][0]
    assert brain.calls[1]["cache_key"] == brain.calls[0]["cache_key"] and brain.calls[1]["slot"] == 0
    history = list(hub._history)

    for path in (hub.config.goals_path, hub.config.memory_path):
        path.write_text(path.read_text(encoding="utf-8") + "- something new\n", encoding="utf-8")
        assert hub.prewarm(now=NOW) is True and hub.prewarm(now=NOW) is False
    hub.invalidate_warm_cache()
    assert hub.prewarm(now=NOW) is True
    assert hub._history == history and hub._turn_count == 1


def test_a_turn_leaves_the_prompt_warm_but_a_failed_prewarm_does_not(tmp_path: Path) -> None:
    hub, brain = _hub(tmp_path)
    hub.send("hey", now=NOW)
    assert hub.prewarm(now=NOW) is False and len(brain.calls) == 1

    hub, brain = _hub(tmp_path, [None])
    assert hub.prewarm(now=NOW) is False, "the model was unavailable"
    assert hub.prewarm(now=NOW) is True

    hub.invalidate_warm_cache()
    hub.config.local_llm.enabled = False
    assert hub.prewarm(now=NOW) is False


def test_t3_client_prewarms_only_the_local_hub(tmp_path: Path) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    brain = FakeChatBrain([])
    client = T3CodeClient(cfg, MemoryStore(cfg), ThreadRegistry(cfg), local_brain=brain)
    client.invalidate_local_hub_cache()
    cfg.routing.hub_backend = "cloud"
    client.prewarm_local_hub(background=False)
    assert brain.calls == []
    cfg.routing.hub_backend = "local"
    client.prewarm_local_hub(background=False)
    client.prewarm_local_hub(background=False)
    assert len(brain.calls) == 1
    client.invalidate_local_hub_cache()
    client.prewarm_local_hub(background=True)
    assert wait_for(lambda: len(brain.calls) == 2)

    def broken(*_a, **_kw):
        raise OSError("llama-server is gone")

    brain.chat = broken
    client.invalidate_local_hub_cache()
    client.prewarm_local_hub(background=False)  # logged, never raised into the voice loop


def test_t3_client_prepares_for_orders_only_when_they_can_come(tmp_path: Path) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    client = T3CodeClient(cfg, MemoryStore(cfg), ThreadRegistry(cfg), local_brain=FakeChatBrain([]))
    release, prepare = threading.Event(), MagicMock(side_effect=lambda: release.wait(3))
    client._get_local_hub().mac.prepare = prepare
    cfg.computer_use.enabled = False
    client.prepare_mac_control()
    cfg.computer_use.enabled, cfg.routing.hub_backend = True, "cloud"
    client.prepare_mac_control()
    cfg.routing.hub_backend = "local"
    assert not prepare.called
    client.prepare_mac_control()  # returns while it still reads: the user is talking
    assert wait_for(lambda: prepare.call_count == 1)
    release.set()


def test_hub_turn_lets_the_local_hub_judge_builds_unless_a_thread_is_focused(daemon_env) -> None:
    d, cfg, *_ = daemon_env
    d.local_brain.classify_route.return_value = ("low", "")
    d.t3.execute_route.return_value = T3Reply("", "Sure.", "completed")
    cfg.routing.hub_backend = "local"
    d.registry.get_focus.return_value = None
    say_turn(d, "Fix the mic bug in Ippoko")
    d.local_brain.classify_route.assert_not_called()
    assert d.t3.execute_route.call_args[0][0].action == "hub_chat"
    d.t3.prewarm_local_hub.assert_called_once_with(background=True)

    d.registry.get_focus.return_value = TrackedThread("thread:1", "Build: mic", thought_level="high")
    say_turn(d, "Fix the mic bug in Ippoko")
    assert d.local_brain.classify_route.call_count == 1
    cfg.routing.hub_backend = "cloud"
    d.registry.get_focus.return_value = None
    say_turn(d, "Fix the mic bug in Ippoko")
    assert d.local_brain.classify_route.call_count == 2


def test_listening_starts_the_prewarm_before_the_user_speaks(daemon_env) -> None:
    d = daemon_env.d
    order: list[str] = []
    d.t3.prewarm_local_hub.side_effect = lambda **_kw: order.append("prewarm")
    d.t3.prepare_mac_control.side_effect = lambda: order.append("prepare")
    d._listen_with_semantic_gate = lambda **_kw: order.append("listen") or ("", "empty")
    d._run_conversational_turn(prefix_audio=NO_AUDIO, play_ack=True, triggered_by_wake=True)
    assert order == ["prewarm", "prepare", "listen"]


def test_live_context_drops_templates_and_old_noise_without_touching_the_files(tmp_path: Path) -> None:
    hub, brain = _hub(tmp_path)
    cfg, reg = hub.config, hub.registry
    goals = (
        "# My Goals\n\n> Edit this anytime by hand.\n\n\n## Why It Matters\n- (Why these goals matter.)\n> My own words\n"
        "- \n\n## Today's Top Priorities\n- [ ] Apply for jobs (2026-12-01)\n"
    )
    cfg.goals_path.write_text(goals, encoding="utf-8")
    for i in range(9):
        reg.append_context_note(f"note {i}", now=NOW)
    for tid, status, used in (
        ("mcp:old", "completed", "2026-12-01T08:00:00"), ("mcp:new", "completed", "2026-12-01T09:00:00"),
        ("mcp:run", "running", "2026-12-01T07:00:00"), ("mcp:wait", "waiting", "2026-12-01T06:00:00"),
    ):
        reg.register_thread(TrackedThread(tid, f"Build {tid[4:]}", role="build", status=status, last_used_at=used))
    hub.send("hey", now=NOW)
    system = brain.calls[0]["messages"][0]["content"]
    assert "Apply for jobs" in system and "> My own words" in system
    assert "Edit this anytime" not in system and "Why these goals matter" not in system and "\n\n\n" not in system
    assert "note 3" in system and "note 2" not in system
    assert "mcp:run" in system and "mcp:wait" in system
    assert "Build new" in system and "mcp:new" not in system and "Build old" not in system
    assert cfg.goals_path.read_text(encoding="utf-8") == goals


def test_after_work_hours_every_hub_turn_marks_off_hours_without_work_priming(tmp_path: Path) -> None:
    hub, brain = _hub(tmp_path)
    hub.config.nudges.work_start, hub.config.nudges.work_end = "09:00", "20:00"
    hub.config.goals_path.write_text("# Today's Top Priorities\n- Apply to 10 jobs\n", encoding="utf-8")

    def turn_sent(now: datetime) -> str:
        hub.send("Continue the scenario.", now=now)
        return brain.calls[-1]["messages"][-1]["content"]

    assert "Off hours" not in turn_sent(datetime(2026, 12, 3, 14, 0))
    for evening in (datetime(2026, 12, 3, 20, 0), datetime(2026, 12, 3, 22, 30), datetime(2026, 12, 4, 1, 0)):
        sent = turn_sent(evening)
        assert "Off hours" in sent
        assert "ADHD accountability buddy" not in sent and "[Pacing:" not in sent

    from ippoko.t3_client import build_hub_persona

    local_rules = build_local_hub_system_prompt(hub.config).splitlines()[1:6]
    cloud_rules = build_hub_persona(hub.config).splitlines()[1:6]
    assert local_rules == cloud_rules, "local and cloud hubs share the same core behavior rules"


def test_the_hub_sees_its_own_volume_actions_in_the_history(tmp_path: Path) -> None:
    hub, brain = _hub(tmp_path, ['{"speak":"Louder.","listen_mode":"conversation","volume":"up"}'])
    hub.send("be louder and tell me a joke", now=NOW)
    hub.send("another one", now=NOW)
    hub.send("and another", now=NOW)
    said = [json.loads(m["content"]) for m in brain.calls[-1]["messages"] if m["role"] == "assistant"]
    assert [s.get("volume") for s in said] == ["up", None]


CHECKIN_REPLY_NOTE = '[Daemon note: The user is answering your accountability check-in #2 ("What are you on?"). Keep it short.]'


def _paced(brain: FakeChatBrain) -> list[bool]:
    return ["[Pacing:" in call["messages"][-1]["content"] for call in brain.calls]


def test_a_nudge_is_followed_by_three_replies_without_one(tmp_path: Path) -> None:
    hub, brain = _hub(tmp_path)
    hub.send("[PROACTIVE EVENT — SPEAK ALOUD TO USER]\nAccountability check-in #1", now=NOW)
    for i in range(5):
        hub.send(f"Turn {i + 1}", now=NOW)
    assert _paced(brain) == [False, True, True, True, False, True]
    assert len({call["messages"][0]["content"] for call in brain.calls}) == 1, "the cached system prompt never changes"
    assert all("[Pacing:" not in m["content"] for call in brain.calls for m in call["messages"][:-1])


def test_answering_a_checkin_is_not_held_and_restarts_the_cooldown(tmp_path: Path) -> None:
    hub, brain = _hub(tmp_path)
    hub.send("hey", now=NOW)
    hub.send("still on the résumé", extra_context=CHECKIN_REPLY_NOTE, now=NOW)
    for i in range(4):
        hub.send(f"Turn {i}", now=NOW)
    assert _paced(brain) == [True, False, True, True, True, False]


@pytest.mark.parametrize("fresh_start", ["reset", "force_new_thread", "next_day"])
def test_a_new_conversation_restarts_the_cooldown(tmp_path: Path, fresh_start: str) -> None:
    hub, brain = _hub(tmp_path)
    for i in range(2):
        hub.send(f"Turn {i}", now=NOW)
    if fresh_start == "reset":
        hub.reset()
    later = NOW.replace(day=2) if fresh_start == "next_day" else NOW
    hub.send("hi again", force_new_thread=fresh_start == "force_new_thread", now=later)
    for i in range(3):
        hub.send(f"Turn {i}", now=later)
    assert _paced(brain) == [True, True, True, True, True, False]


def test_context_header_mentions_wake_pesters_only_until_the_user_is_up(tmp_path: Path) -> None:
    mem = MemoryStore(IppokoConfig(root_dir=tmp_path))
    assert "Wake pesters" not in mem.build_context_header(NOW), "nothing to mention before the first one"
    with mem.edit_state() as st:
        st.wake_pester_date, st.wake_pester_count = "2026-11-30", 3
    assert "Wake pesters" not in mem.build_context_header(NOW), "yesterday's pester count does not carry over"
    with mem.edit_state() as st:
        st.wake_pester_date, st.wake_pester_count = NOW.date().isoformat(), 3
    header = mem.build_context_header(NOW)
    assert "Awake confirmed today: no" in header and "Wake pesters today: 3" in header
    mem.confirm_awake(NOW)
    header = mem.build_context_header(NOW)
    assert "Awake confirmed today: yes" in header and "Wake pesters" not in header


@pytest.mark.parametrize(
    ("raw", "said"),
    [  # shapes real models produced
        ('{volume:"down", "speak":"Okay.\n\nQuieter now.","listen_mode":"conversation"}[TOOL_CALLS]\n</s>\n[TOOL_CALLS]', "Okay.\n\nQuieter now."),
        ('{"speak": "Here you go.” }', "Here you go."),
        ('{"speak": "Want more?” }  \n{"listen_mode": "conversation"}', "Want more?"),
        ('{"speak": "Hi..." *soft tone* "...again?",\n"listen_mode": "confirm"\n}\n\n*leans in*', 'Hi..." *soft tone* "...again?'),
        ('{"speak": "For example..." \n"listen_mode": "conversation"}', "For example..."),
        ('{"speak": "For example... \n"listen_mode": "conversation"}', "For example..."),
        ('{"speak": "For example..., "listen_mode": conversation}', "For example..."),
        ('{"speak": "For example..."\nlisten_mode: "conversation"}', "For example..."),
        ('{"speak": "For example...\\", \\"listen_mode\\": \\"conversation\\"", "volume": "up"}', "For example..."),
        ('{"speak": "Cut off at the token lim', "Cut off at the token lim"),
        ('Just plain words. {"listen_mode": "conversation"}', "Just plain words."),
        ('{"speak": "Sure. {\\"listen_mode\\": \\"standby\\"}", "listen_mode": "conversation"}', "Sure."),
        ('Plain words.</s>[INST] next', "Plain words."),
        ('{"listen_mode": "conversation"}', "Sorry, I lost my train of thought. Say that again?"),
        ("Just plain words.", "Just plain words."),
    ],
)
def test_broken_json_is_never_spoken(tmp_path: Path, raw: str, said: str) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    brain = MagicMock()
    brain.chat.side_effect = lambda _messages, **kw: raw if kw.get("slot") == HUB_SLOT else "still not json"
    brain.plan_actions.return_value, brain.classify_context_need.return_value = "{}", (False, False)
    hub = LocalVoiceHub(cfg, MemoryStore(cfg), ThreadRegistry(cfg), brain)
    assert hub.send("hello").reply == said


def test_speakable_keeps_ordinary_text() -> None:
    for text in ("Volume: up a bit!", 'She said "speak up", so I did.', 'Set "volume": up. Done.', "Use {braces} freely."):
        assert speakable(text) == text


@pytest.mark.parametrize(
    ("answer", "needs"),
    [("screen", (True, False)), ("day", (False, True)), ("both", (True, True)), ("none", (False, False)), ("garbled", (False, False))],
)
def test_the_model_says_whether_a_turn_needs_the_screen_or_the_day(answer: str, needs: tuple[bool, bool]) -> None:
    from ippoko.local_llm import CONTEXT_NEED_PROMPT

    brain = FakeLocalModel(answer)
    assert brain.classify_context_need("Can you look at my screen?") == needs
    assert brain.prompts == [(CONTEXT_NEED_PROMPT, "Can you look at my screen?")]


def _last_prompt(brain: FakeChatBrain) -> str:
    return brain.calls[-1]["messages"][-1]["content"]


def test_asking_to_check_the_screen_takes_screenshots_and_gives_the_reply_what_they_show(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ippoko import local_hub
    from ippoko.screens import Screenshot

    hub, brain = _hub(tmp_path)
    asked, sizes = [], []
    brain.classify_context_need = lambda text, **_: (True, False)

    def describe_screen(path: Path, *, question: str = "") -> str:
        asked.append(question)
        return {"1.jpg": "A Figma mockup of a pricing page titled 'Go Pro'"}.get(path.name, "")

    def capture_screens(out_dir: Path, now: datetime, *, max_px: int) -> list[Screenshot]:
        sizes.append(max_px)
        return [Screenshot(out_dir / "1.jpg", "external monitor, their main work screen")]

    brain.describe_screen = describe_screen
    monkeypatch.setattr(local_hub, "capture_screens", capture_screens)
    hub.send("Check my screen and tell me what you think about it.", now=NOW)
    assert "external monitor, their main work screen: A Figma mockup of a pricing page titled 'Go Pro'" in _last_prompt(brain)
    assert asked == ["Check my screen and tell me what you think about it."]
    assert sizes[0] >= 1600 > hub.config.nudges.screenshot_max_px


def test_a_follow_up_question_is_judged_with_the_assistants_last_line(tmp_path: Path) -> None:
    from ippoko.local_llm import CONTEXT_NEED_PROMPT

    model = FakeLocalModel("screen")
    assert model.classify_context_need("Where on the calendar does it say that?", last_assistant_line="Your calendar says 'Invalid Credentials'.") == (True, False)
    assert model.prompts == [(CONTEXT_NEED_PROMPT, "Assistant: Your calendar says 'Invalid Credentials'.\nUser: Where on the calendar does it say that?")]

    hub, brain = _hub(tmp_path, ['{"speak":"Your calendar says Invalid Credentials.","listen_mode":"conversation"}'])
    judged: list[tuple[str, str]] = []
    brain.classify_context_need = lambda text, *, last_assistant_line="": judged.append((text, last_assistant_line)) or (False, False)
    hub.send("what's on my calendar?", now=NOW)
    hub.send("Where on the calendar does it say that?", now=NOW)
    assert judged == [("what's on my calendar?", ""), ("Where on the calendar does it say that?", "Your calendar says Invalid Credentials.")]


def test_the_chat_prompt_has_no_example_tasks_a_small_model_could_take_as_real(tmp_path: Path) -> None:
    prompt = build_local_hub_system_prompt(IppokoConfig(root_dir=tmp_path))
    for leak in ("Call Ana", "Nguyen", "fix the Ippoko menu", "Fix menu"):
        assert leak not in prompt
    assert "Never claim you clicked, typed" in prompt


def test_asking_to_check_the_screen_without_a_screenshot_says_it_cannot_see(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ippoko import local_hub

    hub, brain = _hub(tmp_path)
    brain.classify_context_need = lambda text, **_: (True, False)
    brain.describe_screen = lambda path, **_: "anything"
    monkeypatch.setattr(local_hub, "capture_screens", lambda out_dir, now, **_: [])
    hub.send("look at my screen", now=NOW)
    assert "no screenshot could be read" in _last_prompt(brain)


def test_ordinary_turns_take_no_screenshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from ippoko import local_hub

    hub, brain = _hub(tmp_path)
    brain.classify_context_need = lambda text, **_: (False, False)
    monkeypatch.setattr(local_hub, "capture_screens", lambda *a, **k: pytest.fail("took a screenshot"))
    hub.send("what should I cook tonight?", now=NOW)


@pytest.mark.parametrize(
    "raw",
    [
        '{"speak":"Since you insist...","listen_mode":"conversation"}\nThe two of us step out of the shadows and take your hands.',
        '{"speak":"Since you insist...","listen_mode":"conversation","scenario":"The two of us step out of the shadows and take your hands."}',
    ],
)
def test_a_story_written_outside_speak_is_still_spoken(tmp_path: Path, raw: str) -> None:
    hub, _ = _hub(tmp_path, [raw])
    reply = hub.send("tell me a long story", now=NOW).reply
    assert reply.startswith("Since you insist...") and "take your hands." in reply


_SAID = "Got it. Job search documentation or portfolio building, solid work."
_REPLY = json.dumps({"speak": _SAID, "listen_mode": "standby"})
_SETTINGS = json.dumps({"listen_mode": "standby", "session_timeout_sec": 150, "checkin_phrase": "Another push?"}, indent=2)


@pytest.mark.parametrize(
    "raw",
    [
        f"{_REPLY}\n```json\n{_SETTINGS}\n```",
        f"```json\n{_REPLY}\n```\n\n```JSON\n{_SETTINGS}\n```",
        f"```json\n{_REPLY}\n```\n\n```json\n{{\"speak\": \"Okay, stepping back now.\", \"listen_mode\": \"standby\"}}\n```",
        f"{_REPLY}\n``` json\n{_SETTINGS}\n```",
        f"{_REPLY}\n```json-ld\n{_SETTINGS}\n```",
        f"{_REPLY}\n\njson\n{_SETTINGS}",
        f'{_REPLY}\n```json\n[{{"file": "goals", "action": "add", "text": "Call Ana about the lease"}}]\n```',
    ],
)
def test_json_after_the_reply_is_not_spoken(tmp_path: Path, raw: str) -> None:
    hub, _ = _hub(tmp_path, [raw])
    assert hub.send("I'm taking screenshots", now=NOW).reply == _SAID


@pytest.mark.parametrize("fenced", ["```Once upon a time a dragon slept in the hills.```", "```markdown\nOnce upon a time a dragon slept in the hills.\n```"])
def test_a_story_in_a_fence_after_the_reply_is_spoken_whole(tmp_path: Path, fenced: str) -> None:
    hub, _ = _hub(tmp_path, [f"{_REPLY}\n{fenced}"])
    assert hub.send("tell me a story", now=NOW).reply == f"{_SAID}\n\nOnce upon a time a dragon slept in the hills."


def test_a_restart_keeps_the_conversation_and_its_rules(tmp_path: Path) -> None:
    hub, _ = _hub(tmp_path, ['{"speak":"Two of me, coming right up.","listen_mode":"conversation"}'])
    hub.send("tell me the scenario with two of you", now=NOW)

    restarted = LocalVoiceHub(hub.config, MemoryStore(hub.config), ThreadRegistry(hub.config), brain := FakeChatBrain([]))
    restarted.send("give me that scenario again", now=NOW)
    told = json.dumps(brain.calls[-1]["messages"])
    assert "tell me the scenario with two of you" in told and "Two of me, coming right up." in told
    assert restarted._turn_count == 2

    next_day = LocalVoiceHub(hub.config, MemoryStore(hub.config), ThreadRegistry(hub.config), brain := FakeChatBrain([]))
    next_day.send("morning", now=NOW.replace(day=2))
    assert "two of you" not in json.dumps(brain.calls[-1]["messages"]), "a new day still starts a new conversation"


def test_starting_a_new_conversation_is_remembered_across_a_restart(tmp_path: Path) -> None:
    hub, _ = _hub(tmp_path)
    hub.send("remember the lizard", now=NOW)
    hub.reset()
    restarted = LocalVoiceHub(hub.config, MemoryStore(hub.config), ThreadRegistry(hub.config), brain := FakeChatBrain([]))
    restarted.send("hi", now=NOW)
    assert "lizard" not in json.dumps(brain.calls[-1]["messages"])


def test_long_turns_stay_verbatim_next_turn_and_compact_once_older(tmp_path: Path) -> None:
    long_user = "Here is all the background for my story request. " * 20
    long_story = "A long sentence about the sea and the lighthouse at the end. " * 25
    compacted_calls: list[tuple[str, str]] = []

    class CompactingBrain(FakeChatBrain):
        def compact_turn(self, role: str, text: str) -> str:
            compacted_calls.append((role, text))
            return f"compact-{role}: kept all points"

    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    brain = CompactingBrain([json.dumps({"speak": long_story, "listen_mode": "conversation"})])
    hub = LocalVoiceHub(cfg, MemoryStore(cfg), ThreadRegistry(cfg), brain)

    reply = hub.send(long_user, now=NOW).reply
    assert reply == long_story.strip()

    # Turn 2: immediate follow-up sees the full prior user prompt and full story verbatim (no 400/600 char truncation)
    hub.send("what happened at the lighthouse?", now=NOW)
    turn2_msgs = brain.calls[-1]["messages"]
    assert long_user.strip() in turn2_msgs[-3]["content"]
    assert json.loads(turn2_msgs[-2]["content"])["speak"] == long_story.strip()

    # Once Turn 1 ages past the latest pair, background compaction summarizes the longest entry first (at most one per turn)
    assert wait_for(lambda: len(compacted_calls) == 1)
    assert wait_for(lambda: "compact-assistant: kept all points" in hub.config.hub_session_path.read_text(encoding="utf-8"))

    hub.send("and after that?", now=NOW)
    turn3_msgs = brain.calls[-1]["messages"]
    assert json.loads(turn3_msgs[2]["content"])["speak"] == "compact-assistant: kept all points"

    # Next turn compacts the remaining long user message from Turn 1
    assert wait_for(lambda: len(compacted_calls) == 2)
    assert wait_for(lambda: "compact-user: kept all points" in hub.config.hub_session_path.read_text(encoding="utf-8"))
    hub.send("one more thing", now=NOW)
    turn4_msgs = brain.calls[-1]["messages"]
    assert "compact-user: kept all points" in turn4_msgs[1]["content"]


def test_history_drops_oldest_pairs_to_stay_within_context_budget(tmp_path: Path) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    cfg.local_llm.llama_ctx_size = 8192
    cfg.local_llm.reply_max_tokens = 1024
    # No compact_turn on FakeChatBrain -> full long replies stay in history until budget drops oldest pairs
    replies = [json.dumps({"speak": f"Story {i} " + ("word " * 700), "listen_mode": "conversation"}) for i in range(4)]
    brain = FakeChatBrain(replies)
    hub = LocalVoiceHub(cfg, MemoryStore(cfg), ThreadRegistry(cfg), brain)

    for i in range(4):
        hub.send(f"Tell me story {i}", now=NOW)
    hub.send("final question", now=NOW)
    sent_history = brain.calls[-1]["messages"][1:-1]
    assert len(sent_history) % 2 == 0 and len(sent_history) < 8, "oldest pairs were dropped to fit the context budget"
    assert "Story 3" in sent_history[-1]["content"], "most recent turn is kept"
    assert all("Story 0" not in m["content"] for m in sent_history), "oldest turn was dropped first"


def test_goals_check_runs_after_same_turn_goal_add_and_survives_failed_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ippoko import local_hub
    from ippoko.cancel import TurnCancelled
    from ippoko.local_hub import GOAL_ADD_JUDGE_PROMPT

    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    empty_today = "# My Goals\n\n## Today's Top Priorities\n-\n\n## This Week\n- Ship it (2026-12-01)\n\n## Why It Matters\n- Freedom\n"
    cfg.goals_path.write_text(empty_today, encoding="utf-8")
    mem, reg = MemoryStore(cfg), ThreadRegistry(cfg)
    reviewed_goals: list[str] = []
    real_review = local_hub.goals_review_note
    monkeypatch.setattr(local_hub, "goals_review_note", lambda md, now: reviewed_goals.append(md) or real_review(md, now))

    class ScriptedBrain(FakeChatBrain):
        def __init__(self) -> None:
            super().__init__([])
            self.fail_next = False
            self.plan_json = "{}"

        def chat(self, messages, **kw):  # type: ignore[override]
            if self.fail_next:
                self.fail_next = False
                raise TurnCancelled()
            return super().chat(messages, **kw)

        def plan_actions(self, _system: str, _user: str) -> str:
            return self.plan_json

        def classify_setting(self, system: str, _text: str, **_kw: object) -> str:
            return "goal" if system is GOAL_ADD_JUDGE_PROMPT else "save"

    brain = ScriptedBrain()
    hub = LocalVoiceHub(cfg, mem, reg, brain)
    work_now = datetime(2026, 12, 1, 10, 0)  # Tuesday during work hours
    for _ in range(3):
        hub.send("hi", now=work_now)  # pass the initial 3-turn pacing cooldown

    brain.fail_next = True
    with pytest.raises(TurnCancelled):
        hub.send("what next?", now=work_now)
    assert mem.load_state().goals_review_date != work_now.date().isoformat(), "cancelled turn must not use up today's check"

    brain.plan_json = '{"file_updates":[{"file":"goals","action":"add","section":"today","text":"Apply to Sony"}]}'
    hub.send("add a goal to apply to Sony", now=work_now)
    assert mem.load_state().goals_review_date == work_now.date().isoformat()
    assert "Apply to Sony" in reviewed_goals[-1], "today's goal added on this turn is already in goals.md when reviewed"


@pytest.mark.parametrize(
    "bad_session",
    [
        {"date": "2026-12-01", "turn_count": 1, "history": [{"role": "user", "content": "only one"}]},
        {"date": "2026-12-01", "turn_count": 1, "history": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "not json"}]},
        {"date": "2026-12-01", "turn_count": "oops", "history": []},
    ],
)
def test_malformed_hub_session_is_ignored_cleanly(tmp_path: Path, bad_session: dict) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    cfg.hub_session_path.write_text(json.dumps(bad_session), encoding="utf-8")
    brain = FakeChatBrain([])
    brain.plan_actions = lambda _s, _u: "{}"  # type: ignore[attr-defined]
    hub = LocalVoiceHub(cfg, MemoryStore(cfg), ThreadRegistry(cfg), brain)
    assert hub.send("hello", now=NOW).reply == "Okay."
    assert len(brain.calls[-1]["messages"]) == 2, "corrupt prior history was discarded"


DESCRIPTION = "A red fox on a green hill at sunset, flat vector art, 1024 square."


class PlanningBrain(FakeChatBrain):
    """A chat model plus a tools model that answers every turn with `plan`."""

    def __init__(self, replies: list[str | None], plan: str = "{}", judge: str = "send") -> None:
        super().__init__(replies)
        self.plan, self.judge, self.planner_prompts = plan, judge, []

    def plan_actions(self, _system: str, user: str) -> str:
        self.planner_prompts.append(user)
        return self.plan

    def classify_setting(self, _system: str, _text: str, **_kw: object) -> str:
        return self.judge


def _client_with_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, brain: FakeChatBrain, *, cloud: bool = False):
    cfg = IppokoConfig(root_dir=tmp_path)
    if cloud:
        cfg.routing.hub_backend = "cloud"
    mem, reg = MemoryStore(cfg), ThreadRegistry(cfg)
    reg.register_thread(TrackedThread("thread:img-7", "Build: Create Image From Description", role="build",
                                      project_name="image-marks-eval", thought_level="high", status="completed"))
    client = T3CodeClient(cfg, mem, reg, local_brain=brain)
    sent: list[tuple[list[str], str]] = []
    monkeypatch.setattr(client, "_run_t3_cli", lambda cmd, stdin, *, wait=True: sent.append((cmd, stdin)) or
                        T3Reply("thread:img-7", "", "running"))
    return client, reg, sent


def test_the_tools_model_picks_the_thread_and_the_voice_model_writes_what_it_gets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reply = json.dumps({"speak": "Sent it over!", "listen_mode": "conversation", "thread_message": f"Make this image: {DESCRIPTION}"})
    brain = PlanningBrain([reply], plan='{"send_to_thread":"Build: Create Image From Description"}')
    client, reg, sent = _client_with_worker(tmp_path, monkeypatch, brain)

    r = client.send_hub_message("send that to the build thread, not to me", now=NOW)

    assert '"Build: Create Image From Description" (image-marks-eval, completed)' in brain.planner_prompts[-1]
    assert 'build thread "Build: Create Image From Description"' in _last_prompt(brain)
    assert len(sent) == 1
    cmd, stdin = sent[0]
    assert cmd[1:3] == ["thread", "send"] and "thread:img-7" in cmd
    assert DESCRIPTION in stdin
    assert r.reply == "Sent it over!" and r.launched_async is True
    assert reg.get_thread("thread:img-7").status == "running", "the watcher reports back when the worker answers"


@pytest.mark.parametrize(
    ("plan", "judge"),
    [("{}", "send"), ('{"send_to_thread":"Build: Create Image From Description"}', "chat")],
    ids=["the tools model picks no thread", "the judge says it's chat"],
)
def test_nothing_is_sent_unless_both_models_agree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plan: str, judge: str
) -> None:
    reply = '{"speak":"Got it! Sending to the build thread.","listen_mode":"conversation","thread_message":"hi"}'
    client, _, sent = _client_with_worker(tmp_path, monkeypatch, PlanningBrain([reply], plan=plan, judge=judge))
    client.send_hub_message("how is the image coming along?", now=NOW)
    assert sent == [], "the voice model alone can't send"
    assert "build thread" not in _last_prompt(client._get_local_hub().brain), "the voice model isn't told to write one"


def test_the_cloud_hub_can_message_a_worker_by_title(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from ippoko.t3_client import ThreadMessage

    client, _, sent = _client_with_worker(tmp_path, monkeypatch, FakeChatBrain([]), cloud=True)
    hub_reply = T3Reply("thread:hub", "Sent!", "completed", send_to_thread=ThreadMessage("image description", DESCRIPTION))
    monkeypatch.setattr(client, "_start_new_hub_thread", lambda *_a, **_k: hub_reply)
    assert client.send_hub_message("send the description to the image build", now=NOW).reply == "Sent!"
    assert len(sent) == 1 and "thread:img-7" in sent[0][0] and DESCRIPTION in sent[0][1]


def test_a_mid_conversation_rollover_keeps_the_latest_exchange(tmp_path: Path) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.routing.hub_max_turns = 5
    turns = [json.dumps({"speak": f"Reply {i}", "listen_mode": "conversation"}) for i in range(5)]
    brain = PlanningBrain([*turns, "Summary.", '{"speak":"Sending.","listen_mode":"conversation"}'])
    hub = LocalVoiceHub(cfg, MemoryStore(cfg), ThreadRegistry(cfg), brain)
    for i in range(5):
        hub.send(f"Turn {i}", now=NOW)
    hub.send("send that to the build thread", now=NOW)

    assert "Local hub summary: Summary." in hub.registry.read_rolling_context()
    seen = [m["content"] for m in brain.calls[-1]["messages"][1:-1]]
    assert seen == ["User (spoken): Turn 4", '{"speak":"Reply 4","listen_mode":"conversation"}']
    assert "Reply 4" in brain.planner_prompts[-1]

"""The always-loaded utility model, tools that run before the reply is written, and the app's personality messages."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from huggingface_hub import constants as hf_constants

import ippoko.daemon as daemon_mod
import ippoko.local_hub as hub_mod
from helpers import make_host, say_turn, wait_for
from ippoko.config import IppokoConfig, load_config
from ippoko.local_hub import GOAL_ADD_JUDGE_PROMPT, SAVE_JUDGE_PROMPT, LocalVoiceHub
from ippoko.local_llm import CLASSIFIER_SLOT, HUB_SLOT, LocalBrain
from ippoko.memory import MemoryStore
from ippoko.models import UTILITY_MODEL, find_local_model
from ippoko.registry import ThreadRegistry
from ippoko.t3_client import EscalateBuild, T3CodeClient

pytestmark = pytest.mark.xdist_group("mlx_vlm")  # one worker pays for this slow import, not each

NOW = datetime(2026, 12, 1, 14, 15)
LLAMA8 = "mlx-community/Llama-3.1-8B-Instruct-4bit"
QWEN14 = "mlx-community/Qwen3-14B-4bit"


# --- LocalBrain -----------------------------------------------------------------------------------


@pytest.fixture()
def brains(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SimpleNamespace:
    """A real LocalBrain over fake weights: `loads` lists repos loaded, `ran` which repo's weights answered each request."""
    import mlx_vlm

    env = SimpleNamespace(cfg=IppokoConfig(root_dir=tmp_path), loads=[], ran=[], broken=set())
    env.brain = LocalBrain(env.cfg)

    def load(repo: str, **_kw) -> tuple[str, object, MagicMock]:
        if repo in env.broken:
            raise RuntimeError("out of memory")
        env.loads.append(repo)
        return repo, object(), MagicMock(apply_chat_template=MagicMock(return_value="<prompt>"))

    def generate(model: str, *_a, **_kw) -> SimpleNamespace:
        env.ran.append(model)
        return SimpleNamespace(text="SEND")

    monkeypatch.setattr(env.brain, "_load_mlx", load)
    monkeypatch.setattr(mlx_vlm, "generate", generate)
    return env


def _answered_by(env: SimpleNamespace, ask) -> str:  # noqa: ANN001
    env.ran.clear()
    ask()
    assert len(env.ran) == 1
    return env.ran[0]


def test_utility_model_does_the_tools_and_the_chosen_model_only_talks(brains, tmp_path: Path) -> None:
    brains.cfg.local_llm.model = LLAMA8  # text-only
    brain = brains.brain
    assert brain.warmup() is True and brains.loads == [UTILITY_MODEL, LLAMA8]
    msgs = [{"role": "user", "content": "hi"}]
    for ask in (
        lambda: brain.evaluate_turn("What's on my schedule today?", assistant_name="Mika", in_session=True),
        lambda: brain.classify_setting("Reply with one word.", "hello"),
        lambda: brain.read_screen(tmp_path / "shot.png"),
        lambda: brain.plan_actions("plan", "User: louder"),
        lambda: brain.chat(msgs, slot=CLASSIFIER_SLOT),
    ):
        assert _answered_by(brains, ask) == UTILITY_MODEL
    for slot in (HUB_SLOT, None):
        assert _answered_by(brains, lambda slot=slot: brain.chat(msgs, slot=slot)) == LLAMA8


def test_switching_the_chat_model_never_reloads_the_utility_model(brains) -> None:
    brain = brains.brain
    assert brains.cfg.local_llm.model == UTILITY_MODEL
    assert brain.warmup() is True and brains.loads == [UTILITY_MODEL], "one copy of the weights when both are the 4B"
    msgs = [{"role": "user", "content": "hi"}]
    assert _answered_by(brains, lambda: brain.chat(msgs, slot=HUB_SLOT)) == UTILITY_MODEL
    for model in (LLAMA8, QWEN14):
        brains.cfg.local_llm.model = model
        assert brain.reload() is True
        assert _answered_by(brains, lambda: brain.chat(msgs, slot=HUB_SLOT)) == model
    brains.cfg.local_llm.model = UTILITY_MODEL
    assert brain.reload() is True
    assert brains.loads == [UTILITY_MODEL, LLAMA8, QWEN14]
    brain.close()
    assert brain.warmup() is True and brains.loads[3:] == [UTILITY_MODEL], "close frees both"


def test_utility_model_talks_when_the_chosen_model_cannot_load(brains) -> None:
    brains.cfg.local_llm.model, brains.broken = LLAMA8, {LLAMA8}
    assert brains.brain.warmup() is True
    assert _answered_by(brains, lambda: brains.brain.chat([{"role": "user", "content": "hi"}], slot=HUB_SLOT)) == UTILITY_MODEL
    assert brains.brain.reload() is False, "a switch to a model that cannot load is still reported as failed"
    assert brains.brain.warmup() is True and brains.loads == [UTILITY_MODEL]


def test_reading_ahead_goes_in_slices_and_stops_between_them(brains, monkeypatch: pytest.MonkeyPatch) -> None:
    prompt, read = "rule " * 500, []
    monkeypatch.setattr(brains.brain, "chat", lambda messages, *, tools=None, **_kw: read.append((messages[0]["content"], tools)))
    brains.brain.warm(prompt, cache_key="k", stop=lambda: False)
    assert read == [], "it never loads the model by itself"
    assert brains.brain.warmup() is True
    brains.brain._util_tokenizer.encode.return_value = [1, 2, 3]
    brains.brain.warm(prompt, cache_key="k", stop=lambda: False, tools=[{"type": "function"}])
    assert [prompt[: len(part)] for part, _ in read] == [part for part, _ in read] and len(read) > 1
    assert read[-1] == (prompt, [{"type": "function"}])
    read.clear()
    brains.brain.warm(prompt, cache_key="k", stop=lambda: len(read) == 1)
    assert len(read) == 1


# --- Execute-first tools --------------------------------------------------------------------------


class PlanningBrain:
    """Scripted plans, judges that agree unless told otherwise, and a chat model that records what it was told."""

    def __init__(self, *plans: dict | str, reply: dict | None = None, agree: bool = True, asked_for_goal: bool = True) -> None:
        self.plans, self.agree, self.asked_for_goal = list(plans), agree, asked_for_goal
        self.planned_for: list[str] = []
        self.reply = {"speak": "There you go.", "listen_mode": "conversation", **(reply or {})}
        self.events: list[str] = []
        self.told: list[str] = []

    def plan_actions(self, _system: str, user: str) -> str:
        self.planned_for.append(user)
        plan = self.plans.pop(0)
        return plan if isinstance(plan, str) else json.dumps(plan)

    def classify_setting(self, system: str, _text: str, **_kw: object) -> str:
        if system == GOAL_ADD_JUDGE_PROMPT:
            return "goal" if self.asked_for_goal else "news"
        return "save" if system == SAVE_JUDGE_PROMPT and self.agree else "none"

    def classify_route(self, *_a: object, **_kw: object) -> tuple[str, str]:
        return ("high", "ippoko") if self.agree else ("low", "")

    def judge_awake(self, _text: str) -> bool | None:
        return True if self.agree else None

    def chat(self, messages: list[dict], **_kw: object) -> str:
        self.events.append("chat")
        self.told.append(messages[-1]["content"])
        return json.dumps(self.reply)


@pytest.fixture()
def volume(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """The Mac's volume control, faked for the hub's tools and for the daemon's own path."""
    adjust = MagicMock(return_value=(19, 38))
    monkeypatch.setattr(hub_mod, "adjust_macos_volume", adjust)
    monkeypatch.setattr(daemon_mod, "adjust_macos_volume", adjust)
    return adjust


def _hub(tmp_path: Path, brain: PlanningBrain) -> LocalVoiceHub:
    cfg = IppokoConfig(root_dir=tmp_path)
    return LocalVoiceHub(cfg, MemoryStore(cfg), ThreadRegistry(cfg), brain)


def test_volume_changes_before_the_reply_is_written_and_only_once(daemon_env, volume: MagicMock) -> None:
    d, cfg, memory, *_ = daemon_env
    cfg.routing.hub_backend = "local"
    brain = PlanningBrain({"volume": "*2"})
    volume.side_effect = lambda spec: brain.events.append(f"volume {spec}") or (19, 38)
    with memory.edit_state() as st:
        st.wake_saved_volume, st.wake_set_volume = 19, 60
    registry = ThreadRegistry(cfg)
    d.registry, d.t3 = registry, T3CodeClient(cfg, memory, registry, local_brain=brain)
    d.t3.prewarm_local_hub = MagicMock()
    say_turn(d, "tell me a joke and make yourself twice as loud")
    assert brain.events == ["volume *2", "chat"]
    assert "Mac system volume is now 38% (was 19%)" in brain.told[0]
    assert d._speak_with_optional_barge_in.call_args[0][0] == "There you go."
    assert memory.load_state().wake_saved_volume is None, "the wake alarm must not put the old volume back"


def test_a_failed_volume_change_is_reported_to_the_chat_model(tmp_path: Path, volume: MagicMock) -> None:
    volume.return_value = None
    brain = PlanningBrain({"volume": "up"})
    reply = _hub(tmp_path, brain).send("louder", now=NOW)
    assert "volume control was unavailable" in brain.told[0] and reply.volume_applied is True


def test_files_are_saved_first_and_a_build_is_passed_on(tmp_path: Path) -> None:
    brain = PlanningBrain({
        "file_updates": [{"file": "goals", "action": "add", "text": "Call Ana"}],
        "escalate_build": {"task": "Fix the menu", "project": "ipoko"}, "awake_confirmed": True,
    })
    hub = _hub(tmp_path, brain)
    reply = hub.send("add a goal to call Ana and fix the menu, I'm up", now=NOW)
    assert "Call Ana" in hub.config.goals_path.read_text(encoding="utf-8")
    assert "- Saved: goals.md: added 'Call Ana'" in brain.told[0]
    assert "- Starting background build in ippoko: Fix the menu." in brain.told[0]
    assert "has only just started" in brain.told[0], "or the chat model says the bug is already fixed"
    assert reply.escalate_build == EscalateBuild("Fix the menu", "ippoko") and reply.awake_confirmed is True


def test_an_empty_plan_means_no_action_even_if_the_chat_model_invents_one(tmp_path: Path, volume: MagicMock) -> None:
    invented = {"volume": "max", "awake_confirmed": True, "escalate_build": {"task": "x"}, "quiet_until": "15:00",
                "file_updates": [{"file": "goals", "action": "add", "text": "Invented"}]}
    brain = PlanningBrain({}, reply=invented)
    hub = _hub(tmp_path, brain)
    reply = hub.send("what do you think about lizards?", now=NOW)
    assert "What already happened" not in brain.told[0]
    assert (reply.volume, reply.awake_confirmed, reply.escalate_build) == ("", None, None) and reply.quiet_until == "15:00"
    assert "Invented" not in hub.config.goals_path.read_text(encoding="utf-8")
    volume.assert_not_called()


def test_planned_builds_saves_and_wakeups_need_the_judges_to_agree(tmp_path: Path) -> None:
    brain = PlanningBrain({
        "file_updates": [{"file": "memory", "action": "add", "text": "User is annoyed"}],
        "escalate_build": {"task": "refactor checkout"}, "awake_confirmed": True,
    }, agree=False)
    hub = _hub(tmp_path, brain)
    reply = hub.send("good morning, I'm refactoring checkout and you're annoying", now=NOW)
    assert reply.escalate_build is None and reply.awake_confirmed is None
    assert "annoyed" not in hub.config.memory_path.read_text(encoding="utf-8") and "What already happened" not in brain.told[0]


def test_without_a_usable_plan_the_chat_models_own_actions_count(tmp_path: Path, volume: MagicMock) -> None:
    reply = _hub(tmp_path, PlanningBrain('{"volume": "u', reply={"volume": "up"})).send("louder", now=NOW)
    assert reply.volume == "up" and reply.volume_applied is False, "the daemon still has to apply it"
    volume.assert_not_called()


# --- App messages ---------------------------------------------------------------------------------


def test_app_sets_the_personality_live_and_it_survives_a_restart(daemon_env) -> None:
    d, cfg, *_ = daemon_env
    host = make_host(cfg, d)
    persona = 'Call me "Cap".\nUse C:\\pirate talk.'
    host._on_message({"type": "set_personality", "personality": "cozy_pal"})
    host._on_message({"type": "set_personality", "personality": "no_such_one"})
    assert d.t3.reset_thread.call_count == 1 and d.t3.invalidate_local_hub_cache.call_count == 1
    host._on_message({"type": "set_custom_persona", "text": f"  {persona}  "})
    assert d.t3.reset_thread.call_count == 2
    meta = host._meta()
    assert (meta["personality"], meta["custom_persona"]) == ("cozy_pal", persona)
    saved = load_config(cfg.config_file).assistant
    assert (saved.personality, saved.custom_persona) == ("cozy_pal", persona), "quotes and newlines keep config.toml valid"
    host._on_message({"type": "set_custom_persona", "text": "x" * 900})
    assert len(cfg.assistant.custom_persona) == 600


def test_the_utility_model_is_marked_and_cannot_be_deleted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hub = tmp_path / "hub"
    weights = hub / f"models--{UTILITY_MODEL.replace('/', '--')}" / "blobs" / "w"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"w")
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(hub))
    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.local_llm.model = LLAMA8
    assert find_local_model(LLAMA8) is not None
    host = make_host(cfg, MagicMock())
    host._on_message({"type": "delete_local_model", "id": UTILITY_MODEL})
    assert wait_for(lambda: host.bridge.send.called) and weights.exists()
    assert [m["id"] for m in host.bridge.send.call_args[0][0]["local_models"] if m["is_utility"]] == [UTILITY_MODEL]


# --- Goals ----------------------------------------------------------------------------------------


def _goals(tmp_path: Path, today: str, week: str = "- Ship the updater (2026-11-30)", why: str = "- Freedom") -> IppokoConfig:
    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    cfg.goals_path.write_text(
        f"# My Goals\n\n## Long-Term / North Star\n- Great job in SF\n\n## Why It Matters\n{why}\n\n"
        f"## This Week\n{week}\n\n## Today's Top Priorities\n{today}\n",
        encoding="utf-8",
    )
    return cfg


def test_news_about_what_they_did_never_becomes_a_new_goal(tmp_path: Path) -> None:
    cfg = _goals(tmp_path, "- [ ] Keep improving Ippoko (2026-12-01)")
    brain = PlanningBrain(
        {"file_updates": [{"file": "goals", "action": "add", "text": "Grab coffee"}]}, asked_for_goal=False
    )
    LocalVoiceHub(cfg, MemoryStore(cfg), ThreadRegistry(cfg), brain).send("I'm gonna grab some coffee", now=NOW)
    assert "Grab coffee" not in cfg.goals_path.read_text(encoding="utf-8")


def test_saying_they_did_a_goal_checks_it_off_because_the_planner_sees_the_open_goals(tmp_path: Path) -> None:
    cfg = _goals(tmp_path, "- [ ] Apply to Sony (2026-12-01)")
    brain = PlanningBrain({"file_updates": [{"file": "goals", "action": "complete", "match": "Apply to Sony"}]})
    LocalVoiceHub(cfg, MemoryStore(cfg), ThreadRegistry(cfg), brain).send("I already applied to Sony", now=NOW)
    assert "[Open goals: Apply to Sony]" in brain.planned_for[0]
    assert "- [x] Apply to Sony" in cfg.goals_path.read_text(encoding="utf-8")


def test_a_new_day_archives_goals_checked_off_earlier(tmp_path: Path) -> None:
    cfg = _goals(tmp_path, "- [x] Apply to Sony (2026-11-30)\n- [ ] Keep improving Ippoko (2026-11-30)")
    LocalVoiceHub(cfg, MemoryStore(cfg), ThreadRegistry(cfg), PlanningBrain({})).send("hey", now=NOW)
    goals = cfg.goals_path.read_text(encoding="utf-8")
    assert "Apply to Sony" not in goals and "Keep improving Ippoko" in goals
    assert "- [x] Apply to Sony (2026-11-30)" in cfg.goals_done_path.read_text(encoding="utf-8")


def test_the_first_work_hours_turn_asks_about_leftover_goals_and_only_once_a_day(tmp_path: Path) -> None:
    cfg = _goals(tmp_path, "- [ ] Job apps (2026-11-30)\n- [ ] Fix the orb (2026-11-30)")
    brain = PlanningBrain(*[{}] * 8)
    hub = LocalVoiceHub(cfg, MemoryStore(cfg), ThreadRegistry(cfg), brain)
    for said in ("morning", "coffee first", "ok", "what's up", "cool", "thanks", "ok", "and now?"):
        hub.send(said, now=NOW)
    asked = [i for i, told in enumerate(brain.told) if "Goals check" in told]
    assert asked == [3], "after the new conversation's cooldown, and once a day"
    assert "Left on their list from earlier days: Job apps (11-30); Fix the orb (11-30)" in brain.told[3]
    assert "Nothing is set for today" in brain.told[3]
    assert "Pacing" in brain.told[4], "the goals check is a nudge, so the cooldown starts again"


def test_the_goals_check_asks_for_this_week_and_why_until_they_are_filled(tmp_path: Path) -> None:
    from ippoko.nudges import goals_review_note

    today = NOW.date().isoformat()
    note = goals_review_note(_goals(tmp_path, f"- [ ] Fix the orb ({today})", week="-", why="-").goals_path.read_text(), NOW)
    assert "This Week is empty or from last week" in note and "Why It Matters is empty" in note
    assert "Left on their list" not in note and "Nothing is set for today" not in note
    filled = _goals(tmp_path, f"- [ ] Fix the orb ({today})", week=f"- Ship the updater ({today})").goals_path.read_text()
    assert goals_review_note(filled, NOW) == ""


def test_no_goals_check_after_work_hours(tmp_path: Path) -> None:
    cfg = _goals(tmp_path, "- [ ] Job apps (2026-11-30)")
    brain = PlanningBrain({})
    LocalVoiceHub(cfg, MemoryStore(cfg), ThreadRegistry(cfg), brain).send("hey", now=NOW.replace(hour=23))
    assert "Goals check" not in brain.told[0]

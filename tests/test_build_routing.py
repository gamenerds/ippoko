"""
Build routing: the local model alone decides when speech launches a HIGH build thread.

Incident 2026-11-30 10:46: "...I am resuming building a website and looking at different design implementations"
(a check-in answer) spawned a build thread because a keyword regex matched "building". Keywords must never spawn
a build; only the local model's judgment (or an explicit "use high reasoning" prefix) can.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from helpers import FakeLocalModel
from ippoko.config import IppokoConfig
from ippoko.local_llm import BUILD_INTENT_PROMPT, LocalBrain, parse_build_intent
from ippoko.memory import MemoryStore
from ippoko.registry import ThreadRegistry
from ippoko.router import route_utterance
from ippoko.t3_client import _escalate_build_from_output

NOW = datetime(2026, 11, 30, 10, 46)
INCIDENT = (
    "Thanks for checking in. I am comparing layouts and resuming building a website "
    "and looking at different design implementations"
)
CHECKIN = "Hey, it's ten forty-five. How's the portfolio site coming along?"
BUILD_OFFER = "Sounds like the mic is cutting you off mid-sentence. Want me to spin up a build to fix that?"


@pytest.fixture
def env(tmp_path: Path):
    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.assistant.name = "Mika"
    cfg.projects = {"ippoko": str(tmp_path / "ippoko"), "web app": str(tmp_path / "web-app")}
    return cfg, MemoryStore(cfg), ThreadRegistry(cfg)


def _route(env, text: str, brain=None, last: str = ""):
    cfg, mem, reg = env
    return route_utterance(text, cfg, mem, reg, now=NOW, local_brain=brain, last_assistant_line=last)


@pytest.mark.parametrize(
    "said, last",
    [
        (INCIDENT, CHECKIN),
        ("I'm building my website right now", ""),
        ("I'm building my website right now", CHECKIN),
        ("why did you start that thread? I never asked you to build anything", ""),
        ("still debugging the login page, almost done", CHECKIN),
        ("yeah I'm implementing the new design and refactoring the code", CHECKIN),
        ("working on the ippoko daemon, I'll deploy it later", CHECKIN),
    ],
)
def test_talk_about_own_work_check_ins_and_complaints_never_spawn_builds(env, said: str, last: str) -> None:
    brain = FakeLocalModel("chat", config=env[0])  # the model judges these as chat
    d = _route(env, said, brain, last)
    assert d.action == "hub_chat" and d.tier == "low", d
    # The local model was the judge (it was asked), not a keyword list
    assert len(brain.prompts) == 1 and brain.prompts[0][0] == BUILD_INTENT_PROMPT
    assert brain.prompts[0][1].endswith(f"User: {said}")


@pytest.mark.parametrize(
    "said",
    [
        INCIDENT,
        "I'm building my website right now",
        "fix the bug in Ippoko where the mic cuts me off",
        "In web app, fix the hero spacing",
        "build me an app",
    ],
)
def test_keywords_alone_never_spawn_a_build(env, said: str) -> None:
    # No local model at all (e.g. it failed to load): nothing is a build, the hub decides and can escalate
    assert _route(env, said).action == "hub_chat"
    # Local model present but unavailable / disabled: same
    env[0].local_llm.use_for_routing_fallback = False
    assert _route(env, said, FakeLocalModel("build", config=env[0])).action == "hub_chat"


def test_model_judges_requests_without_any_coding_keyword(env) -> None:
    said = "the alarm is way too loud, sort that out please"
    d = _route(env, said, FakeLocalModel("chat", {said: "build|ippoko"}, config=env[0]))
    assert d.action == "spawn_build" and d.tier == "high" and d.cleaned_message == said
    assert d.project is not None and d.project.name == "ippoko"


def test_yes_after_a_build_offer_spawns_with_offer_as_context(env) -> None:
    brain = FakeLocalModel("chat", {"yes": "build|ippoko"}, config=env[0])
    d = _route(env, "yes", brain, BUILD_OFFER)
    assert d.action == "spawn_build" and BUILD_OFFER in d.extra_context
    # The classifier saw the assistant's offer, which is what makes this "yes" a build
    user_prompt = brain.prompts[0][1]
    assert f"Assistant: {BUILD_OFFER}" in user_prompt and "Assistant's name: Mika" in user_prompt


def test_force_prefixes_still_override_the_model(env) -> None:
    brain = FakeLocalModel("chat", config=env[0])
    d = _route(env, "use high reasoning, explain the router", brain)
    assert d.action == "spawn_build" and d.cleaned_message == "explain the router"
    brain_build = FakeLocalModel("build", config=env[0])
    assert _route(env, "quick question, how do I build a website?", brain_build).action == "hub_chat"
    assert brain.prompts == [] and brain_build.prompts == []  # explicit prefixes skip the model


def test_hub_escalate_build_path_still_parses() -> None:
    eb = _escalate_build_from_output({"speak": "On it.", "escalate_build": {"task": "Fix X", "project": "ippoko"}})
    assert eb is not None and eb.task == "Fix X" and eb.project == "ippoko"


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("build|ippoko", ("high", "ippoko")),
        ("Build | web app.", ("high", "web app")),
        ("build", ("high", "")),
        ("build|none", ("high", "")),
        ('"build"', ("high", "")),
        ("chat", ("low", "")),
        ("", ("low", "")),
        ("building", ("low", "")),
        ("I think build", ("low", "")),
    ],
)
def test_parse_build_intent(raw: str, expected: tuple[str, str]) -> None:
    assert parse_build_intent(raw) == expected


@pytest.mark.integration
def test_build_intent_real_local_model(tmp_path: Path) -> None:
    """The real Qwen3-4B judge on the incident and its neighbours (skipped where the model can't load)."""
    brain = LocalBrain(IppokoConfig(root_dir=tmp_path))
    if not brain.warmup():
        pytest.skip("local MLX model unavailable")
    for said, last, tier in (
        (INCIDENT, CHECKIN, "low"),
        ("I'm building my website right now", "", "low"),
        ("why did you start that thread? I never asked you to build anything", "", "low"),
        ("still debugging the login page, almost done", CHECKIN, "low"),
        ("yep, I'm on it, styling the navbar and wiring up the contact form", CHECKIN, "low"),
        ("yes", "Did you drink some water yet?", "low"),
        ("fix the bug in Ippoko where the mic cuts me off mid-sentence", "", "high"),
        ("yes", BUILD_OFFER, "high"),
        ("can you add dark mode to the demo app menu screen", "", "high"),
    ):
        assert brain.classify_route(said, ["ippoko", "web app", "demo app"], last_assistant_line=last)[0] == tier, said

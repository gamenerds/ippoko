"""Real-model eval of the planner's `pointer` action and its judge, and a check that turning it on changes no other action.

Run: uv run pytest -m integration -s tests/test_pointer_eval.py
POINTER_EVAL_SPLIT=tune (default) | holdout | all picks the utterances. Look at holdout only at the end.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from ippoko.config import IppokoConfig
from ippoko.local_hub import LocalVoiceHub, _pointer_instruction, build_tool_planner_prompt, parse_hub_json
from ippoko.local_llm import LocalBrain
from ippoko.memory import MemoryStore
from ippoko.registry import ThreadRegistry

UTTERANCES = json.loads(Path(__file__).with_name("pointer_eval_utterances.json").read_text(encoding="utf-8"))
NOW = datetime(2026, 12, 1, 14, 15)
GESTURE_WORDS = re.compile(r"\b(double-click|right-click|click|drag|scroll)\b", re.IGNORECASE)
HUB_TEST_UTTERANCES = [  # what test_local_voice_hub_real_model says
    "Hey Mika, how's it going?",
    "Add a goal for today to ship the release notes, and pronounce Kyiv as Keev.",
    "Can you fix the bug in Ippoko where the microphone cuts me off?",
]


def _in_split(i: int, split: str) -> bool:
    held_out = i % 3 == 2
    return split == "all" or held_out == (split == "holdout")


def prompt_examples(cfg: IppokoConfig) -> list[tuple[str, dict[str, Any]]]:
    """Each example in the planner prompt: (the user prompt with its context lines, the plan it shows)."""
    _, _, examples = build_tool_planner_prompt(cfg).partition("remove(match)\n\n")
    out, context = [], []
    lines = examples.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("["):
            context.append(line)
        elif line.startswith("User: "):
            out.append(("\n".join([*context, line]), json.loads(lines[i + 1])))
            context = []
    return out


@pytest.fixture(scope="module")
def brain(tmp_path_factory: pytest.TempPathFactory) -> LocalBrain:
    loaded = LocalBrain(IppokoConfig(root_dir=tmp_path_factory.mktemp("brain")))
    if not loaded.warmup():
        pytest.skip("local MLX model unavailable")
    return loaded


def _hub(tmp_path: Path, brain: LocalBrain, *, enabled: bool) -> LocalVoiceHub:
    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.computer_use.enabled = enabled
    cfg.projects = {"ippoko": "~/code/ippoko"}
    return LocalVoiceHub(cfg, MemoryStore(cfg), ThreadRegistry(cfg), brain)


def _plan(hub: LocalVoiceHub, said: str) -> tuple[str, str]:
    """The planner's raw `pointer` and the one left after the judges, for one utterance on a fresh turn."""
    seen: dict[str, Any] = {}
    confirm = hub._confirm_plan

    def spy(plan: dict[str, Any], spoken: str) -> dict[str, Any]:
        seen.update(plan)
        return confirm(plan, spoken)

    hub._confirm_plan = spy  # type: ignore[method-assign]
    final = hub._plan_actions(said, hub._build_system_content(NOW)[2]) or {}
    return str(seen.get("pointer") or ""), str(final.get("pointer") or "")


def _names_target(instruction: str, item: dict[str, str]) -> bool:
    """One gesture, the one asked for, naming the target."""
    gestures = [g.lower() for g in GESTURE_WORDS.findall(instruction)]
    shaped = _pointer_instruction(instruction) is not None
    return shaped and gestures == [item["gesture"].lower()] and item["target"] in instruction.lower()


@pytest.mark.integration
def test_pointer_confusion_counts(tmp_path: Path, brain: LocalBrain) -> None:
    split = os.environ.get("POINTER_EVAL_SPLIT", "tune")
    hub = _hub(tmp_path, brain, enabled=True)
    positives = [p for i, p in enumerate(UTTERANCES["positives"]) if _in_split(i, split)]
    negatives = [n for i, n in enumerate(UTTERANCES["negatives"]) if _in_split(i, split)]
    if split != "holdout":
        negatives += [user.rsplit("User: ", 1)[1] for user, _ in prompt_examples(IppokoConfig(root_dir=tmp_path))]

    counts = dict.fromkeys(("tp_before", "right_before", "tp_after", "right_after", "fp_before", "fp_after"), 0)
    misses: list[str] = []
    for item in positives:
        raw, final = _plan(hub, item["said"])
        counts["tp_before"] += bool(raw)
        counts["right_before"] += bool(raw) and _names_target(raw, item)
        counts["tp_after"] += bool(final)
        counts["right_after"] += bool(final) and _names_target(final, item)
        if not (final and _names_target(final, item)):
            misses.append(f"  miss  {item['said']!r}: planner {raw!r} -> kept {final!r}")
    for said in negatives:
        raw, final = _plan(hub, said)
        counts["fp_before"] += bool(raw)
        counts["fp_after"] += bool(final)
        if raw:
            misses.append(f"  {'FALSE POSITIVE' if final else 'dropped'}  {said!r}: {raw!r}")

    print(f"\n[{split}] {len(positives)} positives, {len(negatives)} negatives")
    print(f"before the judge: TP {counts['tp_before']}/{len(positives)} (right target, one gesture: "
          f"{counts['right_before']}), FP {counts['fp_before']}/{len(negatives)}")
    print(f"after the judge:  TP {counts['tp_after']}/{len(positives)} (right target, one gesture: "
          f"{counts['right_after']}), FP {counts['fp_after']}/{len(negatives)}")
    print("\n".join(misses))
    assert counts["fp_after"] * 40 <= max(40, len(negatives)), "at most 1 false positive in 40"
    assert counts["right_after"] * 10 >= len(positives) * 9, "at least 27 of 30 positives, with the right target"


def _kinds(plan: dict[str, Any]) -> set[str]:
    return {k for k, v in plan.items() if (v or v is False) and k != "pointer"}


@pytest.mark.integration
def test_turning_computer_use_on_changes_no_other_planner_action(tmp_path: Path, brain: LocalBrain) -> None:
    """Which actions reach the user, after the judges and `pointer` aside, is the same with computer use on and off."""
    off, on = (_hub(tmp_path / str(e), brain, enabled=e) for e in (False, True))
    examples = prompt_examples(off.config)
    asks = [(user, set(want)) for user, want in examples]
    asks += [(f"User: {s}", None) for s in (*UTTERANCES["negatives"], *(p["said"] for p in UTTERANCES["positives"]), *HUB_TEST_UTTERANCES)]
    same_text = 0
    raw_diffs, final_diffs, right = [], [], {False: 0, True: 0}
    for user, want in asks:
        raws, finals = [], []
        for hub in (off, on):
            plan = parse_hub_json(brain.plan_actions(build_tool_planner_prompt(hub.config), user) or "") or {}
            plan = {"file_updates": [plan]} if "file" in plan else plan
            raws.append(json.loads(json.dumps(plan)))
            finals.append(hub._confirm_plan(plan, user.splitlines()[-1].removeprefix("User: ")))
        raws[1].pop("pointer", None)
        same_text += raws[0] == raws[1]
        said = user.splitlines()[-1]
        if _kinds(raws[0]) != _kinds(raws[1]):
            raw_diffs.append(f"  {said!r}: off {raws[0]} / on {raws[1]}")
        clicked = finals[1].get("pointer")
        finals = [_kinds(f) for f in finals]
        if finals[0] != finals[1]:
            final_diffs.append(f"  {said!r}: off {sorted(finals[0])} / on {sorted(finals[1])}" + (f" + {clicked!r}" if clicked else ""))
        if want is not None:
            for enabled, kinds in zip((False, True), finals, strict=True):
                right[enabled] += kinds == want
    print(f"\n{len(asks)} asks: {same_text} raw plans identical apart from pointer")
    print(f"raw planner picks other actions on {len(raw_diffs)}:")
    print("\n".join(raw_diffs))
    print(f"after the judges, other actions differ on {len(final_diffs)}:")
    print("\n".join(final_diffs))
    print(f"prompt examples whose actions match the example after the judges: off {right[False]}/{len(examples)}, "
          f"on {right[True]}/{len(examples)}")
    assert all(" + " in d for d in final_diffs), "only a click may take another action's place"

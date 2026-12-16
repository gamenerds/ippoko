"""Daytime accountability nudges: decisions, escalation, token use, reply handling, daemon wiring."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import ippoko.daemon as daemon_mod
import ippoko.scheduler as scheduler_mod
import ippoko.screens as screens_mod
from helpers import DAY, GOALS, at, make_daemon, make_scheduler, nudge_ctx, say_turn
from ippoko.config import IppokoConfig
from ippoko.daemon import DaemonState
from ippoko.memory import MemoryStore
from ippoko.nudges import (
    NUDGE_REPLY_PROMPT,
    NudgeReply,
    big_picture,
    classify_nudge_reply,
    compose_local_nudge,
    current_and_next_block,
    is_work_time,
    reset_nudges_if_new_day,
    should_nudge,
    unchecked_priorities,
)
from ippoko.scheduler import _first_goal_line
from ippoko.screens import Screenshot
from ippoko.t3_client import ListenControl, T3Reply


def _should(cfg: IppokoConfig, memory: MemoryStore, now: datetime):
    st = memory.load_state()
    reset_nudges_if_new_day(st, now)
    return should_nudge(cfg, st, now)


def _last_prompt(t3: MagicMock) -> str:
    return t3.send_proactive_prompt.call_args[0][0]


def test_work_hours_quiet_hours_and_days() -> None:
    cfg = IppokoConfig()
    cfg.nudges.quiet_hours = ["12:30-13:15"]
    assert not is_work_time(cfg, at(8, 59))
    assert is_work_time(cfg, at(9, 0))
    assert not is_work_time(cfg, at(12, 45)), "quiet hours"
    assert is_work_time(cfg, at(13, 15))
    assert not is_work_time(cfg, at(20, 0))
    cfg.nudges.days = "tue,wed"
    assert not is_work_time(cfg, at(10)), "Monday not in days"


def test_should_nudge_gating(checkin_env) -> None:
    cfg, memory, *_ = checkin_env
    assert _should(cfg, memory, at(10)).fire

    # Not up yet: the morning pester owns the morning
    cfg.morning_pester.enabled = True
    with memory.edit_state() as st:
        st.awake_confirmed_date = None
    assert not _should(cfg, memory, at(10)).fire
    # ...but talking to the assistant after the wake window opened counts as up
    memory.mark_user_interaction(at(9, 30))
    assert _should(cfg, memory, at(10)).fire

    # Just talked: quiet for 10 minutes
    memory.mark_user_interaction(at(9, 55))
    d = _should(cfg, memory, at(10))
    assert not d.fire and d.due_at == at(10, 5)
    assert _should(cfg, memory, at(10, 5)).fire

    # Global (morning) snooze and nudge snooze are both respected
    with memory.edit_state() as st:
        st.snoozed_until = at(10, 30).isoformat()
    assert not _should(cfg, memory, at(10, 10)).fire
    with memory.edit_state() as st:
        st.snoozed_until, st.nudge_date, st.nudge_snoozed_until = None, DAY.date().isoformat(), at(10, 30).isoformat()
    assert not _should(cfg, memory, at(10, 10)).fire
    assert _should(cfg, memory, at(10, 31)).fire

    cfg.checkin.enabled = False  # "turn off check-ins" turns these off too
    assert not _should(cfg, memory, at(11)).fire


def test_interval_escalation_and_token_use(checkin_env, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, memory, t3, sched, spoken, hub, _ = checkin_env
    sched.tick(at(8, 30))  # not due: no LLM call at all
    assert t3.send_proactive_prompt.call_count == 0 and not spoken

    sched.tick(at(10))
    assert spoken == [("LLM nudge 1", True, "chime")]
    prompt = _last_prompt(t3)
    assert "check-in #1" in prompt and "résumé" in prompt and "Reply to recruiter" not in prompt
    assert "No screenshots this time" in prompt and "Don't assume they're slacking" in prompt
    assert "Frontmost app: Google Chrome" in prompt
    sched.tick(at(10, 20))
    assert len(spoken) == 1, "interval not reached"

    # From here on the screens are captured; they keep showing non-work -> the non-work tone escalates
    monkeypatch.setattr(screens_mod, "capture_screens", lambda *a, **k: [Screenshot(Path("/s/1.jpg"), "display 1")])
    hub.activity = "non_work"
    tones = []
    for t in [at(10, 35), at(11, 10), at(11, 45), at(12, 20)]:
        sched.handle_user_reply("uh, just looking at stuff", now=t - timedelta(minutes=30))
        sched.tick(t)
        tones.append(_last_prompt(t3).split("Tone: ")[1].split(" ")[0].strip(",:"))
    # 10:00 had no verdict, so the streak grows from 10:35; it reaches escalate_after (2) by 11:45
    assert tones == ["light", "light", "firmer", "firmer"]
    assert t3.send_proactive_prompt.call_count == 5

    # Screens showing work reset it straight back
    hub.activity = "work"
    for reply_at, tick_at in ((at(12, 30), at(12, 55)), (at(13, 0), at(13, 30))):
        sched.handle_user_reply("hm", now=reply_at)
        sched.tick(tick_at)
    assert "Tone: light" in _last_prompt(t3)
    assert memory.load_state().nudge_no_progress_streak == 0 and memory.load_state().last_checkin_activity == "work"

    # Ticking a box in goals.md still counts as progress
    hub.activity = "non_work"
    for t in (at(14, 5), at(14, 40)):
        sched.handle_user_reply("hm", now=t - timedelta(minutes=5))
        sched.tick(t)
    assert memory.load_state().nudge_no_progress_streak == 2
    cfg.goals_path.write_text(GOALS.replace("- [ ] Keep improving", "- [x] Keep improving"), encoding="utf-8")
    sched.handle_user_reply("hm", now=at(15, 10))
    sched.tick(at(15, 15))
    assert "Tone: light" in _last_prompt(t3)


def test_unanswered_nudges_go_local_then_back_off(checkin_env) -> None:
    _, _, t3, sched, spoken, *_ = checkin_env
    for t in (at(10), at(10, 35), at(11, 10)):
        sched.tick(t)
    # 1st: LLM, 2nd: LLM (1 unanswered), 3rd: 2 unanswered -> 0-token local line
    assert t3.send_proactive_prompt.call_count == 2 and len(spoken) == 3
    assert spoken[2][0].startswith(("Quick check-in", "Hey,", "Checking in", "Check-in number", "It's"))
    sched.tick(at(11, 45))  # 3 unanswered
    sched.tick(at(12, 20))  # 4 unanswered -> interval doubles to 70 min
    assert len(spoken) == 5
    sched.tick(at(13, 0))
    assert len(spoken) == 5, "backed off"
    sched.tick(at(13, 30))
    assert len(spoken) == 6 and t3.send_proactive_prompt.call_count == 2


def test_skips_while_engaged_and_falls_back_when_hub_down(checkin_env) -> None:
    _, _, t3, sched, spoken, hub, _ = checkin_env
    hub.engaged = True
    sched.tick(at(10))
    assert not spoken
    hub.engaged = False
    t3.send_proactive_prompt.side_effect = RuntimeError("quota")
    sched.tick(at(10))
    assert len(spoken) == 1 and "résumé" not in spoken[0][0] and "Ippoko" in spoken[0][0]


def test_schedule_block_start_nudges_for_that_block(checkin_env) -> None:
    cfg, memory, t3, sched, spoken, *_ = checkin_env
    blocks = [
        {"time": "14:00", "title": "Résumé deep work", "duration_min": 60, "status": "pending", "notes": "experience section"},
        {"time": "16:00", "title": "Gym", "status": "pending"},
    ]
    cfg.schedule_path.write_text(json.dumps({"date": DAY.date().isoformat(), "blocks": blocks}), encoding="utf-8")
    sched.tick(at(13, 50))  # periodic nudge first
    assert len(spoken) == 1
    sched.tick(at(14, 2))  # block start beats the interval
    assert len(spoken) == 2
    assert "'Résumé deep work' (14:00) starts now" in _last_prompt(t3) and "experience section" in _last_prompt(t3)
    sched.tick(at(14, 5))
    assert len(spoken) == 2, "each block announced once"
    cur, nxt = current_and_next_block(memory.read_schedule(), at(14, 30))
    assert cur["title"] == "Résumé deep work" and nxt["title"] == "Gym"


class NudgeAnswers:
    """The local model's answer to each check-in reply, by what was said; `asked` lists the questions it got."""

    def __init__(self, **answers: str) -> None:
        self.answers, self.asked = answers, []

    def classify_setting(self, system: str, text: str, **_kw: object) -> str:
        self.asked.append(system)
        return self.answers.get(text, "none")


def _scheduler_hearing(checkin_env, brain: NudgeAnswers):  # noqa: ANN001, ANN202
    """`checkin_env`'s scheduler, with `brain` reading replies (and only replies)."""
    cfg, memory, t3, *_ = checkin_env
    cfg.memory_tidy.use_local_llm = False
    return make_scheduler(cfg, memory, t3, [], local_brain=brain)


@pytest.mark.parametrize(
    ("answer", "minutes"),
    [("not_now=0", 20), ("not_now=60", 60), ("not_now=45", 45), ("not_now=1", 5), ("not_now=999", 240), ("not now = 30", 30)],
)
def test_not_now_replies_say_how_long(answer: str, minutes: int) -> None:
    assert classify_nudge_reply("later", brain=NudgeAnswers(later=answer)).not_now_minutes == minutes


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("progress", NudgeReply(progress=True)),
        ("stuck", NudgeReply(stuck=True)),
        ("none", NudgeReply()),
        ("something else entirely", NudgeReply()),
    ],
)
def test_reply_classification_is_the_models(answer: str, expected: NudgeReply) -> None:
    brain = NudgeAnswers(said=answer)
    assert classify_nudge_reply("said", brain=brain) == expected
    assert brain.asked == [NUDGE_REPLY_PROMPT]


def test_without_a_model_no_reply_is_read_into() -> None:
    for said in ("not now, give me an hour", "I finished it", "I haven't started"):
        assert classify_nudge_reply(said) == NudgeReply()


def test_handle_user_reply(checkin_env) -> None:
    memory = checkin_env.memory
    brain = NudgeAnswers(**{
        "not now": "not_now=0",
        "I'm working on the résumé, leave me alone": "progress",
        "I don't know where to start with the résumé honestly, it's a lot": "stuck",
    })
    sched = _scheduler_hearing(checkin_env, brain)
    assert sched.handle_user_reply("hello", now=at(9)) is None, "nothing pending"

    sched.tick(at(10))
    out = sched.handle_user_reply("not now", now=at(10, 1))
    assert out.local_reply == "Okay, backing off. I'll check back around 10:21 AM."
    assert memory.load_state().nudge_snoozed_until == at(10, 21).isoformat(timespec="seconds")
    assert sched.handle_user_reply("not now", now=at(10, 2)) is None, "already answered"

    sched.tick(at(10, 40))
    out = sched.handle_user_reply("I'm working on the résumé, leave me alone", now=at(10, 41))
    assert out.reply.progress and not out.local_reply
    assert memory.load_state().nudge_no_progress_streak == 0

    sched.tick(at(11, 20))
    out = sched.handle_user_reply("I don't know where to start with the résumé honestly, it's a lot", now=at(11, 21))
    assert out.reply.stuck and not out.local_reply and "check-in #3" in out.context_note and "LLM nudge 3" in out.context_note

    sched.tick(at(12))
    asked = len(brain.asked)
    assert sched.handle_user_reply("hey what's the weather", now=at(12, 30)) is None, "outside reply window"
    assert len(brain.asked) == asked, "a reply outside the window is not sent to the model"
    assert memory.load_state().nudge_unanswered_streak == 0
    assert sched.back_off_nudges(now=at(13)) == at(13, 20)


def test_daemon_not_now_is_local_and_other_replies_get_context(checkin_env, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, memory, *_ = checkin_env
    sched = _scheduler_hearing(checkin_env, NudgeAnswers(**{"not now": "not_now=0", "I guess the résumé but I keep putting it off": "stuck"}))
    cfg.conversation.mode = "always_on"
    monkeypatch.setattr(daemon_mod, "play_sound", MagicMock())
    d = make_daemon(
        cfg, memory=memory, scheduler=sched, _in_session=True, _state=DaemonState.SESSION,
        _speak_with_optional_barge_in=MagicMock(return_value=None),
    )
    d.t3.execute_route.return_value = T3Reply(
        thread_id="hub", reply="Open the doc.", status="completed", listen_control=ListenControl(listen_mode="standby")
    )
    now = datetime.now().replace(second=0, microsecond=0)
    sched.trigger_nudge(now=now)
    say_turn(d, "not now")
    assert d.t3.execute_route.call_count == 0, "'not now' never reaches the cloud"
    assert "backing off" in d._speak_with_optional_barge_in.call_args[0][0] and not d._in_session

    sched.trigger_nudge(now=now)
    d._in_session = True
    say_turn(d, "I guess the résumé but I keep putting it off")
    assert "answering your accountability check-in #2" in d.t3.execute_route.call_args.kwargs["extra_context"]
    # Hub wrapped the check-in up (standby) -> nudges back off
    assert memory.load_state().nudge_snoozed_until is not None and not d._in_session


def test_wake_pester_raises_low_volume_without_escalation(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(scheduler_mod, "is_macos_output_muted", lambda: False)
    monkeypatch.setattr(scheduler_mod, "unmute_macos_output", lambda: calls.append("unmute"))
    monkeypatch.setattr(scheduler_mod, "get_macos_volume", lambda: 5)
    monkeypatch.setattr(scheduler_mod, "set_macos_volume", lambda v: calls.append(("set", v)))
    scheduler_mod.ensure_wake_audible(SimpleNamespace(escalate_volume=False, min_volume=45, max_volume=80), step=2)
    assert calls == [("set", 45)]


# --- Big picture (goals.md North Star + Why It Matters) ------------------------------------------

WHY = "So I stop feeling behind and land a job I'm proud of"
GOALS_WITH_WHY = f"""# My Goals

## Long-Term / North Star
- Ship an open-source ADHD assistant people actually use

## Why It Matters
- {WHY} (2026-11-30)

## This Week
- (Tell Ippoko what matters most this week.)

## Today's Top Priorities
- [ ] Edit my résumé (2026-11-30)
"""


def test_big_picture_reads_long_term_sections_only() -> None:
    north, why = big_picture(GOALS_WITH_WHY)
    assert (north, why) == ("Ship an open-source ADHD assistant people actually use", WHY)
    # Placeholders don't count
    assert big_picture(GOALS_WITH_WHY.replace(f"- {WHY} (2026-11-30)", "- (Why these goals matter to you.)")) == (north, "")
    # Long-term lines are never today's priorities, even without a Today section
    no_today = GOALS_WITH_WHY.split("## Today's")[0] + "## Backlog\n- Clean the desk\n"
    assert unchecked_priorities(no_today) == ["Clean the desk"]
    assert unchecked_priorities(GOALS_WITH_WHY) == ["Edit my résumé"]
    assert _first_goal_line(GOALS_WITH_WHY) == "Edit my résumé", "today's priority, not the north star"


def _ctx(tone: int, **kw):
    return nudge_ctx(now=at(14, 15), count=3, no_progress_streak=2, tone=tone, priorities=["Edit my résumé"], **kw)


def test_firm_local_nudges_remind_the_user_why() -> None:
    why = "So I stop feeling behind"
    firm = compose_local_nudge(_ctx(1, why=why))
    assert f"Remember why: {why}." in firm and firm.rstrip().endswith("?"), "the closing question stays last"
    assert "Remember why" not in compose_local_nudge(_ctx(0, why=why)), "gentle check-ins stay light"
    assert "Remember why" not in compose_local_nudge(_ctx(1, why="x" * 200)), "too long to say aloud"


def test_trigger_nudge_passes_goals_big_picture_to_the_hub(checkin_env) -> None:
    cfg, _, t3, sched, *_ = checkin_env
    cfg.goals_path.write_text(GOALS_WITH_WHY, encoding="utf-8")
    sched.trigger_nudge(now=at(10))
    assert "So I stop feeling behind" in _last_prompt(t3) and "Ship an open-source ADHD assistant" in _last_prompt(t3)


def test_goals_review_keeps_dates_aligned_past_placeholders() -> None:
    from ippoko.nudges import _section_items, goals_review_note

    goals = (
        "# My Goals\n\n"
        "## Why It Matters\n- Build a calm life (2026-11-20)\n\n"
        "## This Week\n- Ship release (2026-11-30)\n\n"
        "## Today's Top Priorities\n"
        "-\n"
        "- (Confirm your top 1-3 priorities)\n"
        "- [ ] Apply to Sony (2026-11-28)\n"
        "- [ ] Fix orb (2026-11-28)\n"
    )
    assert _section_items(goals, "priorit") == [("Apply to Sony", "2026-11-28"), ("Fix orb", "2026-11-28")]
    note = goals_review_note(goals, at(10))
    assert "Apply to Sony (11-28)" in note and "Fix orb (11-28)" in note

    with_today = goals.replace("Apply to Sony (2026-11-28)\n- [ ] Fix orb (2026-11-28)", "Ship release (2026-11-30)")
    assert goals_review_note(with_today, at(10)) == ""

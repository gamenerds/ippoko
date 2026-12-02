"""Daily memory.md tidy: safety tiers, verification, backups, the review queue and scheduling."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from ippoko.config import IppokoConfig
from ippoko.memory import IppokoState, MemoryStore
from ippoko.memory_tidy import (
    candidate_pairs,
    parse_entries,
    parse_judgement,
    plan_tidy,
    read_review_items,
    tidy_memory,
)
from ippoko.scheduler import should_tidy_memory

NOW = datetime(2026, 12, 10, 3, 30)
TODAY = NOW.date()

MEMORY = """# Ippoko Memory & Working Style

> Ippoko updates this file as he gets to know you.

## Communication Style
- Keep spoken responses concise and natural.
- Push back when I'm stalling or making excuses.

## Known Patterns & Excuses
- (Ippoko will note more patterns as you talk.)
- Getting out of bed after 7:00 AM is a battle.
- Keep spoken responses concise and natural (2026-11-20).
- Prefers build threads to run on Gemini 4 Neon model for coding (2026-11-29).
- Build threads should now run on Claude Opus model for coding instead (2026-12-04).
- Never count Spotify or background music as evidence of not working (2026-11-29).
- Music while working is fine; never count background music as evidence of slacking (2026-12-01).
- Wants daytime check-ins to keep working on the résumé (2026-12-09).
- Daytime check-ins should push résumé work hard (2026-12-09).
"""


def _judge(verdicts: dict[str, str]):
    """Fake local model: verdict by a keyword in the NEWER line."""
    calls: list[tuple[str, str]] = []

    def judge(older: str, newer: str) -> str:
        calls.append((older, newer))
        for key, verdict in verdicts.items():
            if key in newer:
                return verdict
        return "different"

    judge.calls = calls  # type: ignore[attr-defined]
    return judge


def test_parse_entries_keeps_continuation_lines() -> None:
    entries = parse_entries("## A\n- one\n  still one\n- two\n\nprose\n## B\n- three\n")
    assert [(e.section, e.text) for e in entries] == [("A", "one still one"), ("A", "two"), ("B", "three")]
    assert parse_judgement(" Same.") == "same" and parse_judgement("replaced") == "replaced"
    assert parse_judgement("maybe?") == "different"


def test_tier1_placeholders_and_near_exact_duplicates() -> None:
    result = plan_tidy(MEMORY, today=TODAY)
    reasons = {r.entry.text: (r.tier, r.reason) for r in result.removed}
    assert reasons["(Ippoko will note more patterns as you talk.)"] == (1, "placeholder")
    # Same words, one with a date: the fuller (later, on a tie) line stays, the other goes
    assert reasons["Keep spoken responses concise and natural."][0] == 1
    assert "Keep spoken responses concise and natural (2026-11-20)." in result.new_text
    assert result.queued == [], "no model, no review items"


def test_lone_placeholder_is_kept() -> None:
    text = "## Patterns\n- (Ippoko will note more patterns as you talk.)\n## Style\n- Be brief.\n"
    assert plan_tidy(text, today=TODAY).removed == []


def test_model_only_sees_similar_pairs_and_its_verdicts_are_tiered() -> None:
    judge = _judge({"Claude Opus": "replaced", "Music while working": "same", "push résumé": "same"})
    result = plan_tidy(MEMORY, today=TODAY, judge_fn=judge)
    judged = {(o[:20], n[:20]) for o, n in judge.calls}
    assert ("Prefers build thread", "Build threads should") in judged
    assert all("out of bed" not in o + n for o, n in judge.calls), "dissimilar lines never reach the model"

    removed = {r.entry.text: r for r in result.removed}
    # Tier 2: judged "same" and verified (the removed line's words are in the kept one)
    spotify = removed["Never count Spotify or background music as evidence of not working (2026-11-29)."]
    assert spotify.tier == 2 and "Music while working is fine" in result.new_text
    # Tier 3: "replaced" is never applied, only queued for the user
    assert any("Gemini 4 Neon" in q and "Claude Opus" in q for q in result.queued)
    assert "Gemini 4 Neon" in result.new_text
    # Tier 4: lines from the last two days are left alone even when judged "same"
    assert "Daytime check-ins should push résumé work hard (2026-12-09)." in result.new_text
    assert "Wants daytime check-ins to keep working on the résumé (2026-12-09)." in result.new_text


def test_same_verdict_failing_verification_is_queued_not_removed() -> None:
    text = (
        "## P\n- Works best with lo-fi music and a timer on the desk (2026-11-01).\n"
        "- Works best with a timer, standing desk and coffee nearby (2026-11-02).\n"
    )
    result = plan_tidy(text, today=TODAY, judge_fn=lambda a, b: "same")
    assert result.removed == []
    assert result.queued and result.queued[0].startswith("Possibly the same")


def test_never_removes_a_large_share_in_one_run() -> None:
    text = (
        "## P\n"
        "- Focus works best with a timer and music (2026-11-01).\n"
        "- Focus works best with a timer, music and coffee (2026-11-02).\n"
        "- Focus works best with a timer, music and the phone away (2026-11-03).\n"
        "- Focus works best with a timer, music, coffee and a walk first (2026-11-04).\n"
    )
    result = plan_tidy(text, today=TODAY, judge_fn=lambda a, b: "same", max_removal_fraction=0.25)
    assert result.removed == [], "model removals over the cap are rolled back"
    assert result.queued and result.new_text == text


def test_distinct_numbers_are_not_duplicates() -> None:
    text = "## P\n- Wake-up alarm at 7 on weekdays.\n- Wake-up alarm at 8 on weekdays.\n"
    assert plan_tidy(text, today=TODAY).removed == []


def test_tidy_writes_backup_and_review_queue(tmp_path: Path) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    MemoryStore(cfg)
    cfg.memory_path.write_text(MEMORY, encoding="utf-8")
    judge = _judge({"Claude Opus": "replaced"})
    result = tidy_memory(cfg, judge_fn=judge, now=NOW)
    assert result.written and result.backup is not None
    assert result.backup.read_text(encoding="utf-8") == MEMORY
    assert "(Ippoko will note more patterns" not in cfg.memory_path.read_text(encoding="utf-8")
    items = read_review_items(cfg)
    assert len(items) == 1 and "Gemini 4 Neon" in items[0] and items[0].startswith("[2026-12-10]")
    # A second run finds nothing new to write and doesn't repeat the review item
    again = tidy_memory(cfg, judge_fn=judge, now=NOW)
    assert not again.written and again.queued == [] and len(read_review_items(cfg)) == 1
    # The hub sees the queue in its full context
    header = MemoryStore(cfg).build_context_header(NOW, include_full_files=True)
    assert "Memory review queue" in header and "Gemini 4 Neon" in header


def test_dry_run_and_concurrent_edit_never_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    MemoryStore(cfg)
    cfg.memory_path.write_text(MEMORY, encoding="utf-8")
    assert not tidy_memory(cfg, now=NOW, dry_run=True).written
    assert cfg.memory_path.read_text(encoding="utf-8") == MEMORY

    import ippoko.memory_tidy as mt

    real_plan = mt.plan_tidy

    def plan_then_hub_edits(text, **kw):  # noqa: ANN001, ANN003
        out = real_plan(text, **kw)
        cfg.memory_path.write_text(MEMORY + "- New fact from the hub (2026-12-10).\n", encoding="utf-8")
        return out

    monkeypatch.setattr(mt, "plan_tidy", plan_then_hub_edits)
    result = tidy_memory(cfg, now=NOW)
    assert not result.written and "changed" in result.skipped
    assert "New fact from the hub" in cfg.memory_path.read_text(encoding="utf-8")


def test_candidate_pairs_put_the_older_line_first() -> None:
    entries = parse_entries(
        "## P\n- Build threads now run on Claude Opus model for coding (2026-12-04).\n"
        "- Build threads run on Gemini 4 Neon model for coding (2026-11-29).\n"
    )
    [(older, newer)] = candidate_pairs(entries)
    assert "Gemini" in older.text and "Claude" in newer.text


def test_should_tidy_memory_schedule() -> None:
    cfg = IppokoConfig()
    state = IppokoState(awake_confirmed_date=TODAY.isoformat())
    assert should_tidy_memory(cfg, state, NOW)
    assert not should_tidy_memory(cfg, state, NOW.replace(hour=2)), "before after_hour"
    assert not should_tidy_memory(cfg, IppokoState(memory_tidy_date=TODAY.isoformat()), NOW), "once a day"
    talking = IppokoState(last_user_interaction_at=NOW.replace(hour=3, minute=0).isoformat())
    assert not should_tidy_memory(cfg, talking, NOW), "user active in the last 45 min"
    # Morning wake-up pending (window 6:30-11:30 by default config? use the dataclass default 7:00)
    not_up = IppokoState()
    assert should_tidy_memory(cfg, not_up, NOW), "3:30 is well before the wake window"
    assert not should_tidy_memory(cfg, not_up, NOW.replace(hour=6, minute=45)), "run-up to the alarm"
    assert not should_tidy_memory(cfg, not_up, NOW.replace(hour=9)), "alarm still going"
    assert should_tidy_memory(cfg, state, NOW.replace(hour=9)), "already up"
    cfg.memory_tidy.enabled = False
    assert not should_tidy_memory(cfg, state, NOW)

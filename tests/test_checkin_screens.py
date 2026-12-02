"""Check-ins judge activity from screenshots of every display, not from goal checkboxes."""

from __future__ import annotations

import json
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import ippoko.screens as screens_mod
from helpers import DAY, at, nudge_ctx
from ippoko.nudges import build_nudge_prompt, compose_local_nudge
from ippoko.scheduler import _checkin_activity
from ippoko.screens import Screenshot, classify_front_app, label_screens, parse_screen_reading
from ippoko.t3_client import REPLY_JSON_SCHEMA, _screen_activity_from_output

REAL_CAPTURE = screens_mod.capture_screens  # conftest stubs it per test; the capture tests exercise the real one
SHOTS = [
    Screenshot(Path("/data/screens/checkin-1.jpg"), "built-in laptop screen"),
    Screenshot(Path("/data/screens/checkin-2.jpg"), "external monitor, their main work screen"),
]

# --- Prompt wording -----------------------------------------------------------------------------


def test_prompt_puts_every_screenshot_first_and_forbids_no_progress_talk_on_work() -> None:
    prompt = build_nudge_prompt(nudge_ctx(screens=SHOTS, front_app="Google Chrome"))
    lines = prompt.splitlines()
    assert lines[1].startswith("SCREENS FIRST")
    assert "- /data/screens/checkin-1.jpg (built-in laptop screen)" in lines
    assert "- /data/screens/checkin-2.jpg (external monitor, their main work screen)" in lines
    for phrase in (
        "terminals", "T3 Code", "localhost", "résumé", "Music or Spotify playing is never slacking",
        "they ARE working. Ask what they're working on right now", "Never say they've made no progress",
        "`screen_activity`", "only a hint; the screenshots win",
    ):
        assert phrase in prompt
    assert "no visible progress" not in prompt


def test_push_only_applies_when_screens_show_non_work() -> None:
    prompt = build_nudge_prompt(nudge_ctx(screens=SHOTS, no_progress_streak=4, tone=2))
    non_work = next(ln for ln in prompt.splitlines() if ln.startswith("- Screens clearly show non-work"))
    assert "call out the avoidance" in non_work
    work = next(ln for ln in prompt.splitlines() if ln.startswith("- Screens show work"))
    assert "avoid" in work and "call out" not in work  # the work branch only forbids it
    assert "At the last 4 check-in(s) in a row, their screens showed non-work." in prompt
    assert "no visible progress" not in prompt


def test_without_screenshots_the_hub_just_asks() -> None:
    prompt = build_nudge_prompt(nudge_ctx(no_progress_streak=4, tone=2))
    assert "No screenshots this time" in prompt and "Don't assume they're slacking" in prompt
    assert "call out the avoidance" not in prompt
    assert "Tone: warm and curious: ask what they're working on right now" in prompt


def test_block_prompt_cheers_on_if_already_working() -> None:
    prompt = build_nudge_prompt(nudge_ctx(screens=SHOTS, block={"time": "14:00", "title": "Résumé deep work"}))
    assert "If they're already on this block, cheer them on" in prompt


@pytest.mark.parametrize(("tone", "count"), [(tone, count) for tone in (0, 1, 2) for count in (1, 2, 3)])
def test_local_lines_never_claim_nothing_moved(tone: int, count: int) -> None:
    line = compose_local_nudge(nudge_ctx(tone=tone, count=count, no_progress_streak=2 * tone)).lower()
    assert "nothing moved" not in line and "nothing's moved" not in line


# --- Front app / verdict ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "app,kind",
    [
        ("Cursor", "work"), ("T3 Code", "work"), ("Terminal", "work"), ("iTerm2", "work"), ("Ghostty", "work"),
        ("Code", "work"), ("Xcode", "work"), ("Pages", "work"), ("Spotify", "music"), ("Music", "music"),
        ("Google Chrome", "unknown"), ("Safari", "unknown"), ("", "unknown"),
    ],
)
def test_classify_front_app(app: str, kind: str) -> None:
    assert classify_front_app(app) == kind


@pytest.mark.parametrize(
    ("hub", "front", "verdict"),
    [
        ("work", "unknown", "work"),
        ("non_work", "work", "non_work"),  # the screens win over the app name
        ("unclear", "work", "work"),
        ("", "music", "unclear"),  # music is never counted as slacking
        ("", "unknown", "unclear"),
        ("bogus", "unknown", "unclear"),
    ],
)
def test_checkin_activity_prefers_the_hub_verdict(hub: str, front: str, verdict: str) -> None:
    assert _checkin_activity(hub, front) == verdict


def test_reply_schema_and_parser_carry_screen_activity() -> None:
    assert REPLY_JSON_SCHEMA["properties"]["screen_activity"]["enum"] == ["work", "non_work", "unclear"]
    assert "screen_activity" not in REPLY_JSON_SCHEMA.get("required", [])
    assert _screen_activity_from_output({"speak": "hi", "screen_activity": "Work"}) == "work"
    assert _screen_activity_from_output({"speak": "hi", "screen_activity": "napping"}) == ""
    assert _screen_activity_from_output(None) == ""


# --- Scheduler wiring ---------------------------------------------------------------------------


class _ScreenReader:
    """Stands in for the local model's `read_screen`: one answer per screenshot file name, ('', '') = can't read."""

    def __init__(self, answers: dict[str, tuple[str, str]]) -> None:
        self.answers = answers

    def read_screen(self, path: Path) -> tuple[str, str]:
        return self.answers.get(path.name, ("", ""))


@pytest.fixture()
def env(checkin_env, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Check-ins that capture SHOTS; the first one doesn't reset today's state, and none falls back to a local line."""
    checkin_env.cfg.nudges.local_after_unanswered = 99  # these tests fire check-ins back to back without answering
    with checkin_env.memory.edit_state() as st:
        st.nudge_date = DAY.date().isoformat()
    captured: list[Path] = []

    def fake_capture(out_dir, now=None, **kw):
        captured.append(out_dir)
        return [replace(s) for s in SHOTS]

    monkeypatch.setattr(screens_mod, "capture_screens", fake_capture)
    return SimpleNamespace(**checkin_env._asdict(), captured=captured)


def _streak(env) -> int:
    return env.memory.load_state().nudge_no_progress_streak


def _set_streak(env, n: int) -> None:
    with env.memory.edit_state() as st:
        st.nudge_no_progress_streak = n


def _prompt(env) -> str:
    return env.t3.send_proactive_prompt.call_args[0][0]


def test_every_checkin_captures_screens_and_sends_their_paths(env) -> None:
    env.sched.trigger_nudge(now=at(10))
    assert env.captured == [env.cfg.screens_dir]
    assert str(SHOTS[0].path) in _prompt(env) and str(SHOTS[1].path) in _prompt(env)
    assert _prompt(env).index("SCREENS FIRST") < _prompt(env).index("Open top priorities")


def test_work_on_screen_never_builds_a_no_progress_streak(env) -> None:
    """The bug: four check-ins of active coding were reported as '4 check-ins with no visible progress'."""
    env.hub.activity = "work"
    for t in (at(10), at(10, 40), at(11, 20), at(12), at(12, 40)):
        env.sched.trigger_nudge(now=t)
    st = env.memory.load_state()
    assert st.nudge_no_progress_streak == 0 and st.last_checkin_activity == "work"
    assert st.last_work_seen_at == at(12, 40).isoformat(timespec="seconds")
    assert "showed non-work" not in _prompt(env) and "no visible progress" not in _prompt(env)


def test_only_non_work_screens_escalate_and_work_resets(env) -> None:
    env.hub.activity = "non_work"
    for t in (at(10), at(10, 40), at(11, 20)):
        env.sched.trigger_nudge(now=t)
    assert _streak(env) == 3
    env.hub.activity = "unclear"
    env.sched.trigger_nudge(now=at(12))
    assert _streak(env) == 3, "an unclear look neither grows nor resets it"
    env.hub.activity = "work"
    env.sched.trigger_nudge(now=at(12, 40))
    assert _streak(env) == 0


def test_local_model_reads_the_screens_and_the_hub_gets_only_its_descriptions(env) -> None:
    env.sched._local_brain = _ScreenReader({
        "checkin-1.jpg": ("Spotify playing lo-fi", "unclear"),
        "checkin-2.jpg": ("VS Code editing scheduler.py next to a terminal", "work"),
    })
    env.hub.activity = "non_work"  # the hub never saw the images, so its guess doesn't count
    _set_streak(env, 3)
    env.sched.trigger_nudge(now=at(10))
    assert "- external monitor, their main work screen: VS Code editing scheduler.py next to a terminal (work)" in _prompt(env)
    assert str(SHOTS[0].path) not in _prompt(env) and str(SHOTS[1].path) not in _prompt(env)
    st = env.memory.load_state()
    assert st.last_checkin_activity == "work" and st.nudge_no_progress_streak == 0


def test_a_screen_the_local_model_cant_read_goes_to_the_hub_as_an_image(env) -> None:
    env.sched._local_brain = _ScreenReader({"checkin-1.jpg": ("YouTube video full screen", "non_work")})
    env.hub.activity = "work"
    env.sched.trigger_nudge(now=at(10))
    assert "- built-in laptop screen: YouTube video full screen (non-work)" in _prompt(env)
    assert f"- {SHOTS[1].path} ({SHOTS[1].label})" in _prompt(env) and str(SHOTS[0].path) not in _prompt(env)
    assert env.memory.load_state().last_checkin_activity == "non_work", "the local verdict wins over the hub's"


def test_local_lines_still_judge_from_the_screens_when_the_local_model_reads_them(env) -> None:
    """Unanswered check-ins skip the hub; reading screens on-device still keeps the streak honest."""
    env.cfg.nudges.local_after_unanswered = 0
    env.sched._local_brain = _ScreenReader({"checkin-2.jpg": ("Reddit front page", "non_work")})
    env.sched.trigger_nudge(now=at(10))
    env.t3.send_proactive_prompt.assert_not_called()
    assert env.captured == [env.cfg.screens_dir] and _streak(env) == 1


def test_hub_reader_setting_sends_the_images(env) -> None:
    env.cfg.nudges.screen_reader = "hub"
    env.sched._local_brain = _ScreenReader({"checkin-1.jpg": ("anything", "work")})
    env.sched.trigger_nudge(now=at(10))
    assert str(SHOTS[0].path) in _prompt(env) and str(SHOTS[1].path) in _prompt(env) and "on-device model" not in _prompt(env)


@pytest.mark.parametrize(
    ("raw", "seen", "verdict"),
    [  # real Qwen3-VL-4B answers on the user's check-in screenshots, plus format drift
        ("A developer’s screen showing a design review of a portfolio site.  \nwork",
         "A developer’s screen showing a design review of a portfolio site", "work"),
        ("A macOS Finder window with HTML files and a local server tab; non_work",
         "A macOS Finder window with HTML files and a local server tab", "non_work"),
        ("Netflix in Safari\nNon-work.", "Netflix in Safari", "non_work"),
        ("Lock screen\n**unclear**", "Lock screen", "unclear"),
        ("Network settings open in System Settings", "Network settings open in System Settings", "unclear"),
        ("", "", "unclear"),
    ],
)
def test_parse_screen_reading(raw: str, seen: str, verdict: str) -> None:
    assert parse_screen_reading(raw) == (seen, verdict)


def test_no_verdict_with_a_coding_app_in_front_counts_as_work(env) -> None:
    _set_streak(env, 3)
    env.mac.front = "Cursor"
    env.sched.trigger_nudge(now=at(10))
    assert _streak(env) == 0


def test_local_fallback_stays_gentle_when_music_or_code_is_in_front(env) -> None:
    _set_streak(env, 4)  # earlier check-ins saw non-work
    env.t3.send_proactive_prompt.side_effect = RuntimeError("hub down")
    env.mac.front = "Spotify"
    line = env.sched.trigger_nudge(now=at(10))
    assert "five-minute timer" not in line.lower() and "weren't on work" not in line
    assert _streak(env) == 4, "music neither resets nor grows it"


# --- capture_screens ----------------------------------------------------------------------------


@pytest.fixture()
def fake_commands(monkeypatch: pytest.MonkeyPatch):
    """Fake `system_profiler`, `screencapture` and `sips` for the given displays; returns the commands run."""
    calls: list[list[str]] = []

    def install(sizes: list[tuple[int, int]], builtin: tuple[int, int] | None) -> list[list[str]]:
        displays = [
            {"_spdisplays_pixels": f"{w} x {h}", **({"spdisplays_connection_type": "spdisplays_internal"} if (w, h) == builtin else {})}
            for w, h in sizes
        ]

        def run(cmd, **kw):
            calls.append(list(cmd))
            out = ""
            if cmd[0] == "system_profiler":
                out = json.dumps({"SPDisplaysDataType": [{"spdisplays_ndrvs": displays}]})
            elif cmd[0] == "screencapture":
                for f, _ in zip([a for a in cmd[1:] if a.endswith(".jpg")], sizes):
                    Path(f).write_bytes(b"jpg")
            elif cmd[0] == "sips" and "-g" in cmd:
                w, h = sizes[int(Path(cmd[-1]).stem.rsplit("-", 1)[1]) - 1]
                out = f"  pixelWidth: {w}\n  pixelHeight: {h}\n"
            return subprocess.CompletedProcess(cmd, 0, out, "")

        monkeypatch.setattr(screens_mod.subprocess, "run", run)
        return calls

    return install


def test_capture_screens_one_file_per_display_labels_external_and_clears_old(tmp_path, monkeypatch, fake_commands) -> None:
    out = tmp_path / "screens"
    out.mkdir()
    (out / "checkin-old-1.jpg").write_bytes(b"old")
    calls = fake_commands([(3024, 1964), (2560, 1440)], (3024, 1964))
    monkeypatch.setattr(screens_mod, "screen_capture_allowed", lambda: True)

    shots = REAL_CAPTURE(out, at(11, 24), max_px=1600)
    assert [s.label for s in shots] == ["built-in laptop screen", "external monitor, their main work screen"]
    assert all(s.path.exists() for s in shots)
    assert not (out / "checkin-old-1.jpg").exists(), "only the latest set stays on disk"
    shot_cmd = next(c for c in calls if c[0] == "screencapture")
    assert shot_cmd[:4] == ["screencapture", "-x", "-t", "jpg"] and len(shot_cmd) == 6
    assert sum(1 for c in calls if c[:2] == ["sips", "-Z"]) == 2


def test_capture_screens_without_permission_returns_nothing(tmp_path, monkeypatch, fake_commands) -> None:
    calls = fake_commands([(2560, 1440)], None)
    asked = []
    monkeypatch.setattr(screens_mod, "screen_capture_allowed", lambda: False)
    monkeypatch.setattr(screens_mod, "request_screen_capture_access_once", lambda: asked.append(1))
    assert REAL_CAPTURE(tmp_path / "screens", at(10)) == []
    assert asked == [1] and not any(c[0] == "screencapture" for c in calls)


def test_label_screens() -> None:
    assert label_screens([(2560, 1440)], set()) == ["their only screen"]
    assert label_screens([(2560, 1440), (3024, 1964)], {(3024, 1964)}) == [
        "external monitor, their main work screen",
        "built-in laptop screen",
    ]
    assert label_screens([(1920, 1080), (2560, 1440)], set()) == ["display 1", "display 2"]

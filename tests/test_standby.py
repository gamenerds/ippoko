"""
Standby is simply the wake_word listening mode: one variable, config.conversation.mode (saved in config.toml).
The user's rules: standby ONLY when they ask or imply it (never auto-standby); the wake word or a check-in opens
one turn; only the user changes the mode back. Every writer (voice, app, hotkey, hub, config.toml) hits the
same variable and the UI is told at once.
"""

from __future__ import annotations

import itertools
import json
import re
import threading
import time
import tomllib
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

import ippoko.daemon as daemon_mod
from helpers import FakeLocalModel, feed, hears, make_host, say_turn, wait_for, wake_detector
from ippoko import t3_client
from ippoko.audio import AmbientNoiseFloor
from ippoko.config import IppokoConfig, update_toml_value
from ippoko.daemon import LIVE_LISTEN_KEYS, DaemonState, IppokoDaemon, describe_listening
from ippoko.file_watch import FileWatcher
from ippoko.local_llm import LocalBrain
from ippoko.music import MusicMonitor
from ippoko.stt import has_resume_listening_evidence, resume_listening_request, standby_request_kind
from ippoko.t3_client import REPLY_JSON_SCHEMA, ListenControl, T3Reply, build_hub_persona
from ippoko.voice_settings import SettingCommand, apply_setting
from ippoko.wake import WakeLog

COMPLETE = "local_llm: complete turn"


def _hub_replies(d: IppokoDaemon, mode: str, text: str = "Okay!") -> None:
    d.t3.execute_route.return_value = T3Reply(
        thread_id="hub", reply=text, status="completed", listen_control=ListenControl(listen_mode=mode, session_timeout_sec=60)
    )


def _wake_turn(d: IppokoDaemon, text: str, reason: str = COMPLETE):
    """What the audio loop does on a wake-word hit: session mode opens a conversation, then the turn runs."""
    if d.config.conversation.mode == "session":
        d._open_session(ListenControl(listen_mode="conversation", session_timeout_sec=150))
    return say_turn(d, text, reason, wake=True, play_ack=True)


def _checkin_then_reply(d: IppokoDaemon, reply: str, hub_mode: str = "conversation", hub_text: str = "Nice, go get it."):
    d._speak_with_optional_barge_in = MagicMock(return_value=None)
    d._handle_proactive("What are you working on?", listen_after=True, chime=None)
    assert d._in_session, "the check-in opens its own reply window"
    _hub_replies(d, hub_mode, hub_text)
    return say_turn(d, reply)


def _live(d: IppokoDaemon) -> str:
    return str(d.live_listen["live_mode"])


def _toml_mode(cfg: IppokoConfig) -> str:
    return tomllib.loads(cfg.config_file.read_text(encoding="utf-8"))["conversation"]["mode"]


def _real_speech_path(d: IppokoDaemon) -> None:
    """Use the real `_speak_with_optional_barge_in`, with every queued frame counted as speech."""
    d._speak_with_optional_barge_in = IppokoDaemon._speak_with_optional_barge_in.__get__(d)
    d._prefix_overlapped_tts, d._on_spoken = False, None
    d.wake.speech_prob = lambda _f: 0.9


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("go on to standby.", "standby"),
        ("Mika, go quiet for a bit.", "standby"),
        ("Shh.", "standby"),
        ("No Mika, sorry, I wasn't talking to you.", "not_you"),
        ("I wasn't talking to you. I told you to go to the stand-light mode.", "not_you"),  # Whisper's "stand-light"
        ("Well I just, why does it really feel like that? That's what you say. What's the worth of healing?", ""),
        ("Can you explain what standby mode does?", ""),
        ("I stand by what I said.", ""),
        ("Go to standby, but first remind me to call mom.", ""),
        ("Okay standby. What's the weather?", ""),
        ("Why not you?", ""),
        ("Nobody was talking to you", ""),
    ],
)
def test_standby_phrases_from_real_logs(text: str, kind: str) -> None:
    assert standby_request_kind(text, "Mika") == kind


def test_hub_standby_for_stepping_away_is_overruled(daemon_env) -> None:
    """The 7:41 AM bug: 'it's not raining anymore' (off to walk the dog) put Mika in standby until 9:35."""
    d, cfg, *_ = daemon_env
    _hub_replies(d, "standby", "Enjoy the walk, I'll check back at ten past eight!")
    d.local_brain.judge_standby_request.return_value = False
    assert say_turn(d, "It's not raining anymore.") is not None, "still listening: the user can keep talking"
    d.local_brain.judge_standby_request.assert_called_once_with("It's not raining anymore.")
    assert cfg.conversation.mode == "always_on" and d._in_session and d._listen_ctrl.listen_mode == "conversation"
    assert d._listen_ctrl.session_timeout_sec == cfg.conversation.default_session_timeout_sec


def test_unanswered_checkin_never_enters_standby(daemon_env) -> None:
    """The 9:02 AM complaint: no answer to a check-in must not drop Mika into standby."""
    d, cfg, *_ = daemon_env
    d._speak_with_optional_barge_in = MagicMock(return_value=None)
    d._handle_proactive("What are you working on?", listen_after=True, chime=None)
    assert d._in_session
    d._session_last_activity = time.monotonic() - 121
    d._check_session_timeout()  # "Still with me?"
    d._session_last_activity = time.monotonic() - 61
    d._check_session_timeout()  # grace over
    assert not d._in_session and cfg.conversation.mode == "always_on"
    assert d._listens_without_wake_word() and _live(d) == "always_on"


def test_checkin_reply_note_no_longer_asks_for_standby(daemon_env) -> None:
    d, _, memory, *_ = daemon_env
    now = datetime.now()
    with memory.edit_state() as s:
        s.nudge_awaiting_reply, s.last_nudge_at, s.last_nudge_text, s.nudge_count = (
            True, now.isoformat(timespec="seconds"), "What are you on?", 1,
        )
    outcome = d.scheduler.handle_user_reply("working on the résumé", now=now)
    assert outcome is not None and "listen_mode conversation" in outcome.context_note
    assert "then use listen_mode standby" not in outcome.context_note


def test_goodbye_closes_the_session_without_standby(daemon_env) -> None:
    d, cfg, *_ = daemon_env
    d._in_session = True
    assert say_turn(d, "thanks Mika") is None
    assert not d._in_session and cfg.conversation.mode == "always_on"
    assert d._listens_without_wake_word(), "always_on: back to the ambient open mic"


def test_checkins_wait_while_screen_locked(daemon_env) -> None:
    d, cfg, memory, spoken, mac = daemon_env
    now = datetime.now()
    mac.locked = True
    d.scheduler.tick(now)
    assert spoken == []
    mac.locked = False
    d.scheduler.tick(now)
    assert len(spoken) == 1

    # Schedule-block nudges wait too (retried while the block's start window is open)
    blocks = [{"time": now.strftime("%H:%M"), "title": "Résumé"}]
    cfg.schedule_path.write_text(json.dumps({"date": "", "blocks": blocks}), encoding="utf-8")
    mac.locked = True
    d.scheduler.tick(now)
    assert len(spoken) == 1 and memory.load_state().notified_schedule_keys == []
    mac.locked = False
    d.scheduler.tick(now)
    assert len(spoken) == 2 and memory.load_state().notified_schedule_keys


def test_gate_never_flushes_unaddressed_room_talk() -> None:
    """The 3:07 PM utterance was sent by the WAIT 'extended silence flush' outside any session."""
    brain = FakeLocalModel("WAIT")
    text = "Well I just, why does it really feel like that? That's what you say. What's the worth of healing"
    kw = dict(assistant_name="Mika", listen_mode="conversation", pause_sec=8.0, pause_tolerance_sec=2.6)
    assert brain.evaluate_turn(text, in_session=False, **kw).action == "IGNORE"
    assert brain.evaluate_turn(text, in_session=True, **kw).action == "SEND"
    assert brain.evaluate_turn("Mika, " + text, in_session=False, **kw).action == "SEND"


@pytest.mark.parametrize(("mode", "in_session"), list(itertools.product(("always_on", "session", "wake_word"), (False, True))))
def test_live_state_matches_mic_behaviour(daemon_env, mode: str, in_session: bool) -> None:
    """open_mic must agree with what the audio loop actually does."""
    d, cfg, *_ = daemon_env
    cfg.conversation.mode, d._in_session = mode, in_session
    assert d.live_listen["open_mic"] == d._listens_without_wake_word()


def test_every_live_state_is_one_the_menubar_app_knows() -> None:
    """The Swift app switches on these keys (AppState.swift); an unknown key falls back to a generic label."""
    seen = set()
    for mode, in_session, session_mode, muted, enabled in itertools.product(
        ("always_on", "session", "wake_word"), (False, True), ("conversation", "extended_think", "confirm", "bogus"),
        (False, True), (False, True),
    ):
        key, label, _ = describe_listening(
            mode=mode, in_session=in_session, session_mode=session_mode, muted=muted, listening_enabled=enabled, name="Mika"
        )
        assert key in LIVE_LISTEN_KEYS and label, (mode, in_session, session_mode, muted, enabled)
        seen.add(key)
    assert seen == set(LIVE_LISTEN_KEYS), "every documented key is reachable"

    swift = Path(__file__).resolve().parents[1] / "native" / "Sources" / "IppokoApp" / "AppState.swift"
    if not swift.exists():
        pytest.skip("native app sources not present")
    label_switch = re.search(r"var liveModeLabel: String \{(.*?)default:", swift.read_text(encoding="utf-8"), re.S)
    assert label_switch, "liveModeLabel switch not found in AppState.swift"
    swift_keys = set(re.findall(r'case "(\w+)"', label_switch.group(1)))
    assert set(LIVE_LISTEN_KEYS) <= swift_keys, f"no Swift label for {set(LIVE_LISTEN_KEYS) - swift_keys}"


@pytest.mark.parametrize(
    ("answer", "heard", "expected"),
    [("quiet", "whatever", True), (" Quiet.", "whatever", True), ("talk", "whatever", False),
     ("TALK", "whatever", False), ("maybe", "whatever", None), ("quiet", "   ", None)],
)
def test_local_standby_judge_parses_one_word(answer: str, heard: str, expected: bool | None) -> None:
    assert FakeLocalModel(answer).judge_standby_request(heard) is expected


def test_hub_rules_say_standby_only_on_request() -> None:
    desc = REPLY_JSON_SCHEMA["properties"]["listen_mode"]["description"]
    assert "ONLY when the user asks" in desc and "stepping away" in desc
    persona = build_hub_persona(IppokoConfig())
    assert "Never auto-standby" in persona
    assert "Use `standby` when the user says they're stepping away" not in persona


@pytest.mark.parametrize(
    ("text", "resumes"),
    [
        ("Go back to conversation.", True),
        ("Mika, come out of standby please", True),
        ("you can listen again", True),
        ("okay, back to conversation mode", True),
        ("I'm back. You can start listening again.", True),
        ("stop standby", True),
        ("what was the conversation about?", False),
        ("go back to standby", False),
        ("back to work", False),
        ("listen to this song again", False),
        ("I'm back.", False),
        ("the résumé, opening it now", False),
    ],
)
def test_resume_phrases_fast_path(text: str, resumes: bool) -> None:
    assert bool(resume_listening_request(text, "Mika")) is resumes


# --- Wake detection ---


@pytest.mark.parametrize("unprompted", ["", "Mm.", ". . . .", "a little bit of " * 10])
def test_whisper_prompt_echo_on_noise_is_not_a_wake_word(unprompted: str) -> None:
    """11:57 AM: ~1s of room noise must never wake even if a prompted pass would hallucinate 'Mika.'."""
    det, whisper = wake_detector("Mika.", unprompted)
    assert det._check_speech_buffer(100.0, keep_buffer=True) is None
    assert whisper.transcribe.call_count == 1, "unprompted noise skips the prompted pass altogether"


@pytest.mark.parametrize(
    ("prompted", "unprompted", "source"),
    [
        # 1-edit soundalikes like 'Mike' in normal speech need the prompted confirmation, never wake alone
        ("I have to call Mike later.", "I have to call Mike later.", None),
        # 16:53 on 2026-11-30, standby, Electric Feel playing: "give me a picture" -> "Mika Chair" under the prompt
        ("Good morning, Mika Chair.", "Give me a picture of what they were doing.", None),
        # Replayed through whisper-base: the prompt turns "make a" / "maker" into the name
        ("Mika sandwich.", "Make a sandwich.", None),
        ("Mika says.", "The Maker says.", None),
        ("Mika's bandwidth.", "Make a sandwich.", None),
        ("Mika.", "Makeup.", None),
        ("Mika, go quiet.", "make a, go quiet", None),
        # Lyrics with "amiga" in them are never a bare call, however the prompted pass bends them
        ("Mika, ven conmigo.", "Mi amiga, ven conmigo.", None),
        ("Mika says to Casa Amiga.", "Mi casa es tu casa, amiga.", None),
        ("Mika, see you through.", "Amiga, see you through choice", None),
        # The unprompted pass hears the name itself, spelled any way it sounds the same (Mica, Micah, Meeka)
        *[("Hey Mika.", name, "whisper_bare") for name in
          ("Mika", "Hey Mika.", "Hello, Mika", "Mica", "Micah?", "Meeka, go quiet.", "Meika")],
        # 17:06 on 2026-11-30, standby, Spanish music: the first two real calls were rejected, the third woke
        ("Mika.", "Amiga.", "whisper_bare"),
        ("Mika.", "Amika", "whisper_bare"),
        # A greeting glued on, or m heard as n (whisper-base over music)
        ("Hey Mika.", "Himika", "whisper_bare"),
        ("Hey Mika.", "Cheymika", "whisper_bare"),
        ("Hey Mika.", "Hey, Nika", "whisper_bare"),
    ],
)
def test_only_a_name_shaped_word_in_the_unprompted_pass_wakes(prompted: str, unprompted: str, source: str | None) -> None:
    det, _ = wake_detector(prompted, unprompted)
    event = det._check_speech_buffer(100.0, keep_buffer=True)
    assert (event.source if event else None) == source


def _utter(det, prompted: str, unprompted: str, start: float, *, n: int = 10) -> list:
    """One utterance through process_frame: `n` frames of speech then silence. Returns the wake events it produced."""
    det.whisper.transcribe.side_effect = hears(prompted, unprompted)
    det._in_speech, det._speech_frames = False, []
    speech = np.full(1280, 0.05, dtype=np.float32)
    events, t = [], start
    for is_speech in [True] * n + [False] * 5:
        det._vad.predict.return_value = 0.9 if is_speech else 0.0
        events.append(det.process_frame(speech if is_speech else speech * 0.5, now=t))
        t += 0.08
    return [e for e in events if e is not None]


def test_saying_the_name_again_after_a_near_miss_wakes() -> None:
    """Over loud music whisper-base hears a real "Mika." as "Makeup" or "Make a". Once is ignored, twice wakes."""
    det, _ = wake_detector("Mika.", "Makeup")
    assert _utter(det, "Mika.", "Makeup", 100.0) == []  # checked mid-utterance and at the end: still one attempt
    (event,) = _utter(det, "Hey Mika.", "Make a", 103.0)
    assert event.source == "whisper_repeat"


@pytest.mark.parametrize(
    ("first", "second", "gap"),
    [
        # Pure noise prompt echoes (unprompted "") must NEVER wake even seconds apart
        (("Mika.", ""), ("Mika.", ""), 2.0),
        # 2026-12-01 10:14:23-24 coffee shop false wake: long chatter + unrelated short word
        (("Okay Mika?", "Stay tuned for questions if they date come today for unless again"), ("Mika.", "MalVO"), 2.0),
        # 2026-12-01 09:40:36 & 10:13:35-37 & 10:18:42: unrelated 1-3 word cafe fragments
        (("Okay Mika?", "CON Warden"), ("Mika.", "MalVO"), 2.0),
        (("Mika.", "phyogenesis sometimes animated"), ("Mika.", "buttopic"), 2.0),
        (("Mika.", "Cool answer..."), ("Okay Mika.", "No."), 2.0),
        # One real near miss followed by empty noise must not wake either
        (("Mika.", "Makeup"), ("Mika.", ""), 2.0),
        # A near miss then a sentence with "make" in it
        (("Mika.", "Makeup"), ("Mika sandwich.", "Make a sandwich."), 2.0),
        # Two real near misses far apart
        (("Mika.", "Makeup"), ("Mika.", "Makeup"), 9.0),
        (("Mika.", "Makeup"), ("Mika.", "Makeup"), 30.0),
    ],
)
def test_two_utterances_that_are_not_a_repeated_name_never_wake(first: tuple, second: tuple, gap: float) -> None:
    det, _ = wake_detector(*first)
    assert _utter(det, *first, 100.0) == []
    assert _utter(det, *second, 100.0 + gap) == []


def test_intervening_speech_clears_near_miss_repeat_state() -> None:
    """'Makeup' -> 'No.' -> 'Make a' must not trigger a repeat wake across unrelated speech."""
    det, whisper = wake_detector("Mika.", "Makeup")
    assert det._check_speech_buffer(100.0, keep_buffer=True) is None and det._near_miss is not None
    det._utterance, whisper.transcribe.side_effect = 2, hears("No.", "No.")
    assert det._check_speech_buffer(102.0, keep_buffer=True) is None and det._near_miss is None
    det._utterance, whisper.transcribe.side_effect = 3, hears("Hey Mika.", "Make a")
    assert det._check_speech_buffer(104.0, keep_buffer=True) is None


def test_wake_reset_clears_pending_near_miss() -> None:
    det, _ = wake_detector("Mika.", "Makeup")
    assert _utter(det, "Mika.", "Makeup", 100.0) == []
    det.reset()
    assert _utter(det, "Mika.", "Makeup", 102.0) == []


def test_every_wake_candidate_lands_in_the_wake_log(tmp_path: Path) -> None:
    det, whisper = wake_detector("Hey Mika.", "Okay, meet.")
    det.wake_log = WakeLog(tmp_path / "wake_log.jsonl", context=lambda: {"listen_mode": "wake_word", "followup_window": False})
    det._check_speech_buffer(100.0, keep_buffer=True)
    det._speech_frames = [np.full(1280, 0.02, dtype=np.float32)] * 14
    whisper.transcribe.side_effect = hears("Hey Mika.", "Hey Micah.")
    det._check_speech_buffer(200.0, keep_buffer=True)

    rejected, accepted = (json.loads(line) for line in (tmp_path / "wake_log.jsonl").read_text().splitlines())
    assert rejected["accepted"] is False and rejected["listen_mode"] == "wake_word" and rejected["followup_window"] is False
    assert rejected["prompted_transcript"] == "Hey Mika." and rejected["unprompted_transcript"] == "Okay, meet."
    assert accepted["accepted"] is True
    assert (accepted["matched_token"], accepted["match_method"], accepted["match_distance"]) == ("Micah", "sounds_like", 0)


def test_wake_log_keeps_only_the_recent_wakes(tmp_path: Path) -> None:
    log = WakeLog(tmp_path / "wake_log.jsonl", keep=3)
    for i in range(10):
        log.record(n=i)
    assert [json.loads(line)["n"] for line in (tmp_path / "wake_log.jsonl").read_text().splitlines()] == [7, 8, 9]


# --- Standby = the wake_word mode, held in one variable ---


@pytest.mark.parametrize("text", ["go quiet for a bit", "No Mika, sorry, I wasn't talking to you."])
def test_asking_for_quiet_sets_the_one_mode_variable(daemon_env, text: str) -> None:
    """Standby is config.conversation.mode == wake_word, saved to config.toml and pushed to the UI. Nothing else."""
    d, cfg, memory, *_ = daemon_env
    d._in_session = True
    assert say_turn(d, text) is None
    d.t3.execute_route.assert_not_called()  # answered locally
    assert cfg.conversation.mode == "wake_word" and _toml_mode(cfg) == "wake_word"
    assert not d._in_session and not d._listens_without_wake_word() and _live(d) == "wake_word"
    d._on_changed.assert_called()
    assert memory.load_state().standby_quiet_until is not None, "check-ins pause for a while too"


def test_a_wake_word_turn_never_changes_the_mode(daemon_env) -> None:
    """The 11:57 / 12:54 bugs: standby ended without the user asking. Now the wake word only opens one turn."""
    d, cfg, *_ = daemon_env
    d.set_mode("wake_word", source="test")
    _hub_replies(d, "conversation", "The résumé's experience section.")
    _wake_turn(d, "Mika, what should I work on next?")
    d.t3.execute_route.assert_called_once()
    assert "standby (wake-word mode)" in d.t3.execute_route.call_args.kwargs["extra_context"]
    assert cfg.conversation.mode == "wake_word" and d._in_session, "a short window to answer the reply"


def test_standby_follow_up_window_hears_replies_then_closes(daemon_env) -> None:
    """4:29 PM: in standby the mic closed the moment Mika finished, so the user's natural answer went unheard."""
    d, cfg, *_ = daemon_env
    d.set_mode("wake_word", source="test")
    d.local_brain.judge_resume_request.return_value = False
    _checkin_then_reply(d, "the résumé, opening it now", hub_text="Nice. Which line first?")
    d.t3.execute_route.assert_called_once()
    assert d._listens_without_wake_word() and "then back to standby" in str(d.live_listen["live_label"])
    assert d._listen_ctrl.session_timeout_sec == cfg.conversation.standby_reply_window_sec

    # Answered without the wake word: heard, and the window opens again after Mika's reply
    _hub_replies(d, "conversation", "Love it.")
    say_turn(d, "the photo and name header")
    assert d.t3.execute_route.call_count == 2 and d._in_session

    d._session_last_activity = time.monotonic() - cfg.conversation.standby_reply_window_sec - 1
    daemon_mod.play_sound.reset_mock()
    d._check_session_timeout()
    daemon_mod.play_sound.assert_not_called()  # dropped back silently
    assert not d._listens_without_wake_word() and _live(d) == "wake_word"
    assert cfg.conversation.mode == "wake_word" and _toml_mode(cfg) == "wake_word", "the window never changed the mode"


@pytest.mark.parametrize("asked_quiet", [None, True, False])
def test_hub_standby_in_standby_closes_the_follow_up_window(daemon_env, asked_quiet: bool | None) -> None:
    """11:34 AM: cafe chatter kept the window open turn after turn. Already in standby, hub standby always closes it."""
    d, cfg, *_ = daemon_env
    d.set_mode("wake_word", source="test")
    d.local_brain.judge_standby_request.return_value = asked_quiet
    _checkin_then_reply(d, "and then she said the coffee was cold", hub_mode="standby")
    assert not d._in_session and not d._listens_without_wake_word()
    assert cfg.conversation.mode == "wake_word" and _toml_mode(cfg) == "wake_word"


@pytest.mark.parametrize(
    "text",
    [
        "And we have to start with the question.",
        "I'm up.",
        "Now Mika, I need you to tell me a new joke that's really good.",
        "Visa and Mika 5M. Let's cover.",
        "Okay, even though you're in standby after you answer me, you don't just go directly off and I have to say "
        "your name again every single time, that's really annoying and I want it to stay open for a little while.",
    ],
)
def test_real_log_false_resumes_never_reach_the_local_judge(daemon_env, text: str) -> None:
    """11:29 AM: Qwen judged "And we have to start with the question." a resume request and standby ended."""
    d = daemon_env.d
    d.set_mode("wake_word", source="test")
    d.local_brain.judge_resume_request.return_value = True  # the model's real (wrong) verdict on these
    assert not has_resume_listening_evidence(text)
    assert d._judged_resume_request(text) is False
    d.local_brain.judge_resume_request.assert_not_called()
    brain = MagicMock()
    brain._generate_unlocked.return_value = "resume"
    assert LocalBrain.judge_resume_request(brain, text) is False, "the brain itself refuses without asking the model"
    brain._generate_unlocked.assert_not_called()


def test_a_real_resume_request_still_reaches_the_local_judge(daemon_env) -> None:
    d = daemon_env.d
    text = "Mika, I'm off the call so you can hear me again, what's next?"
    d.local_brain.judge_resume_request.return_value = True
    assert has_resume_listening_evidence(text) and d._judged_resume_request(text) is True


@pytest.mark.parametrize("trigger", ["checkin", "wake"])
def test_hub_conversation_in_standby_never_leaves_standby(daemon_env, trigger: str) -> None:
    """Hub "conversation" after a check-in or wake word only opens the short reply window; the mode stays standby."""
    d, cfg, *_ = daemon_env
    d.set_mode("wake_word", source="test")
    d.local_brain.judge_resume_request.return_value = True
    if trigger == "checkin":
        _checkin_then_reply(d, "And we have to start with the question.", hub_text="Which question?")
    else:
        _hub_replies(d, "conversation", "Which question?")
        _wake_turn(d, "Mika, and we have to start with the question.")
    assert "standby (wake-word mode)" in d.t3.execute_route.call_args.kwargs["extra_context"]
    assert cfg.conversation.mode == "wake_word" and _toml_mode(cfg) == "wake_word"
    assert d._in_session and d._listen_ctrl.session_timeout_sec <= cfg.conversation.standby_reply_window_sec


def test_silent_standby_reply_speaks_nothing_and_closes_the_window(daemon_env, monkeypatch: pytest.MonkeyPatch) -> None:
    """11:30 AM: Mika read "Submitted silent standby response via `t3_submit_output`." aloud."""
    d, cfg, memory, *_ = daemon_env
    raw = "Submitted silent standby response via `t3_submit_output`."
    stdout = json.dumps({"threadId": "hub", "status": "completed", "reply": raw, "output": {"speak": "", "listen_mode": "standby"}})
    monkeypatch.setattr(t3_client.subprocess, "run", MagicMock(return_value=MagicMock(returncode=0, stdout=stdout, stderr="")))
    cli = cfg.root_dir / "t3"
    cli.touch()
    reply = t3_client.T3CodeClient(cfg, memory)._run_t3_cli([str(cli), "chat"], "")
    assert reply.reply == "" and reply.listen_control.listen_mode == "standby"

    d.set_mode("wake_word", source="test")

    d.t3.execute_route.return_value = reply
    d._on_reply = MagicMock()
    d._speak_with_optional_barge_in = MagicMock(return_value=None)
    d._handle_proactive("What are you working on?", listen_after=True, chime=None)
    d._speak_with_optional_barge_in.reset_mock()
    d._on_reply.reset_mock()
    assert say_turn(d, "two lattes and a croissant please") is None
    d._speak_with_optional_barge_in.assert_not_called()
    d._on_reply.assert_not_called()
    assert not d._in_session and cfg.conversation.mode == "wake_word"


@pytest.mark.parametrize("heard", [("", "user_cancelled"), ("", "timeout")])
def test_cancelled_orb_click_in_standby_leaves_the_mic_closed(daemon_env, heard: tuple[str, str]) -> None:
    """An orb click in standby is one turn: cancelling or timing out must not leak a 150s open-mic session."""
    d, cfg, *_ = daemon_env
    d.set_mode("wake_word", source="test")
    d._listen_with_semantic_gate = MagicMock(return_value=heard)
    assert d._manual_listen_turn() is None
    assert not d._in_session and not d._listens_without_wake_word() and cfg.conversation.mode == "wake_word"


def test_unanswered_checkin_window_in_standby_closes_quietly(daemon_env) -> None:
    d, cfg, *_ = daemon_env
    d.set_mode("wake_word", source="test")
    d._speak_with_optional_barge_in = MagicMock(return_value=None)
    d._handle_proactive("What are you working on?", listen_after=True, chime=None)
    assert d._listens_without_wake_word() and "then back to standby" in str(d.live_listen["live_label"])
    d._session_last_activity = time.monotonic() - 121
    d._check_session_timeout()
    d._speak_with_optional_barge_in.assert_called_once()  # only the check-in itself, no "Still with me?"
    assert not d._in_session and cfg.conversation.mode == "wake_word"


@pytest.mark.parametrize("text", ["Go back to conversation.", "Mika, come out of standby please"])
def test_asking_to_come_back_switches_the_mode_to_always_on(daemon_env, text: str) -> None:
    d, cfg, memory, *_ = daemon_env
    d._in_session = True
    say_turn(d, "go quiet")
    _wake_turn(d, text)
    d.t3.execute_route.assert_not_called()  # answered locally
    assert cfg.conversation.mode == "always_on" and _toml_mode(cfg) == "always_on" and d._in_session
    assert memory.load_state().standby_quiet_until is None, "leaving standby ends its check-in pause"


def test_local_model_judges_other_ways_of_asking_to_come_back(daemon_env) -> None:
    """Phrasings the fast path doesn't know are judged by the local model (intent, not keywords)."""
    d, cfg, *_ = daemon_env
    d.set_mode("wake_word", source="test")
    d.local_brain.judge_resume_request.return_value = None  # unclear is not a yes
    _wake_turn(d, "Mika, what's next on my list?")
    assert cfg.conversation.mode == "wake_word"
    d.local_brain.judge_resume_request.return_value = True
    _wake_turn(d, "Mika, I'm off the call so you can hear me again, what's next?")
    assert cfg.conversation.mode == "always_on"
    assert "standby (wake-word mode)" not in d.t3.execute_route.call_args.kwargs["extra_context"]


def test_hub_standby_the_user_asked_for_switches_the_mode(daemon_env) -> None:
    """The 2:51 PM bug: after a standby reply, room talk still reached the hub. Now the mode itself changes."""
    d, cfg, *_ = daemon_env
    _hub_replies(d, "standby", "Okay, I'll let you talk.")
    d.local_brain.judge_standby_request.return_value = True
    assert say_turn(d, "hold on, I'm on a call with my mom") is None
    assert cfg.conversation.mode == "wake_word" and _toml_mode(cfg) == "wake_word"
    assert not d._in_session and not d._listens_without_wake_word()


def test_every_writer_changes_the_same_variable_and_tells_the_ui(daemon_env) -> None:
    """App picker, app hotkey, a voice command and a config.toml edit all land in config.conversation.mode."""
    d, cfg, *_ = daemon_env
    host = make_host(cfg, d, _push_state=MagicMock())
    host._on_message({"type": "set_mode", "mode": "session"})
    assert cfg.conversation.mode == "session" and _toml_mode(cfg) == "session"
    host._on_message({"type": "cycle_mode"})
    assert cfg.conversation.mode == "wake_word" and _toml_mode(cfg) == "wake_word"
    apply_setting(SettingCommand("mode", "always_on"), cfg, daemon=d)
    assert cfg.conversation.mode == "always_on" and _toml_mode(cfg) == "always_on"
    assert d._on_changed.call_count == 3, "the UI hears about every change"

    # `ippoko mode wake_word` (another process) rewrites config.toml: the kernel file event applies it, no polling
    d._file_watch = None
    d._start_file_watch()
    try:
        update_toml_value(cfg.config_file, "conversation", "mode", "wake_word")
        assert wait_for(lambda: cfg.conversation.mode == "wake_word"), "the running daemon follows the file"
        assert _live(d) == "wake_word" and d._on_changed.call_count == 4
    finally:
        d._file_watch.stop()


def test_other_settings_in_standby_keep_standby(daemon_env, monkeypatch: pytest.MonkeyPatch) -> None:
    d, cfg, *_ = daemon_env
    d.set_mode("wake_word", source="test")
    d.local_brain.judge_resume_request.return_value = False
    monkeypatch.setattr(daemon_mod, "apply_setting", lambda cmd, config, daemon=None: MagicMock(reply="Okay, cozy voice.", after=None))
    cozy = MagicMock(source="grammar", setting="voice", value="cozy", heard="cozy")
    monkeypatch.setattr(daemon_mod, "parse_settings", lambda text, config, brain: [cozy])
    _checkin_then_reply(d, "change voice to cozy")
    assert cfg.conversation.mode == "wake_word" and d._in_session, "the confirmation gets a short reply window too"


def test_wake_word_followed_by_background_audio_opens_nothing(daemon_env) -> None:
    """Session mode: a wake hit whose follow-up is judged background audio leaves no open conversation."""
    d, cfg, *_ = daemon_env
    d.set_mode("session", source="test")
    _wake_turn(d, "", "ignored:background/music")
    assert not d._in_session and cfg.conversation.mode == "session" and _live(d) == "session"


def test_native_meta_publishes_the_mode_and_live_state(daemon_env) -> None:
    d, cfg, *_ = daemon_env
    d.registry.get_focus.return_value = None
    d.registry.list_active_workers.return_value = []
    d.registry.load_usage.return_value = MagicMock(local_turns=0, low_turns=0, high_turns=0)
    d.set_mode("wake_word", source="test")
    meta = make_host(cfg, d)._meta()
    assert meta["mode"] == "wake_word" and meta["live_mode"] == "wake_word" and meta["open_mic"] is False
    assert "standby" not in meta, "no second standby flag"


# --- The menu bar is updated by events only: no timers, no repeats ---


def test_file_watcher_sees_every_kind_of_write(tmp_path: Path) -> None:
    """In-place writes, atomic replaces (state.json, config.toml) and a file appearing all wake the watcher."""
    a, b, c = tmp_path / "state.json", tmp_path / "config.toml", tmp_path / "usage.json"
    a.write_text("{}")
    b.write_text("x = 1\n")
    seen: list[str] = []
    watcher = FileWatcher([a, b, c], lambda p: seen.append(p.name)).start()
    try:
        a.write_text('{"k": 1}')  # in place
        assert wait_for(lambda: "state.json" in seen)
        tmp = tmp_path / ".config.toml.tmp"
        tmp.write_text("x = 2\n")
        tmp.replace(b)  # atomic replace: a new inode at the same path
        assert wait_for(lambda: "config.toml" in seen)
        c.write_text("{}")  # didn't exist when watching started
        assert wait_for(lambda: "usage.json" in seen)
        seen.clear()
        b.write_text("x = 3\n")  # still watched after the replace
        assert wait_for(lambda: seen == ["config.toml"])
        time.sleep(0.3)
        assert seen == ["config.toml"], "one report per write burst, nothing without a write"
    finally:
        watcher.stop()


def test_ui_push_is_event_driven_and_never_repeats(daemon_env) -> None:
    """No meta timer: a push goes out when something changed, and an unchanged state is never re-sent."""
    d, cfg, *_ = daemon_env
    d.music = MusicMonitor(settings=cfg.music)
    d.music.on_change(d._on_music_changed)
    d._music_changed = threading.Event()
    d.registry.get_focus.return_value = None
    d.registry.load_usage.return_value = MagicMock(local_turns=0, low_turns=0, high_turns=0)
    host = make_host(cfg, d)
    d._on_changed = host._push_state
    assert not hasattr(host, "_meta_loop")

    host._push_state()
    host._push_state()
    assert host.bridge.send.call_count == 1, "same state twice: sent once"
    d.set_mode("wake_word", source="app")
    assert host.bridge.send.call_count == 2 and host.bridge.send.call_args[0][0]["mode"] == "wake_word"

    # Spotify announces a new track (forwarded by Ippoko.app): the menu bar shows it, Mika may comment
    burn = {"type": "now_playing", "app": "Spotify", "playing": True, "artist": "Travis Scott", "track": "Burn"}
    host._on_message(burn)
    assert host.bridge.send.call_args[0][0]["music"] == '"Burn" by Travis Scott'
    assert d._music_changed.is_set() and d.music.current().track == "Burn"
    host._on_message(dict(burn))
    host._on_message({"type": "ptt_start"})
    assert host.bridge.send.call_count == 3, "a repeated event or a message that changes nothing sends nothing"


@pytest.mark.parametrize(
    ("act", "heard"), [("trigger_manual_listen", ("finish this thought", "user_sent")), ("cancel_turn", ("", "user_cancelled"))]
)
def test_orb_click_sends_and_right_click_cancels_what_it_is_hearing(daemon_env, act: str, heard: tuple[str, str]) -> None:
    """Clicking the orb on "Hearing you..." sends what it heard so far; right-click drops it as if nothing was said."""
    d = daemon_env.d
    d._manual_listen_event, d._prefix_overlapped_tts = threading.Event(), False
    d.whisper = MagicMock()
    d.whisper.transcribe.return_value = "finish this thought"
    d.local_brain.evaluate_turn.return_value = MagicMock(action="WAIT")
    d._state = DaemonState.RECORDING
    result: list[tuple[str, str]] = []
    prefix = np.ones(16000, dtype=np.float32)
    loop = threading.Thread(target=lambda: result.append(d._listen_with_semantic_gate(prefix_audio=prefix, triggered_by_wake=True)))
    loop.start()
    time.sleep(0.2)  # mid-utterance: the gate is still waiting for the user to finish
    getattr(d, act)()
    loop.join(timeout=2)
    assert result == [heard]
    assert not d._manual_listen_event.is_set(), "a click while hearing you must not queue another turn"

    d._state = DaemonState.SESSION
    d.trigger_manual_listen()
    assert d._manual_listen_event.is_set(), "a click when not hearing you still opens a turn"


def test_standby_drops_thinking_time_and_tts_tail_audio(daemon_env) -> None:
    """2026-12-01 10:15-10:17 loop: in standby, audio heard while Mika thinks or at TTS end must not chain turns."""
    d, cfg, *_ = daemon_env
    d.set_mode("wake_word", source="test")
    d._noise_floor = AmbientNoiseFloor()
    _real_speech_path(d)

    # Loud cafe chatter queued while Mika was thinking -> drained and observed, never kept as next turn
    feed(d, 0.055, 30)
    assert d._take_queued_speech() is None
    assert d._audio_queue.empty() and d._noise_floor.floor > 0.0

    # Soft speech tail overlapping the end of TTS in standby -> never carried into an automatic next turn
    cfg.conversation.barge_in = "always"
    d.tts.speak.side_effect = lambda _t, **_kw: feed(d, 0.015, 6)
    assert d._speak_with_optional_barge_in("Just say my name if you need me!") is None
    assert d._prefix_overlapped_tts is False


def test_signoff_capture_reply_false_never_keeps_queued_speech(daemon_env) -> None:
    """2026-12-01 10:17:48: going-quiet / standby sign-offs never queue thinking-time audio even from always_on."""
    d = daemon_env.d
    _real_speech_path(d)
    feed(d, 0.055, 20)
    assert d._speak_with_optional_barge_in("Going quiet now.", capture_reply=False) is None
    assert d._audio_queue.empty()


def test_standby_auto_barge_in_requires_headphones_not_open_speakers(daemon_env, monkeypatch: pytest.MonkeyPatch) -> None:
    """In standby under barge_in=auto, open-speaker AEC lets loud cafe voices cut off Mika; require headphones."""
    d, cfg, *_ = daemon_env
    d.bridge, cfg.conversation.barge_in = MagicMock(aec_active=True), "auto"
    monkeypatch.setattr(daemon_mod, "is_headphone_output", lambda _idx: False)
    d.set_mode("always_on", source="test")
    assert d._barge_in_enabled() is True
    d.set_mode("wake_word", source="test")
    assert d._barge_in_enabled() is False
    monkeypatch.setattr(daemon_mod, "is_headphone_output", lambda _idx: True)
    assert d._barge_in_enabled() is True


def test_standby_respects_local_gate_ignore_even_during_quiet_lull(daemon_env) -> None:
    """In standby mode, Qwen3-VL IGNORE is always respected even if the ambient noise floor briefly dips."""
    d, cfg, *_ = daemon_env
    d.set_mode("wake_word", source="test")
    d._in_session = True
    d._noise_floor = AmbientNoiseFloor()
    assert not d._is_noisy_environment()  # ambient floor currently reads quiet
    d._prefix_overlapped_tts = False
    d.whisper = MagicMock()
    d.whisper.transcribe.return_value = "Sorry there they came back where were doing today"
    d.wake.speech_prob = lambda _f: 0.0
    d.local_brain = FakeLocalModel("IGNORE", config=cfg)  # real evaluate_turn logic, the model says IGNORE

    def feed_silence() -> None:  # silence after a speech prefix so pause_sec passes 1.45s quickly
        for _ in range(30):
            feed(d, 0.0, 1)
            time.sleep(0.06)

    threading.Thread(target=feed_silence, daemon=True).start()
    text, reason = d._listen_with_semantic_gate(prefix_audio=np.full(16000, 0.05, dtype=np.float32), triggered_by_wake=False)
    assert text == "" and reason.startswith("ignored:")


def test_standby_reply_window_caps_timeout_when_noisy(daemon_env) -> None:
    d = daemon_env.d
    d.set_mode("wake_word", source="test")
    d.config.conversation.standby_reply_window_sec = 30
    d._noise_floor = AmbientNoiseFloor()
    for _ in range(100):
        d._noise_floor.observe(0.011)
    assert d._is_noisy_environment()
    d._open_standby_reply_window(ListenControl(listen_mode="conversation", session_timeout_sec=30))
    assert d._listen_ctrl.session_timeout_sec == 12

"""Mac volume by voice: the spec parser, the spoken grammar, and the Voice Hub's `volume` action."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

import ippoko.audio as audio_mod
from helpers import FakeBrain, say_turn
from ippoko.audio import adjust_macos_volume, canonical_volume_spec, parse_volume_spec
from ippoko.config import IppokoConfig
from ippoko.memory import MemoryStore
from ippoko.registry import ThreadRegistry
from ippoko.t3_client import REPLY_JSON_SCHEMA, T3CodeClient, T3Reply
from ippoko.voice_settings import SettingCommand, apply_setting, parse_settings


@pytest.fixture()
def speaker(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """The Mac's output volume; None is what macOS reports for outputs it can't control."""
    state = SimpleNamespace(volume=25)
    monkeypatch.setattr(audio_mod, "get_macos_volume", lambda: state.volume)
    monkeypatch.setattr(audio_mod, "set_macos_volume", lambda level: setattr(state, "volume", level))
    return state


@pytest.fixture()
def mika() -> IppokoConfig:
    cfg = IppokoConfig()
    cfg.assistant.name = "Mika"
    return cfg


def _parsed(text: str, cfg: IppokoConfig, brain: FakeBrain | None = None) -> list[tuple[str, str]]:
    return [(c.setting, c.value) for c in parse_settings(text, cfg, brain)]


@pytest.mark.parametrize(
    ("raw", "parsed", "canonical"),
    [
        ("up", ("delta", 15), "up"),
        (" Down ", ("delta", -15), "down"),
        ("max", ("set", 100), "max"),
        ("FULL", ("set", 100), "max"),
        ("+25", ("delta", 25), "+25"),
        ("+25%", ("mul", 1.25), "*1.25"), ("+50%", ("mul", 1.5), "*1.5"), ("+100%", ("mul", 2.0), "*2"), ("+500%", ("mul", 6.0), "*6"),
        ("-50%", ("mul", 0.5), "*0.5"), ("-25%", ("mul", 0.75), "*0.75"), ("-100%", ("mul", 0.0), "0"),
        ("*2", ("mul", 2.0), "*2"), ("2x", ("mul", 2.0), "*2"), ("X2", ("mul", 2.0), "*2"), ("2X", ("mul", 2.0), "*2"),
        ("*1.5", ("mul", 1.5), "*1.5"), ("1.5x", ("mul", 1.5), "*1.5"), ("0.5x", ("mul", 0.5), "*0.5"),
        ("*0.05", ("mul", 0.05), "*0.05"), ("10x", ("mul", 10.0), "*10"),
        ("-10", ("delta", -10), "-10"),
        ("+100", ("delta", 100), "+100"),
        ("60 %", ("set", 60), "60"),
        ("060", ("set", 60), "60"),
        ("0", ("set", 0), "0"),
        (0, ("set", 0), "0"),
        (100, ("set", 100), "100"),
    ],
)
def test_volume_spec_accepts(raw: object, parsed: tuple[str, float], canonical: str) -> None:
    assert parse_volume_spec(raw) == parsed
    assert canonical_volume_spec(raw) == canonical
    assert canonical_volume_spec(canonical) == canonical, "a canonical spec is stored and parsed again when it is applied"


@pytest.mark.parametrize("raw", [
    True, False, None, "", "%", "loud", "101", "101%", "+101", "-0", "+0", "+0%", "-0%", "+501%", "-101%", "+", "1.5", 1.5, -5, 101,
    "1x", "*1", "*1.0", "*0", "0x", "*0.04", "11x", "x", "*", "*-2", "2xx", "*2x", ["up"], {"volume": "up"}, "٣", "٣x", "*٣",
])
def test_volume_spec_rejects(raw: object) -> None:
    assert parse_volume_spec(raw) is None
    assert canonical_volume_spec(raw) == ""


@pytest.mark.parametrize(
    ("spec", "start", "end"),
    [
        ("up", 25, 40), ("down", 25, 10), ("+25", 25, 50), ("-10", 25, 15), ("60", 25, 60), (60, 25, 60), ("max", 25, 100),
        ("up", 95, 100), ("+100", 50, 100), ("down", 5, 0), ("-30", 20, 0),
        ("*2", 19, 38), ("2x", 60, 100), ("*1.5", 20, 30), ("+50%", 50, 75), ("-50%", 50, 25), ("+25%", 40, 50), ("*0.5", 31, 16),
        ("-100%", 40, 0),
        ("*2", 0, 20), ("*0.5", 0, 0), ("*2", 100, 100),  # doubling silence starts from 10
        ("*1.05", 4, 10), ("*0.9", 4, 0),  # too small a factor to change a whole percent still changes it
    ],
)
def test_adjust_changes_the_mac_volume_within_0_to_100(speaker, spec: object, start: int, end: int) -> None:
    speaker.volume = start
    assert adjust_macos_volume(spec) == (start, end)
    assert speaker.volume == end


def test_adjust_takes_a_custom_step_and_reports_failure(speaker) -> None:
    assert adjust_macos_volume("down", default_step=5) == (25, 20)
    assert adjust_macos_volume("louder please") is None and speaker.volume == 20
    speaker.volume = None
    assert adjust_macos_volume("up") is None and speaker.volume is None


def test_adjust_goes_through_osascript_like_the_wake_alarm(monkeypatch: pytest.MonkeyPatch) -> None:
    sets: list[str] = []

    def fake_run(cmd, **_kw):  # noqa: ANN001, ANN003
        if cmd[-1].startswith("set volume"):
            sets.append(cmd[-1])
        return SimpleNamespace(returncode=0, stdout="50\n" if sets else "25\n")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert adjust_macos_volume("+25") == (25, 50)
    assert sets == ["set volume output volume 50 without output muted"]


NOTCHES = [round(i * 100 / 16) for i in range(17)]


@pytest.mark.parametrize(
    ("spec", "start", "end"),
    [
        ("*2", 19, 38), ("+50%", 50, 75), ("*0.5", 50, 25),
        ("+2", 19, 25), ("-2", 19, 12), ("*1.1", 19, 25), ("*0.9", 19, 12),  # macOS rounds these back to the notch they left
        ("+2", 94, 100), ("-2", 6, 0),
        ("20", 19, 19), ("18", 19, 19),  # an exact level stays on the nearest notch
    ],
)
def test_adjust_moves_at_least_one_notch_and_reports_the_real_level(
    monkeypatch: pytest.MonkeyPatch, spec: str, start: int, end: int
) -> None:
    """2026-12-02 09:00: the hub's +2 at 19% was logged as 21%, but this Mac has 16 volume notches and stayed at 19%."""
    state = SimpleNamespace(volume=start)
    monkeypatch.setattr(audio_mod, "get_macos_volume", lambda: state.volume)
    monkeypatch.setattr(audio_mod, "set_macos_volume", lambda v: setattr(state, "volume", min(NOTCHES, key=lambda n: abs(n - v))))
    assert adjust_macos_volume(spec) == (start, end)
    assert state.volume == end


@pytest.mark.parametrize(
    ("text", "value"),
    [
        # 2026-12-02, as transcribed
        ("Also, can you increase your volume just a little bit?", "+10"),
        ("Increase system volume 25%.", "*1.25"),
        ("Increase volume by 50% system volume.", "*1.5"),
        ("Increase volume by 50% compared to what it is right now.", "*1.5"),
        ("Increase volume two times.", "*2"), ("Increase system volume to 2x.", "*2"),
        ("Increase system volume two times.", "*2"), ("Make it two times larger than what it is today. Right now.", "*2"),
        ("increase volume by 2x", "*2"), ("increase system volume 2x", "*2"), ("make it 2x louder", "*2"), ("make it two times louder", "*2"),
        ("make it two times larger", "*2"), ("2x louder", "*2"), ("twice as loud", "*2"), ("be twice as loud as you are now", "*2"),
        ("double the volume", "*2"), ("double system volume", "*2"), ("twice the volume", "*2"), ("triple the volume", "*3"),
        ("volume 2x", "*2"), ("set the volume to 2x", "*2"), ("multiply volume by two", "*2"), ("multiply volume by 1.5", "*1.5"),
        ("increase volume by 1.5x", "*1.5"), ("1.5 times louder", "*1.5"), ("increase volume 2.5x", "*2.5"), ("increase volume by half", "*1.5"),
        ("half the volume", "*0.5"), ("halve the volume", "*0.5"), ("cut the volume in half", "*0.5"), ("half as loud", "*0.5"),
        ("reduce the volume by half", "*0.5"), ("set volume to 0.5x", "*0.5"), ("decrease volume by 2x", "*0.5"), ("2x quieter", "*0.5"),
        ("two times quieter", "*0.5"), ("twice as quiet", "*0.5"),
        ("increase system volume by 50%", "*1.5"), ("increase volume 50%", "*1.5"), ("make it 50% louder", "*1.5"), ("increase volume by 150%", "*2.5"),
        ("decrease volume by 50%", "*0.5"), ("decrease volume by 100%", "0"), ("set the volume to 50% of what it is now", "*0.5"),
        ("increase volume by 20 points", "+20"), ("increase volume by 20 percentage points", "+20"),
        ("Increase the volume of the laptop you're on. It's too quiet. I can barely hear you.", "up"),
        ("increase your volume", "up"), ("increase your volume a lot", "+25"), ("turn up the volume", "up"), ("turn the volume up", "up"),
        ("volume up", "up"), ("be louder", "up"), ("be way louder", "+25"), ("be much louder", "+25"), ("speak louder", "up"),
        ("talk louder", "up"), ("Mika, speak up please", "up"), ("louder", "up"), ("slightly louder", "+10"), ("make yourself louder", "up"),
        ("make your voice louder", "up"), ("turn it up", "up"),
        ("turn down the volume", "down"), ("lower the volume", "down"), ("decrease volume", "down"), ("be quieter", "down"),
        ("speak softer", "down"), ("volume down", "down"), ("quieter", "down"), ("softer", "down"), ("turn it down a bit", "-10"),
        ("i can barely hear you", "up"), ("You're too quiet.", "up"), ("You're way too loud.", "down"), ("You're too quiet. Speak up.", "up"),
        ("increase volume by 20 percent", "*1.2"), ("turn volume up 15%", "*1.15"), ("turn the volume 15% up", "*1.15"),
        ("decrease volume 10%", "*0.9"), ("lower the volume by 20", "-20"),
        ("set volume to 60%", "60"), ("set system volume to 50", "50"), ("volume to 70", "70"), ("volume 80%", "80"),
        ("increase volume to 60%", "60"), ("lower the volume to 20", "20"), ("Put the volume at 40.", "40"),
        ("max volume", "max"), ("full volume", "max"), ("increase volume to max", "max"), ("max out the volume", "max"),
        ("turn volume all the way up", "max"), ("turn the volume all the way down", "0"),
    ],
)
def test_spoken_volume_commands_need_no_model(mika: IppokoConfig, text: str, value: str) -> None:
    assert _parsed(text, mika) == [("volume", value)]


def test_volume_combines_with_other_settings(mika: IppokoConfig) -> None:
    assert _parsed("switch voice to cozy and turn the volume up", mika) == [("voice", "cozy"), ("volume", "up")]


@pytest.mark.parametrize(
    "text",
    [
        "So, you're not increasing system volume.",
        "why can't you increase your volume",
        "Okay, so why can't you increase your voice right now when I'm asking you to?",
        "you did increase it before",
        "you did increase it before when you were trying to wake me up. On your third attempt to wake me up, you were much louder than on my second attempt.",
        "My phone is too quiet.",
        "turn down the lights", "turn up the heat", "it's too quiet in here", "it's too quiet today", "you're too quiet in here", "don't increase the volume",
        "make the image two times larger", "double the font size", "cut the audio in half", "cut it in half", "double it", "make it larger",
        "run it three times", "say it twice", "two times", "you were 2x louder before", "don't double the volume",
        "increase the volume on my phone", "put that down", "bring it up", "what's the volume", "read volume 2",
    ],
)
def test_talk_that_is_not_a_volume_command_is_left_alone(mika: IppokoConfig, text: str) -> None:
    assert _parsed(text, mika) == []
    assert _parsed(text, mika, FakeBrain(settings="volume=up")) == [], "not even when the local model says so"


@pytest.mark.parametrize("text", ["set the volume to 150", "change the volume by 20", "increase volume by 0", "increase volume by 1x", "increase volume by 20 times",
                                  "increase volume 2x by 10%", "set the volume to half", "increase your volume and tell me a joke"])
def test_unclear_or_mixed_volume_requests_are_not_guessed_by_the_grammar(mika: IppokoConfig, text: str) -> None:
    assert _parsed(text, mika) == []


def test_local_model_handles_looser_volume_phrasings(mika: IppokoConfig) -> None:
    for text, answer, value in (
        ("I need you to be louder when I'm asking you to stop making excuses", "volume=up", "up"),
        ("bump your loudness by twenty percent", "volume=+20%", "*1.2"),
        ("bump your loudness by 20 percent", "volume=+20", "*1.2"),  # the model often drops the percent sign
        ("bump your loudness by 20 points", "volume=+20", "+20"),
        ("I want the volume to be twice what it is", "volume=*2", "*2"), ("I want the volume to be twice what it is", "volume=2x", "*2"),
        ("raise how loud you are a fair amount", "volume=*1.5.", "*1.5"), ("raise how loud you are a fair amount", "volume=-25%", "*0.75"),
        ("don't talk so loud", "volume=-15", "-15"),
        ("put the volume around halfway", "volume=50", "50"),
        ("crank the volume as far as it goes", "volume=full", "max"),
    ):
        assert _parsed(text, mika) == [], text
        assert _parsed(text, mika, FakeBrain(settings=answer)) == [("volume", value)], text
    for text, answer in (
        ("put the volume around halfway", "volume=250"),
        ("put the volume around halfway", "volume=loud"),
        ("put the volume around halfway", "none"),
        ("put the volume around halfway", "volume=*1"),
        ("stop reminding me three times", "volume=*2"),
        ("stop reminding me to drink water", "volume=down"),  # the words are not about loudness
    ):
        assert _parsed(text, mika, FakeBrain(settings=answer)) == [], (text, answer)


def test_applying_volume_is_brief_and_honest(daemon_env, speaker) -> None:
    d, cfg, memory, *_ = daemon_env
    with memory.edit_state() as st:
        st.wake_saved_volume, st.wake_set_volume = 20, 62

    def apply(value: str) -> str:
        return apply_setting(SettingCommand("volume", value), cfg, daemon=d).reply

    speaker.volume = None
    assert apply("up") == "I couldn't change the Mac volume right now."
    assert memory.load_state().wake_saved_volume == 20, "nothing changed, so the alarm still owes the old volume"

    speaker.volume = 62
    assert apply("+25") == "Volume's at 87%." and speaker.volume == 87
    state = memory.load_state()
    assert state.wake_saved_volume is None and state.wake_set_volume is None
    assert apply("max") == "Volume's at 100%."
    assert apply("up") == "Volume is already at 100%."
    assert apply_setting(SettingCommand("volume", "40"), cfg).reply == "Volume's at 40%.", "works without a daemon (CLI)"


def test_spoken_volume_command_runs_on_device_without_the_hub(daemon_env, speaker) -> None:
    d = daemon_env.d
    say_turn(d, "Also, can you increase your volume just a little bit?")
    assert speaker.volume == 35
    assert [c.args[0] for c in d._speak_with_optional_barge_in.call_args_list] == ["Volume's at 35%."]
    d.t3.execute_route.assert_not_called()


LONG_REQUEST = (
    "Stop talking when I'm trying to reply to you and increase your volume. I don't care what you want or what you think. "
    "When I'm asking you to do something, you have to do it."
)


def test_hub_volume_action_changes_the_mac_before_the_reply_is_spoken(daemon_env, speaker) -> None:
    d, _, memory, *_ = daemon_env
    with memory.edit_state() as st:
        st.wake_saved_volume, st.wake_set_volume = 20, 25
    heard: list[tuple[str, int | None]] = []
    d._speak_with_optional_barge_in = lambda text, **_kw: heard.append((text, speaker.volume))
    d.t3.execute_route.return_value = T3Reply("", "Louder now.", "completed", volume="+40", awake_confirmed=True)
    say_turn(d, LONG_REQUEST)
    assert heard == [("Louder now.", 65)]
    assert speaker.volume == 65 and memory.load_state().wake_saved_volume is None

    d.t3.execute_route.return_value = T3Reply("", "Sure.", "completed")
    say_turn(d, "How is my schedule looking?")
    assert heard[-1] == ("Sure.", 65), "no volume action, no change"


def test_hub_never_claims_a_volume_change_that_failed(daemon_env, speaker) -> None:
    d = daemon_env.d
    speaker.volume = None
    d.t3.execute_route.return_value = T3Reply("", "Louder now.", "completed", volume="up")
    say_turn(d, LONG_REQUEST)
    assert "couldn't change the Mac volume" in d._speak_with_optional_barge_in.call_args[0][0]


@pytest.mark.parametrize(("raw", "expected"), [("UP", "up"), ("+20%", "*1.2"), ("2x", "*2"), ("*0.5", "*0.5"), (70, "70"), ("very loud", ""), (True, ""), (None, "")])
def test_cloud_hub_reply_carries_a_valid_volume_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw: object, expected: str) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.routing.hub_backend = "cloud"
    cli = tmp_path / "t3"
    cli.touch()
    cfg.t3.cli_path = str(cli)
    client = T3CodeClient(cfg, MemoryStore(cfg), ThreadRegistry(cfg))
    stdout = json.dumps({"threadId": "t", "status": "completed", "output": {"speak": "Ok.", "listen_mode": "conversation", "volume": raw}})
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout=stdout, stderr=""))
    assert client.send_hub_message("be louder").volume == expected


def test_cloud_hub_may_send_a_volume_but_need_not() -> None:
    assert REPLY_JSON_SCHEMA["properties"]["volume"]["type"] == "string" and "volume" not in REPLY_JSON_SCHEMA["required"]


def test_the_suite_never_shows_a_real_notification(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Guards conftest: a test that forgets to fake notifications must not reach the user's screen."""
    launched = tmp_path / "launched"
    fake = tmp_path / "osascript"
    fake.write_text(f'#!/bin/sh\ntouch "{launched}"\n', encoding="utf-8")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    audio_mod.send_macos_notification("any title", "any message")
    assert not launched.exists()
    audio_mod.run_osascript("return 1")
    assert launched.exists(), "the fake was never reachable, so the check above proved nothing"

"""A local-hub reply is spoken from its first finished sentence on, while the model still writes the rest."""

from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

import ippoko.daemon as daemon_mod
from helpers import feed, make_host, say_turn, wait_for
from ippoko.cancel import TurnCancelled, cancellable, check_cancelled
from ippoko.daemon import DaemonState, IppokoDaemon
from ippoko.local_hub import speakable, streamed_sentences
from ippoko.local_llm import HUB_SLOT
from ippoko.registry import ThreadRegistry
from ippoko.reply_stream import ReplyStream
from ippoko.t3_client import T3CodeClient, T3Reply
from ippoko.tts import SpeechSynthesizer

ONE, TWO, THREE = "Your morning is wide open.", "Lunch is at one.", "Want me to block an hour?"
REPLY = f"{ONE} {TWO} {THREE}"


def hub_json(speak: str, listen_mode: str = "conversation", **extra: object) -> str:
    return json.dumps({"speak": speak, "listen_mode": listen_mode, **extra})


# --- The parser -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "sentences"),
    [
        (hub_json(REPLY), [ONE, f" {TWO}"]),  # the last sentence only counts as finished with more text after it
        (hub_json("Wait"), []),
        (hub_json(""), []),
        (hub_json("", "standby"), []),
        ('{"volume": "up", "file_updates": [{"file": "memory", "text": "Says \\"speak\\": \\"Loud. Very.\\" often"}], '
         '"speak": "Hi there. Louder', ["Hi there."]),
        ('{"escalate_build": {"speak": "Not this. Nor this. "}, "speak": "Only this. And', ["Only this."]),
        ('{"speak": "She said \\"go. now\\" to me.\\nThen she left. And', ['She said "go.', ' now" to me.', "\nThen she left."]),
        ('{"speak": "Caf\\u00e9 time! \\ud83d\\ude00 Go. N', ["Café time!", " 😀 Go."]),
        ('{"speak": "Ends in a slash \\\\. Then', ["Ends in a slash \\."]),
        ('{"speak": "One. Two "quoted. words" here. Three. Four', ["One."]),  # a stray quote may be the end of the string
        ('{"speak": "Sure. Yes. {\\"listen_mode\\": \\"standby. x\\"} y. z', ["Sure."]),
        ('{"speak": "Here. You go. ” , listen_mode: "a. b. c', ["Here."]),
        ('{"speak": "Here. You go.” “listen_mode”: “a. b. c', ["Here."]),
        ('{"speak": "Hi. Yes.","mood":"Happy. So. Very', ["Hi."]),
        ('{speak: “Okay. Quiet', ["Okay."]),
        ('```json\n{"speak": "Hi. There', ["Hi."]),
        ('{"speak": "Look. ```py\\nprint(1). And 2. Then. ', ["Look."]),
        ('{"speak": "Use `a. b` now. Or [the. doc](x. y). Done', ["Use `a. b` now.", " Or [the. doc](x. y)."]),
        ('{"speak": "Ask Dr. Who, e.g. at 7:00 a.m. today, vs. 1. never. Fine', ["Ask Dr. Who, e.g. at 7:00 a.m. today, vs. 1. never."]),
        ("Just plain words. And more. Still no JSON", []),
        ('"speak": "No brace. At all', []),
        ('{"speak": "Over. Done"}</s>[INST] {"speak": "Next. Turn. x', ["Over."]),
        ('{"speak": "Bad \\x escape. Here. Now', []),
    ],
)
def test_only_finished_sentences_of_speak_come_out(raw: str, sentences: list[str]) -> None:
    assert streamed_sentences(raw) == sentences
    seen: list[str] = []
    for end in range(len(raw) + 1):  # however the text is cut into chunks
        now = streamed_sentences(raw[:end])
        assert now[: len(seen)] == seen or not now, f"took back {seen} at {raw[:end]!r}"
        seen = max(seen, now, key=len)


@pytest.mark.parametrize(
    ("speak", "escaped"),
    [
        (REPLY, True),
        ("  Leading space. “Curly, quotes”, she said. Right? Yes!", True),
        ("  Leading space. “Curly, quotes”, she said. Right? Yes!", False),
        ('Tab\there. Slash \\ and "quotes". Café 😀! Done... ok. Bye.', True),
        ('Tab\there. Slash \\ and "quotes". Café 😀! Done... ok. Bye.', False),
        ("First line.\n\nSecond line. 1. One thing. 2. Another [link](http://x.y/z). `code. here` ok. Fin", True),
        ("Use {braces} freely. Or not. Sure.", True),
    ],
)
def test_what_is_streamed_is_the_start_of_the_final_reply(speak: str, escaped: bool) -> None:
    raw = json.dumps({"volume": "up", "speak": speak, "listen_mode": "confirm"}, ensure_ascii=escaped)
    final = speakable(json.loads(raw)["speak"].strip())
    streamed = ["".join(streamed_sentences(raw[:end])) for end in range(len(raw) + 1)]
    assert all(final.startswith(s) for s in streamed)
    assert streamed == sorted(streamed, key=len) and len(streamed[-1]) < len(final)


# --- A whole turn: real daemon turn, T3 client, local hub and TTS over a scripted model and a silent voice ----------------


class ScriptedBrain:
    """Writes `chunks` one by one; an Event among them holds it there, an exception is raised, None repeats until cancelled."""

    def __init__(self, *chunks: object, plan: str = "{}") -> None:
        self.chunks, self.plan = chunks, plan
        self.writing, self.repaired = False, ""

    def chat(self, _messages, *, slot=None, on_text=None, **_kw) -> str:  # noqa: ANN001
        if slot != HUB_SLOT:
            return self.repaired
        text, self.writing = "", True
        try:
            for chunk in self.chunks:
                check_cancelled()
                if isinstance(chunk, threading.Event):
                    while not chunk.wait(0.01):
                        check_cancelled()
                elif isinstance(chunk, Exception):
                    raise chunk
                else:
                    text += chunk
                    if on_text is not None:
                        on_text(text)
            return text
        finally:
            self.writing = False

    def plan_actions(self, *_a: object) -> str:
        return self.plan

    def classify_setting(self, *_a: object, **_kw: object) -> str:
        return "none"

    def classify_route(self, *_a: object, **_kw: object) -> tuple[str, str]:
        return "high", ""

    def judge_standby_request(self, _text: str) -> bool:
        return True


class SilentVoice:
    """Kokoro that only notes what it was asked to say."""

    def __init__(self) -> None:
        self.said: list[str] = []

    def create(self, text: str, **_kw: object) -> tuple[np.ndarray, int]:
        self.said.append(text)
        return np.full(240, 0.1, dtype=np.float32), 24000


@pytest.fixture()
def talk(daemon_env, monkeypatch: pytest.MonkeyPatch):  # noqa: ANN001, ANN201
    """`talk(brain)` starts a turn on its own thread; `.join()` gives what the turn returned."""
    d, cfg = daemon_env.d, daemon_env.cfg
    monkeypatch.setattr(daemon_mod, "send_macos_notification", MagicMock())
    d._speak_with_optional_barge_in = IppokoDaemon._speak_with_optional_barge_in.__get__(d)
    d._prefix_overlapped_tts, d._manual_listen_event = False, threading.Event()
    d.config.conversation.barge_in = "always"
    d.wake.speech_prob = lambda f: 0.9 if np.abs(f).mean() > 100 else 0.0
    d.registry = ThreadRegistry(cfg)
    d.tts = SpeechSynthesizer(cfg)
    d.tts._kokoro = voice = SilentVoice()
    cfg.tts.engine = "kokoro"
    cfg.tts.kokoro_voice = "bm_george"
    d._on_spoken, d._on_reply = MagicMock(), MagicMock()

    def start(brain: ScriptedBrain) -> SimpleNamespace:
        d.local_brain = brain
        d.t3 = T3CodeClient(cfg, daemon_env.memory, d.registry, local_brain=brain)
        d.t3.prewarm_local_hub = d.t3.prepare_mac_control = MagicMock()
        hub = d.t3._get_local_hub()
        out: list[object] = []

        def run() -> None:
            try:
                out.append(say_turn(d, "How does my day look?"))
            except RuntimeError as exc:
                out.append(exc)

        turn = threading.Thread(target=run, daemon=True)
        turn.start()

        def join() -> object:
            turn.join(5)
            assert out, "the turn never ended"
            assert not [t.name for t in threading.enumerate() if t.name.startswith("hub-reply")], "a worker thread was left behind"
            return out[0]

        return SimpleNamespace(join=join, hub=hub, voice=voice, d=d, brain=brain)

    yield start
    d._turn_cancel.set()  # after a failed test: a worker still writing would keep pytest from exiting


def _history(turn) -> list[str]:  # noqa: ANN001
    return [json.loads(m["content"])["speak"] for m in turn.hub._history if m["role"] == "assistant"]


def test_the_first_sentence_is_said_before_the_reply_is_written(talk) -> None:  # noqa: ANN001
    second, rest = threading.Event(), threading.Event()
    turn = talk(ScriptedBrain('{"speak": "', f"{ONE} Lu", second, f"nch is at one. {THREE[:4]}", rest, f'{THREE[4:]}", "listen_mode": "confirm"}}'))
    d = turn.d
    assert wait_for(lambda: turn.voice.said == [ONE])
    assert turn.brain.writing and d._state == DaemonState.SPEAKING and d._last_assistant_line == ONE
    d._on_spoken.assert_called_once_with(ONE)
    second.set()
    assert wait_for(lambda: turn.voice.said == [ONE, TWO]) and turn.brain.writing
    assert d._last_assistant_line == f"{ONE} {TWO}", "echoes of anything being said are recognized"
    rest.set()
    turn.join()
    assert turn.voice.said == [ONE, TWO, THREE], "nothing is said twice"
    assert _history(turn) == [REPLY] and d._last_assistant_line == REPLY
    d._on_reply.assert_called_once_with(REPLY, "")
    assert d._on_spoken.call_args.args == (REPLY,)
    assert d._listen_ctrl.listen_mode == "confirm" and d._in_session


def test_barge_in_stops_the_model_and_keeps_what_was_said(talk) -> None:  # noqa: ANN001
    turn = talk(ScriptedBrain(f'{{"speak": "{ONE} Lu', threading.Event()))
    assert wait_for(lambda: turn.voice.said == [ONE])
    time.sleep(0.4)  # a barge-in does not count in the first 0.35s
    feed(turn.d, 0.1, 6)
    assert turn.join() is not None, "the user's words start the next turn"
    assert not turn.brain.writing and _history(turn) == [ONE] and turn.d._last_assistant_line == ONE
    turn.d._on_reply.assert_called_once_with(ONE, "")
    assert turn.voice.said == [ONE] and turn.d._in_session and not turn.d._turn_cancel.is_set()


@pytest.mark.parametrize(
    ("barge_in", "message"),
    [
        ("off", {"type": "set_muted", "muted": True}),
        ("off", {"type": "ptt_start"}),
        ("off", {"type": "interrupt"}),
        ("always", {"type": "interrupt"}),
    ],
)
def test_every_way_to_silence_the_reply_stops_the_model(talk, barge_in: str, message: dict) -> None:  # noqa: ANN001
    turn = talk(ScriptedBrain(f'{{"speak": "{ONE} Lu', threading.Event()))
    turn.d.config.conversation.barge_in = barge_in
    assert wait_for(lambda: turn.voice.said == [ONE])
    make_host(turn.d.config, turn.d)._on_message(message)
    assert wait_for(lambda: not turn.brain.writing, 1.0)
    turn.join()
    assert _history(turn) == [ONE] and turn.voice.said == [ONE]


def test_stopping_the_model_does_not_wait_for_a_sentence_being_synthesized(talk) -> None:  # noqa: ANN001
    more, synthesized = threading.Event(), threading.Event()
    turn = talk(ScriptedBrain(f'{{"speak": "{ONE} Lu', more, "nch is at one. Wa", threading.Event()))
    turn.voice.create = lambda text, **_kw: turn.voice.said.append(text) or synthesized.wait(3) and (np.zeros(240), 24000)
    assert wait_for(lambda: turn.voice.said == [ONE])
    more.set()
    time.sleep(0.1)
    turn.d.tts.stop()
    assert wait_for(lambda: not turn.brain.writing, 1.0)
    synthesized.set()
    turn.join()
    assert _history(turn) == [ONE], "the second sentence was written but never reached the voice"


def test_a_crash_while_speaking_stops_the_model(talk) -> None:  # noqa: ANN001
    start = threading.Event()
    turn = talk(ScriptedBrain(start, f'{{"speak": "{ONE} Lu', threading.Event()))
    turn.d._speak_with_optional_barge_in = MagicMock(side_effect=RuntimeError("no speaker"))
    start.set()
    assert isinstance(turn.join(), RuntimeError) and not turn.brain.writing


def test_right_click_before_speech_drops_the_turn(talk) -> None:  # noqa: ANN001
    turn = talk(ScriptedBrain('{"speak": "Your morning is wi', threading.Event()))
    assert wait_for(lambda: turn.brain.writing)
    turn.d.cancel_turn()
    assert turn.join() is None
    assert turn.voice.said == [] and _history(turn) == [] and not turn.brain.writing
    turn.d._on_reply.assert_not_called()


def test_a_click_just_before_the_first_word_still_drops_the_turn() -> None:
    signal, stream = threading.Event(), ReplyStream()
    stream.add([ONE])
    signal.set()
    with cancellable(signal), pytest.raises(TurnCancelled):
        stream.begin()
    assert stream.cut_short() == "", "nothing was said, so the hub rolls the turn back"


def test_right_click_during_speech_does_not_undo_the_turn(talk) -> None:  # noqa: ANN001
    rest = threading.Event()
    turn = talk(ScriptedBrain(f'{{"speak": "{ONE} Lu', rest, 'nch is at one."}'))
    assert wait_for(lambda: turn.voice.said == [ONE])
    turn.d.cancel_turn()
    rest.set()
    turn.join()
    assert turn.voice.said == [ONE, TWO] and _history(turn) == [f"{ONE} {TWO}"]


def test_standby_after_streamed_speech_goes_quiet_and_drops_the_mic(talk) -> None:  # noqa: ANN001
    """The reply is written to its end, so its listen_mode is known, and the user talks over its last sentence."""
    rest, last_sentence = threading.Event(), threading.Event()
    turn = talk(ScriptedBrain('{"speak": "Going quiet now. Ca', rest, 'll me.", "listen_mode": "standby"}'))
    create = turn.voice.create
    turn.voice.create = lambda text, **kw: (text == "Call me." and last_sentence.wait(3), create(text, **kw))[1]
    assert wait_for(lambda: turn.voice.said == ["Going quiet now."])
    rest.set()
    assert wait_for(lambda: turn.d._on_reply.called)
    time.sleep(0.4)
    feed(turn.d, 0.1, 6)
    assert wait_for(turn.d.tts._stop_event.is_set), "the user talked over it"
    last_sentence.set()
    assert turn.join() is None
    assert turn.d.config.conversation.mode == "wake_word" and not turn.d._in_session and turn.d._audio_queue.empty()


def test_silent_standby_stays_silent(talk) -> None:  # noqa: ANN001
    turn = talk(ScriptedBrain(*hub_json("", "standby")))
    assert turn.join() is None
    assert turn.voice.said == [] and turn.d.config.conversation.mode == "wake_word"
    turn.d._on_spoken.assert_not_called()


@pytest.mark.parametrize("plan", ["no plan at all", '{"escalate_build": {"task": "Fix the orb", "project": "ippoko"}}'])
def test_a_reply_without_a_plan_or_with_a_build_is_said_whole(talk, monkeypatch: pytest.MonkeyPatch, plan: str) -> None:  # noqa: ANN001
    monkeypatch.setattr(T3CodeClient, "_run_t3_cli", lambda *_a, **_kw: T3Reply("build-1", "", "running"))
    rest = threading.Event()
    turn = talk(ScriptedBrain(f'{{"speak": "{ONE} {TWO} Wa', rest, 'nt me to block an hour?"}', plan=plan))
    assert wait_for(lambda: turn.brain.writing)
    time.sleep(0.3)
    assert turn.voice.said == [] and turn.d._state == DaemonState.THINKING
    rest.set()
    turn.join()
    assert " ".join(turn.voice.said) == REPLY


@pytest.mark.parametrize(
    ("raw", "said"),
    [
        ('{volume:"down", "speak":"Okay.\n\nQuieter now.","listen_mode":"conversation"}[TOOL_CALLS]\n</s>\n[TOOL_CALLS]', "Okay. Quieter now."),
        ('{"speak": "Want more? Just ask.” }  \n{"listen_mode": "conversation"}', "Want more? Just ask."),
        ('{"speak": "Hi. He said "no way. really" to me. Bye.", "listen_mode": "confirm"}', 'Hi. He said "no way. really" to me. Bye.'),
        ('{"speak": "Sure. {\\"listen_mode\\": \\"standby\\"}", "listen_mode": "conversation"}', "Sure."),
        ('{"speak": "I take notes. For example..." \n"listen_mode": "conversation"}', "I take notes. For example..."),
        ('{"speak": "One. Two.” “checkin_phrase”: “Still there? Hey. You.”}', "One. Two."),
        ('{"speak": "One. Two. Cut off at the token lim', "One. Two. Cut off at the token lim"),
        ('Plain words. {"listen_mode": "conversation"}', "Plain words."),
    ],
)
def test_broken_json_is_never_said_however_it_is_streamed(talk, raw: str, said: str) -> None:  # noqa: ANN001
    end = threading.Event()
    brain = ScriptedBrain(*raw, end)
    brain.repaired = hub_json("The repair used other words. Entirely.") if raw.startswith('{"speak": "Hi. He') else "still not json"
    turn = talk(brain)
    wait_for(lambda: turn.voice.said, 0.5)
    end.set()
    turn.join()
    assert " ".join(turn.voice.said) == said


def test_a_final_reply_that_differs_is_not_said_over_the_first_one(talk) -> None:  # noqa: ANN001
    """A second `speak` key wins when the JSON is parsed."""
    rest = threading.Event()
    turn = talk(ScriptedBrain(f'{{"speak": "{ONE} Lu', rest, 'nch.", "speak": "Your day is full."}'))
    assert wait_for(lambda: turn.voice.said == [ONE])
    rest.set()
    turn.join()
    assert turn.voice.said == [ONE] and _history(turn) == [ONE]
    turn.d._on_reply.assert_called_once_with(ONE, "")


def test_a_model_that_dies_midway_ends_the_reply_there(talk) -> None:  # noqa: ANN001
    die = threading.Event()
    turn = talk(ScriptedBrain(f'{{"speak": "{ONE} Lu', die, RuntimeError("[METAL] Insufficient Memory")))
    assert wait_for(lambda: turn.voice.said == [ONE])
    die.set()
    turn.join()
    assert turn.voice.said == [ONE] and _history(turn) == [ONE]

    turn = talk(ScriptedBrain('{"speak": "Your mor', RuntimeError("[METAL] Insufficient Memory")))
    turn.join()
    assert turn.voice.said[1:] == ["Sorry, my local model hit a snag right now. Try saying that again."]


def test_an_addition_to_a_streamed_reply_is_the_only_thing_said_at_the_end(talk, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    send = T3CodeClient.send_hub_message

    def with_volume(self, *a, **kw) -> T3Reply:  # noqa: ANN001, ANN002, ANN003
        reply = send(self, *a, **kw)
        reply.volume, reply.volume_applied = "up", False
        return reply

    monkeypatch.setattr(T3CodeClient, "send_hub_message", with_volume)
    monkeypatch.setattr(daemon_mod, "adjust_macos_volume", lambda _spec: None)
    rest = threading.Event()
    turn = talk(ScriptedBrain(f'{{"speak": "{ONE} Lu', rest, 'nch is at one."}'))
    assert wait_for(lambda: turn.voice.said == [ONE])
    rest.set()
    turn.join()
    sorry = "Actually, I couldn't change the Mac volume right now."
    assert turn.voice.said == [ONE, TWO, sorry] and turn.d._last_assistant_line == f"{ONE} {TWO} {sorry}"

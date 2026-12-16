from __future__ import annotations

import base64
import json
import os
import queue
import random
import socket
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

import ippoko.daemon as daemon_mod
import ippoko.native_host as native_host_mod
from helpers import FakeBrain, feed, frame, make_daemon, say_turn, synth_phrase, wait_for
from ippoko.audio import is_virtual_device, play_sound, select_input_device
from ippoko.bridge import NativeBridge, get_active_bridge
from ippoko.config import IppokoConfig, load_config, on_setting_change
from ippoko.daemon import DaemonState
from ippoko.local_llm import LocalBrain
from ippoko.memory import MemoryStore
from ippoko.models import effort_option, is_quota_error, resolve, set_model
from ippoko.music import MusicMonitor, NowPlaying, looks_like_music_noise
from ippoko.native_host import NativeHost
from ippoko.registry import ThreadRegistry, TrackedThread
from ippoko.router import ProjectMatch, route_utterance
from ippoko.stt import (
    WhisperEngine,
    contains_wake_word,
    is_cancel_phrase,
    is_goodbye_phrase,
    is_stray_filler,
    split_at_stop_phrase,
    strip_leading_wake_word,
)
from ippoko.t3_client import ListenControl, T3CodeClient, T3Reply, _listen_control_from_output
from ippoko.tts import (
    VOICE_PRESETS,
    SpeechSynthesizer,
    extract_emojis,
    resolve_voice_settings,
    sanitize_for_speech,
    soften_backchannel,
    split_sentences,
)
from ippoko.voice_settings import apply_setting, parse_settings
from ippoko.wake import FRAME_SAMPLES, SAMPLE_RATE, HybridWakeDetector


def _copy_real_config(tmp_path: Path) -> Path:
    path = tmp_path / "config.toml"
    path.write_text((Path(__file__).resolve().parents[1] / "config.example.toml").read_text(encoding="utf-8"), encoding="utf-8")
    return path


def test_virtual_audio_filtering(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("Background Music", "BlackHole 2ch", "LoomAudioDevice"):
        assert is_virtual_device(name)
    assert not is_virtual_device("MacBook Pro Microphone")
    fake_devices = [
        {"name": "BlackHole 2ch", "max_input_channels": 2, "default_samplerate": 48000.0},
        {"name": "MacBook Pro Microphone", "max_input_channels": 1, "default_samplerate": 48000.0},
    ]
    import ippoko.audio as audio_mod

    monkeypatch.setattr(audio_mod.sd, "query_devices", lambda: fake_devices)
    idx, name, _sr = select_input_device("")
    assert idx == 1 and name == "MacBook Pro Microphone"
    assert not is_virtual_device(name), f"Expected physical mic, got {name}"


def test_stt_text_helpers_and_renaming() -> None:
    assert contains_wake_word("Hey Dopa") and contains_wake_word("Dopa, remind me to eat")
    assert contains_wake_word("Hey Mika, what's up?", assistant_name="Mika")
    assert not contains_wake_word("Hello world", assistant_name="Mika")
    for heard in ("make", "make a sandwich", "the maker said", "makeup", "give me a picture", "Mike's mic"):
        assert not contains_wake_word(heard, assistant_name="Mika"), heard
    assert strip_leading_wake_word("A Dopa. Dopa. How are you doing?") == "How are you doing?"
    assert strip_leading_wake_word("Hey Mika, plan my afternoon", assistant_name="Mika") == "plan my afternoon"
    assert split_at_stop_phrase("Remind me to call mom at 3pm, over and out.") == (True, "Remind me to call mom at 3pm")
    assert split_at_stop_phrase("what's on my schedule over now?") == (True, "what's on my schedule")
    assert is_cancel_phrase("Hey Mika, never mind.", assistant_name="Mika")
    assert is_goodbye_phrase("Thanks Mika!", assistant_name="Mika") and is_goodbye_phrase("That's all for now")
    assert not is_goodbye_phrase("Thanks, can you also build a landing page?")
    assert is_stray_filler("Yeah.") and not is_stray_filler("Yeah, let's build that app")


def test_tts_presets_blending_and_backchannels(tmp_path: Path) -> None:
    raw = "## Plan\n- **Step 1:** Open `goals.md` — right now\nCheck [T3](https://app.t3.codes)\n```python\nprint(1)\n```"
    clean = sanitize_for_speech(raw)
    assert "```" not in clean and "https://" not in clean and "—" not in clean
    assert len(split_sentences(raw)) >= 1

    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.tts.voice_preset, cfg.tts.kokoro_voice = "anime", ""
    spec, speed, lang = resolve_voice_settings(cfg)
    assert "+" in spec and speed > 1.0 and lang == "en-us"
    assert "anime" in VOICE_PRESETS and "anime_warm" in VOICE_PRESETS

    tts = SpeechSynthesizer(cfg)
    fake_kokoro = MagicMock()
    fake_kokoro.get_voice_style.side_effect = lambda _name: np.ones(4, dtype=np.float32)
    fake_kokoro.create.return_value = (np.ones(2400, dtype=np.float32) * 0.2, 24000)
    tts._kokoro = fake_kokoro
    tts.warmup_backchannels()
    assert "mm_hmm" not in tts._backchannel_cache and "right" in tts._backchannel_cache
    assert tts._backchannel_cache["right"][0].size > 1000


def test_music_monitor_and_noise_filter() -> None:
    for noise in ("♪ ♪", "[Music]", "la la la la la"):
        assert looks_like_music_noise(noise)
    assert not looks_like_music_noise("Hey, what's on my schedule today?")

    mon = MusicMonitor(enabled=True, occasional_comments=True, cooldown_minutes=30, comment_chance=1.0)
    mon._cached = NowPlaying(playing=True, artist="Red Hot Chili Peppers", track="Scar Tissue", app="Spotify")
    mon._last_poll = datetime(2026, 11, 29, 10, 0)

    def check(minute: int):
        return mon.check_for_comment_opportunity(now=datetime(2026, 11, 29, 10, minute), rng=random.Random(1))

    hit1 = check(0)  # first time seeing the track: a comment opportunity
    assert hit1 is not None and hit1.artist == "Red Hot Chili Peppers"
    assert check(2) is None  # same track again: no duplicate comment
    mon._cached = NowPlaying(playing=True, artist="Daft Punk", track="Voyager", app="Spotify")
    assert check(10) is None  # different track within the cooldown: suppressed
    mon._cached = NowPlaying(playing=True, artist="Radiohead", track="Jigsaw Falling Into Place", app="Spotify")
    mon._last_poll = datetime(2026, 11, 29, 10, 45)
    hit2 = check(45)  # different track after the cooldown: fires
    assert hit2 is not None and hit2.artist == "Radiohead"


def test_structured_output_schema_and_t3_commands(tmp_path: Path) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    client = T3CodeClient(cfg, MemoryStore(cfg), ThreadRegistry(cfg))
    cmd_hub = client.build_start_command(use_output_schema=True)
    assert "thought_level=low" in cmd_hub and "--output-schema" in cmd_hub
    assert cfg.reply_schema_path.exists()

    speak, ctrl = _listen_control_from_output(
        {
            "speak": "What's the first thing on your mind today?", "listen_mode": "extended_think",
            "session_timeout_sec": 180, "pause_tolerance_sec": 4.2, "checkin_phrase": "Still thinking it through?",
        },
        cfg,
    )
    assert speak == "What's the first thing on your mind today?"
    assert ctrl.listen_mode == "extended_think" and ctrl.session_timeout_sec == 180
    assert abs(ctrl.pause_tolerance_sec - 4.2) < 0.01 and "Still thinking" in ctrl.checkin_phrase


def test_smart_three_tier_routing_and_context_switching(tmp_path: Path) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.assistant.name = "Mika"
    cfg.projects = {"web app": str(tmp_path / "web-app"), "cli tool": str(tmp_path / "cli-tool")}
    mem, reg = MemoryStore(cfg), ThreadRegistry(cfg)
    now = datetime(2026, 11, 29, 10, 15)

    def route(said: str, brain=None):
        return route_utterance(said, cfg, reg, now=now, local_brain=brain)

    assert route("What time is it?").action == "hub_chat", "the hub's model answers, not a phrase match"
    # Being awake is judged by the hub from context, never matched locally on words like "good morning"
    for said in ("Okay I'm up", "Good morning Mika", "I'm not sick. I just said good morning."):
        assert route(said).tier == "low"
        assert mem.load_state().awake_confirmed_date is None
    assert route("Help me make a schedule for today").tier == "low"
    assert route("Help me build a morning routine").tier == "low"

    # Builds are judged by the local model (stubbed here), never by keywords alone
    assert route("In web app, fix the hero spacing").action == "hub_chat"
    brain = MagicMock()
    brain.classify_route.return_value = ("high", "")
    d_proj = route("In web app, fix the hero spacing", brain)
    assert d_proj.tier == "high" and d_proj.action == "spawn_build"
    assert d_proj.project is not None and d_proj.project.name == "web app"

    reg.register_thread(TrackedThread(
        thread_id="thread:web-123", title="Build: hero spacing", role="build", project_name="web app",
        project_path=str(tmp_path / "web-app"), thought_level="high", status="completed",
    ))
    assert route("Switch to web app").action == "hub_chat"
    assert reg.get_focus(now=now) is None, "only the model moves focus, never a phrase"
    reg.set_focus("thread:web-123", now=now)
    assert route("Back to Mika").target_thread.thread_id == "thread:web-123", "a focused thread hears everything"
    assert reg.get_focus(now=now).thread_id == "thread:web-123"


@pytest.mark.integration
def test_local_qwen3_turn_gate_real_model(tmp_path: Path) -> None:
    """Verify real local Qwen3-VL-4B-Instruct-4bit turn-gating, music ignoring & music comment."""
    brain = LocalBrain(IppokoConfig(root_dir=tmp_path))
    assert brain.warmup(), "Qwen3-VL-4B local MLX model failed to load"
    rhcp = NowPlaying(playing=True, artist="Red Hot Chili Peppers", track="Under the Bridge", app="Spotify")
    for text, kw, expected in (
        # Incomplete thought, then a complete question
        ("The first thing is", dict(in_session=True, listen_mode="extended_think", last_assistant_line="What's first?",
                                    speech_sec=1.5, pause_sec=1.5), "WAIT"),
        ("What's on my schedule today?", dict(in_session=True, listen_mode="conversation", speech_sec=2.2, pause_sec=1.8), "SEND"),
        # An RHCP lyric while RHCP plays (not in session) is ignored; addressing the assistant over music is sent
        ("Under the bridge downtown is where I drew some blood",
         dict(in_session=False, speech_sec=3.0, pause_sec=1.5, now_playing=rhcp), "IGNORE"),
        ("Hey Dopa, remind me to call Mom at three.", dict(in_session=False, speech_sec=2.8, pause_sec=1.6, now_playing=rhcp), "SEND"),
    ):
        got = brain.evaluate_turn(text, assistant_name="Dopa", **kw)
        assert got.action == expected, f"Expected {expected} for {text!r}, got {got}"
    quip = brain.generate_music_comment(rhcp, assistant_name="Dopa", personality="blunt_friend")  # 0 cloud tokens
    assert len(quip) > 8, f"Expected non-empty music comment, got {quip!r}"


@pytest.mark.integration
@pytest.mark.parametrize("name", ["Dopa", "Mika"])
def test_local_wake_detection_custom_and_default_name(name: str, tmp_path: Path) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    det = HybridWakeDetector(cfg.wake, WhisperEngine(cfg.stt), assistant_name=name)
    audio = synth_phrase(f"Hey {name}", pad_sec=0.6)
    events = (
        det.process_frame(audio[start : start + FRAME_SAMPLES], now=100.0 + 0.08 * i)
        for i, start in enumerate(range(0, len(audio) - FRAME_SAMPLES, FRAME_SAMPLES))
    )
    assert any(ev is not None for ev in events), f"Failed to wake on 'Hey {name}'"


@pytest.mark.integration
def test_room_noise_never_wakes_mika_via_prompt_echo(tmp_path: Path) -> None:
    """Real Whisper: primed with 'Hey Mika. Mika.', it transcribes brown noise as 'Mika.' (the 11:57 AM standby exit)."""
    cfg = IppokoConfig(root_dir=tmp_path)
    whisper = WhisperEngine(cfg.stt)
    det = HybridWakeDetector(cfg.wake, whisper, assistant_name="Mika")
    rng = np.random.default_rng(0)
    echoed = 0
    for seconds in (0.85, 1.1, 1.35):
        x = np.cumsum(rng.standard_normal(int(16000 * seconds)))
        x -= np.convolve(x, np.ones(400) / 400, "same")
        noise = (x / np.sqrt(np.mean(x**2)) * 0.02).astype(np.float32)
        echoed += "Mika" in whisper.transcribe(noise, initial_prompt="Hey Mika. Mika.")
        det._speech_frames = list(noise[: len(noise) // FRAME_SAMPLES * FRAME_SAMPLES].reshape(-1, FRAME_SAMPLES))
        assert det._check_speech_buffer(100.0 + seconds, keep_buffer=True) is None, f"noise woke Mika ({seconds}s)"
    assert echoed, "precondition: the prompted pass alone does echo 'Mika.' on this noise"


def test_native_bridge_protocol() -> None:
    """Fake the Swift Ippoko.app side of both Unix sockets and check frames + play_pcm round-trip."""
    short = Path(tempfile.mkdtemp(prefix="jb", dir="/tmp"))  # AF_UNIX paths must be < 104 bytes
    paths = {"audio": str(short / "a.sock"), "ctrl": str(short / "c.sock")}
    servers = {}
    for key, path in paths.items():
        servers[key] = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        servers[key].bind(path)
        servers[key].listen(1)

    def accept() -> tuple[socket.socket, socket.socket]:
        return servers["ctrl"].accept()[0], servers["audio"].accept()[0]

    def send(conn: socket.socket, msg: dict) -> None:
        conn.sendall(json.dumps(msg).encode() + b"\n")

    bridge = NativeBridge(paths["audio"], paths["ctrl"])
    received: list[np.ndarray] = []
    got_frame = threading.Event()
    msgs: list[dict] = []
    bridge.on_audio_frame = lambda f: (received.append(f), got_frame.set())
    bridge.on_message = msgs.append
    t = threading.Thread(target=bridge.connect, daemon=True)
    t.start()
    ctrl_conn, audio_conn = accept()
    t.join(timeout=5)
    assert get_active_bridge() is bridge

    # Swift -> Python: one 80ms float32 frame + aec status
    sent = (np.arange(FRAME_SAMPLES, dtype=np.float32) / FRAME_SAMPLES).astype("<f4")
    audio_conn.sendall(sent.tobytes())
    send(ctrl_conn, {"type": "aec_status", "enabled": True, "mic": "MacBook Pro Microphone"})
    assert got_frame.wait(3), "no audio frame received"
    assert np.allclose(received[0], sent)
    assert wait_for(lambda: bridge.aec_active, 1.0) and bridge.mic_name == "MacBook Pro Microphone"
    assert msgs and msgs[0]["type"] == "aec_status"

    # Python -> Swift: blocking play waits for playback_done
    clip = np.linspace(-0.5, 0.5, 2400, dtype=np.float32)
    done = threading.Event()
    threading.Thread(target=lambda: (bridge.play(clip, 24000, blocking=True), done.set()), daemon=True).start()
    buf = b""
    while b"\n" not in buf:
        buf += ctrl_conn.recv(65536)
    msg = json.loads(buf.split(b"\n", 1)[0])
    assert msg["type"] == "play_pcm" and msg["sample_rate"] == 24000 and msg["speech"] is True
    assert np.allclose(np.frombuffer(base64.b64decode(msg["b64_f32"]), dtype="<f4"), clip)
    assert not done.wait(0.2), "play() returned before playback_done"
    send(ctrl_conn, {"type": "playback_done", "id": msg["id"]})
    assert done.wait(3), "play() never unblocked"

    # A chime is marked so the avatar doesn't mouth it
    threading.Thread(target=play_sound, args=("chime",), daemon=True).start()
    buf = b""
    while b"\n" not in buf:
        buf += ctrl_conn.recv(1 << 20)
    assert json.loads(buf.split(b"\n", 1)[0])["speech"] is False

    # Kokoro TTS routes through the bridge: one play_pcm per sentence, speak() waits for the last one
    tts = SpeechSynthesizer(IppokoConfig(root_dir=short))
    fake_kokoro = MagicMock()
    fake_kokoro.create.return_value = (np.linspace(-0.2, 0.2, 2400, dtype=np.float32), 24000)
    tts._kokoro = fake_kokoro
    speech = (
        "Good morning, it is seven o'clock and the sun is already up over the city. "
        "You told me yesterday that today is the day you finally ship the voice assistant, so let's get moving!"
    )
    expected = len(split_sentences(speech))
    assert expected >= 2
    acked: list[str] = []

    def fake_swift_player() -> None:
        pending = b""
        while len(acked) < expected:
            pending += ctrl_conn.recv(1 << 20)
            while b"\n" in pending:
                line, pending = pending.split(b"\n", 1)
                if (m := json.loads(line)).get("type") == "play_pcm":
                    acked.append(m["id"])
                    send(ctrl_conn, {"type": "playback_done", "id": m["id"]})

    threading.Thread(target=fake_swift_player, daemon=True).start()
    t0 = time.monotonic()
    tts.speak(speech)
    assert len(acked) == expected, f"expected {expected} sentence clips via bridge, got {len(acked)}"
    assert time.monotonic() - t0 < 20

    # Ippoko.app re-execs itself (mic change / AEC toggle): Python keeps running and reconnects
    reconnected = threading.Event()
    bridge.on_reconnect = reconnected.set
    ctrl_conn.close()
    audio_conn.close()
    ctrl_conn, audio_conn = accept()
    assert reconnected.wait(5), "bridge did not reconnect after Ippoko.app restart"
    assert get_active_bridge() is bridge and bridge.connected
    got_frame.clear()
    audio_conn.sendall(sent.tobytes())
    assert got_frame.wait(3), "no audio after reconnect"

    # Ippoko.app quitting for good: after the reconnect window the bridge closes and reports it
    gone = threading.Event()
    bridge.on_disconnect, bridge.reconnect_timeout_sec = gone.set, 0.5
    for srv in servers.values():
        srv.close()
    for path in paths.values():
        os.unlink(path)
    ctrl_conn.close()
    audio_conn.close()
    assert gone.wait(5), "bridge never gave up after Ippoko.app quit"
    assert get_active_bridge() is None
    short.rmdir()


def test_native_bridge_reconnects_audio_alone_while_control_stays_up() -> None:
    """Ippoko.app drops only audio.sock (a stalled send): Python must reconnect it, not go deaf behind a live ctrl.sock."""
    short = Path(tempfile.mkdtemp(prefix="jb", dir="/tmp"))  # AF_UNIX paths must be < 104 bytes
    paths = {"audio": str(short / "a.sock"), "ctrl": str(short / "c.sock")}
    servers = {}
    for key, path in paths.items():
        servers[key] = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        servers[key].bind(path)
        servers[key].listen(4)
        servers[key].settimeout(5)

    bridge = NativeBridge(paths["audio"], paths["ctrl"])
    received: list[np.ndarray] = []
    got_frame, reconnected, gone = threading.Event(), threading.Event(), threading.Event()
    bridge.on_audio_frame = lambda f: (received.append(f), got_frame.set())
    bridge.on_reconnect, bridge.on_disconnect = reconnected.set, gone.set
    t = threading.Thread(target=bridge.connect, daemon=True)
    t.start()
    ctrl_conn, audio_conn = servers["ctrl"].accept()[0], servers["audio"].accept()[0]
    t.join(timeout=5)

    def frame(value: float) -> np.ndarray:
        return np.full(FRAME_SAMPLES, value, dtype="<f4")

    def audio_threads() -> int:
        return sum(th.name == "bridge-audio" and th.is_alive() for th in threading.enumerate())

    try:
        audio_conn.close()
        audio_conn = servers["audio"].accept()[0]
        audio_conn.sendall(frame(0.25).tobytes())
        assert got_frame.wait(3), "no audio after audio.sock alone was reconnected"
        assert np.allclose(received[-1], 0.25)
        assert bridge.connected and not reconnected.is_set() and not gone.is_set()
        assert wait_for(lambda: audio_threads() == 1, 1.0)

        # An app restart closes ctrl.sock right after audio.sock: only the full relink may dial the new server
        audio_conn.close()
        ctrl_conn.close()
        ctrl_conn, audio_conn = servers["ctrl"].accept()[0], servers["audio"].accept()[0]
        assert reconnected.wait(5), "bridge did not relink after the app restart"
        got_frame.clear()
        audio_conn.sendall(frame(0.5).tobytes())
        assert got_frame.wait(3), "no audio after the app restart"
        assert np.allclose(received[-1], 0.5)
        servers["audio"].settimeout(0.5)
        with pytest.raises(TimeoutError):
            servers["audio"].accept()
        assert audio_threads() == 1 and not gone.is_set()
    finally:
        bridge.close()
        ctrl_conn.close()
        audio_conn.close()
        for srv in servers.values():
            srv.close()
        for path in paths.values():
            os.unlink(path)
        short.rmdir()
    assert wait_for(lambda: audio_threads() == 0, 1.0), "audio thread outlived close()"


def test_listening_toggle_push_to_talk_and_settings_messages(tmp_path: Path) -> None:
    """Listening gate, hold-to-talk capture, and Settings/hotkey control messages (no models needed)."""
    cfg_path = _copy_real_config(tmp_path)
    cfg = load_config(str(cfg_path))
    states: list[DaemonState] = []
    d = make_daemon(
        cfg, _audio_queue=queue.Queue(maxsize=600), _in_session=True, _state=DaemonState.SESSION,
        _input_name="Test Mic", whisper=MagicMock(), _on_state=lambda st, _detail: states.append(st),
    )
    d.whisper.transcribe.return_value = "remind me to call mom"

    # Toggle off: deaf, session closed, state shows listening_off; sessions can't reopen while off
    d.set_listening(False)
    assert not d.listening_enabled and not d._in_session and states[-1] == DaemonState.LISTENING_OFF
    d._open_session(ListenControl(listen_mode="conversation"))
    assert not d._in_session, "reply must not open a hands-free session while listening is off"

    # Hold-to-talk: press interrupts TTS, capture runs until release, then sends with full transcription
    d.ptt_start()
    assert d._ptt_held.is_set() and d._ptt_requested.is_set()
    d.tts.stop.assert_called()
    feed(d, 0.05, 10)  # 0.8s of "speech"
    threading.Timer(0.3, d.ptt_end).start()
    t0 = time.monotonic()
    assert d._listen_push_to_talk(prefix_audio=frame(0.0)) == ("remind me to call mom", "push_to_talk")
    assert 0.3 <= time.monotonic() - t0 < 2.0
    sent_audio = d.whisper.transcribe.call_args[0][0]
    assert sent_audio.size >= 11 * FRAME_SAMPLES

    # A tap shorter than 0.3s is dropped instead of sending noise to the cloud
    d._ptt_held.clear()
    assert d._listen_push_to_talk(prefix_audio=np.zeros(int(SAMPLE_RATE * 0.1), dtype=np.float32))[1] == "ptt_too_short"

    d._state = DaemonState.LISTENING_OFF  # turn finished; toggling never overrides a busy state mid-turn
    d.set_listening(True)
    assert d.listening_enabled and states[-1] == DaemonState.IDLE

    # Everything said aloud is reported (orb tooltip: "[name]: [what was said]")
    spoken: list[str] = []
    d._on_spoken, d._audio_queue, cfg.conversation.barge_in = spoken.append, queue.Queue(), "off"
    d._speak_with_optional_barge_in("Still there?")
    assert spoken == ["Still there?"] and d.tts.speak.call_args[0][0] == "Still there?"

    # NativeHost: messages before the daemon exists are queued; afterwards routed to the daemon
    host = NativeHost(cfg, "/tmp/unused-a.sock", "/tmp/unused-c.sock")
    host.bridge.send = MagicMock()
    host._on_message({"type": "set_listening", "enabled": False})
    assert host._pending and host._pending[0]["type"] == "set_listening"
    host.daemon = mock_d = MagicMock()
    for m in host._pending:
        host._on_message(m)
    mock_d.set_listening.assert_called_with(False)
    host._on_message({"type": "ptt_start"})
    host._on_message({"type": "ptt_end"})
    mock_d.ptt_start.assert_called_once()
    mock_d.ptt_end.assert_called_once()

    cfg.conversation.mode = "always_on"
    host._on_message({"type": "cycle_mode"})
    mock_d.set_mode.assert_called_with("session", source="app hotkey")
    host._on_message({"type": "set_name", "name": "  Nova  "})
    assert cfg.assistant.name == "Nova" and load_config(str(cfg_path)).assistant.name == "Nova"
    mock_d.t3.reset_thread.assert_called()


def test_backchannels_are_murmured_and_sparse() -> None:
    sr = 24000
    clip = (0.3 * np.sin(2 * np.pi * 220 * np.arange(int(sr * 0.5)) / sr)).astype(np.float32)
    soft = soften_backchannel(clip, sr, volume=0.45, semitones=-1.5)
    rms = lambda a: float(np.sqrt(np.mean(np.square(a))))  # noqa: E731
    assert 20 * np.log10(rms(soft) / rms(clip)) < -6.0  # clearly quieter than speech
    assert soft.size > clip.size * 1.05  # pitched down / slightly slower
    assert abs(soft[0]) < 1e-4  # soft onset, no click
    conv = load_config(None).conversation
    assert conv.backchannel_min_speech_sec >= 15 and conv.backchannel_min_gap_sec >= 30
    assert conv.backchannel_min_pause_sec >= 3.0


@pytest.mark.parametrize(
    ("text", "spoken"),
    [
        ("Oh, very clever 😏 — now get up!", "Oh, very clever, now get up!"),
        ("Nice work 👍🏽! Ship it 🚀", "Nice work! Ship it"),
        ("Price is 2 → 3", "Price is 2 to 3"),
        ("Plain sentence, no emoji.", "Plain sentence, no emoji."),
    ],
)
def test_emojis_are_not_spoken(text: str, spoken: str) -> None:
    assert sanitize_for_speech(text) == spoken


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        ("Oh, very clever 😏 — now get up!", ["😏"]),
        ("Pair up 👨\u200d💻 and go 🇺🇦", ["👨\u200d💻", "🇺🇦"]),
        ("Done ✅ ⭐", ["✅", "⭐"]),
        ("Copyright © 2026™, step → next ✓", []),
    ],
)
def test_emojis_are_shown(text: str, shown: list[str]) -> None:
    assert extract_emojis(text) == shown


def test_music_comments_setting_message(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IPPOKO_HOME", str(tmp_path))
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text("[music]\noccasional_comments = true\n", encoding="utf-8")
    cfg = load_config(str(cfg_path))
    assert cfg.music.occasional_comments is True
    d = make_daemon(cfg, music=MusicMonitor(settings=cfg.music))
    host = NativeHost(cfg, str(tmp_path / "audio.sock"), str(tmp_path / "ctrl.sock"))
    host._push_state = lambda: None  # status push to the Swift app; not what this test checks
    host.daemon = d
    for enabled in (False, True):
        host._on_message({"type": "set_music_comments", "enabled": enabled})
        assert d.music.occasional_comments is enabled, "the running daemon follows right away"
        assert load_config(str(cfg_path)).music.occasional_comments is enabled, "and the choice survives a restart"


def test_dead_mic_is_announced_not_silent(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ippoko.app gave up on a mic that sends nothing: say so out loud and post a notification."""
    notes: list[tuple[str, str]] = []
    monkeypatch.setattr(native_host_mod, "send_macos_notification", lambda title, msg, *a, **k: notes.append((title, msg)))
    host = NativeHost(load_config(None), "/tmp/x-audio.sock", "/tmp/x-ctrl.sock")
    host.bridge.send, host.daemon = MagicMock(), MagicMock()
    host._on_message({"type": "mic_dead", "mic": "MacBook Pro Microphone"})
    assert notes and "coreaudiod" in notes[0][1]
    wait_for(lambda: host.daemon.tts.speak.called, 0.5)
    assert "can't hear your microphone" in host.daemon.tts.speak.call_args[0][0]


def test_model_catalog_switching_and_provider_options(tmp_path: Path) -> None:
    """AI model selection: voice intents, CLI aliases, per-provider reasoning option, quota detection."""
    assert resolve("claudeAgent/claude-haiku-5-5").model == "claude-haiku-5-5"
    assert resolve("gpt astra").model == "gpt-6.2-astra"
    assert resolve("opus 5.5").model == "claude-opus-5-5"
    assert resolve("nonsense") is None

    # Each provider gets its own reasoning option name
    assert effort_option("claudeAgent", "low") == "effort=low"
    assert effort_option("codex", "high") == "reasoningEffort=high"
    assert effort_option("antigravity_gemini", "low") == "thought_level=low"
    assert effort_option("antigravity_gemini", "xhigh") == "thought_level=high"
    assert effort_option("cursor", "low") is None

    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text('[t3]\nprovider = "antigravity_gemini"\nmodel = "gemini-4-neon"\n', encoding="utf-8")
    cfg = load_config(str(cfg_path))
    assert set_model(cfg, resolve("sonnet")) is True
    assert set_model(cfg, resolve("sonnet")) is False
    text = cfg_path.read_text(encoding="utf-8")
    assert 'provider = "claudeAgent"' in text and 'model = "claude-sonnet-5-5"' in text

    client = T3CodeClient(cfg, MagicMock(), MagicMock())
    cmd = client.build_start_command(thought_level="low")
    i = cmd.index("--provider")
    assert cmd[i + 1 : i + 4] == ["claudeAgent", "--model", "claude-sonnet-5-5"]
    assert cmd[cmd.index("--option") + 1] == "effort=low"
    set_model(cfg, resolve("terra"))
    cmd = client.build_start_command(thought_level="high")
    assert cmd[cmd.index("--option") + 1] == "reasoningEffort=high"

    assert is_quota_error("T3 Code error: Individual quota reached. Please upgrade your subscription")
    assert not is_quota_error("connection refused")


def _settings(cmds) -> list[tuple[str, str]]:  # noqa: ANN001
    return [(c.setting, c.value) for c in cmds]


@pytest.fixture()
def mika_cfg() -> IppokoConfig:
    cfg = load_config(None)
    cfg.assistant.name = "Mika"
    return cfg


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Switch model to Claude Opus.", ("model", "opus")),
        ("switch model to Claude Sonat", ("model", "sonnet")),
        ("Switch to a GPT solve.", ("model", "sol")),
        ("Switch model to GPT Soul, S-O-L.", ("model", "sol")),
        ("use GPT astro instead", ("model", "astra")),
        ("switch model to Gemini Nia", ("model", "neon")),
        ("switch model to carbon", ("model", "carbon")),
        ("Switch to quads on it.", ("model", "sonnet")),
        ("Hey Mika, please switch to Terra", ("model", "terra")),
        ("change to GPT 6.1 Terra", ("model", "terra")),
        ("switch voice to cozy", ("voice", "cozy")),
        ("Change voice to anime warm.", ("voice", "anime_warm")),
        ("change your voice to the British guy", ("voice", "ippoko")),
        ("use the soft anime voice", ("voice", "anime_soft")),
        ("switch to a different voice", ("voice", "next")),
        ("Switch mode to wake, also known as prompt.", ("mode", "wake_word")),
        ("switch mode to session", ("mode", "session")),
        ("switch mode to all this on", ("mode", "always_on")),
        ("switch to always-on", ("mode", "always_on")),
        ("stop listening", ("listening", "off")),
        ("mute yourself", ("mute", "on")),
        ("stop saying mm-hmm", ("backchannels", "off")),
        ("turn off music comments", ("music_comments", "off")),
        ("disable the morning pestering", ("morning_pester", "off")),
        ("talk a bit faster", ("speed", "faster")),
        ("set build reasoning to max", ("build_reasoning", "max")),
        ("switch personality to cozy pal", ("personality", "cozy_pal")),
        ("change your name to Nova", ("name", "Nova")),
        ("Switch model to cloth opus.", ("model", "opus")),
        ("Switch model to clods on it.", ("model", "sonnet")),
        ("Switch model to cords on it.", ("model", "sonnet")),
        ("Switch model to cloud-oppress.", ("model", "opus")),
        ("Switch model to GPT saw.", ("model", "sol")),
        ("Switch mode to all was on.", ("mode", "always_on")),
        ("switch model to llama", ("model", "")),  # unknown value: answered locally, never sent to the cloud
    ],
)
def test_voice_settings_grammar_needs_no_model(mika_cfg: IppokoConfig, text: str, expected: tuple[str, str]) -> None:
    """Spoken settings: exact phrases and real Whisper mishearings need no model."""
    assert _settings(parse_settings(text, mika_cfg)) == [expected]


@pytest.mark.parametrize(
    "text",
    [
        "switch to the web app",
        "switch back to Ippoko",
        "switch to dark mode",
        "switch careers",
        "what's on my schedule",
        "use the opus of Bach as a reference",
        "switch to opus and fix the website",
        "change the voice of the landing page copy",
        "change the model to include a user id field",
        "stop listening to that song",
        "stop pestering me",
        "For this project I want you to add local model triggered settings changes, so if I say switch model to opus you do it",
    ],
)
def test_voice_settings_grammar_leaves_everything_else_untouched(mika_cfg: IppokoConfig, text: str) -> None:
    assert parse_settings(text, mika_cfg) == []


def test_voice_settings_guards(mika_cfg: IppokoConfig) -> None:
    cfg = mika_cfg
    assert _settings(parse_settings("switch model to opus and voice to cozy", cfg)) == [("model", "opus"), ("voice", "cozy")]
    # Local model answers are only trusted when they name a listed value AND the words are about that setting
    ok = FakeBrain(settings="voice=bro")
    assert _settings(parse_settings("can you sound like a guy", cfg, ok)) == [("voice", "bro")] and ok.asked["settings"] == 1
    for text, answer in (
        ("what's up", "backchannels=on"),
        ("stop speaking over me", "backchannels=on"),  # asked, but the words say nothing about backchannels
        ("I'd like to set up a session", "mode=session"),
        ("stop reminding me to drink water", "checkins=off"),
        ("switch to the GPT one for coding", "model=opus"),  # wrong vendor
        ("switch your voice to something nice", "voice=morgan"),  # not a real value
        ("switch to the website thread", "model=opus"),  # content words: model never consulted
        ("switch model to zebra crossing", "model=terra"),  # guess that sounds nothing like what was said
    ):
        got = parse_settings(text, cfg, FakeBrain(settings=answer))
        assert all(not c.value for c in got), (text, got)
    unused = FakeBrain(settings="voice=bro")
    assert parse_settings("what should I eat for lunch", cfg, unused) == [] and unused.asked["settings"] == 0
    # ...and nothing here could name a model, so the local model isn't asked about a model switch either
    assert unused.asked["model"] == 0


@pytest.mark.parametrize(
    ("text", "answer", "expected"),
    [
        ("Changed the model to quad opus.", "model=opus", ("model", "opus")),  # past tense + Claude misheard
        ("changed the model to quad opus", "model=unknown: quad opus", ("model", "opus")),
        ("go with the hiker one", "model=haiku", ("model", "haiku")),
        ("make yourself run on GPT soul", "model=unknown: soul", ("model", "sol")),
        ("could we go with the llama model from now on", "model=unknown: llama", ("model", "")),
        ("changed the model to zebra crossing", "model=terra", ("model", "")),  # guessed name: say we don't have it
        ("swap yourself over to the GPT one", "model=opus", ("model", "")),  # wrong vendor
        ("which model are you on", "none", None),
        ("the opus of Bach is great", "none", None),
        ("changed the model to quad opus", "", None),  # local model unavailable: falls through exactly as before
    ],
)
def test_model_switch_is_judged_by_local_model_not_keywords(text: str, answer: str, expected: tuple | None) -> None:
    """Any phrasing the local model judges to be a model switch is handled on-device, never routed to the cloud."""
    brain = FakeBrain(model=answer)
    got = parse_settings(text, load_config(None), brain)
    assert _settings(got) == ([expected] if expected else [])
    assert brain.asked["model"] == 1


def test_voice_settings_apply_live_and_never_reach_cloud(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A spoken settings change updates config.toml + the running daemon, without a single T3 Code call."""
    cfg_path = _copy_real_config(tmp_path)
    cfg = load_config(str(cfg_path))
    cfg.t3.provider, cfg.t3.model = "claudeAgent", "claude-sonnet-5-5"
    cfg.conversation.mode, cfg.tts.voice_preset, cfg.assistant.name = "wake_word", "anime_warm", "Mika"
    monkeypatch.setattr(daemon_mod, "play_sound", MagicMock())
    d = make_daemon(cfg, local_brain=FakeBrain(), _on_changed=MagicMock(), _speak_with_optional_barge_in=MagicMock(return_value=None))
    on_setting_change(cfg, d._on_setting_changed)  # as IppokoDaemon.__init__ does

    def say(text: str) -> str:
        say_turn(d, text, wake=True)
        return d._speak_with_optional_barge_in.call_args[0][0]

    def saved() -> IppokoConfig:
        return load_config(str(cfg_path))

    assert "Claude Opus 5.5" in say("Mika, switch model to Claude Opus.")
    assert saved().t3.model == "claude-opus-5-5"
    d.t3.reset_thread.assert_not_called()
    assert "already" in say("switch to opus")

    say("switch voice to cozy")
    assert saved().tts.voice_preset == "cozy"
    d.tts.warmup_backchannels.assert_called()

    say("switch mode to all this on")
    assert saved().conversation.mode == "always_on" and d._in_session
    say("switch mode to wake word")
    assert saved().conversation.mode == "wake_word" and not d._in_session

    for text in ("turn off backchannels", "talk faster", "turn off music comments"):
        say(text)
    after = saved()
    assert after.conversation.backchannels_enabled is False and after.music.occasional_comments is False
    assert after.tts.kokoro_speed > 1.0 and cfg.music.occasional_comments is False

    assert "don't have a model called llama" in say("switch model to llama")

    # The exact transcript that used to leak to the cloud: past tense + "quad" for Claude
    d.local_brain = FakeBrain(model="model=fable")
    assert "Claude Fable 5.2" in say("changed the model to quad fable.")
    assert saved().t3.model == "claude-fable-5-2"
    d.local_brain = FakeBrain(model="model=unknown: mistral")
    assert "don't have a model called mistral" in say("let's go with mistral for the brain")
    d.local_brain = FakeBrain()

    say("stop listening")
    assert not d.listening_enabled and d.state == DaemonState.LISTENING_OFF
    say("turn listening on")  # reachable via push-to-talk
    assert d.listening_enabled

    d.t3.execute_route.assert_not_called()
    # The UI hears about each change exactly once: 8 setting changes (model x2, voice, mode x2, backchannels,
    # speed, music comments) + "stop listening" said mid-reply. "Turn listening on" goes out with the idle state.
    assert d._on_changed.call_count == 9
    assert parse_settings("how was your day", cfg) == []


@pytest.mark.integration
def test_local_qwen3_settings_understanding_real_model(tmp_path: Path) -> None:
    """The real local model handles phrasings the grammar can't (skips cleanly if unavailable)."""
    cfg = IppokoConfig(root_dir=tmp_path)
    brain = LocalBrain(cfg)
    if not brain.warmup():
        pytest.skip("local model unavailable")
    for text, expected in {
        "can you sound like a guy": ("voice", "bro"),
        "change your voice to something softer": ("voice", "anime_soft"),
        "only respond when I say your name": ("mode", "wake_word"),
        "switch model to the cheapest claude": ("model", "haiku"),
        "don't let me interrupt you": ("barge_in", "off"),
        "I want you to use Opus now": ("model", "opus"),
        "changed the model to quad opus": ("model", "opus"),
        "switched to the model quad opus": ("model", "opus"),
        "I want the brain to be gemini carbon": ("model", "carbon"),
        "could we go with the llama model from now on": ("model", ""),
        "can you talk about my songs more often": ("music_frequency", "more"),
        "chill with the song remarks": ("music_frequency", "less"),
    }.items():
        assert _settings(parse_settings(text, cfg, brain)) == [expected], (text, parse_settings(text, cfg, brain))
    for text in (
        "switch to dark mode",
        "speak to me like a coach",
        "start a new session with my therapist tomorrow",
        "which model are you running",
        "is claude sonnet better than gemini",
        "I love the opus by Mozart",
        "change the data model to add an email column",
        "talk to me more",
        "skip this song",
    ):
        assert parse_settings(text, cfg, brain) == [], (text, parse_settings(text, cfg, brain))


def test_music_comment_frequency_by_voice(tmp_path: Path) -> None:
    """"Comment on my music more / less" moves the per-song chance, judged by the local model and grounded in music words."""
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text("[music]\noccasional_comments = true\ncomment_chance = 0.40\n", encoding="utf-8")
    cfg = load_config(str(cfg_path))
    assert cfg.music.comment_cooldown_minutes == 5

    more = parse_settings("can you talk about my songs more often", cfg, FakeBrain(music="music_comments=more"))
    assert _settings(more) == [("music_frequency", "more")]
    # The model saying yes isn't enough: the words have to be about music
    assert parse_settings("speak to me like a coach", cfg, FakeBrain(music="music_comments=more")) == []

    assert "more often" in apply_setting(more[0], cfg, daemon=MagicMock()).reply
    assert cfg.music.comment_chance == 0.55 and "comment_chance = 0.55" in cfg_path.read_text(encoding="utf-8")

    less = parse_settings("fewer music remarks", cfg, FakeBrain(music="music_comments=less"))[0]
    for _ in range(5):
        apply_setting(less, cfg)
    assert cfg.music.comment_chance == 0.05  # never rounds down to silently off
    assert "already" in apply_setting(less, cfg).reply

    apply_setting(parse_settings("normal amount of music comments", cfg, FakeBrain(music="music_comments=normal"))[0], cfg)
    assert cfg.music.comment_chance == 0.40

    # Asking for more while comments are off turns them back on
    cfg.music.occasional_comments = False
    assert "back on" in apply_setting(more[0], cfg).reply
    assert cfg.music.occasional_comments and cfg.music.comment_chance == 0.55


def test_build_thread_registers_unknown_folder_as_t3_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    client = T3CodeClient(cfg, MemoryStore(cfg), ThreadRegistry(cfg))
    folder = tmp_path / "new-site"
    folder.mkdir()
    project = ProjectMatch(name="new site", path=str(folder))
    launches: list[str] = []
    registered: list[str] = []
    state = {"known": False}

    def fake_run(cmd, stdin_text, *, wait=True):  # noqa: ANN001
        launches.append(cmd[-2])
        if cmd[-2] == str(folder) and not state["known"]:
            raise RuntimeError("T3 Code error: No T3 Code project matches " + cmd[-2])
        return T3Reply(thread_id="thread:new", reply="ok", status="running")

    def fake_register(path: str) -> bool:
        registered.append(path)
        state["known"] = True
        return True

    def spawn():
        return client._spawn_build_thread("fix it", project=project, thought_level="high", async_run=True, now=datetime.now())

    monkeypatch.setattr(client, "_run_t3_cli", fake_run)
    monkeypatch.setattr(client, "_register_t3_project", fake_register)
    reply = spawn()
    assert registered == [str(folder)] and launches == [str(folder), str(folder)]
    assert reply.project_name == "new site"
    assert client.registry.get_thread("thread:new").project_path == str(folder)

    # If registering fails, it still launches (in No project) and says so honestly
    launches.clear()
    state["known"] = False
    monkeypatch.setattr(client, "_register_t3_project", lambda _p: False)
    reply = spawn()
    assert launches == [str(folder), cfg.t3.resolved_project]
    assert reply.project_name == "No project"

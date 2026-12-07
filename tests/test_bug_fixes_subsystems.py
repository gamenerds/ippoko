from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import threading
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

import ippoko.memory_tidy as tidy_mod
import ippoko.music as music_mod
import ippoko.scheduler as scheduler_mod
import ippoko.tts as tts_mod
from helpers import DAY, at, make_daemon, make_host, wait_for, wake_detector
from ippoko.config import DEFAULT_VOICE_PRESET, IppokoConfig, parse_iso
from ippoko.file_watch import FileWatcher
from ippoko.memory import MemoryStore
from ippoko.memory_tidy import TidyResult, plan_tidy, read_review_items, tidy_memory
from ippoko.music import MusicMonitor, NowPlaying
from ippoko.nudges import is_work_time, should_nudge
from ippoko.promises import hold_proactive
from ippoko.registry import ThreadRegistry
from ippoko.tts import VOICE_PRESETS, SpeechSynthesizer

BROWSER = NowPlaying(playing=True, artist="Khruangbin", track="Maria También", app="MediaRemote")
SPOTIFY = NowPlaying(playing=True, artist="Travis Scott", track="Burn", app="Spotify")


@pytest.fixture()
def media_remote(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    fake = SimpleNamespace(now=None, calls=0)

    def query() -> NowPlaying | None:
        fake.calls += 1
        return fake.now

    def no_applescript(*_a: object) -> None:
        raise AssertionError("Spotify / Music must not be polled over AppleScript once the app pushes events")

    monkeypatch.setattr(music_mod, "_query_nowplaying_cli", query)
    monkeypatch.setattr(music_mod, "_query_scriptable_player", no_applescript)
    return fake


def test_browser_track_found_at_launch_updates_when_it_stops_and_changes(media_remote: SimpleNamespace) -> None:
    mon = MusicMonitor(enabled=True)
    heard: list[NowPlaying] = []
    mon.on_change(heard.append)
    mon.update(BROWSER)
    t0 = datetime(2026, 12, 6, 10, 0)

    media_remote.now = None
    assert not mon.current(now=t0).playing
    assert heard[-1] == NowPlaying(playing=False)

    next_track = NowPlaying(playing=True, artist="Bonobo", track="Kerala", app="MediaRemote")
    media_remote.now = next_track
    assert mon.current(now=t0 + timedelta(seconds=10)) == next_track
    assert heard[-1] == next_track


def test_browser_track_shows_while_spotify_is_paused(media_remote: SimpleNamespace) -> None:
    mon = MusicMonitor(enabled=True)
    mon.update(NowPlaying(playing=False, app="Spotify"))
    media_remote.now = BROWSER
    assert mon.current(now=datetime(2026, 12, 6, 10, 0)) == BROWSER


def test_pushed_spotify_track_is_served_without_polling(media_remote: SimpleNamespace) -> None:
    mon = MusicMonitor(enabled=True)
    mon.update(SPOTIFY)
    media_remote.now = BROWSER
    t0 = datetime(2026, 12, 6, 10, 0)
    assert mon.current(now=t0) == SPOTIFY and mon.current(now=t0 + timedelta(minutes=5)) == SPOTIFY
    assert media_remote.calls == 0


def test_evented_media_remote_poll_is_throttled(media_remote: SimpleNamespace) -> None:
    mon = MusicMonitor(enabled=True)
    mon.update(NowPlaying(playing=False, app="Spotify"))
    t0 = datetime(2026, 12, 6, 10, 0)
    for sec in (0, 1, 2, 3):
        mon.current(max_age_sec=8.0, now=t0 + timedelta(seconds=sec))
    assert media_remote.calls == 1
    mon.current(max_age_sec=8.0, now=t0 + timedelta(seconds=9))
    assert media_remote.calls == 2


def test_app_state_push_reads_music_without_deadlocking_on_a_browser_track(tmp_path: Path, media_remote: SimpleNamespace) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    music = MusicMonitor(enabled=True)
    music.update(NowPlaying(playing=False))
    d = make_daemon(cfg, music=music, memory=MemoryStore(cfg), registry=ThreadRegistry(cfg), _music_changed=threading.Event())
    host = make_host(cfg, d)
    d._on_changed = host._push_state
    music.on_change(d._on_music_changed)
    media_remote.now = BROWSER

    push = threading.Thread(target=host._push_state, daemon=True)
    push.start()
    push.join(2)
    assert not push.is_alive(), "pushing state must not wait on the Now Playing poll it starts"
    assert wait_for(lambda: any(c.args[0].get("music") == BROWSER.label for c in host.bridge.send.call_args_list))


def test_a_stale_browser_poll_cannot_overwrite_a_newer_spotify_event(monkeypatch: pytest.MonkeyPatch) -> None:
    mon = MusicMonitor(enabled=True)
    heard: list[NowPlaying] = []
    mon.on_change(heard.append)
    mon.update(NowPlaying(playing=False, app="Spotify"))
    started, release = threading.Event(), threading.Event()

    def slow_query() -> NowPlaying:
        started.set()
        release.wait(5)
        return BROWSER

    monkeypatch.setattr(music_mod, "_query_nowplaying_cli", slow_query)
    mon.current(now=datetime(2026, 12, 6, 10, 0), poll=False)
    assert started.wait(2)
    mon.update(SPOTIFY)
    release.set()
    assert wait_for(lambda: not mon._polling)
    assert mon.current(now=datetime(2026, 12, 6, 10, 1), poll=False) == SPOTIFY
    assert heard[-1] == SPOTIFY and BROWSER not in heard


def test_a_delayed_scheduled_poll_cannot_erase_a_newer_spotify_event(media_remote: SimpleNamespace) -> None:
    mon = MusicMonitor(enabled=True)
    heard: list[NowPlaying] = []
    mon.on_change(heard.append)
    mon.update(NowPlaying(playing=False, app="Spotify"))
    scheduled: list[tuple[int, bool]] = []
    mon._start_poll = lambda gen, evented: scheduled.append((gen, evented))

    mon.current(now=datetime(2026, 12, 6, 10, 0), poll=False)
    assert len(scheduled) == 1
    mon.update(SPOTIFY)
    media_remote.now = None
    mon._poll(*scheduled[0])
    assert media_remote.calls == 0
    assert mon.current(now=datetime(2026, 12, 6, 10, 1), poll=False) == SPOTIFY
    assert heard[-1] == SPOTIFY


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("Always play music while coding.", "Never play music while coding."),
        ("Remind me about the gym in the morning.", "Don't remind me about the gym in the morning."),
        ("Count music as a sign of working.", "Do not count music as a sign of working."),
    ],
)
def test_opposite_memories_are_not_deleted_as_duplicates(a: str, b: str) -> None:
    text = f"## Preferences\n- {a}\n- {b}\n"
    result = plan_tidy(text, today=DAY.date())
    assert result.removed == [] and result.new_text == text
    reviewed = plan_tidy(text, today=DAY.date(), judge_fn=lambda _a, _b: "replaced")
    assert reviewed.removed == [] and len(reviewed.queued) == 1


def test_review_queue_shows_the_assistants_name(tmp_path: Path) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.assistant.name = "Mika"
    MemoryStore(cfg)
    cfg.memory_path.write_text(
        "## Setup\n- Mika runs build threads on Gemini 4 Neon model for coding (2026-11-29).\n"
        "- Mika now runs build threads on Claude Opus model for coding (2026-12-04).\n",
        encoding="utf-8",
    )
    tidy_memory(cfg, judge_fn=lambda _a, _b: "replaced", now=datetime(2026, 12, 10, 3, 30))
    [item] = read_review_items(cfg)
    assert "Mika" in item and "{assistant_name}" not in item


def _open_fds() -> int:
    return len(os.listdir("/dev/fd"))


def test_file_watcher_stop_closes_every_descriptor(tmp_path: Path) -> None:
    files = [tmp_path / "state.json", tmp_path / "config.toml"]
    for f in files:
        f.write_text("{}")
    before = _open_fds()
    for _ in range(3):
        watcher = FileWatcher(files, lambda _p: None).start()
        watcher.stop()
        watcher.stop()
    assert _open_fds() == before


def test_unstarted_file_watcher_stop_closes_its_descriptors(tmp_path: Path) -> None:
    before = _open_fds()
    FileWatcher([tmp_path / "x.json"], lambda _p: None).stop()
    assert _open_fds() == before


class _Stream(io.BytesIO):

    def __init__(self, data: bytes, fail_after: int | None = None, content_length: int | None = None) -> None:
        super().__init__(data)
        self.fail_after = fail_after
        self._headers = {"Content-Length": str(content_length)} if content_length is not None else {}

    def info(self) -> dict[str, str]:
        return self._headers

    def read(self, n: int | None = -1) -> bytes:
        if self.fail_after is not None and self.tell() >= self.fail_after:
            raise ConnectionResetError("connection dropped")
        return super().read(n if self.fail_after is None else min(n if n and n > 0 else 1 << 30, self.fail_after))


@pytest.fixture()
def kokoro_net(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SimpleNamespace:
    net = SimpleNamespace(urls=[], clock=1000.0, body=lambda url: _Stream(b"weights for " + url.encode()))

    def urlopen(url: str, data: object = None, timeout: float | None = None) -> _Stream:
        net.urls.append(url)
        return net.body(url)

    loaded: list[tuple[str, str]] = []
    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    monkeypatch.setattr(tts_mod.time, "monotonic", lambda: net.clock)
    monkeypatch.setitem(sys.modules, "kokoro_onnx", SimpleNamespace(Kokoro=lambda m, v: loaded.append((m, v)) or MagicMock()))
    cfg = IppokoConfig(root_dir=tmp_path)
    shutil.rmtree(cfg.models_dir, ignore_errors=True)
    net.cfg, net.tts, net.loaded = cfg, SpeechSynthesizer(cfg), loaded
    return net


def test_kokoro_download_lands_whole_files_and_loads(kokoro_net: SimpleNamespace) -> None:
    assert kokoro_net.tts.ensure_kokoro_loaded()
    models = kokoro_net.cfg.models_dir
    assert (models / "kokoro-v1.0.onnx").read_bytes() == b"weights for " + tts_mod.KOKORO_MODEL_URL.encode()
    assert (models / "voices-v1.0.bin").read_bytes() == b"weights for " + tts_mod.KOKORO_VOICES_URL.encode()
    assert sorted(p.name for p in models.iterdir()) == ["kokoro-v1.0.onnx", "voices-v1.0.bin"]
    assert len(kokoro_net.loaded) == 1


def test_interrupted_kokoro_download_leaves_nothing_behind(kokoro_net: SimpleNamespace) -> None:
    kokoro_net.body = lambda url: _Stream(b"x" * 4096, fail_after=1024)
    assert not kokoro_net.tts.ensure_kokoro_loaded()
    assert list(kokoro_net.cfg.models_dir.iterdir()) == [], "no truncated model is left to load next launch"
    assert kokoro_net.loaded == []


def test_short_http_body_under_content_length_is_rejected_and_retried(kokoro_net: SimpleNamespace) -> None:
    kokoro_net.body = lambda url: _Stream(b"partial", content_length=1024)
    assert not kokoro_net.tts.ensure_kokoro_loaded()
    assert list(kokoro_net.cfg.models_dir.iterdir()) == []
    assert kokoro_net.loaded == []
    kokoro_net.body = lambda url: _Stream(b"w" * 1024, content_length=1024)
    kokoro_net.clock += 3600
    assert kokoro_net.tts.ensure_kokoro_loaded() and len(kokoro_net.loaded) == 1


def test_failed_kokoro_download_is_not_retried_on_every_line(kokoro_net: SimpleNamespace) -> None:
    kokoro_net.body = lambda url: (_ for _ in ()).throw(OSError("offline"))
    for _ in range(5):
        kokoro_net.tts.speak("Hello there.")
    assert len(kokoro_net.urls) == 1
    kokoro_net.body = lambda url: _Stream(b"weights")
    kokoro_net.clock += 3600
    assert kokoro_net.tts.ensure_kokoro_loaded() and len(kokoro_net.loaded) == 1


def test_concurrent_kokoro_downloads_keep_isolated_temp_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "kokoro-v1.0.onnx"
    both_started, fail_done = threading.Barrier(2), threading.Event()
    payload = b"complete kokoro weights" * 200

    class _CoordinatedStream(io.BytesIO):
        def __init__(self, should_fail: bool) -> None:
            super().__init__(payload)
            self.should_fail = should_fail
            self.step = 0

        def read(self, n: int | None = -1) -> bytes:
            self.step += 1
            if self.step == 1:
                both_started.wait(timeout=5)
                if self.should_fail:
                    return super().read(16)
                return super().read(16)
            if self.should_fail:
                raise ConnectionResetError("dropped mid-download")
            fail_done.wait(timeout=5)
            return super().read(n)

    def fake_urlopen(url: str, timeout: float | None = None) -> _CoordinatedStream:
        return _CoordinatedStream(should_fail=url.endswith("/fail"))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    errors: list[BaseException] = []

    def run_fail() -> None:
        try:
            tts_mod._download("https://example.test/fail", target)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
        finally:
            fail_done.set()

    def run_ok() -> None:
        tts_mod._download("https://example.test/ok", target)

    t1, t2 = threading.Thread(target=run_fail), threading.Thread(target=run_ok)
    t1.start()
    t2.start()
    t1.join(5)
    t2.join(5)
    assert len(errors) == 1 and isinstance(errors[0], ConnectionResetError)
    assert target.read_bytes() == payload
    assert sorted(p.name for p in tmp_path.iterdir()) == ["kokoro-v1.0.onnx"]


def test_concurrent_kokoro_loads_download_and_load_once(kokoro_net: SimpleNamespace) -> None:
    started, release = threading.Event(), threading.Event()

    class _SlowStream(_Stream):
        def read(self, n: int | None = -1) -> bytes:
            started.set()
            release.wait(5)
            return super().read(n)

    kokoro_net.body = lambda url: _SlowStream(b"weights for " + url.encode())
    results: list[bool] = []
    t1 = threading.Thread(target=lambda: results.append(kokoro_net.tts.ensure_kokoro_loaded()))
    t2 = threading.Thread(target=lambda: results.append(kokoro_net.tts.ensure_kokoro_loaded()))
    t1.start()
    assert started.wait(2)
    t2.start()
    release.set()
    t1.join(5)
    t2.join(5)
    assert results == [True, True]
    assert len(kokoro_net.urls) == 2 and len(kokoro_net.loaded) == 1


class _FakeKokoro:
    def __init__(self) -> None:
        self.voices: list[object] = []

    def get_voice_style(self, name: str) -> np.ndarray:
        if not name.startswith(("af_", "am_", "bf_", "bm_", "jf_")):
            raise KeyError(name)
        return np.ones(4, dtype=np.float32)

    def create(self, _text: str, *, voice: object, **_kw: object) -> tuple[np.ndarray, int]:
        self.voices.append(voice)
        return np.full(2400, 0.1, dtype=np.float32), 24000


@pytest.mark.parametrize("bad_voice", ["af_sky:0.6x+jf_nezumi:0.4", "af_sky:0.6+nobody:0.4"])
def test_malformed_kokoro_blend_speaks_with_the_default_voice(tmp_path: Path, bad_voice: str) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.tts.kokoro_voice = bad_voice
    tts = SpeechSynthesizer(cfg)
    tts._kokoro = kokoro = _FakeKokoro()
    tts.speak("Hello there.")
    assert kokoro.voices == [VOICE_PRESETS[DEFAULT_VOICE_PRESET].voice_spec]


@pytest.mark.skipif(shutil.which("say") is None, reason="macOS say")
def test_say_reads_text_that_starts_with_a_dash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.tts.engine = "say"
    argv: list[list[str]] = []
    popen = subprocess.Popen
    monkeypatch.setattr(subprocess, "Popen", lambda args, *a, **k: argv.append(list(args)) or MagicMock())
    SpeechSynthesizer(cfg).speak("-r 5 hi there")
    monkeypatch.setattr(subprocess, "Popen", popen)
    [cmd] = argv
    out, one_word = tmp_path / "said.aiff", tmp_path / "hi.aiff"
    subprocess.run([cmd[0], "-o", str(out), *cmd[1:]], check=True, timeout=30, stdin=subprocess.DEVNULL)
    subprocess.run(["say", "-o", str(one_word), "hi"], check=True, timeout=30)
    assert out.stat().st_size > one_word.stat().st_size


def _block_at_14(cfg: IppokoConfig) -> None:
    block = {"time": "14:00", "title": "Résumé deep work", "status": "pending"}
    cfg.schedule_path.write_text(json.dumps({"date": DAY.date().isoformat(), "blocks": [block]}), encoding="utf-8")


@pytest.fixture(params=["nudge", "legacy reminder"])
def block_env(request: pytest.FixtureRequest, checkin_env):  # noqa: ANN201
    cfg = checkin_env.cfg
    cfg.nudges.enabled = request.param == "nudge"
    _block_at_14(cfg)
    return checkin_env


def test_block_reminder_waits_for_the_conversation_to_end(block_env) -> None:
    _, _, _, sched, spoken, hub, _ = block_env
    hub.engaged = True
    sched.tick(at(14, 1))
    assert spoken == []
    hub.engaged = False
    sched.tick(at(14, 2))
    assert len(spoken) == 1, "held, not dropped"
    sched.tick(at(14, 3))
    assert len(spoken) == 1


@pytest.mark.parametrize("field", ["snoozed_until", "nudge_snoozed_until"])
def test_block_reminder_respects_a_snooze(block_env, field: str) -> None:
    _, memory, _, sched, spoken, *_ = block_env
    with memory.edit_state() as st:
        setattr(st, field, at(15).isoformat())
    sched.tick(at(14, 1))
    assert spoken == []


def test_block_reminder_waits_until_the_user_is_up(block_env) -> None:
    cfg, memory, _, sched, spoken, *_ = block_env
    cfg.morning_pester.enabled = True
    cfg.morning_pester.start_hour, cfg.morning_pester.end_hour = 6, 11
    with memory.edit_state() as st:
        st.awake_confirmed_date = None
    sched.tick(at(14, 1))
    assert spoken == []
    memory.mark_user_interaction(at(14, 1))
    sched.tick(at(14, 2))
    assert len(spoken) == 1


@pytest.fixture()
def tidy_env(checkin_env, monkeypatch: pytest.MonkeyPatch):  # noqa: ANN201
    outcomes: list[TidyResult | Exception] = []
    calls: list[int] = []

    def fake_tidy(*_a: object, **_k: object) -> TidyResult:
        calls.append(1)
        out = outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return out

    monkeypatch.setattr(scheduler_mod, "tidy_memory", fake_tidy)
    sched = checkin_env.sched

    def tick(when: datetime) -> None:
        sched.tick(when)
        if sched._tidy_thread is not None:
            sched._tidy_thread.join(timeout=5)

    return SimpleNamespace(memory=checkin_env.memory, outcomes=outcomes, calls=calls, tick=tick)


@pytest.mark.parametrize(
    "abort", [OSError("disk full"), TidyResult(skipped="memory.md changed while tidying; trying again next time", retry=True)]
)
def test_aborted_tidy_runs_again_the_same_night(tidy_env, abort: object) -> None:
    tidy_env.outcomes.extend([abort, TidyResult()])
    tidy_env.tick(at(3, 30))
    assert tidy_env.memory.load_state().memory_tidy_date is None
    tidy_env.tick(at(3, 31))
    assert len(tidy_env.calls) == 1, "no retry storm every scheduler tick"
    tidy_env.tick(at(4, 0))
    assert len(tidy_env.calls) == 2 and tidy_env.memory.load_state().memory_tidy_date == DAY.date().isoformat()
    tidy_env.tick(at(5, 0))
    assert len(tidy_env.calls) == 2, "once a day after it finished"


def test_concurrent_memory_edit_is_reported_as_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    MemoryStore(cfg)
    text = "## P\n- Likes tea.\n- Likes tea.\n"
    cfg.memory_path.write_text(text, encoding="utf-8")
    real_plan = tidy_mod.plan_tidy

    def plan_then_hub_edits(t: str, **kw: object) -> TidyResult:
        out = real_plan(t, **kw)
        cfg.memory_path.write_text(text + "- New fact.\n", encoding="utf-8")
        return out

    monkeypatch.setattr(tidy_mod, "plan_tidy", plan_then_hub_edits)
    assert tidy_memory(cfg).retry
    monkeypatch.setattr(tidy_mod, "plan_tidy", real_plan)
    done = tidy_memory(cfg)
    assert done.written and not done.retry


def test_short_hold_keeps_a_longer_snooze(checkin_env) -> None:
    cfg, memory, *_ = checkin_env
    with memory.edit_state() as st:
        st.snoozed_until = st.nudge_snoozed_until = at(12).isoformat()
    hold_proactive(cfg, memory, at(10, 30), now=at(10))
    st = memory.load_state()
    assert parse_iso(st.snoozed_until) == at(12) and parse_iso(st.nudge_snoozed_until) == at(12)
    assert not should_nudge(cfg, st, at(11)).fire
    hold_proactive(cfg, memory, at(13), now=at(10))
    st = memory.load_state()
    assert parse_iso(st.snoozed_until) == at(13) and parse_iso(st.nudge_snoozed_until) == at(13)


@pytest.mark.parametrize("bad", ["12:30-1pm", "noon-13:00", "12:30-25:00"])
def test_malformed_quiet_hours_do_not_silence_the_afternoon(bad: str) -> None:
    cfg = IppokoConfig()
    cfg.nudges.quiet_hours = [bad, "17:00-17:30"]
    assert is_work_time(cfg, at(15)) and is_work_time(cfg, at(10))
    assert not is_work_time(cfg, at(17, 10)), "a valid window next to it still holds"


def test_wake_reset_clears_vad_memory() -> None:
    from openwakeword.vad import VAD

    det, _ = wake_detector("", "")
    det._vad = VAD()
    rng = np.random.default_rng(0)
    t = np.arange(16000 * 2) / 16000
    loud = (8000 * np.sin(2 * np.pi * 220 * t) * np.sin(2 * np.pi * 3 * t) + 2000 * rng.standard_normal(t.size)).astype(np.int16)
    quiet = (50 * rng.standard_normal(1280)).astype(np.int16)
    for i in range(0, loud.size - 1280, 1280):
        det.speech_prob(loud[i : i + 1280])
    det.reset()
    assert det.speech_prob(quiet.copy()) == pytest.approx(float(VAD().predict(quiet.copy())), abs=1e-6)

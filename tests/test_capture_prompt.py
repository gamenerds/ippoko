"""
macOS's "bypass the private window picker" prompt: watched only around a check-in capture, and the watch
always ends (answered, never shown, left up, error, or shutdown).
"""

from __future__ import annotations

import json
import queue
import subprocess
import threading
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import ippoko.screens as screens_mod
from helpers import make_scheduler, wait_for
from ippoko.config import IppokoConfig
from ippoko.memory import MemoryStore
from ippoko.screens import CapturePromptWatcher, classify_prompt_event

REAL_CAPTURE = screens_mod.capture_screens  # conftest stubs it per test; these tests exercise the real one

SHOWN = "+[SCAlert showAlertWithTitle:bodyText:defaultButtonText:secondaryButtonText:url:requireReponse:imageURL:]:140"
REFUSED = (
    "+[SCAlert showAlertWithTitle:bodyText:defaultButtonText:secondaryButtonText:url:requireReponse:imageURL:]:156 "
    "user acknowledgement refused"
)
HEADER = 'Filtering the log data using "process == "replayd""\n'


class FakeLogStream:
    """Stands in for `log stream`: lines are pushed by the test; terminate() ends the output like the real one."""

    def __init__(self, cmd, **_kw) -> None:
        self.cmd = cmd
        self._lines: queue.Queue[str | None] = queue.Queue()
        self.terminated = threading.Event()
        self.returncode = None
        self.stdout = iter(self._lines.get, None)

    def push(self, message: str) -> None:
        self._lines.put(json.dumps({"eventMessage": message, "processImagePath": "/usr/libexec/replayd"}) + "\n")

    def header(self) -> None:
        self._lines.put(HEADER)

    def terminate(self) -> None:
        self.terminated.set()
        self.returncode = -15
        self._lines.put(None)

    def kill(self) -> None:
        self.terminate()

    def wait(self, timeout=None) -> int:
        return self.returncode or 0


def _watcher(on_shown, *, attaches: bool = True, ready_sec: float = 1.0, **kw):
    procs: list[FakeLogStream] = []

    def popen(cmd, **pkw):
        p = FakeLogStream(cmd, **pkw)
        if attaches:
            p.header()
        procs.append(p)
        return p

    return CapturePromptWatcher(on_shown, popen=popen, ready_sec=ready_sec, **kw), procs


def test_classify_prompt_event() -> None:
    assert classify_prompt_event(SHOWN) == "shown"
    assert classify_prompt_event(REFUSED) == "answered"
    assert classify_prompt_event("+[SCAlertStatsManager requireAlertWithCanonicalBundleID:auditToken:]:161") == ""


def test_prompt_shown_then_refused_speaks_once_and_stops_watching() -> None:
    told: list[int] = []
    w, procs = _watcher(lambda: told.append(1))
    assert w.start()
    cmd = procs[0].cmd
    assert cmd[:3] == ["/usr/bin/log", "stream", "--style"] and "--timeout" in cmd, "log stream can't outlive us"
    w.capture_done()
    procs[0].push(SHOWN)
    assert wait_for(lambda: told == [1])
    assert w.running, "keeps watching until the prompt is answered"
    procs[0].push(REFUSED)
    assert wait_for(lambda: not w.running)
    assert w.outcome == "refused" and procs[0].terminated.is_set()
    assert told == [1]


def test_no_prompt_stops_shortly_after_capture() -> None:
    told: list[int] = []
    w, procs = _watcher(lambda: told.append(1), appear_sec=0.1)
    assert w.start()
    w.capture_done()
    assert wait_for(lambda: not w.running)
    assert w.outcome == "no_prompt" and procs[0].terminated.is_set() and told == []


def test_unanswered_prompt_stops_at_the_answer_timeout() -> None:
    w, procs = _watcher(lambda: None, appear_sec=0.1, answer_sec=0.2)
    assert w.start()
    w.capture_done()
    procs[0].push(SHOWN)
    assert wait_for(lambda: not w.running)
    assert w.outcome == "unanswered" and procs[0].terminated.is_set()


def test_capture_that_never_finishes_still_stops() -> None:
    w, procs = _watcher(lambda: None, capture_sec=0.1)
    assert w.start()  # capture_done() never called
    assert wait_for(lambda: not w.running)
    assert procs[0].terminated.is_set()


def test_stream_that_never_attaches_is_stopped_and_capture_goes_on() -> None:
    w, procs = _watcher(lambda: None, attaches=False, ready_sec=0.1)  # no header: never attaches
    assert w.start() is False
    assert not w.running and procs[0].terminated.is_set()


def test_log_stream_that_cant_start_leaves_nothing_running() -> None:
    def popen(cmd, **kw):
        raise OSError("no log binary")

    w = CapturePromptWatcher(lambda: None, popen=popen)
    assert w.start() is False and not w.running and w.outcome == "error"


def test_shutdown_stops_every_watch() -> None:
    w, procs = _watcher(lambda: None)
    assert w.start()
    screens_mod.stop_prompt_watchers()
    assert not w.running and procs[0].terminated.is_set()


# --- capture_screens wiring -----------------------------------------------------------------------


@pytest.fixture()
def capture_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(screens_mod, "screen_capture_allowed", lambda: True)
    monkeypatch.setattr(screens_mod, "_display_pixels", lambda: (set(), 1))
    started: list[CapturePromptWatcher] = []
    order: list[str] = []
    real_start = CapturePromptWatcher.start

    def start(self):
        order.append("watch")
        started.append(self)
        return real_start(self)

    def popen(cmd, **kw):
        p = FakeLogStream(cmd)
        p.header()
        return p

    monkeypatch.setattr(CapturePromptWatcher, "start", start)
    orig_init = CapturePromptWatcher.__init__

    def init(self, on_shown, **kw):
        orig_init(self, on_shown, popen=popen, appear_sec=0.1, **kw)

    monkeypatch.setattr(CapturePromptWatcher, "__init__", init)
    return tmp_path / "screens", started, order


def test_watch_starts_before_the_screenshot_and_ends_after_it(capture_env, monkeypatch) -> None:
    out, started, order = capture_env

    def run(cmd, **kw):
        if cmd[0] == "screencapture":
            order.append("capture")
            Path(cmd[-1]).write_bytes(b"jpg")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(screens_mod.subprocess, "run", run)
    shots = REAL_CAPTURE(out, max_px=0, on_prompt=lambda: None)
    assert len(shots) == 1
    assert order == ["watch", "capture"]
    assert wait_for(lambda: not started[0].running) and started[0].outcome == "no_prompt"


def test_failed_screenshot_stops_the_watch_right_away(capture_env, monkeypatch) -> None:
    out, started, _ = capture_env

    def run(cmd, **kw):
        if cmd[0] == "screencapture":
            raise subprocess.TimeoutExpired(cmd, 20)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(screens_mod.subprocess, "run", run)
    assert REAL_CAPTURE(out, max_px=0, on_prompt=lambda: None) == []
    assert not started[0].running and started[0].outcome == "error"


def test_no_watch_without_permission(capture_env, monkeypatch) -> None:
    out, started, _ = capture_env
    monkeypatch.setattr(screens_mod, "screen_capture_allowed", lambda: False)
    monkeypatch.setattr(screens_mod, "request_screen_capture_access_once", lambda: None)
    assert REAL_CAPTURE(out, on_prompt=lambda: None) == []
    assert started == []


def test_mika_explains_the_prompt_without_opening_the_mic(tmp_path) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    spoken: list[tuple] = []
    make_scheduler(cfg, MemoryStore(cfg), MagicMock(), spoken)._explain_capture_prompt()
    assert spoken == [(screens_mod.CAPTURE_PROMPT_EXPLANATION, False, None)]
    assert spoken[0][0].startswith("That popup is just macOS re-checking my screenshot access")

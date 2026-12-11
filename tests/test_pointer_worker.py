"""The pointer worker as the hub sees it: a real subprocess speaking JSON lines, with the model and desktop faked."""

from __future__ import annotations

import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from ippoko.pointer.protocol import Act, Blocked, Ready, Result, decode, encode
from ippoko.pointer.types import Fire, FireResult, Outcome
from ippoko.pointer.view import Rect

TESTS = Path(__file__).parent
RUN_FAKE_WORKER = f"import sys; sys.path.insert(0, {str(TESTS)!r}); import test_pointer_worker as t; t.run_fake_worker(sys.argv[1:])"
DISPLAY = Rect(0, 0, 1512, 982)
EXIT_S = 10.0


class ScriptedModel:
    """Clicks the middle of the screen, says an "absent" target is impossible, and fails on "explode"."""

    def fire(self, fire: Fire) -> FireResult:
        print("model noise that must not reach the protocol")
        if "explode" in fire.task:
            raise RuntimeError("the model exploded")
        if "absent" in fire.task.lower():
            return FireResult(np.array([[0.5, 0.5, 0.0, 0.0, 0.0]] * 4, dtype=np.float32), (0.5, 0.5), (0.0, 0.0, 1.0))
        actions = np.array([[0.5, 0.5, 1.0, 0.0, 0.0]] + [[0.5, 0.5, 0.0, 0.0, 0.0]] * 3, dtype=np.float32)
        return FireResult(actions, (0.5, 0.5), (1.0, 0.0, 0.0))


class FakeWorkerDesktop:
    def __init__(self) -> None:
        from test_pointer_play import FakeDesktop

        self.inner = FakeDesktop()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def displays(self) -> tuple[Rect, ...]:
        return (DISPLAY,)

    @contextmanager
    def capturing(self, display: Rect):
        yield

    def release_all(self) -> None:
        return None


def run_fake_worker(argv: list[str]) -> None:
    from ippoko.pointer.__main__ import Machine, emitter, read_acts, serve, take_stdout

    missing, idle_s = tuple(name for name in argv[0].split(",") if name), float(argv[1])
    emit = emitter(take_stdout())
    serve(Machine(lambda: missing, ScriptedModel, FakeWorkerDesktop), read_acts(sys.stdin, idle_s), emit)


def start(missing: str = "", idle_s: float = 30.0) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-c", RUN_FAKE_WORKER, missing, str(idle_s)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )


def read(worker: subprocess.Popen):
    line = worker.stdout.readline()
    assert line, "the worker closed its stdout"
    return decode(line)


def send(worker: subprocess.Popen, line: str) -> None:
    worker.stdin.write(line + "\n")
    worker.stdin.flush()


def test_the_worker_answers_each_act_with_one_result_in_order_and_exits_at_eof():
    worker = start()
    try:
        assert read(worker) == Ready()
        send(worker, encode(Act("a1", 'Click the "Send" button')))
        send(worker, "not a message")
        send(worker, encode(Act("a2", 'Click the "Absent" button')))
        send(worker, encode(Act("a3", "Click to explode")))
        send(worker, encode(Act("a4", "   ")))
        results = [read(worker) for _ in range(4)]
        worker.stdin.close()
        assert worker.wait(EXIT_S) == 0
        assert worker.stdout.read() == ""
    finally:
        worker.kill()
    assert [(result.id, result.outcome) for result in results] == [
        ("a1", Outcome.RELEASED),
        ("a2", Outcome.IMPOSSIBLE),
        ("a3", Outcome.FAILED),
        ("a4", Outcome.FAILED),
    ]
    assert all(isinstance(result, Result) for result in results)
    assert "the model exploded" in results[2].detail


def test_a_missing_permission_is_blocked_and_the_worker_exits():
    worker = start(missing="screen_recording,accessibility")
    try:
        assert read(worker) == Blocked(("screen_recording", "accessibility"))
        assert worker.wait(EXIT_S) == 0
        assert worker.stdout.read() == ""
    finally:
        worker.kill()


def test_the_worker_exits_after_its_idle_time_without_an_act():
    worker = start(idle_s=0.5)
    try:
        assert read(worker) == Ready()
        began = time.monotonic()
        assert worker.wait(EXIT_S) == 0
        assert 0.4 < time.monotonic() - began < EXIT_S
    finally:
        worker.kill()


def test_the_idle_time_restarts_with_each_act():
    worker = start(idle_s=1.0)
    try:
        assert read(worker) == Ready()
        for index in range(3):
            time.sleep(0.6)
            send(worker, encode(Act(f"a{index}", 'Click the "Send" button')))
            assert read(worker).outcome is Outcome.RELEASED
        assert worker.wait(EXIT_S) == 0
    finally:
        worker.kill()

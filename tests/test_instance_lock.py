"""Only one Ippoko brain may run: a second would double every check-in, screenshot and voice."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from ippoko import instance_lock

HOLDER = """
import sys, time
from pathlib import Path
from ippoko import instance_lock
instance_lock.acquire(Path(sys.argv[1]), wait=False) or sys.exit(3)
print("held", flush=True)
time.sleep(60)
"""


@pytest.fixture(autouse=True)
def _release():
    yield
    instance_lock.release()


def _hold_in_other_process(path: Path) -> subprocess.Popen:
    proc = subprocess.Popen([sys.executable, "-c", HOLDER, str(path)], stdout=subprocess.PIPE, text=True)
    assert proc.stdout.readline().strip() == "held"
    return proc


def test_second_brain_is_refused_while_first_runs(tmp_path: Path) -> None:
    path = instance_lock.lock_path(tmp_path)
    other = _hold_in_other_process(path)
    try:
        assert instance_lock.acquire(path, wait=False) is False
        assert instance_lock.holder_pid(path) == other.pid
    finally:
        other.kill()
        other.wait()
    # The kernel drops the lock when the holder dies, even on SIGKILL: no stale lock blocks a restart
    assert instance_lock.acquire(path, wait=False) is True
    assert instance_lock.holder_pid(path) == os.getpid()


def test_bridge_brain_waits_for_the_old_one_to_exit(tmp_path: Path) -> None:
    path = instance_lock.lock_path(tmp_path)
    other = _hold_in_other_process(path)
    got = threading.Event()
    t = threading.Thread(target=lambda: instance_lock.acquire(path, wait=True, poll_sec=0.05) and got.set())
    t.start()
    try:
        assert not got.wait(0.4)  # still waiting while the old brain runs
        other.send_signal(signal.SIGTERM)
        other.wait()
        assert got.wait(3)
    finally:
        if other.poll() is None:
            other.kill()
        t.join(3)
    assert instance_lock.holder_pid(path) == os.getpid()


def test_cli_run_refuses_when_ippoko_is_already_running(tmp_path: Path) -> None:
    from ippoko.cli import _claim_brain
    from ippoko.config import IppokoConfig

    config = IppokoConfig(root_dir=tmp_path)
    other = _hold_in_other_process(instance_lock.lock_path(config.data_dir))
    try:
        assert _claim_brain(config) is False
    finally:
        other.kill()
        other.wait()
    time.sleep(0.05)
    assert _claim_brain(config) is True

from __future__ import annotations

import fcntl
import logging
import os
import time
from pathlib import Path

log = logging.getLogger("ippoko.instance")

LOCK_NAME = ".brain.lock"

_held_fd: int | None = None


def lock_path(data_dir: Path) -> Path:
    return data_dir / LOCK_NAME


def holder_pid(path: Path) -> int:
    try:
        return int(path.read_text().strip() or 0)
    except (OSError, ValueError):
        return 0


def acquire(path: Path, *, wait: bool, poll_sec: float = 1.0) -> bool:
    global _held_fd
    if _held_fd is not None:
        return True
    path.parent.mkdir(parents=True, exist_ok=True)
    # O_CLOEXEC: child processes (t3, caffeinate, screencapture) must not inherit and keep the lock
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
    waited = False
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if not wait:
                os.close(fd)
                return False
            if not waited:
                log.warning("Another Ippoko brain is running (pid %s); waiting for it to exit.", holder_pid(path) or "?")
                waited = True
            time.sleep(poll_sec)
    os.ftruncate(fd, 0)
    os.write(fd, f"{os.getpid()}\n".encode())
    _held_fd = fd
    if waited:
        log.info("Previous Ippoko brain exited; this one is taking over.")
    return True


def release() -> None:
    global _held_fd
    if _held_fd is None:
        return
    fd, _held_fd = _held_fd, None
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)

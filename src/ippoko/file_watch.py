from __future__ import annotations

import contextlib
import logging
import os
import select
import threading
from collections.abc import Callable, Iterable
from pathlib import Path

log = logging.getLogger("ippoko.file_watch")

_FILE_EVENTS = select.KQ_NOTE_WRITE | select.KQ_NOTE_EXTEND | select.KQ_NOTE_DELETE | select.KQ_NOTE_RENAME | select.KQ_NOTE_ATTRIB
_OPEN_FLAGS = getattr(os, "O_EVTONLY", os.O_RDONLY)
_SETTLE_SEC = 0.15


def _inode(path: Path) -> int | None:
    try:
        return path.stat().st_ino
    except OSError:
        return None


class FileWatcher:
    def __init__(self, paths: Iterable[Path], on_change: Callable[[Path], None]) -> None:
        self._paths = [Path(p).resolve() for p in paths]
        self._on_change = on_change
        self._kq = select.kqueue()
        self._wake_r, self._wake_w = os.pipe()
        self._fds: dict[int, Path] = {}
        self._inodes: dict[Path, int | None] = {}
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def _watch(self, path: Path, events: int) -> int:
        fd = os.open(path, _OPEN_FLAGS)
        self._fds[fd] = path
        self._kq.control([select.kevent(fd, select.KQ_FILTER_VNODE, select.KQ_EV_ADD | select.KQ_EV_CLEAR, events)], 0)
        return fd

    def _arm(self, path: Path) -> None:
        for fd in [fd for fd, p in self._fds.items() if p == path]:
            os.close(fd)
            del self._fds[fd]
        try:
            self._inodes[path] = os.fstat(self._watch(path, _FILE_EVENTS)).st_ino
        except OSError:
            self._inodes[path] = None

    def start(self) -> FileWatcher:
        for directory in sorted({p.parent for p in self._paths}):
            self._watch(directory, select.KQ_NOTE_WRITE)
        for path in self._paths:
            self._arm(path)
        self._kq.control([select.kevent(self._wake_r, select.KQ_FILTER_READ, select.KQ_EV_ADD)], 0)
        self._thread = threading.Thread(target=self._run, name="file-watch", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._stop.is_set():
            return
        self._stop.set()
        with contextlib.suppress(OSError):
            os.write(self._wake_w, b"x")
        if self._thread is not None:
            self._thread.join(timeout=2)
            if self._thread.is_alive():
                log.warning("File watcher thread did not stop; leaving its descriptors open.")
                return
        for fd in [*self._fds, self._wake_r, self._wake_w]:
            with contextlib.suppress(OSError):
                os.close(fd)
        self._fds.clear()
        self._kq.close()

    def _run(self) -> None:
        while not self._stop.is_set():
            events = self._kq.control(None, 16, None)
            changed: set[Path] = set()
            while events:
                changed |= self._handle(events)
                if self._stop.is_set():
                    return
                events = self._kq.control(None, 16, _SETTLE_SEC)
            for path in sorted(changed):
                try:
                    self._on_change(path)
                except Exception as exc:
                    log.warning("File change handler failed for %s: %s", path.name, exc)

    def _handle(self, events: list[select.kevent]) -> set[Path]:
        changed: set[Path] = set()
        for ev in events:
            target = self._fds.get(ev.ident)
            if target in self._paths:
                changed.add(target)
                if ev.fflags & (select.KQ_NOTE_DELETE | select.KQ_NOTE_RENAME):
                    self._arm(target)
            elif target is not None:
                for path in self._paths:
                    if path.parent == target and _inode(path) != self._inodes.get(path):
                        self._arm(path)
                        changed.add(path)
        return changed

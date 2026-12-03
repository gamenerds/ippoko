"""A reply that is spoken while the local hub still writes it."""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterator

from ippoko.cancel import check_cancelled

log = logging.getLogger("ippoko.reply_stream")


class ReplyStream:
    """
    The finished sentences of one reply. The thread that writes it calls `add` and then `finish` or `cut_short`; the daemon
    calls `begin` and `stop`; the TTS thread iterates. Joined, the sentences are always the start of the reply.
    """

    def __init__(self) -> None:
        self._cv = threading.Condition()
        self._sentences: list[str] = []
        self._taken = 0
        self._written = False
        self.started = False  # the user hears it, so the turn can no longer be undone

    @property
    def text(self) -> str:
        with self._cv:
            return "".join(self._sentences)

    def add(self, sentences: list[str]) -> None:
        """`sentences` is everything finished so far."""
        with self._cv:
            if not self._written and len(sentences) > len(self._sentences):
                self._sentences += sentences[len(self._sentences) :]
                self._cv.notify_all()

    def finish(self, reply: str) -> str:
        """The whole reply is known: queue the rest of it. Returns the reply to keep, which is never at odds with what was said."""
        with self._cv:
            said = "".join(self._sentences)
            if self.started and not reply.startswith(said):
                log.warning("The final reply does not start with what was already said; keeping what was said.")
                reply = said
            if not self._written:
                self._written = True
                if self.started and (rest := reply[len(said) :]):
                    self._sentences.append(rest)
                self._cv.notify_all()
            return reply

    def cut_short(self) -> str:
        """Writing ended early. Returns what the user heard, or will; "" if speech never began."""
        with self._cv:
            if not self._written:
                self._written = True
                del self._sentences[self._taken :]
                self._cv.notify_all()
            return "".join(self._sentences) if self.started else ""

    def begin(self) -> str:
        """Wait for the first sentence and take it; "" when the whole reply came first (or there is none)."""
        with self._cv:
            self._cv.wait_for(lambda: self._sentences or self._written)
            check_cancelled()
            if self._written:
                return ""
            self.started, self._taken = True, 1
            return self._sentences[0]

    def stop(self, signal: threading.Event) -> None:
        """Speech is over: set `signal` if the reply is still being written."""
        with self._cv:
            if not self._written:
                signal.set()

    def __iter__(self) -> Iterator[str]:
        """What came after the last piece taken, and "" now and then while there is nothing, so the speaker can stop."""
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._taken < len(self._sentences) or self._written, timeout=0.05)
                piece = "".join(self._sentences[self._taken :])
                self._taken = len(self._sentences)
                if not piece and self._written:
                    return
            yield piece

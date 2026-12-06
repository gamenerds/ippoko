"""Cancelling the turn the assistant is thinking about (right-click on the orb)."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from typing import Any, TypeVar

T = TypeVar("T")


class TurnCancelled(BaseException):
    """Not an `Exception`: the fallbacks for a failed model call must not answer a turn the user cancelled."""


# Per thread, so cancelling the user's turn never touches a check-in being written on the scheduler's thread.
_signal: ContextVar[threading.Event | None] = ContextVar("turn_cancel_signal", default=None)


@contextlib.contextmanager
def cancellable(signal: threading.Event) -> Iterator[None]:
    """Work inside the block raises `TurnCancelled` at its next check once `signal` is set."""
    token = _signal.set(signal)
    try:
        yield
    finally:
        _signal.reset(token)


def is_cancellable() -> bool:
    return _signal.get() is not None


def check_cancelled() -> None:
    signal = _signal.get()
    if signal is not None and signal.is_set():
        raise TurnCancelled


def stop_generation_when_cancelled(_tokens: Any, logits: Any) -> Any:
    """An MLX logits processor: called once per generated token."""
    check_cancelled()
    return logits


def run_cancellable(call: Callable[[], T]) -> T:
    """Wait for a blocking `call`, but abandon it (its result is dropped) as soon as the turn is cancelled."""
    if not is_cancellable():
        return call()
    check_cancelled()
    done, results, errors = threading.Event(), [], []

    def run() -> None:
        try:
            results.append(call())
        except BaseException as exc:  # anything, or `results[0]` below would fail with an unrelated IndexError
            errors.append(exc)
        finally:
            done.set()

    threading.Thread(target=run, name="cancellable-call", daemon=True).start()
    while not done.wait(0.05):
        check_cancelled()
    if errors:
        raise errors[0]
    return results[0]

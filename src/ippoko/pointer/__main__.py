"""The pointer worker: `python -m ippoko.pointer [--idle-s 300] [--bits 8|16]`, speaking `protocol.py` on stdin and stdout.

`python -m ippoko.pointer --once "Click the Send button"` plays one instruction for a person to watch.
Only protocol lines go to stdout; everything else, native libraries included, goes to stderr.
"""

from __future__ import annotations

import argparse
import io
import logging
import os
import queue
import signal
import sys
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import IO, Protocol

from PIL import Image

from ippoko.pointer.history import History
from ippoko.pointer.play import Desktop, Ended, Play, run_play, task_prompt
from ippoko.pointer.protocol import Act, Blocked, Message, Ready, Result, decode, encode
from ippoko.pointer.types import Outcome, PointerModel
from ippoko.pointer.view import Rect, display_under, fit_view

log = logging.getLogger("ippoko.pointer")

IDLE_S = 300.0
FULL_BITS = 16  # the weights as published
BITS = 8  # finishes the same simulated tasks as 16 in about 0.5 GB less
WARMUP_INSTRUCTION = "Move the cursor to the center of the screen."
WARMUP_GRAY = 128


class WorkerDesktop(Desktop, Protocol):
    def displays(self) -> tuple[Rect, ...]: ...

    def capturing(self, display: Rect) -> AbstractContextManager[None]: ...

    def release_all(self) -> None: ...


@dataclass(frozen=True)
class Machine:
    """What the worker runs on. `main` wires macOS and the real model; the tests wire fakes."""

    missing_permissions: Callable[[], tuple[str, ...]]  # and asks macOS to prompt for them
    load_model: Callable[[], PointerModel]
    open_desktop: Callable[[], AbstractContextManager[WorkerDesktop]]


def serve(machine: Machine, acts: Iterator[Act], emit: Callable[[Message], None]) -> None:
    missing = machine.missing_permissions()
    if missing:
        emit(Blocked(missing))
        return
    model = machine.load_model()
    with machine.open_desktop() as desktop, ThreadPoolExecutor(1, thread_name_prefix="pointer-model") as model_thread:
        try:
            warm_up(model, desktop)
            emit(Ready())
            for act in acts:
                emit(perform(act, model, model_thread, desktop))
        finally:
            desktop.release_all()


def warm_up(model: PointerModel, desktop: WorkerDesktop) -> None:
    """One throwaway fire per capture size, so the first real step is not the one that compiles."""
    for rect in sorted({fit_view(display) for display in desktop.displays()}, key=lambda rect: (rect.w, rect.h)):
        history = History()
        history.append([0.5, 0.5, 0.0, 0.0, 0.0], 0.0, gray_jpeg(rect))
        model.fire(history.fire(task_prompt(WARMUP_INSTRUCTION, rect)))
        log.info("warmed up the %dx%d capture", rect.w, rect.h)


def perform(act: Act, model: PointerModel, model_thread: ThreadPoolExecutor, desktop: WorkerDesktop) -> Result:
    if not act.instruction.strip():
        return Result(act.id, Outcome.FAILED, "the instruction is blank")
    try:
        point = desktop.focus_point() if hasattr(desktop, "focus_point") else desktop.cursor()
        display = display_under(point, desktop.displays())
        rect = fit_view(display)
        with desktop.capturing(display):
            play = Play(desktop, lambda fire: model_thread.submit(model.fire, fire), act.instruction, rect, act.timeout_s)
            ended = run_play(play)
    except Exception as error:
        log.exception("the play %s failed", act.id)
        ended = Ended(Outcome.FAILED, f"{type(error).__name__}: {error}")
    finally:
        desktop.release_all()
    log.info("%s %r ended %s %s", act.id, act.instruction, ended.outcome.value, ended.detail)
    return Result(act.id, ended.outcome, ended.detail)


def read_acts(lines: IO[str], idle_s: float) -> Iterator[Act]:
    """Each `Act` from `lines`, until they end or none comes for `idle_s`."""
    arrived: queue.Queue[str | None] = queue.Queue()

    def pump() -> None:
        for line in lines:
            arrived.put(line)
        arrived.put(None)

    threading.Thread(target=pump, name="pointer-stdin", daemon=True).start()
    while True:
        try:
            line = arrived.get(timeout=idle_s)
        except queue.Empty:
            log.info("no instruction for %g s, so the worker exits", idle_s)
            return
        if line is None:
            return
        try:
            message = decode(line)
        except ValueError as error:
            log.warning("%s", error)
            continue
        if isinstance(message, Act):
            yield message
        else:
            log.warning("the worker answers only act, got %s", type(message).__name__)


def gray_jpeg(rect: Rect) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (rect.w, rect.h), (WARMUP_GRAY,) * 3).save(buffer, format="JPEG", quality=50)
    return buffer.getvalue()


def take_stdout() -> IO[str]:
    """The protocol's own stdout; fd 1 is pointed at stderr so nothing else can write a line into the protocol."""
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    sys.stdout.flush()
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    return protocol


def emitter(out: IO[str]) -> Callable[[Message], None]:
    def emit(message: Message) -> None:
        out.write(encode(message) + "\n")
        out.flush()

    return emit


def mac_machine(bits: int | None) -> Machine:
    from ippoko.pointer import mac

    def load_model() -> PointerModel:
        import mlx.core as mx

        mx.set_cache_limit(0)
        from ippoko.pointer.model import download_model_dir, load_pointer_model

        return load_pointer_model(download_model_dir(), bits=bits)

    return Machine(lambda: mac.missing_permissions(prompt=True), load_model, mac.MacDesktop)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ippoko.pointer", description=__doc__.splitlines()[0])
    parser.add_argument("--idle-s", type=float, default=IDLE_S, help="exit after this long with no instruction")
    parser.add_argument("--bits", type=int, default=BITS, choices=(BITS, FULL_BITS), help="the model's weights: 8 saves memory, 16 is as published")
    parser.add_argument("--once", metavar="INSTRUCTION", help="play one instruction and exit, for a person to watch")
    args = parser.parse_args(argv)
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # so the way out still lets go of held buttons
    emit = emitter(take_stdout())
    acts = iter([Act("once", args.once)]) if args.once else read_acts(sys.stdin, args.idle_s)
    serve(mac_machine(None if args.bits == FULL_BITS else args.bits), acts, emit)
    return 0


if __name__ == "__main__":
    sys.exit(main())

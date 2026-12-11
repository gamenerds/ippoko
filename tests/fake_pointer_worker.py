"""Stands in for `python -m ippoko.pointer`: speaks its protocol with no model. Usage: fake_pointer_worker.py MODE STARTS_FILE --idle-s SECONDS

MODE "ready" answers each Act by its instruction: "outcome:<value> <detail>" sends that Outcome, "hang" never answers,
"exit" quits without answering, anything else is released. "blocked:<perm>,<perm>" says Blocked and exits.
"silent" never says anything. Each start appends its pid to STARTS_FILE. Like the real one, it exits after SECONDS idle.
"""

from __future__ import annotations

import os
import signal
import sys
import time
from pathlib import Path

from ippoko.pointer.protocol import Act, Blocked, Ready, Result, decode, encode
from ippoko.pointer.types import Outcome


def say(message: object) -> None:
    print(encode(message), flush=True)  # type: ignore[arg-type]


def main(mode: str, starts: Path, idle_s: float) -> None:
    with starts.open("a") as f:
        f.write(f"{os.getpid()}\n")
    if mode == "silent":
        time.sleep(3600)
    if mode.startswith("blocked:"):
        say(Blocked(tuple(mode.removeprefix("blocked:").split(","))))
        return
    say(Ready())
    signal.setitimer(signal.ITIMER_REAL, idle_s)  # SIGALRM's default ends the process
    for line in sys.stdin:
        signal.setitimer(signal.ITIMER_REAL, 0)
        act = decode(line)
        assert isinstance(act, Act)
        if act.instruction == "hang":
            time.sleep(3600)
        if act.instruction == "exit":
            return
        if act.instruction.startswith("outcome:"):
            value, _, detail = act.instruction.removeprefix("outcome:").partition(" ")
            say(Result(act.id, Outcome(value), detail))
        else:
            say(Result(act.id, Outcome.RELEASED))
        signal.setitimer(signal.ITIMER_REAL, idle_s)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), float(sys.argv[sys.argv.index("--idle-s") + 1]))

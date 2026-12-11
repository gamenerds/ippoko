"""What the hub and the pointer worker say to each other: one JSON object per line on the worker's stdin and stdout.

The worker is `python -m ippoko.pointer`. Its first line is `Ready` or `Blocked`; after `Blocked` it exits.
Then it answers every `Act` with one `Result`, in order. It exits on stdin EOF and after its idle time with no `Act`.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

from ippoko.pointer.types import Outcome

PERMISSIONS = ("screen_recording", "accessibility")


@dataclass(frozen=True)
class Act:
    id: str
    instruction: str  # one gesture in Dexter's wording: `Click the "Send" button`
    timeout_s: float = 15.0


@dataclass(frozen=True)
class Ready:
    pass


@dataclass(frozen=True)
class Blocked:
    missing: tuple[str, ...]  # from PERMISSIONS


@dataclass(frozen=True)
class Result:
    id: str
    outcome: Outcome
    detail: str = ""


Message = Act | Ready | Blocked | Result
_KINDS: dict[str, type] = {"act": Act, "ready": Ready, "blocked": Blocked, "result": Result}
_NAMES = {kind: name for name, kind in _KINDS.items()}


def encode(message: Message) -> str:
    return json.dumps({"type": _NAMES[type(message)], **asdict(message)})


def decode(line: str) -> Message:
    """Raises ValueError for anything that is not one of ours."""
    try:
        body = json.loads(line)
        kind = _KINDS[body.pop("type")]
        if kind is Result:
            body["outcome"] = Outcome(body["outcome"])
        if kind is Blocked:
            body["missing"] = tuple(body["missing"])
        return kind(**body)
    except (KeyError, TypeError, AttributeError, json.JSONDecodeError) as exc:
        raise ValueError(f"not a pointer message: {line!r}") from exc

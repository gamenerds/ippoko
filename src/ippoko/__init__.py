from __future__ import annotations

import functools
import subprocess
from pathlib import Path

FALLBACK_VERSION = "0.0.0"


@functools.cache
def _version() -> str:
    """The newest release tag this checkout contains; releases are git tags, so git is the source of truth."""
    try:
        out = subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), "describe", "--tags", "--match", "v[0-9]*", "--abbrev=0"],
                             capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return FALLBACK_VERSION
    tag = out.stdout.strip() if out.returncode == 0 else ""
    return tag.removeprefix("v") or FALLBACK_VERSION


def __getattr__(name: str) -> str:
    if name == "__version__":
        return _version()
    raise AttributeError(name)

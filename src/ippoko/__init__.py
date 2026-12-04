from __future__ import annotations

import functools
import subprocess
from pathlib import Path

NO_VERSION = "v0.0.0"
CODE_ROOT = Path(__file__).resolve().parents[2]
"""Where this code lives: a git clone, or `versions/<tag>` of an installed copy. The user's data lives in
`config.root_dir` (IPPOKO_HOME), which may be elsewhere."""


def release_tag(code_root: Path = CODE_ROOT) -> str:
    """The `vX.Y.Z` of the code at `code_root`: the VERSION file an installed copy carries, else the newest tag git sees."""
    try:
        return (code_root / "VERSION").read_text().strip() or NO_VERSION
    except OSError:
        pass
    try:
        out = subprocess.run(["git", "-C", str(code_root), "describe", "--tags", "--match", "v[0-9]*", "--abbrev=0"],
                             capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return NO_VERSION
    return (out.stdout.strip() if out.returncode == 0 else "") or NO_VERSION


@functools.cache
def _version() -> str:
    return release_tag().removeprefix("v")


def __getattr__(name: str) -> str:
    if name == "__version__":
        return _version()
    raise AttributeError(name)

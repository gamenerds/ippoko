from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "native" / "build_app.sh"
_TOOLS = {
    "swift": 'if [[ "$*" == *--show-bin-path* ]]; then echo "$FAKE_BIN"; else mkdir -p "$FAKE_BIN"; echo new > "$FAKE_BIN/IppokoApp"; fi',
    "codesign": "exit 0",
    "security": "exit 1",
    "openssl": "exit 1",
    # The rename of the finished bundle over the installed one fails (a full disk, a busy volume).
    "mv": 'case "$1" in */.Ippoko-build.*/Ippoko.app) exit 1;; esac; exec /bin/mv "$@"',
}


@pytest.mark.skipif(shutil.which("zsh") is None, reason="build_app.sh is a zsh script")
def test_a_failed_move_into_place_keeps_the_installed_app(tmp_path: Path) -> None:
    native, shims = tmp_path / "native", tmp_path / "bin"
    (native / "Resources" / "Avatars").mkdir(parents=True)
    (native / "Resources" / "AppIcon.icns").write_text("icon")
    shutil.copy(_SCRIPT, native / "build_app.sh")
    shims.mkdir()
    for name, body in _TOOLS.items():
        (shims / name).write_text(f"#!/bin/zsh\n{body}\n")
        (shims / name).chmod(0o755)
    installed = native / "Ippoko.app" / "Contents" / "MacOS" / "IppokoApp"
    installed.parent.mkdir(parents=True)
    installed.write_text("old")

    env = {**os.environ, "PATH": f"{shims}:/usr/bin:/bin", "HOME": str(tmp_path), "FAKE_BIN": str(tmp_path / "build"),
           "IPPOKO_VERSION": "v0.5.0"}
    proc = subprocess.run(["/bin/zsh", str(native / "build_app.sh")], env=env, capture_output=True, text=True)

    assert proc.returncode != 0
    assert installed.read_text() == "old"
    assert [p.name for p in native.iterdir() if p.name.startswith(".Ippoko-build")] == []

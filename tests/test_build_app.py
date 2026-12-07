from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(shutil.which("zsh") is None, reason="build_app.sh is a zsh script")

_SCRIPT = Path(__file__).resolve().parents[1] / "native" / "build_app.sh"
_SWIFT = 'if [[ "$*" == *--show-bin-path* ]]; then echo "$FAKE_BIN"; else mkdir -p "$FAKE_BIN"; echo new > "$FAKE_BIN/IppokoApp"; fi'
# A fake keychain holds the password it was created with, so unlocking with any other password fails as it would for real.
_SECURITY = """case "$1" in
  create-keychain) setopt noclobber; { print -rn -- "$3" > "$4" } 2>/dev/null || { echo "A keychain with the same name already exists." >&2; exit 48; };;
  import) [[ -z "${FAIL_IMPORT:-}" ]];;
  delete-keychain) rm -f "$2";;
  unlock-keychain) [[ "$(cat "$4")" == "$3" ]];;
esac"""
# Each build waits here until the other one also reaches certificate creation, so builds that are not serialized both
# decide to create the identity before either has made the keychain.
_OPENSSL = """if [[ "$1" == req ]]; then
  touch "$BARRIER/$$"
  for i in {1..15}; do arrived=("$BARRIER"/*(N)); (( $#arrived >= 2 )) && break; sleep 0.1; done
fi"""


def _project(tmp_path: Path, tools: dict[str, str]) -> tuple[Path, dict[str, str]]:
    native, shims = tmp_path / "native", tmp_path / "bin"
    (native / "Resources" / "Avatars").mkdir(parents=True)
    (native / "Resources" / "AppIcon.icns").write_text("icon")
    shutil.copy(_SCRIPT, native / "build_app.sh")
    shims.mkdir()
    for name, body in {"swift": _SWIFT, **tools}.items():
        (shims / name).write_text(f"#!/bin/zsh\n{body}\n")
        (shims / name).chmod(0o755)
    env = {**os.environ, "PATH": f"{shims}:/usr/bin:/bin", "HOME": str(tmp_path), "FAKE_BIN": str(tmp_path / "build"),
           "IPPOKO_VERSION": "v0.5.0", "BARRIER": str(tmp_path / "barrier"), "CODESIGN_LOG": str(tmp_path / "codesign.log")}
    (tmp_path / "barrier").mkdir()
    return native, env


def _signing_dir(tmp_path: Path) -> Path:
    return tmp_path / "Library" / "Application Support" / "Ippoko" / "signing"


def test_a_failed_move_into_place_keeps_the_installed_app(tmp_path: Path) -> None:
    # The rename of the finished bundle over the installed one fails (a full disk, a busy volume).
    native, env = _project(tmp_path, {"codesign": "exit 0", "security": "exit 1", "openssl": "exit 1",
                                      "mv": 'case "$1" in */.Ippoko-build.*/Ippoko.app) exit 1;; esac; exec /bin/mv "$@"'})
    installed = native / "Ippoko.app" / "Contents" / "MacOS" / "IppokoApp"
    installed.parent.mkdir(parents=True)
    installed.write_text("old")

    proc = subprocess.run(["/bin/zsh", str(native / "build_app.sh")], env=env, capture_output=True, text=True)

    assert proc.returncode != 0
    assert installed.read_text() == "old"
    assert [p.name for p in native.iterdir() if p.name.startswith(".Ippoko-build")] == []


def test_concurrent_first_builds_share_one_signing_identity(tmp_path: Path) -> None:
    native, env = _project(tmp_path, {"security": _SECURITY, "openssl": _OPENSSL, "codesign": 'echo "$*" >> "$CODESIGN_LOG"'})

    builds = [subprocess.Popen(["/bin/zsh", str(native / "build_app.sh"), str(tmp_path / f"out{i}" / "Ippoko.app")],
                               env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for i in (1, 2)]
    outputs = [b.communicate(timeout=60)[0] for b in builds]

    assert [b.returncode for b in builds] == [0, 0], outputs
    signing = _signing_dir(tmp_path)
    assert (signing / "ippoko-signing.keychain-db").read_text() == (signing / "keychain.pass").read_text()
    signatures = (tmp_path / "codesign.log").read_text().splitlines()
    assert len(signatures) == 2 and all("--keychain" in s for s in signatures), signatures


def test_a_half_made_identity_is_removed_so_the_next_build_retries(tmp_path: Path) -> None:
    native, env = _project(tmp_path, {"security": _SECURITY, "openssl": "", "codesign": 'echo "$*" >> "$CODESIGN_LOG"'})

    proc = subprocess.run(["/bin/zsh", str(native / "build_app.sh")], env={**env, "FAIL_IMPORT": "1"},
                          capture_output=True, text=True)

    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert not (_signing_dir(tmp_path) / "ippoko-signing.keychain-db").exists()
    [signature] = (tmp_path / "codesign.log").read_text().splitlines()
    assert "--sign -" in signature and "--keychain" not in signature


def test_a_slow_first_build_keeps_its_signing_lock_past_300_wait_ticks(tmp_path: Path) -> None:
    slow_security = """case "$1" in
  create-keychain) setopt noclobber; { print -rn -- "$3" > "$4" } 2>/dev/null || { echo "exists" >&2; exit 48; };;
  import)
    touch "$IMPORT_STARTED"
    for i in {1..500}; do [[ -f "$ALLOW_IMPORT" ]] && break; /bin/sleep 0.01; done
    ;;
  delete-keychain) rm -f "$2";;
  unlock-keychain) [[ "$(cat "$4")" == "$3" ]];;
esac"""
    fast_sleep = """if [[ "$1" == "0.1" ]]; then
  echo x >> "$WAIT_TICKS"
  /bin/sleep 0.001
else
  /bin/sleep "$@"
fi"""
    native, env = _project(
        tmp_path,
        {"security": slow_security, "openssl": "", "sleep": fast_sleep, "codesign": 'echo "$*" >> "$CODESIGN_LOG"'},
    )
    import_started, allow_import, wait_ticks = tmp_path / "import.started", tmp_path / "import.allow", tmp_path / "ticks"
    env.update({"IMPORT_STARTED": str(import_started), "ALLOW_IMPORT": str(allow_import), "WAIT_TICKS": str(wait_ticks)})

    first = subprocess.Popen(["/bin/zsh", str(native / "build_app.sh"), str(tmp_path / "out1" / "Ippoko.app")],
                             env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    second = None
    try:
        for _ in range(500):
            if import_started.exists():
                break
            time.sleep(0.01)
        assert import_started.exists()

        second = subprocess.Popen(["/bin/zsh", str(native / "build_app.sh"), str(tmp_path / "out2" / "Ippoko.app")],
                                  env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for _ in range(500):
            if wait_ticks.exists() and len(wait_ticks.read_text().splitlines()) >= 350:
                break
            time.sleep(0.01)
        assert wait_ticks.exists() and len(wait_ticks.read_text().splitlines()) >= 350
        assert second.poll() is None, "second build must keep waiting while the first build is alive"
        allow_import.write_text("go")

        out1 = first.communicate(timeout=30)[0]
        out2 = second.communicate(timeout=30)[0]
    finally:
        for proc in (first, second):
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
    assert [first.returncode, second.returncode] == [0, 0], [out1, out2]
    signatures = (tmp_path / "codesign.log").read_text().splitlines()
    assert len(signatures) == 2 and all("--keychain" in s for s in signatures), signatures


def test_a_dead_builds_stale_signing_lock_is_reclaimed(tmp_path: Path) -> None:
    native, env = _project(tmp_path, {"security": _SECURITY, "openssl": "", "codesign": 'echo "$*" >> "$CODESIGN_LOG"'})
    dead = subprocess.Popen(["/usr/bin/true"])
    dead.wait()
    signing = _signing_dir(tmp_path)
    signing.mkdir(parents=True)
    (signing / ".signing.lock").write_text(f"{dead.pid}\n")

    proc = subprocess.run(["/bin/zsh", str(native / "build_app.sh")], env=env, capture_output=True, text=True, timeout=15)

    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert not (signing / ".signing.lock").exists()
    [signature] = (tmp_path / "codesign.log").read_text().splitlines()
    assert "--keychain" in signature

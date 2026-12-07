from __future__ import annotations

import os
import shutil
import signal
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


def test_a_slow_first_build_keeps_its_signing_lock_until_it_finishes(tmp_path: Path) -> None:
    slow_security = """case "$1" in
  create-keychain) setopt noclobber; { print -rn -- "$3" > "$4" } 2>/dev/null || { echo "exists" >&2; exit 48; };;
  import)
    touch "$IMPORT_STARTED"
    for i in {1..500}; do [[ -f "$ALLOW_IMPORT" ]] && break; /bin/sleep 0.01; done
    ;;
  delete-keychain) rm -f "$2";;
  unlock-keychain) [[ "$(cat "$4")" == "$3" ]];;
esac"""
    native, env = _project(
        tmp_path,
        {"security": slow_security, "openssl": "", "codesign": 'echo "$*" >> "$CODESIGN_LOG"'},
    )
    import_started, allow_import = tmp_path / "import.started", tmp_path / "import.allow"
    env.update({"IMPORT_STARTED": str(import_started), "ALLOW_IMPORT": str(allow_import)})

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
        time.sleep(0.4)
        assert second.poll() is None, "second build must keep waiting while the first build is alive"
        assert not (tmp_path / "codesign.log").exists()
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


def test_a_killed_builds_signing_lock_and_half_imported_keychain_recover(tmp_path: Path) -> None:
    slow_security = """case "$1" in
  create-keychain) setopt noclobber; { print -rn -- "$3" > "$4" } 2>/dev/null || { echo "exists" >&2; exit 48; };;
  import)
    touch "$LOCK_HELD"
    /bin/sleep 30
    ;;
  delete-keychain) rm -f "$2";;
  unlock-keychain) [[ "$(cat "$4")" == "$3" ]];;
esac"""
    native, env = _project(tmp_path, {"security": slow_security, "openssl": "", "codesign": 'echo "$*" >> "$CODESIGN_LOG"'})
    lock_held = tmp_path / "lock.held"
    first = subprocess.Popen(["/bin/zsh", str(native / "build_app.sh"), str(tmp_path / "out1" / "Ippoko.app")],
                             env={**env, "LOCK_HELD": str(lock_held)}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, start_new_session=True)
    try:
        for _ in range(500):
            if lock_held.exists():
                break
            time.sleep(0.01)
        assert lock_held.exists()
        os.killpg(first.pid, signal.SIGKILL)
        first.wait(timeout=5)
    finally:
        if first.poll() is None:
            os.killpg(first.pid, signal.SIGKILL)
            first.wait(timeout=5)

    signing = _signing_dir(tmp_path)
    assert not (signing / "ippoko-signing.keychain-db").exists(), "half-imported keychain must never be promoted"
    (tmp_path / "bin" / "security").write_text(f"#!/bin/zsh\n{_SECURITY}\n")
    proc = subprocess.run(["/bin/zsh", str(native / "build_app.sh"), str(tmp_path / "out2" / "Ippoko.app")],
                          env=env, capture_output=True, text=True, timeout=15)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert (signing / "ippoko-signing.keychain-db").read_text() == (signing / "keychain.pass").read_text()
    assert list(signing.glob(".ippoko-signing.staging.*")) == []
    [signature] = (tmp_path / "codesign.log").read_text().splitlines()
    assert "--keychain" in signature


def test_macos14_lockf_command_mode_serializes_concurrent_builds(tmp_path: Path) -> None:
    # macOS 14 Sonoma's lockf rejects single-fd invocations and requires `lockf ... FILE COMMAND [ARGS]`.
    sonoma_lockf = """if (( $# < 2 )); then echo "usage: lockf file command" >&2; exit 64; fi
exec /usr/bin/lockf "$@" """
    native, env = _project(
        tmp_path,
        {"lockf": sonoma_lockf, "security": _SECURITY, "openssl": _OPENSSL, "codesign": 'echo "$*" >> "$CODESIGN_LOG"'},
    )
    builds = [subprocess.Popen(["/bin/zsh", str(native / "build_app.sh"), str(tmp_path / f"out{i}" / "Ippoko.app")],
                               env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for i in (1, 2)]
    outputs = [b.communicate(timeout=30)[0] for b in builds]
    assert [b.returncode for b in builds] == [0, 0], outputs
    signatures = (tmp_path / "codesign.log").read_text().splitlines()
    assert len(signatures) == 2 and all("--keychain" in s for s in signatures), signatures


def test_legacy_lock_and_reclaim_directories_do_not_bypass_or_block_signing(tmp_path: Path) -> None:
    native, env = _project(tmp_path, {"security": _SECURITY, "openssl": _OPENSSL, "codesign": 'echo "$*" >> "$CODESIGN_LOG"'})
    signing = _signing_dir(tmp_path)
    (signing / ".signing.lock").mkdir(parents=True)
    (signing / ".signing.reclaim").mkdir(parents=True)

    builds = [subprocess.Popen(["/bin/zsh", str(native / "build_app.sh"), str(tmp_path / f"out{i}" / "Ippoko.app")],
                               env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for i in (1, 2)]
    outputs = [b.communicate(timeout=30)[0] for b in builds]

    assert [b.returncode for b in builds] == [0, 0], outputs
    assert (signing / "ippoko-signing.keychain-db").read_text() == (signing / "keychain.pass").read_text()
    signatures = (tmp_path / "codesign.log").read_text().splitlines()
    assert len(signatures) == 2 and all("--keychain" in s for s in signatures), signatures


def test_staging_cleanup_removes_only_dead_pids_and_preserves_live_siblings(tmp_path: Path) -> None:
    native, env = _project(tmp_path, {"security": _SECURITY, "openssl": "", "codesign": 'echo "$*" >> "$CODESIGN_LOG"'})
    signing = _signing_dir(tmp_path)
    signing.mkdir(parents=True)
    dead = subprocess.Popen(["/usr/bin/true"])
    dead.wait()
    live = subprocess.Popen(["/bin/sleep", "30"])
    try:
        dead_stage = signing / f".ippoko-signing.staging.{dead.pid}.keychain-db"
        live_stage = signing / f".ippoko-signing.staging.{live.pid}.keychain-db"
        dead_stage.write_text("stale")
        live_stage.write_text("in-progress")

        proc = subprocess.run(["/bin/zsh", str(native / "build_app.sh")], env=env, capture_output=True, text=True, timeout=15)

        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert not dead_stage.exists()
        assert live_stage.exists(), "a live build's staging keychain must never be deleted"
        [signature] = (tmp_path / "codesign.log").read_text().splitlines()
        assert "--keychain" in signature
    finally:
        live.kill()
        live.wait(timeout=5)

from __future__ import annotations

import http.client
import io
import json
import os
import plistlib
import subprocess
import sys
import tarfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import ippoko.native_host as native_host_mod
import ippoko.updater as updater_mod
from helpers import wait_for
from ippoko import release_tag
from ippoko.config import load_config
from ippoko.native_host import NativeHost
from ippoko.updater import (
    APP_HOME_ENV,
    CURRENT,
    DEV_CHECKOUT,
    FEED_ENV,
    PREVIOUS,
    AppHome,
    Cancelled,
    Phase,
    Release,
    UpdateError,
    Updater,
    release_tarball,
    run_command,
)

SIGNED = 'designated => identifier "com.ippoko.assistant.app" and certificate leaf = H"5e1f"'
AD_HOC = '# designated => cdhash H"ea00"'


def make_bundle(app: Path, version: str) -> None:
    exe = app / "Contents" / "MacOS" / "IppokoApp"
    exe.parent.mkdir(parents=True)
    exe.write_text(f"built {version}")
    (app / "Contents" / "Info.plist").write_bytes(plistlib.dumps({"CFBundleShortVersionString": version.removeprefix("v")}))


def make_version(home: AppHome, tag: str, *, ready: bool = True) -> Path:
    """A version as staging leaves it, without the build."""
    root = home.version(tag)
    make_bundle(root / "native" / "Ippoko.app", tag)
    (root / "VERSION").write_text(f"{tag}\n")
    if ready:
        (root / ".ready").touch()
    return root


def fail(home: AppHome, tag: str) -> None:
    """What the app's watchdog does when it rolls back from `tag`."""
    with (home.path / "failed").open("a") as f:
        f.write(f"{tag}\n")


class Crash(BaseException):
    """The process dying mid-stage (SIGKILL, power loss): no except or cleanup runs."""


@dataclass
class FakeTools:
    """Real files and git; uv, the app build and codesign are stand-ins that record what they were asked to do."""

    staged_signature: str = SIGNED
    fail_build: bool = False
    before: dict[str, Callable[[], None]] = field(default_factory=dict)
    """`before[step]` runs right before each such step (`uv sync`, `build_app.sh`, …)."""
    builds: list[str] = field(default_factory=list)
    syncs: list[Path] = field(default_factory=list)
    cancel: threading.Event | None = None
    """What the step in progress stops on."""

    def __call__(self, args: list[str], cwd: Path, env: dict[str, str], cancel: threading.Event | None = None) -> str:
        step = "build_app.sh" if args[0] == "/bin/zsh" else f"{Path(args[0]).name} {args[1]}"
        self.cancel = cancel
        if hook := self.before.get(step):
            hook()
        if cancel is not None and cancel.is_set():
            raise Cancelled
        if step == "build_app.sh":
            assert Path(args[1]) == cwd / "native" / "build_app.sh", "a version builds from its own source"
            if self.fail_build:
                raise UpdateError("build_app.sh failed", "swift build exited 1: error: no such module 'IppokoAudioCore'")
            make_bundle(Path(args[2]), env["IPPOKO_VERSION"])
            (cwd / "native" / ".build" / "release").mkdir(parents=True)
            self.builds.append(env["IPPOKO_VERSION"])
            return ""
        if args[:3] == ["codesign", "-d", "-r-"]:
            return self.staged_signature if "/versions/v0.5.0/" in args[3] else SIGNED
        if args[:2] == ["codesign", "--verify"]:
            return ""
        if args[1:] == ["sync", "--frozen"]:
            assert env["UV_PROJECT_ENVIRONMENT"] == str(cwd / ".venv")
            self.syncs.append(cwd)
            (cwd / ".venv" / "bin").mkdir(parents=True)
            return ""
        return run_command(args, cwd, env, cancel)


def source_tarball(path: Path, files: dict[str, str]) -> None:
    """A release tarball as GitHub serves it: the tree under one `<owner>-<repo>-<sha>/` directory."""
    with tarfile.open(path, "w:gz") as tar:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(f"gamenerds-ippoko-1a2b3c4/{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


V050_FILES = {"pyproject.toml": "[project]\nname = 'ippoko'\n", "native/build_app.sh": "exit 1\n", "src/ippoko/__init__.py": ""}


@dataclass
class Install:
    home: AppHome
    tools: FakeTools
    updater: Updater
    banners: list[str]

    def current(self) -> str | None:
        return self.home.linked(CURRENT)


@pytest.fixture()
def install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Install:
    """v0.4.0 installed and running from an app home whose path has a space; the feed offers v0.5.0."""
    home = AppHome(tmp_path / "Application Support" / "Ippoko")
    monkeypatch.setenv(APP_HOME_ENV, str(home.path))
    running = make_version(home, "v0.4.0")
    (running / ".good").touch()
    home.switch_to("v0.4.0")
    tarball = tmp_path / "v0.5.0.tar.gz"
    source_tarball(tarball, V050_FILES)
    feed = tmp_path / "releases.json"
    feed.write_text(json.dumps([
        {"tag_name": "v0.6.0", "draft": True, "body": "unpublished"},
        {"tag_name": "v0.6.0-rc.1", "prerelease": True, "body": "rc"},
        {"tag_name": "v0.4.0", "published_at": "2026-11-20T10:00:00Z", "body": "### New\n- First"},
        {"tag_name": "v0.5.0", "published_at": "2026-12-01T10:00:00Z", "body": "### Fixed\n- Second",
         "tarball_url": tarball.as_uri()},
    ]))
    monkeypatch.setenv(FEED_ENV, feed.as_uri())
    tools, banners = FakeTools(), []
    return Install(home, tools, Updater(running, home, run=tools, notify=banners.append), banners)


def test_feed_lists_published_releases_newest_first(install: Install) -> None:
    assert [(r.version, r.date, r.notes_md) for r in install.updater.releases()] == [
        ("v0.5.0", "2026-12-01", "### Fixed\n- Second"), ("v0.4.0", "2026-11-20", "### New\n- First")]


def test_check_stages_the_release_beside_the_running_one(install: Install) -> None:
    phases: list[Phase] = []
    install.updater._on_change = lambda s: phases.append(s.phase)
    status = install.updater.check()

    assert (status.phase, status.current, status.latest and status.latest.version) == (Phase.READY, "v0.4.0", "v0.5.0")
    assert phases == [Phase.CHECKING, Phase.AVAILABLE, Phase.DOWNLOADING, Phase.READY]
    staged = install.home.version("v0.5.0")
    assert (staged / "native" / "build_app.sh").read_text() == "exit 1\n", "the tarball's top directory is dropped"
    assert (staged / "VERSION").read_text() == "v0.5.0\n" and (staged / ".ready").exists()
    assert (staged / ".venv" / "bin").is_dir() and (staged / "native" / "Ippoko.app").is_dir()
    assert not (staged / "native" / ".build").exists()
    assert not (staged / ".source.tar.gz").exists()
    assert install.current() == "v0.4.0", "the running version stays current until Restart to Update"


def test_staging_is_idempotent(install: Install) -> None:
    install.updater.check()
    assert install.updater.check().phase == Phase.READY
    assert install.tools.builds == ["v0.5.0"]


def test_a_stage_cut_short_is_wiped_and_built_again(install: Install) -> None:
    def die() -> None:
        raise Crash

    install.tools.before["build_app.sh"] = die
    with pytest.raises(Crash):
        install.updater.check()
    staged = install.home.version("v0.5.0")
    (staged / "leftover").write_text("from the crashed attempt")
    assert not (staged / ".ready").exists()

    install.tools.before.clear()
    assert install.updater.check().phase == Phase.READY
    assert not (staged / "leftover").exists()
    assert install.tools.syncs == [staged, staged]


def test_a_stage_cut_short_while_unpacking_never_counts_as_ready(install: Install, tmp_path: Path,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    source_tarball(tmp_path / "v0.5.0.tar.gz", V050_FILES | {".ready": ""})
    real_extract = updater_mod._extract

    def extract_then_die(archive: Path, dest: Path) -> None:
        real_extract(archive, dest)
        raise Crash

    monkeypatch.setattr(updater_mod, "_extract", extract_then_die)
    with pytest.raises(Crash):
        install.updater.check()
    assert not install.home.is_ready("v0.5.0")

    monkeypatch.setattr(updater_mod, "_extract", real_extract)
    assert install.updater.check().phase == Phase.READY
    assert install.tools.builds == ["v0.5.0"], "the next check builds it instead of offering half a version"


def test_wiping_a_crashed_stage_cut_short_never_leaves_it_ready(install: Install, tmp_path: Path,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    crashed = make_version(install.home, "v0.5.0")  # the source brought `.ready`, then extraction died
    (crashed / ".staging").touch()
    real_rmtree = updater_mod.shutil.rmtree

    def remove_staging_then_die(path: Path, *args: object, **kwargs: object) -> None:
        (Path(path) / ".staging").unlink(missing_ok=True)
        raise Crash

    monkeypatch.setattr(updater_mod.shutil, "rmtree", remove_staging_then_die)
    with pytest.raises(Crash):
        install.updater.check()
    monkeypatch.setattr(updater_mod.shutil, "rmtree", real_rmtree)
    assert not install.home.is_ready("v0.5.0")


def test_markers_in_the_release_source_never_count(install: Install, tmp_path: Path) -> None:
    source_tarball(tmp_path / "v0.5.0.tar.gz", V050_FILES | {".ready": "", ".good": "", ".inuse": "", ".staging": ""})
    install.tools.fail_build = True
    assert install.updater.check().phase == Phase.FAILED
    assert not [m for m in (".ready", ".good", ".inuse") if (install.home.version("v0.5.0") / m).exists()]
    assert not install.home.is_ready("v0.5.0")

    install.tools.fail_build = False
    assert install.updater.check().phase == Phase.READY
    assert install.tools.builds == ["v0.5.0"], "the next check builds it again"


def test_up_to_date_on_the_latest_release(install: Install) -> None:
    updater = Updater(make_version(install.home, "v0.5.0"), install.home, run=install.tools)
    assert updater.check().phase == Phase.UP_TO_DATE
    assert install.tools.builds == []


def test_a_release_the_app_rolled_back_from_is_not_offered_again(install: Install) -> None:
    install.updater.check()
    fail(install.home, "v0.5.0")

    status = install.updater.check()
    assert (status.phase, status.message) == (Phase.UP_TO_DATE, "v0.5.0 didn't start here, so Ippoko stays on v0.4.0.")
    assert install.updater.install("v0.5.0") is None
    assert install.current() == "v0.4.0"


def test_a_failed_release_stays_failed_after_cleanup_deletes_it(install: Install) -> None:
    make_version(install.home, "v0.5.0")
    fail(install.home, "v0.5.0")
    install.home.clean()
    assert not install.home.version("v0.5.0").exists()

    assert install.updater.check().phase == Phase.UP_TO_DATE
    assert install.tools.builds == [], "never downloaded again"


def test_install_refuses_a_release_that_failed_since_it_was_downloaded(install: Install) -> None:
    install.updater.check()
    fail(install.home, "v0.5.0")

    assert install.updater.install("v0.5.0") is None
    assert install.current() == "v0.4.0"
    assert install.banners == ["v0.5.0 didn't start here before. Still on v0.4.0."]


def test_code_outside_the_app_home_is_a_development_checkout(install: Install, tmp_path: Path) -> None:
    clone = tmp_path / "code" / "ippoko"
    clone.mkdir(parents=True)
    (clone / "VERSION").write_text("v0.4.0\n")
    updater = Updater(clone, install.home, run=install.tools)
    assert (updater.managed, updater.status.phase, updater.status.message) == (False, Phase.UNSUPPORTED, DEV_CHECKOUT)

    status = updater.check()
    assert (status.phase, status.message, status.latest and status.latest.version) == (Phase.UNSUPPORTED, DEV_CHECKOUT, "v0.5.0")
    assert updater.install("v0.5.0") is None
    assert not install.home.version("v0.5.0").exists()
    assert install.updater.managed


def test_install_switches_current_and_keeps_the_previous_version(install: Install) -> None:
    install.updater.check()
    assert install.updater.install("v0.5.0") == ("v0.4.0", "v0.5.0")
    assert (install.current(), install.home.linked(PREVIOUS)) == ("v0.5.0", "v0.4.0")
    assert (install.home.path / CURRENT / "VERSION").read_text() == "v0.5.0\n"
    assert sorted(p.name for p in install.home.path.iterdir()) == [".lock", "current", "previous", "versions"]
    assert install.updater.status.phase == Phase.INSTALLING, "stays so until the app restarts into the new version"


def test_a_crash_before_the_switch_leaves_the_old_version_current(install: Install, monkeypatch: pytest.MonkeyPatch) -> None:
    install.updater.check()
    real_replace = Path.replace

    def die_before_current(self: Path, target: Path) -> Path:
        if Path(target).name == CURRENT:
            raise Crash
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", die_before_current)
    with pytest.raises(Crash):
        install.updater.install("v0.5.0")
    monkeypatch.undo()
    assert install.current() == "v0.4.0"
    assert (install.home.path / CURRENT / "VERSION").read_text() == "v0.4.0\n"


def test_rollback_switches_back_and_forth(install: Install) -> None:
    assert install.updater.rollback() is None, "nothing to go back to yet"
    install.updater.check()
    install.updater.install("v0.5.0")
    (install.home.version("v0.5.0") / ".good").touch()

    assert install.updater.rollback() == ("v0.5.0", "v0.4.0")
    assert (install.current(), install.home.linked(PREVIOUS)) == ("v0.4.0", "v0.5.0")
    assert install.updater.rollback() == ("v0.4.0", "v0.5.0")


def test_previous_is_always_a_version_that_proved_good(install: Install) -> None:
    """v0.4.0 is good; v0.5.0 is still on trial when the user moves on to v0.6.0, which then fails."""
    for tag in ("v0.5.0", "v0.6.0"):
        make_version(install.home, tag)
        install.home.switch_to(tag)
    assert install.home.linked(PREVIOUS) == "v0.4.0"
    assert install.updater.rollback() == ("v0.6.0", "v0.4.0")


def test_rollback_needs_a_complete_previous_version(install: Install) -> None:
    make_version(install.home, "v0.3.0", ready=False)
    install.home._point(PREVIOUS, "v0.3.0")
    assert install.updater.rollback() is None
    assert install.current() == "v0.4.0"


def test_cleanup_keeps_current_previous_and_everything_not_named_like_a_version(install: Install) -> None:
    home = install.home
    for tag in ("v0.1.0", "v0.2.0", "v0.3.0"):
        make_version(home, tag, ready=tag != "v0.2.0")
    home._point(PREVIOUS, "v0.3.0")
    for other in ("notes", "v0.3.0-rc.1", "v1"):
        (home.versions / other).mkdir()
    (home.versions / "v0.9.0").symlink_to(home.version("v0.1.0"))
    (home.path / "signing").mkdir()
    (home.path / "signing" / "ippoko-signing.keychain-db").write_text("key")

    install.updater.check()

    assert sorted(p.name for p in home.versions.iterdir()) == ["notes", "v0.3.0", "v0.3.0-rc.1", "v0.4.0", "v0.5.0", "v0.9.0", "v1"]
    assert (home.path / "signing" / "ippoko-signing.keychain-db").read_text() == "key"


_HOLD_LOCK = """
import sys, time
from pathlib import Path
from ippoko.updater import AppHome
with AppHome(Path(sys.argv[1])).lock(wait=True):
    print("locked", flush=True)
    time.sleep(float(sys.argv[2]))
"""


_RUN_FROM = """
import fcntl, sys, time
with open(sys.argv[1], "a") as f:
    fcntl.flock(f, fcntl.LOCK_SH)
    print("running", flush=True)
    time.sleep(30)
"""


def test_cleanup_never_deletes_a_version_an_app_runs_from(install: Install) -> None:
    """An app started from v0.3.0 before `current` moved on, like the app share-locking its version's .inuse."""
    make_version(install.home, "v0.3.0")
    app = subprocess.Popen([sys.executable, "-c", _RUN_FROM, str(install.home.version("v0.3.0") / ".inuse")],
                           stdout=subprocess.PIPE, text=True)
    try:
        assert app.stdout and app.stdout.readline() == "running\n"
        install.home.clean()
        assert install.home.version("v0.3.0").is_dir()
    finally:
        app.kill()
        app.wait(5)
    install.home.clean()
    assert not install.home.version("v0.3.0").exists()


def test_turning_automatic_updates_off_stops_the_download_and_deletes_it(install: Install) -> None:
    u, home, building = install.updater, install.home, threading.Event()
    install.tools.before["build_app.sh"] = lambda: (building.set(), install.tools.cancel and install.tools.cancel.wait(5))
    scheduled = threading.Thread(target=u.check)
    scheduled.start()
    assert building.wait(5)

    u.allow_downloads(False)
    scheduled.join(5)
    assert (u.status.phase, u.status.latest and u.status.latest.version) == (Phase.AVAILABLE, "v0.5.0")
    assert not home.version("v0.5.0").exists() and install.tools.builds == [] and install.banners == []
    assert install.current() == "v0.4.0" and home.is_ready("v0.4.0")

    del install.tools.before["build_app.sh"]
    assert u.check().phase == Phase.AVAILABLE, "a scheduled check that slipped in downloads nothing"
    assert not home.version("v0.5.0").exists()
    assert u.check(by_user=True).phase == Phase.READY, "Check for Updates still downloads"


def test_turning_automatic_updates_on_again_downloads_on_schedule(install: Install) -> None:
    install.updater.allow_downloads(False)
    install.updater.allow_downloads(True)
    assert install.updater.check().phase == Phase.READY


def test_unfinished_downloads_are_deleted_and_everything_else_kept(install: Install) -> None:
    home = install.home
    make_version(home, "v0.3.0")
    home._point(PREVIOUS, "v0.3.0")
    make_version(home, "v0.3.5")
    for tag in ("v0.4.5", "v0.4.6", "v0.4.7"):
        (make_version(home, tag, ready=False) / ".staging").touch()
    (home.version("v0.4.6") / ".ready").touch()  # a .ready beside .staging is still unfinished
    (home.versions / "notes").mkdir()
    app = subprocess.Popen([sys.executable, "-c", _RUN_FROM, str(home.version("v0.4.7") / ".inuse")],
                           stdout=subprocess.PIPE, text=True)
    try:
        assert app.stdout and app.stdout.readline() == "running\n"
        home.remove_unfinished()
    finally:
        app.kill()
        app.wait(5)
    assert sorted(p.name for p in home.versions.iterdir()) == ["notes", "v0.3.0", "v0.3.5", "v0.4.0", "v0.4.7"]


def test_a_development_checkout_never_touches_the_app_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = AppHome(tmp_path / "Ippoko")
    Updater(tmp_path / "clone", home).allow_downloads(False)
    assert not home.path.exists()


def test_a_stopped_download_writes_no_source(install: Install, tmp_path: Path) -> None:
    dest, stopped = tmp_path / "dest", threading.Event()
    dest.mkdir()
    stopped.set()
    with pytest.raises(Cancelled):
        release_tarball((tmp_path / "v0.5.0.tar.gz").as_uri(), stopped)(dest)
    assert not (dest / "pyproject.toml").exists()


def test_a_stopped_command_takes_everything_it_started_with_it(tmp_path: Path) -> None:
    cancel, pids = threading.Event(), tmp_path / "pids"
    threading.Timer(0.3, cancel.set).start()
    started = time.monotonic()
    with pytest.raises(Cancelled):
        run_command(["/bin/sh", "-c", f"sleep 30 & echo $! > {pids}; sleep 30"], tmp_path, {}, cancel)
    assert time.monotonic() - started < 5

    def gone(pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        return False

    assert wait_for(lambda: gone(int(pids.read_text())), 5), "the background sleep died too"


def test_another_process_holding_the_lock_makes_a_scheduled_check_skip_and_a_click_wait(install: Install) -> None:
    holder = subprocess.Popen([sys.executable, "-c", _HOLD_LOCK, str(install.home.path), "1.5"], stdout=subprocess.PIPE, text=True)
    assert holder.stdout and holder.stdout.readline() == "locked\n"

    started = time.monotonic()
    assert install.updater.check().phase == Phase.IDLE, "a scheduled check skips"
    assert time.monotonic() - started < 0.5
    assert install.updater.check(by_user=True).phase == Phase.READY
    assert time.monotonic() - started > 1.0, "the click ran only once the other process let go"
    holder.wait(5)


def test_a_check_the_user_starts_during_a_scheduled_one_waits_and_reports(install: Install) -> None:
    u, building, release = install.updater, threading.Event(), threading.Event()
    install.tools.fail_build = True
    install.tools.before["build_app.sh"] = lambda: (building.set(), release.wait(5))
    scheduled = threading.Thread(target=u.check)
    scheduled.start()
    assert building.wait(5)

    assert u.check().phase == Phase.DOWNLOADING, "another scheduled check skips"
    clicked = threading.Thread(target=lambda: u.check(by_user=True))
    clicked.start()
    time.sleep(0.2)
    release.set()
    scheduled.join(5)
    clicked.join(5)
    assert install.banners == ["build_app.sh failed. Still on v0.4.0."]


def test_restart_to_update_during_a_scheduled_check_still_installs(install: Install) -> None:
    u, checking, release = install.updater, threading.Event(), threading.Event()
    u.check()
    real_releases = u.releases

    def slow_releases() -> list[Release]:
        checking.set()
        release.wait(5)
        return real_releases()

    u.releases = slow_releases  # type: ignore[method-assign]
    scheduled = threading.Thread(target=u.check)
    scheduled.start()
    assert checking.wait(5)

    threading.Timer(0.2, release.set).start()
    assert u.install("v0.5.0") == ("v0.4.0", "v0.5.0")
    scheduled.join(5)
    assert install.current() == "v0.5.0"


def test_install_needs_a_downloaded_update(install: Install) -> None:
    install.updater.check(download=False)
    assert install.updater.install("v0.5.0") is None
    assert install.current() == "v0.4.0"
    assert install.banners == ["v0.5.0 isn't ready to install. Still on v0.4.0."]
    assert install.updater.status.phase == Phase.AVAILABLE


def test_install_switches_only_to_the_version_the_user_clicked(install: Install) -> None:
    install.updater.check()
    pushed: list[Phase] = []
    install.updater._on_change = lambda s: pushed.append(s.phase)

    assert install.updater.install("v0.6.0") is None
    assert install.current() == "v0.4.0"
    assert install.banners == ["v0.6.0 isn't ready to install. Still on v0.4.0."]
    assert pushed == [Phase.READY], "the app hears what is really ready"


@pytest.mark.parametrize("by_user", [True, False])
def test_only_a_check_the_user_started_announces_its_failure(install: Install, by_user: bool) -> None:
    install.tools.fail_build = True
    status = install.updater.check(by_user=by_user)
    assert (status.phase, status.message) == (Phase.FAILED, "Update failed: build_app.sh failed. Still on v0.4.0.")
    assert install.banners == (["build_app.sh failed. Still on v0.4.0."] if by_user else [])
    assert not (install.home.version("v0.5.0") / ".ready").exists()


def test_a_bundle_not_signed_like_the_running_one_is_never_staged(install: Install) -> None:
    install.tools.staged_signature = AD_HOC
    status = install.updater.check()
    assert status.message == "Update failed: the new version isn't signed like the installed one. Still on v0.4.0."
    assert not (install.home.version("v0.5.0") / ".ready").exists()


@pytest.mark.parametrize("by_user", [True, False])
def test_an_unreachable_feed_fails_quietly_unless_the_user_asked(install: Install, monkeypatch: pytest.MonkeyPatch,
                                                                 tmp_path: Path, by_user: bool) -> None:
    monkeypatch.setenv(FEED_ENV, (tmp_path / "missing.json").as_uri())
    status = install.updater.check(by_user=by_user)
    assert status.message == "Update failed: couldn't load the list of releases. Still on v0.4.0."
    assert install.banners == (["couldn't load the list of releases. Still on v0.4.0."] if by_user else [])


def test_a_missing_tarball_fails_the_download(install: Install, tmp_path: Path) -> None:
    (tmp_path / "v0.5.0.tar.gz").unlink()
    status = install.updater.check(by_user=True)
    assert status.message == "Update failed: couldn't download the release. Still on v0.4.0."
    assert not (install.home.version("v0.5.0") / ".ready").exists()


def test_a_dropped_connection_fails_the_check(install: Install, monkeypatch: pytest.MonkeyPatch) -> None:
    def drop(*_args: object, **_kwargs: object) -> None:
        raise http.client.RemoteDisconnected("Remote end closed connection without response")

    monkeypatch.setattr(updater_mod.urllib.request, "urlopen", drop)
    status = install.updater.check(by_user=True)
    assert status.message == "Update failed: couldn't load the list of releases. Still on v0.4.0."
    assert install.banners == ["couldn't load the list of releases. Still on v0.4.0."]


def test_an_unexpected_error_fails_the_check_instead_of_escaping(install: Install, caplog: pytest.LogCaptureFixture) -> None:
    install.tools.before["build_app.sh"] = lambda: [][0]
    status = install.updater.check()
    assert status.message == "Update failed: something unexpected went wrong. Still on v0.4.0."
    assert "IndexError" in caplog.text, "the log keeps the traceback"


def test_a_failed_command_is_one_line_for_the_user_and_in_full_for_the_log(tmp_path: Path) -> None:
    with pytest.raises(UpdateError) as failure:
        run_command(["git", "archive", "no-such-ref"], tmp_path, {})
    assert str(failure.value) == "git archive failed"
    assert "git archive no-such-ref exited" in failure.value.detail
    assert "not a git repository" in failure.value.detail


def test_feed_comes_from_the_repository_named_in_pyproject(install: Install, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv(FEED_ENV)
    (tmp_path / "pyproject.toml").write_text('[project.urls]\nRepository = "https://github.com/someone/ippoko-fork"\n')
    assert Updater(tmp_path, install.home).feed_url() == "https://api.github.com/repos/someone/ippoko-fork/releases?per_page=20"


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture()
def clone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The user's git clone at v0.4.0, with uncommitted config and data that must stay put."""
    for key, value in {"GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1", "GIT_AUTHOR_NAME": "t",
                       "GIT_AUTHOR_EMAIL": "t@example.com", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com"}.items():
        monkeypatch.setenv(key, value)
    repo = tmp_path / "code" / "ippoko"
    (repo / "native").mkdir(parents=True)
    git(repo, "init", "-q", "-b", "main")
    (repo / ".gitignore").write_text("config.toml\ndata/\n")
    (repo / "native" / "build_app.sh").write_text("exit 1\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "feat: first")
    git(repo, "tag", "v0.4.0")
    (repo / "config.toml").write_text("[assistant]\nname = 'Mika'\n")
    (repo / "native" / "build_app.sh").write_text("echo uncommitted edit\n")
    return repo


def test_bootstrap_installs_the_clones_head_and_reuses_it(clone: Path, install: Install, tmp_path: Path) -> None:
    home = AppHome(tmp_path / "fresh home")
    updater = Updater(clone, home, run=install.tools)
    assert updater.bootstrap(clone, clone) == "v0.4.0"
    assert home.linked(CURRENT) == "v0.4.0" and home.is_ready("v0.4.0")
    assert (home.version("v0.4.0") / "native" / "build_app.sh").read_text() == "exit 1\n", "the committed tree only"
    assert not (home.version("v0.4.0") / "config.toml").exists()
    assert git(clone, "status", "--porcelain") == "M native/build_app.sh"

    assert updater.bootstrap(clone, clone) == "v0.4.0"
    assert install.tools.builds == ["v0.4.0"]


def test_bootstrap_never_moves_current_back_to_an_older_clone(clone: Path, install: Install) -> None:
    make_version(install.home, "v0.5.0")
    install.home.switch_to("v0.5.0")
    assert Updater(clone, install.home, run=install.tools).bootstrap(clone, clone) == "v0.5.0"
    assert install.current() == "v0.5.0" and install.tools.builds == []


def test_bootstrap_never_reactivates_a_version_that_failed(clone: Path, tmp_path: Path, install: Install) -> None:
    home = AppHome(tmp_path / "fresh home")
    make_version(home, "v0.3.0")
    home.switch_to("v0.3.0")
    fail(home, "v0.4.0")

    with pytest.raises(UpdateError, match="v0.4.0 didn't start on this Mac before"):
        Updater(clone, home, run=install.tools).bootstrap(clone, clone)
    assert home.linked(CURRENT) == "v0.3.0" and install.tools.builds == []
    assert not (home.path / "data-home").exists(), "a refused install records no data home"


def test_bootstrap_that_cant_record_the_data_home_leaves_current_alone(clone: Path, tmp_path: Path, install: Install,
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    home = AppHome(tmp_path / "fresh home")
    make_version(home, "v0.3.0")
    home.switch_to("v0.3.0")

    def full_disk(path: Path, text: str) -> None:
        raise OSError("No space left on device")

    monkeypatch.setattr(updater_mod, "_write_atomic", full_disk)
    with pytest.raises(OSError):
        Updater(clone, home, run=install.tools).bootstrap(clone, clone)
    assert home.linked(CURRENT) == "v0.3.0", "the LaunchAgent keeps running what it ran"


def test_rollback_never_goes_back_to_a_version_that_failed(install: Install) -> None:
    install.updater.check()
    install.updater.install("v0.5.0")
    (install.home.version("v0.5.0") / ".good").touch()
    install.updater.rollback()
    fail(install.home, "v0.5.0")

    assert install.updater.rollback() is None
    assert install.current() == "v0.4.0"


def test_a_version_proves_itself_good_once_its_daemon_is_online(install: Install, clone: Path) -> None:
    staged = make_version(install.home, "v0.5.0")
    assert not (staged / ".good").exists(), "on trial until then"
    updater_mod.mark_good(staged, install.home)
    assert (staged / ".good").exists()

    updater_mod.mark_good(clone, install.home)
    assert not (clone / ".good").exists(), "a development checkout has no trial"


def test_a_version_the_app_rolled_back_from_is_never_marked_good(install: Install) -> None:
    staged = make_version(install.home, "v0.5.0")
    fail(install.home, "v0.5.0")
    updater_mod.mark_good(staged, install.home)
    assert not (staged / ".good").exists()


def test_marking_good_waits_for_the_lock(install: Install) -> None:
    staged = make_version(install.home, "v0.5.0")
    holder = subprocess.Popen([sys.executable, "-c", _HOLD_LOCK, str(install.home.path), "1"], stdout=subprocess.PIPE, text=True)
    assert holder.stdout and holder.stdout.readline() == "locked\n"
    started = time.monotonic()
    updater_mod.mark_good(staged, install.home)
    assert time.monotonic() - started > 0.5 and (staged / ".good").exists()
    holder.wait(5)


def test_version_comes_from_the_installed_copy_else_git(clone: Path, install: Install) -> None:
    assert release_tag(install.updater.code_root) == "v0.4.0"
    git(clone, "commit", "-q", "--allow-empty", "-m", "feat: second")
    git(clone, "tag", "v0.4.1")
    assert release_tag(clone) == "v0.4.1"


def test_app_drives_the_update_over_the_bridge(install: Install, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("IPPOKO_HOME", str(tmp_path))
    host = NativeHost(load_config(None), "/tmp/x-audio.sock", "/tmp/x-ctrl.sock")
    host.updater = Updater(install.updater.code_root, install.home, run=install.tools, on_change=lambda _status: host._push_state())
    sent: list[dict] = []
    host.bridge.send, host.daemon = sent.append, MagicMock()
    states = lambda: [m["update"] for m in sent if m["type"] == "state"]  # noqa: E731

    host._on_message({"type": "get_releases"})
    assert wait_for(lambda: any(m["type"] == "releases" for m in sent))
    assert next(m for m in sent if m["type"] == "releases") == {"type": "releases", "current": "v0.4.0", "error": "", "items": [
        {"version": "v0.5.0", "date": "2026-12-01", "notes_md": "### Fixed\n- Second"},
        {"version": "v0.4.0", "date": "2026-11-20", "notes_md": "### New\n- First"}], "failed": []}

    host._on_message({"type": "check_update"})
    assert wait_for(lambda: states() and states()[-1]["phase"] == "ready", 10)
    assert [s["phase"] for s in states()] == ["checking", "available", "downloading", "ready"]
    assert states()[-1] == {"phase": "ready", "current": "v0.4.0", "latest": "v0.5.0", "message": ""}

    host._on_message({"type": "install_update", "version": "v0.5.0"})
    assert wait_for(lambda: sent[-1]["type"] == "restart_for_update", 10)
    assert sent[-1] == {"type": "restart_for_update", "from": "v0.4.0", "to": "v0.5.0"}
    assert install.current() == "v0.5.0"


def test_whats_new_hears_which_versions_didnt_start(install: Install, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("IPPOKO_HOME", str(tmp_path))
    host = NativeHost(load_config(None), "/tmp/x-audio.sock", "/tmp/x-ctrl.sock")
    host.updater = Updater(install.updater.code_root, install.home, run=install.tools)
    fail(install.home, "v0.5.0")
    sent: list[dict] = []
    host.bridge.send, host.daemon = sent.append, MagicMock()

    host._on_message({"type": "get_releases"})
    assert wait_for(lambda: sent)
    assert sent[0]["failed"] == ["v0.5.0"]


def test_a_failed_check_from_the_menu_posts_a_banner(install: Install, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    banners: list[tuple[str, str]] = []
    monkeypatch.setattr(native_host_mod, "send_macos_notification", lambda title, body, *a, **k: banners.append((title, body)))
    monkeypatch.setenv("IPPOKO_HOME", str(tmp_path))
    monkeypatch.setenv(FEED_ENV, (tmp_path / "missing.json").as_uri())
    cfg = load_config(None)
    cfg.assistant.name = "Mika"
    host = NativeHost(cfg, "/tmp/x-audio.sock", "/tmp/x-ctrl.sock")
    host.updater = Updater(install.updater.code_root, install.home, run=install.tools, notify=host._update_failed)
    host.bridge.send, host.daemon = MagicMock(), MagicMock()

    host._on_message({"type": "check_update"})
    assert wait_for(lambda: banners)
    assert banners == [("Mika — Update Failed", "couldn't load the list of releases. Still on v0.4.0.")]


def test_automatic_checks_follow_the_setting_without_a_restart(install: Install, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(updater_mod, "FIRST_CHECK_DELAY_SEC", 0.0)
    monkeypatch.setattr(updater_mod, "CHECK_INTERVAL_SEC", 0.0)
    stop, setting, ticks, checks = threading.Event(), {"on": False}, [], []

    def enabled() -> bool:
        ticks.append(setting["on"])
        if len(ticks) == 2:
            setting["on"] = True
        if len(ticks) == 4:
            stop.set()
        return ticks[-1]

    monkeypatch.setattr(install.updater, "check", lambda: checks.append(True))
    install.updater.run_forever(stop, enabled)
    assert ticks == [False, False, True, True] and len(checks) == 2


def test_the_settings_toggle_saves_the_choice_and_checks_when_turned_on(install: Install, monkeypatch: pytest.MonkeyPatch,
                                                                         tmp_path: Path) -> None:
    monkeypatch.setenv("IPPOKO_HOME", str(tmp_path))
    (tmp_path / "config.toml").write_text("[assistant]\nname = 'Mika'\n")
    cfg = load_config(None)
    host = NativeHost(cfg, "/tmp/x-audio.sock", "/tmp/x-ctrl.sock")
    host.bridge.send, host.daemon = MagicMock(), MagicMock()
    calls: list[str] = []
    monkeypatch.setattr(host.updater, "check", lambda *a, **k: calls.append("check"))
    monkeypatch.setattr(host.updater, "allow_downloads", lambda allowed: calls.append(f"allow {allowed}"))

    host._on_message({"type": "set_auto_update", "enabled": False})
    assert load_config(None).updates.enabled is False and host._meta()["auto_update"] is False
    assert wait_for(lambda: calls == ["allow False"])
    time.sleep(0.2)
    assert calls == ["allow False"], "turning it off checks nothing"

    host._on_message({"type": "set_auto_update", "enabled": True})
    assert load_config(None).updates.enabled is True and host._meta()["auto_update"] is True
    assert wait_for(lambda: calls == ["allow False", "allow True", "check"])


def test_a_version_on_trial_does_not_stage_an_update(install: Install) -> None:
    make_version(install.home, "v0.3.0")
    (install.home.version("v0.3.0") / ".good").touch()
    install.home.switch_to("v0.3.0")
    (install.home.version("v0.4.0") / ".good").unlink()
    install.home.switch_to("v0.4.0")

    status = install.updater.check(download=True)
    assert status.phase == Phase.AVAILABLE
    assert install.tools.builds == [], "never holds the lock for a build while the running version is still on trial"
    assert not install.home.is_ready("v0.5.0")

    updater_mod.mark_good(install.updater.code_root, install.home)
    status = install.updater.check(download=True)
    assert status.phase == Phase.READY and install.tools.builds == ["v0.5.0"]


def test_stop_ends_a_running_download_and_its_child_process_group(install: Install, tmp_path: Path) -> None:
    child_pid_file = tmp_path / "child.pid"
    started = threading.Event()

    def spawn_group(args: list[str], cwd: Path, env: dict[str, str], cancel: threading.Event | None = None) -> str:
        if args[1:] == ["sync", "--frozen"]:
            started.set()
            cmd = [sys.executable, "-c", (
                f"import subprocess, sys, time; "
                f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
                f"open({str(child_pid_file)!r}, 'w').write(str(p.pid)); "
                f"time.sleep(60)"
            )]
            return run_command(cmd, cwd, env, cancel)
        return install.tools(args, cwd, env, cancel)

    updater = Updater(install.updater.code_root, install.home, run=spawn_group)
    worker = threading.Thread(target=updater.check, daemon=True)
    worker.start()
    assert wait_for(lambda: started.is_set() and child_pid_file.exists() and child_pid_file.read_text().strip())
    child_pid = int(child_pid_file.read_text().strip())

    updater.stop(wait=True, timeout=5.0)
    worker.join(timeout=5.0)
    assert not worker.is_alive() and updater.status.phase == Phase.AVAILABLE

    def child_gone() -> bool:
        try:
            os.kill(child_pid, 0)
            return False
        except ProcessLookupError:
            return True

    assert wait_for(child_gone, 2.0), "child processes inside the session group exit on shutdown"


def test_cleanup_error_during_cancel_still_leaves_available_and_keeps_loop_alive(
    install: Install, monkeypatch: pytest.MonkeyPatch
) -> None:
    install.tools.before["uv sync"] = lambda: install.updater.stop(wait=False)
    monkeypatch.setattr(AppHome, "remove_unfinished", MagicMock(side_effect=OSError("dir busy")))

    status = install.updater.check(download=True)
    assert status.phase == Phase.AVAILABLE

    monkeypatch.setattr(updater_mod, "FIRST_CHECK_DELAY_SEC", 0.0)
    monkeypatch.setattr(updater_mod, "CHECK_INTERVAL_SEC", 0.0)
    stop, attempts = threading.Event(), 0

    def flaky_check() -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("transient")
        stop.set()

    monkeypatch.setattr(install.updater, "check", flaky_check)
    install.updater.run_forever(stop, lambda: True)
    assert attempts == 2

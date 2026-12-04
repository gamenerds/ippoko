from __future__ import annotations

import http.client
import json
import os
import plistlib
import shutil
import subprocess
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
from ippoko.config import load_config
from ippoko.native_host import NativeHost
from ippoko.updater import DEV_CHECKOUT, FEED_ENV, Phase, Release, UpdateError, Updater, run_command


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


SIGNED = 'designated => identifier "com.ippoko.assistant.app" and certificate leaf = H"5e1f"'
AD_HOC = '# designated => cdhash H"ea00"'


def make_bundle(app: Path, version: str) -> None:
    exe = app / "Contents" / "MacOS" / "IppokoApp"
    exe.parent.mkdir(parents=True)
    exe.write_text(f"built {version}")
    os.utime(exe, (1, 1))  # built before the install checks out the sources it was built from
    (app / "Contents" / "Info.plist").write_bytes(plistlib.dumps({"CFBundleShortVersionString": version.removeprefix("v")}))


class Crash(BaseException):
    """The process dying mid-install (SIGKILL, power loss): no except or rollback runs."""


@dataclass
class FakeTools:
    """Real git; the app build and uv are stand-ins that record what they were asked to do."""

    root: Path
    fail_live_syncs: int = 0
    fail_build: bool = False
    staged_signature: str = SIGNED
    before: dict[str, Callable[[], None]] = field(default_factory=dict)
    """`before[step]` runs right before each such step (`git merge`, `uv sync`, `build_app.sh`, …)."""
    builds: list[str] = field(default_factory=list)
    syncs: list[Path] = field(default_factory=list)

    def __call__(self, args: list[str], cwd: Path, env: dict[str, str]) -> str:
        step = "build_app.sh" if args[0] == "/bin/zsh" else f"{Path(args[0]).name} {args[1]}"
        if hook := self.before.get(step):
            hook()
        if args[0] == "/bin/zsh" and args[1].endswith("native/build_app.sh"):
            assert Path(args[1]).is_relative_to(cwd), "the update builds from its staged source"
            if self.fail_build:
                raise UpdateError("build_app.sh failed", "swift build exited 1: error: no such module 'IppokoAudioCore'")
            make_bundle(Path(args[2]), env["IPPOKO_VERSION"])
            self.builds.append(env["IPPOKO_VERSION"])
            return ""
        if args[:3] == ["codesign", "-d", "-r-"]:
            return SIGNED if Path(args[3]) == self.root / "native" / "Ippoko.app" else self.staged_signature
        if args[:2] == ["codesign", "--verify"]:
            return ""
        if args[1:] == ["sync", "--frozen"]:
            self.syncs.append(cwd)
            if self.fail_live_syncs and cwd == self.root:
                self.fail_live_syncs -= 1
                raise UpdateError("uv sync failed", "uv sync --frozen exited 1: no matching wheel for mlx")
            return ""
        return run_command(args, cwd, env)


@dataclass
class Checkout:
    root: Path
    tools: FakeTools
    updater: Updater
    banners: list[str]

    def bundle(self) -> str:
        return (self.root / "native" / "Ippoko.app" / "Contents" / "MacOS" / "IppokoApp").read_text()


@pytest.fixture()
def checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Checkout:
    """A clone at v0.4.0 of an origin that has released v0.5.0, with an installed app bundle and a file:// feed."""
    (tmp_path / "gitconfig").write_text("")
    for key, value in {"GIT_CONFIG_GLOBAL": str(tmp_path / "gitconfig"), "GIT_CONFIG_NOSYSTEM": "1",
                       "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
                       "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com"}.items():
        monkeypatch.setenv(key, value)
    seed = tmp_path / "seed"
    (seed / "native").mkdir(parents=True)
    git(seed, "init", "-q", "-b", "main")
    (seed / ".gitignore").write_text("data/\nnative/Ippoko.app/\nconfig.toml\n")
    (seed / "native" / "build_app.sh").write_text("exit 1\n")
    for version in ("v0.4.0", "v0.5.0"):
        (seed / "VERSION").write_text(version)
        if version == "v0.5.0":
            (seed / "config.toml").write_text("# defaults that v0.5.0 starts to track\n")
            git(seed, "add", "-f", "config.toml")
        git(seed, "add", "-A")
        git(seed, "commit", "-q", "-m", f"feat: {version}")
        git(seed, "tag", version)
    origin = tmp_path / "origin.git"
    subprocess.run(["git", "clone", "-q", "--bare", str(seed), str(origin)], check=True)
    root = tmp_path / "ippoko"
    subprocess.run(["git", "clone", "-q", str(origin), str(root)], check=True)
    git(root, "reset", "-q", "--hard", "v0.4.0")
    git(root, "tag", "-d", "v0.5.0")  # the clone was made before v0.5.0 existed
    make_bundle(root / "native" / "Ippoko.app", "v0.4.0")
    feed = tmp_path / "releases.json"
    feed.write_text(json.dumps([
        {"tag_name": "v0.6.0", "draft": True, "body": "unpublished"},
        {"tag_name": "v0.6.0-rc.1", "prerelease": True, "body": "rc"},
        {"tag_name": "v0.4.0", "published_at": "2026-11-20T10:00:00Z", "body": "### New\n- First"},
        {"tag_name": "v0.5.0", "published_at": "2026-12-01T10:00:00Z", "body": "### Fixed\n- Second"},
    ]))
    monkeypatch.setenv(FEED_ENV, feed.as_uri())
    tools, banners = FakeTools(root), []
    return Checkout(root, tools, Updater(root, run=tools, notify=banners.append), banners)


V050 = Release("v0.5.0", "2026-12-01", "### Fixed\n- Second")


def test_feed_lists_published_releases_newest_first(checkout: Checkout) -> None:
    assert checkout.updater.releases() == [V050, Release("v0.4.0", "2026-11-20", "### New\n- First")]


def test_check_finds_the_release_then_stages_it_without_touching_the_install(checkout: Checkout) -> None:
    u = checkout.updater
    assert u.check(download=False).to_dict() == {"phase": "available", "current": "v0.4.0", "latest": "v0.5.0", "message": ""}

    assert u.check().phase == Phase.READY
    stage = checkout.root / "data" / "updates" / "v0.5.0"
    assert sorted(p.name for p in stage.iterdir()) == ["Ippoko.app", "ready.json"]
    assert checkout.tools.builds == ["v0.5.0"]
    assert checkout.tools.syncs == [stage / "src"]
    assert git(checkout.root, "describe", "--tags") == "v0.4.0"
    assert checkout.bundle() == "built v0.4.0"


def test_staging_is_idempotent(checkout: Checkout) -> None:
    updates = checkout.root / "data" / "updates"
    (updates / "v0.3.0").mkdir(parents=True)
    (updates / "v0.5.0" / "src.partial").mkdir(parents=True)  # a download that crashed halfway

    assert checkout.updater.check().phase == Phase.READY
    assert checkout.updater.check().phase == Phase.READY
    assert checkout.tools.builds == ["v0.5.0"]
    assert sorted(p.name for p in updates.iterdir()) == ["v0.5.0"]
    assert not (updates / "v0.5.0" / "src.partial").exists()


def test_up_to_date_on_the_latest_release(checkout: Checkout) -> None:
    git(checkout.root, "fetch", "-q", "origin", "tag", "v0.5.0")
    git(checkout.root, "merge", "-q", "--ff-only", "v0.5.0")
    assert checkout.updater.check().phase == Phase.UP_TO_DATE


def test_modified_tracked_files_make_updates_unsupported(checkout: Checkout) -> None:
    (checkout.root / "VERSION").write_text("edited")
    status = checkout.updater.check()
    assert (status.phase, status.message) == (Phase.UNSUPPORTED, "Ippoko's files have local changes. Update with git.")
    assert checkout.tools.builds == []


def test_local_commits_make_updates_unsupported(checkout: Checkout) -> None:
    (checkout.root / "mine.txt").write_text("x")
    git(checkout.root, "add", "mine.txt")
    git(checkout.root, "commit", "-q", "-m", "my change")
    status = checkout.updater.check()
    assert (status.phase, status.latest, status.message) == (Phase.UNSUPPORTED, V050, DEV_CHECKOUT)


def test_a_release_never_overwrites_a_file_it_starts_to_track(checkout: Checkout) -> None:
    (checkout.root / "config.toml").write_text("my settings")
    status = checkout.updater.check()
    assert (status.phase, status.message) == (
        Phase.UNSUPPORTED, "v0.5.0 adds files you already have (config.toml). Move them aside, then update.")

    (checkout.root / "config.toml").unlink()
    checkout.updater.check()
    (checkout.root / "config.toml").write_text("my settings")
    assert checkout.updater.install() is None
    assert (checkout.root / "config.toml").read_text() == "my settings"
    assert git(checkout.root, "describe", "--tags") == "v0.4.0"


def test_not_a_git_checkout_is_unsupported(tmp_path: Path) -> None:
    assert Updater(tmp_path).check().phase == Phase.UNSUPPORTED


@pytest.mark.parametrize("detached", [False, True])
def test_install_fast_forwards_and_swaps_in_the_staged_bundle(checkout: Checkout, detached: bool) -> None:
    root, u = checkout.root, checkout.updater
    if detached:
        git(root, "checkout", "-q", "--detach")
    u.check()

    assert u.install() == ("v0.4.0", "v0.5.0")
    assert git(root, "rev-parse", "HEAD") == git(root, "rev-parse", "v0.5.0^{commit}")
    assert git(root, "branch", "--show-current") == ("" if detached else "main")
    assert (root / "VERSION").read_text() == "v0.5.0"
    assert checkout.tools.syncs[-1] == root
    assert checkout.bundle() == "built v0.5.0"
    exe = root / "native" / "Ippoko.app" / "Contents" / "MacOS" / "IppokoApp"
    assert exe.stat().st_mtime >= (root / "VERSION").stat().st_mtime, "the relaunch must not rebuild"
    assert not (root / "data" / "updates" / "v0.5.0").exists()


def test_failed_install_rolls_back_and_always_tells_the_user(checkout: Checkout, caplog: pytest.LogCaptureFixture) -> None:
    root, u = checkout.root, checkout.updater
    before = git(root, "rev-parse", "HEAD")
    u.check()
    checkout.tools.fail_live_syncs = 1

    assert u.install() is None
    assert (u.status.phase, u.status.message) == (Phase.FAILED, "Update failed: uv sync failed. Still on v0.4.0.")
    assert checkout.banners == ["uv sync failed. Still on v0.4.0."]
    assert "no matching wheel for mlx" in caplog.text, "the log keeps the full error"
    assert git(root, "rev-parse", "HEAD") == before
    assert checkout.tools.syncs[-2:] == [root, root], "re-synced the venv for the old version"
    assert checkout.bundle() == "built v0.4.0"

    assert u.check(by_user=True).phase == Phase.READY, "Retry finds the download still staged"
    assert u.install() == ("v0.4.0", "v0.5.0")


def test_an_edit_made_while_the_install_starts_is_never_erased(checkout: Checkout) -> None:
    root, u = checkout.root, checkout.updater
    u.check()
    checkout.tools.before["git merge"] = lambda: (root / "VERSION").write_text("edited")

    assert u.install() is None
    assert u.status.phase == Phase.FAILED
    assert (root / "VERSION").read_text() == "edited"
    assert git(root, "rev-parse", "HEAD") == git(root, "rev-parse", "v0.4.0")
    assert checkout.bundle() == "built v0.4.0"
    assert not (root / "data" / "updates" / "install.json").exists()


def test_an_edit_that_blocks_the_undo_is_kept_and_the_next_check_finishes(checkout: Checkout) -> None:
    root, u = checkout.root, checkout.updater
    u.check()
    checkout.tools.fail_live_syncs = 1
    checkout.tools.before["uv sync"] = lambda: (root / "VERSION").write_text("edited")

    assert u.install() is None
    assert (root / "VERSION").read_text() == "edited"
    assert (root / "data" / "updates" / "install.json").exists(), "left for the next start to settle"

    checkout.tools.before.clear()
    assert u.check().message == "Ippoko's files have local changes. Update with git."
    assert (root / "VERSION").read_text() == "edited"
    assert git(root, "rev-parse", "HEAD") == git(root, "rev-parse", "v0.5.0^{commit}")
    assert checkout.bundle() == "built v0.5.0"
    assert not (root / "data" / "updates" / "install.json").exists()


def _crash_at_live_sync(checkout: Checkout) -> None:
    """Restart to Update, killed after git moved to v0.5.0 and before the bundle swap."""
    checkout.updater.check()

    def crash() -> None:
        raise Crash

    checkout.tools.before["uv sync"] = crash
    with pytest.raises(Crash):
        checkout.updater.install()
    checkout.tools.before.clear()
    assert git(checkout.root, "describe", "--tags") == "v0.5.0"
    assert checkout.bundle() == "built v0.4.0"


def test_the_next_start_finishes_an_install_cut_short(checkout: Checkout) -> None:
    root = checkout.root
    _crash_at_live_sync(checkout)
    installed: list[tuple[str, str]] = []

    Updater(root, run=checkout.tools, on_installed=lambda *versions: installed.append(versions)).resume()
    assert installed == [("v0.4.0", "v0.5.0")]
    assert checkout.bundle() == "built v0.5.0"
    assert checkout.tools.syncs[-1] == root
    assert git(root, "describe", "--tags") == "v0.5.0"
    assert not (root / "data" / "updates" / "install.json").exists()
    assert Updater(root, run=checkout.tools).check().phase == Phase.UP_TO_DATE


def test_the_next_start_undoes_an_install_cut_short_whose_bundle_is_gone(checkout: Checkout) -> None:
    root = checkout.root
    _crash_at_live_sync(checkout)
    shutil.rmtree(root / "data" / "updates" / "v0.5.0")
    syncs = len(checkout.tools.syncs)

    assert Updater(root, run=checkout.tools).check(download=False).phase == Phase.AVAILABLE
    assert git(root, "describe", "--tags") == "v0.4.0"
    assert checkout.tools.syncs[syncs:] == [root], "re-synced the venv for the old version"
    assert checkout.bundle() == "built v0.4.0"
    assert not (root / "data" / "updates" / "install.json").exists()


def test_a_journal_left_by_a_finished_install_settles_without_changes(checkout: Checkout) -> None:
    root, journal = checkout.root, checkout.root / "data" / "updates" / "install.json"
    checkout.updater.check()
    left: list[str] = []
    checkout.tools.before["uv sync"] = lambda: left.append(journal.read_text())
    assert checkout.updater.install() == ("v0.4.0", "v0.5.0")
    checkout.tools.before.clear()
    journal.write_text(left[0])
    head, exe = git(root, "rev-parse", "HEAD"), root / "native" / "Ippoko.app" / "Contents" / "MacOS" / "IppokoApp"
    built_at = exe.stat().st_mtime

    assert Updater(root, run=checkout.tools).check().phase == Phase.UP_TO_DATE
    assert git(root, "rev-parse", "HEAD") == head
    assert (checkout.bundle(), exe.stat().st_mtime) == ("built v0.5.0", built_at)
    assert not journal.exists()


def test_a_release_tag_moved_after_the_download_is_downloaded_again(checkout: Checkout) -> None:
    root, u, seed = checkout.root, checkout.updater, checkout.root.parent / "seed"
    u.check()
    git(seed, "commit", "-q", "--allow-empty", "-m", "fix: retagged")
    git(seed, "tag", "-f", "v0.5.0")
    git(seed, "push", "-q", "-f", str(root.parent / "origin.git"), "refs/tags/v0.5.0")

    assert u.install() is None
    assert u.status.message == "Update failed: v0.5.0 changed since it was downloaded. Check for updates to download it again. Still on v0.4.0."
    assert git(root, "describe", "--tags") == "v0.4.0"
    assert checkout.bundle() == "built v0.4.0"

    assert u.check(by_user=True).phase == Phase.READY
    assert checkout.tools.builds == ["v0.5.0", "v0.5.0"]
    assert u.install() == ("v0.4.0", "v0.5.0")
    assert git(root, "rev-parse", "HEAD") == git(seed, "rev-parse", "v0.5.0")


def test_a_failure_to_date_the_new_bundle_leaves_the_old_install_whole(checkout: Checkout, monkeypatch: pytest.MonkeyPatch) -> None:
    checkout.updater.check()

    def refuse(*_args: object) -> None:
        raise PermissionError("Operation not permitted")

    monkeypatch.setattr(updater_mod.os, "utime", refuse)
    assert checkout.updater.install() is None
    assert git(checkout.root, "describe", "--tags") == "v0.4.0"
    assert checkout.bundle() == "built v0.4.0"


def test_install_refused_by_a_since_edited_checkout_is_a_failure_too(checkout: Checkout) -> None:
    checkout.updater.check()
    (checkout.root / "VERSION").write_text("edited")
    assert checkout.updater.install() is None
    assert checkout.updater.status.message == "Update failed: Ippoko's files have local changes. Update with git. Still on v0.4.0."
    assert checkout.banners == ["Ippoko's files have local changes. Update with git. Still on v0.4.0."]


@pytest.mark.parametrize("by_user", [True, False])
def test_only_a_check_the_user_started_announces_its_failure(checkout: Checkout, by_user: bool) -> None:
    checkout.tools.fail_build = True
    status = checkout.updater.check(by_user=by_user)
    assert (status.phase, status.message) == (Phase.FAILED, "Update failed: build_app.sh failed. Still on v0.4.0.")
    assert checkout.banners == (["build_app.sh failed. Still on v0.4.0."] if by_user else [])


def test_a_bundle_not_signed_like_the_installed_one_is_never_staged(checkout: Checkout) -> None:
    checkout.tools.staged_signature = AD_HOC
    status = checkout.updater.check()
    assert status.message == "Update failed: the new version isn't signed like the installed one. Still on v0.4.0."
    assert not (checkout.root / "data" / "updates" / "v0.5.0" / "ready.json").exists()


@pytest.mark.parametrize("by_user", [True, False])
def test_an_unreachable_feed_fails_quietly_unless_the_user_asked(checkout: Checkout, monkeypatch: pytest.MonkeyPatch,
                                                                 tmp_path: Path, by_user: bool) -> None:
    monkeypatch.setenv(FEED_ENV, (tmp_path / "missing.json").as_uri())
    status = checkout.updater.check(by_user=by_user)
    assert status.message == "Update failed: couldn't load the list of releases. Still on v0.4.0."
    assert checkout.banners == (["couldn't load the list of releases. Still on v0.4.0."] if by_user else [])


def test_a_dropped_connection_fails_the_check(checkout: Checkout, monkeypatch: pytest.MonkeyPatch) -> None:
    def drop(*_args: object, **_kwargs: object) -> None:
        raise http.client.RemoteDisconnected("Remote end closed connection without response")

    monkeypatch.setattr(updater_mod.urllib.request, "urlopen", drop)
    status = checkout.updater.check(by_user=True)
    assert status.message == "Update failed: couldn't load the list of releases. Still on v0.4.0."
    assert checkout.banners == ["couldn't load the list of releases. Still on v0.4.0."]


def test_an_unexpected_error_fails_the_check_instead_of_escaping(checkout: Checkout, caplog: pytest.LogCaptureFixture) -> None:
    checkout.tools.before["build_app.sh"] = lambda: [][0]
    status = checkout.updater.check()
    assert status.message == "Update failed: something unexpected went wrong. Still on v0.4.0."
    assert "IndexError" in caplog.text, "the log keeps the traceback"


def test_a_failed_command_is_one_line_for_the_user_and_in_full_for_the_log(checkout: Checkout) -> None:
    with pytest.raises(UpdateError) as failure:
        run_command(["git", "merge", "--ff-only", "no-such-tag"], checkout.root, {})
    assert str(failure.value) == "git merge failed"
    assert "git merge --ff-only no-such-tag exited 1" in failure.value.detail
    assert "not something we can merge" in failure.value.detail


def test_a_check_the_user_starts_during_a_scheduled_one_waits_and_reports(checkout: Checkout) -> None:
    u, building, release = checkout.updater, threading.Event(), threading.Event()
    checkout.tools.fail_build = True
    checkout.tools.before["build_app.sh"] = lambda: (building.set(), release.wait(5))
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
    assert checkout.banners == ["build_app.sh failed. Still on v0.4.0."]


def test_restart_to_update_during_a_scheduled_check_still_installs(checkout: Checkout) -> None:
    u, fetching, release = checkout.updater, threading.Event(), threading.Event()
    u.check()
    checkout.tools.before["git fetch"] = lambda: (fetching.set(), release.wait(5))
    scheduled = threading.Thread(target=u.check)
    scheduled.start()
    assert fetching.wait(5)
    checkout.tools.before.clear()

    threading.Timer(0.2, release.set).start()
    assert u.install() == ("v0.4.0", "v0.5.0")
    scheduled.join(5)


def test_install_needs_a_downloaded_update(checkout: Checkout) -> None:
    checkout.updater.check(download=False)
    assert checkout.updater.install() is None
    assert git(checkout.root, "describe", "--tags") == "v0.4.0"


def test_app_drives_the_update_over_the_bridge(checkout: Checkout, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IPPOKO_HOME", str(checkout.root))
    host = NativeHost(load_config(None), "/tmp/x-audio.sock", "/tmp/x-ctrl.sock")
    host.updater = Updater(checkout.root, run=checkout.tools, on_change=lambda _status: host._push_state(),
                           on_installed=host._restart_for_update)
    sent: list[dict] = []
    host.bridge.send, host.daemon = sent.append, MagicMock()
    states = lambda: [m["update"] for m in sent if m["type"] == "state"]  # noqa: E731

    host._on_message({"type": "get_releases"})
    assert wait_for(lambda: any(m["type"] == "releases" for m in sent))
    assert next(m for m in sent if m["type"] == "releases") == {"type": "releases", "current": "v0.4.0", "error": "", "items": [
        {"version": "v0.5.0", "date": "2026-12-01", "notes_md": "### Fixed\n- Second"},
        {"version": "v0.4.0", "date": "2026-11-20", "notes_md": "### New\n- First"}]}

    host._on_message({"type": "check_update"})
    assert wait_for(lambda: states() and states()[-1]["phase"] == "ready", 10)
    assert [s["phase"] for s in states()] == ["checking", "available", "downloading", "ready"]
    assert states()[-1] == {"phase": "ready", "current": "v0.4.0", "latest": "v0.5.0", "message": ""}

    host._on_message({"type": "install_update"})
    assert wait_for(lambda: sent[-1]["type"] == "restart_for_update", 10)
    assert sent[-1] == {"type": "restart_for_update", "from": "v0.4.0", "to": "v0.5.0"}


def test_a_failed_check_from_the_menu_posts_a_banner(checkout: Checkout, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    banners: list[tuple[str, str]] = []
    monkeypatch.setattr(native_host_mod, "send_macos_notification", lambda title, body, *a, **k: banners.append((title, body)))
    monkeypatch.setenv("IPPOKO_HOME", str(checkout.root))
    monkeypatch.setenv(FEED_ENV, (tmp_path / "missing.json").as_uri())
    cfg = load_config(None)
    cfg.assistant.name = "Mika"
    host = NativeHost(cfg, "/tmp/x-audio.sock", "/tmp/x-ctrl.sock")
    host.bridge.send, host.daemon = MagicMock(), MagicMock()

    host._on_message({"type": "check_update"})
    assert wait_for(lambda: banners)
    assert banners == [("Mika — Update Failed", "couldn't load the list of releases. Still on v0.4.0.")]

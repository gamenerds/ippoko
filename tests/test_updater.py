from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from helpers import wait_for
from ippoko.config import load_config
from ippoko.native_host import NativeHost
from ippoko.updater import DEV_CHECKOUT, FEED_ENV, Phase, Release, UpdateError, Updater, run_command


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


@dataclass
class FakeTools:
    """Real git; the app build and uv are stand-ins that record what they were asked to do."""

    root: Path
    fail_live_sync: bool = False
    builds: list[str] = field(default_factory=list)
    syncs: list[Path] = field(default_factory=list)

    def __call__(self, args: list[str], cwd: Path, env: dict[str, str]) -> str:
        if args[0] == "/bin/zsh" and args[1].endswith("native/build_app.sh"):
            assert Path(args[1]).is_relative_to(cwd), "the update builds from its staged source"
            exe = Path(args[2]) / "Contents" / "MacOS" / "IppokoApp"
            exe.parent.mkdir(parents=True)
            exe.write_text(f"built {env['IPPOKO_VERSION']}")
            os.utime(exe, (1, 1))  # built before the install checks out the sources it was built from
            self.builds.append(env["IPPOKO_VERSION"])
            return ""
        if args[1:] == ["sync", "--frozen"]:
            self.syncs.append(cwd)
            if self.fail_live_sync and cwd == self.root:
                raise UpdateError("uv sync failed: no matching wheel")
            return ""
        return run_command(args, cwd, env)


@dataclass
class Checkout:
    root: Path
    tools: FakeTools
    updater: Updater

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
    (seed / ".gitignore").write_text("data/\nnative/Ippoko.app/\n")
    (seed / "native" / "build_app.sh").write_text("exit 1\n")
    for version in ("v0.4.0", "v0.5.0"):
        (seed / "VERSION").write_text(version)
        git(seed, "add", "-A")
        git(seed, "commit", "-q", "-m", f"feat: {version}")
        git(seed, "tag", version)
    origin = tmp_path / "origin.git"
    subprocess.run(["git", "clone", "-q", "--bare", str(seed), str(origin)], check=True)
    root = tmp_path / "ippoko"
    subprocess.run(["git", "clone", "-q", str(origin), str(root)], check=True)
    git(root, "reset", "-q", "--hard", "v0.4.0")
    git(root, "tag", "-d", "v0.5.0")  # the clone was made before v0.5.0 existed
    exe = root / "native" / "Ippoko.app" / "Contents" / "MacOS" / "IppokoApp"
    exe.parent.mkdir(parents=True)
    exe.write_text("built v0.4.0")
    os.utime(exe, (1, 1))
    feed = tmp_path / "releases.json"
    feed.write_text(json.dumps([
        {"tag_name": "v0.6.0", "draft": True, "body": "unpublished"},
        {"tag_name": "v0.6.0-rc.1", "prerelease": True, "body": "rc"},
        {"tag_name": "v0.4.0", "published_at": "2026-11-20T10:00:00Z", "body": "### New\n- First"},
        {"tag_name": "v0.5.0", "published_at": "2026-12-01T10:00:00Z", "body": "### Fixed\n- Second"},
    ]))
    monkeypatch.setenv(FEED_ENV, feed.as_uri())
    tools = FakeTools(root)
    return Checkout(root, tools, Updater(root, run=tools))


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


def test_failed_sync_rolls_the_checkout_back(checkout: Checkout) -> None:
    root, u = checkout.root, checkout.updater
    before = git(root, "rev-parse", "HEAD")
    u.check()
    checkout.tools.fail_live_sync = True

    assert u.install() is None
    assert u.status.phase == Phase.FAILED
    assert "no matching wheel" in u.status.message
    assert git(root, "rev-parse", "HEAD") == before
    assert checkout.tools.syncs[-2:] == [root, root], "re-synced the venv for the old version"
    assert checkout.bundle() == "built v0.4.0"


def test_install_needs_a_downloaded_update(checkout: Checkout) -> None:
    checkout.updater.check(download=False)
    assert checkout.updater.install() is None
    assert git(checkout.root, "describe", "--tags") == "v0.4.0"


def test_app_drives_the_update_over_the_bridge(checkout: Checkout, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IPPOKO_HOME", str(checkout.root))
    host = NativeHost(load_config(None), "/tmp/x-audio.sock", "/tmp/x-ctrl.sock")
    host.updater = Updater(checkout.root, run=checkout.tools, on_change=lambda _status: host._push_state())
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

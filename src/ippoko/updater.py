"""Updates for a source checkout, from the repo's GitHub Releases.

A release is a `vX.Y.Z` tag. Downloading stages everything beside the live install (the tag's source, a signed app
bundle built from it, a warm uv cache) under data/updates/<tag>/, so nothing the running app uses changes until
"Restart to Update". Installing fast-forwards the checkout to the tag, syncs the venv, and renames the staged bundle
over native/Ippoko.app. The bundle is signed with the same local identity, so macOS privacy grants carry over. A
journal written before the first change lets the next start finish or undo an install that a crash cut short.
"""

from __future__ import annotations

import dataclasses
import http.client
import json
import logging
import os
import plistlib
import re
import shlex
import shutil
import subprocess
import tarfile
import threading
import urllib.request
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

log = logging.getLogger("ippoko.updater")

FEED_ENV = "IPPOKO_RELEASES_URL"
FIRST_CHECK_DELAY_SEC = 60.0
CHECK_INTERVAL_SEC = 6 * 3600.0
_TAG = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")
_GITHUB_REMOTE = re.compile(r"github\.com[:/]([^/]+)/([^/]+?)(?:\.git)?/?$")
NO_VERSION = "v0.0.0"
DEV_CHECKOUT = "Development checkout. Update with git."


class Phase(StrEnum):
    UNSUPPORTED = "unsupported"
    IDLE = "idle"
    CHECKING = "checking"
    UP_TO_DATE = "up_to_date"
    AVAILABLE = "available"
    DOWNLOADING = "downloading"
    READY = "ready"
    INSTALLING = "installing"
    FAILED = "failed"


@dataclass(frozen=True)
class Release:
    version: str
    date: str
    notes_md: str


@dataclass(frozen=True)
class UpdateStatus:
    phase: Phase
    current: str
    latest: Release | None = None
    message: str = ""

    def to_dict(self) -> dict[str, str]:
        return {"phase": self.phase.value, "current": self.current, "latest": self.latest.version if self.latest else "",
                "message": self.message}


@dataclass(frozen=True)
class Install:
    """data/updates/install.json: written before an install changes anything, removed once it finished or was undone."""

    tag: str
    commit: str
    old_head: str
    previous: str


class UpdateError(Exception):
    """`str()` is one plain line for the user; `detail` is what the log keeps."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(reason)
        self.detail = detail


Runner = Callable[[list[str], Path, dict[str, str]], str]


def run_command(args: list[str], cwd: Path, env: dict[str, str]) -> str:
    """Runs a command with extra `env`. A failure names the step ("git merge failed") and keeps the output as detail."""
    full_env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"} | env
    proc = subprocess.run(args, cwd=cwd, env=full_env, capture_output=True, text=True)
    if proc.returncode != 0:
        step = " ".join(Path(a).name for a in args[:2] if Path(a).name != "zsh")
        tail = (proc.stderr or proc.stdout).strip()[-2000:]
        raise UpdateError(f"{step} failed", f"{shlex.join(args)} exited {proc.returncode} in {cwd}\n{tail}")
    return proc.stdout


def version_key(tag: str) -> tuple[int, int, int]:
    m = _TAG.match(tag)
    return (int(m[1]), int(m[2]), int(m[3])) if m else (-1, -1, -1)


def parse_releases(data: object) -> list[Release]:
    """GitHub's /releases JSON → published `vX.Y.Z` releases, newest first."""
    items = data if isinstance(data, list) else []
    out = [Release(str(r["tag_name"]), str(r.get("published_at") or "")[:10], str(r.get("body") or ""))
           for r in items if isinstance(r, dict) and _TAG.match(str(r.get("tag_name", "")))
           and not r.get("draft") and not r.get("prerelease")]
    return sorted(out, key=lambda r: version_key(r.version), reverse=True)


def fetch_releases(url: str) -> list[Release]:
    req = urllib.request.Request(url, headers={"User-Agent": "ippoko-updater", "Accept": "application/vnd.github+json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return parse_releases(json.load(resp))
    except (OSError, http.client.HTTPException, ValueError) as exc:
        raise UpdateError("couldn't load the list of releases", f"{url}: {exc}") from exc


def _uv() -> str:
    """launchd's PATH usually lacks ~/.local/bin, where uv installs itself."""
    home_uv = Path.home() / ".local" / "bin" / "uv"
    return shutil.which("uv") or (str(home_uv) if home_uv.exists() else "uv")


class Updater:
    def __init__(self, root: Path, *, run: Runner = run_command, on_change: Callable[[UpdateStatus], None] = lambda status: None,
                 notify: Callable[[str], None] = lambda body: None,
                 on_installed: Callable[[str, str], None] = lambda before, after: None) -> None:
        """`notify` tells the user about a failed update they asked for, even with the menu closed. `on_installed` gets
        the versions of every finished install, including one finished after a crash cut it short."""
        self.root = root
        self._run = run
        self._on_change = on_change
        self._notify = notify
        self._on_installed = on_installed
        self._busy = threading.Lock()
        self.status = UpdateStatus(Phase.IDLE, self._current_version())

    @property
    def updates_dir(self) -> Path:
        return self.root / "data" / "updates"

    def _git(self, *args: str) -> str:
        return self._run(["git", *args], self.root, {}).strip()

    def _succeeds(self, *git_args: str) -> bool:
        try:
            self._git(*git_args)
            return True
        except UpdateError:
            return False

    def _current_version(self) -> str:
        try:
            return self._git("describe", "--tags", "--match", "v[0-9]*", "--abbrev=0") or NO_VERSION
        except UpdateError:
            return NO_VERSION

    def _set(self, phase: Phase, *, latest: Release | None = None, message: str = "") -> UpdateStatus:
        self.status = UpdateStatus(phase, self._current_version(), latest or self.status.latest, message)
        self._on_change(self.status)
        return self.status

    def _fail(self, exc: Exception, *, by_user: bool) -> UpdateStatus:
        """Failures of automatic checks show only in the menu and retry on schedule; one the user started also notifies."""
        if isinstance(exc, (UpdateError, OSError, tarfile.TarError)):
            reason = str(exc).rstrip(".")
            log.warning("Update failed: %s\n%s", reason, getattr(exc, "detail", ""))
        else:
            reason = "something unexpected went wrong"
            log.error("Update failed unexpectedly", exc_info=exc)
        still = f"Still on {self._current_version()}."
        status = self._set(Phase.FAILED, message=f"Update failed: {reason}. {still}")
        if by_user:
            self._notify(f"{reason}. {still}")
        return status

    @contextmanager
    def _exclusive(self, *, wait: bool) -> Iterator[bool]:
        """One operation at a time. What the user asked for waits its turn; a scheduled check is skipped."""
        acquired = self._busy.acquire(blocking=wait)
        try:
            yield acquired
        finally:
            if acquired:
                self._busy.release()

    def feed_url(self) -> str:
        if url := os.environ.get(FEED_ENV):
            return url
        m = _GITHUB_REMOTE.search(self._git("remote", "get-url", "origin"))
        if m is None:
            raise UpdateError("Ippoko wasn't cloned from GitHub. Update with git.")
        return f"https://api.github.com/repos/{m[1]}/{m[2]}/releases?per_page=20"

    def releases(self) -> list[Release]:
        return fetch_releases(self.feed_url())

    def _checkout_problem(self) -> str | None:
        if not self._succeeds("rev-parse", "--is-inside-work-tree"):
            return "Not a git checkout. Reinstall Ippoko with git clone to get updates."
        if self._git("status", "--porcelain", "--untracked-files=no"):
            return "Ippoko's files have local changes. Update with git."
        return None

    def _fetch_tag(self, tag: str) -> None:
        self._git("fetch", "--no-tags", "origin", f"+refs/tags/{tag}:refs/tags/{tag}")

    def _install_problem(self, tag: str) -> str | None:
        if problem := self._checkout_problem():
            return problem
        self._fetch_tag(tag)
        if not self._succeeds("merge-base", "--is-ancestor", "HEAD", tag):
            return DEV_CHECKOUT
        # git overwrites an ignored file when a release starts tracking its path, so name such files instead.
        added = self._git("diff", "-z", "--name-only", "--diff-filter=A", "HEAD", tag).split("\0")
        if present := [path for path in added if path and os.path.lexists(self.root / path)]:
            return f"{tag} adds files you already have ({', '.join(present[:3])}). Move them aside, then update."
        return None

    def _is_staged(self, tag: str) -> bool:
        return (self.updates_dir / tag / "ready.json").exists()

    def _assess(self) -> UpdateStatus:
        """Where this checkout stands against the newest release. Talks to the network, never touches the install."""
        current = self._current_version()
        if problem := self._checkout_problem():
            return UpdateStatus(Phase.UNSUPPORTED, current, message=problem)
        latest = next(iter(self.releases()), None)
        if latest is None or version_key(latest.version) <= version_key(current):
            return UpdateStatus(Phase.UP_TO_DATE, current, latest)
        if problem := self._install_problem(latest.version):
            return UpdateStatus(Phase.UNSUPPORTED, current, latest, problem)
        return UpdateStatus(Phase.READY if self._is_staged(latest.version) else Phase.AVAILABLE, current, latest)

    def check(self, *, download: bool = True, by_user: bool = False) -> UpdateStatus:
        """Check for a newer release; with `download`, stage it right away. `by_user`: a click, not the schedule."""
        with self._exclusive(wait=by_user) as mine:
            if not mine:
                return self.status
            self._set(Phase.CHECKING)
            try:
                self._resume()
                found = self._assess()
                self._set(found.phase, latest=found.latest, message=found.message)
                if not (download and found.phase == Phase.AVAILABLE and found.latest):
                    return self.status
                self._set(Phase.DOWNLOADING, latest=found.latest)
                self._stage(found.latest.version)
            except Exception as exc:
                return self._fail(exc, by_user=by_user)
            log.info("Update %s is ready to install", found.latest.version)
            return self._set(Phase.READY)

    def _stage(self, tag: str) -> None:
        """Called only when `tag` has no ready.json, so whatever is in its dir is a crashed attempt: start over."""
        stage = self.updates_dir / tag
        for old in self.updates_dir.glob("*"):
            shutil.rmtree(old, ignore_errors=True)
        stage.mkdir(parents=True)
        self._fetch_tag(tag)
        archive, partial, src = stage / "src.tar", stage / "src.partial", stage / "src"
        self._git("archive", "--format=tar", "-o", str(archive), tag)
        with tarfile.open(archive) as tar:
            tar.extractall(partial, filter="data")
        partial.rename(src)
        archive.unlink()
        self._run(["/bin/zsh", str(src / "native" / "build_app.sh"), str(stage / "Ippoko.app")], src, {"IPPOKO_VERSION": tag})
        self._check_signature(stage / "Ippoko.app")
        # Only to fill uv's cache, so the install's own sync is quick and works offline.
        self._run([_uv(), "sync", "--frozen"], src, {"UV_PROJECT_ENVIRONMENT": str(src / ".venv")})
        shutil.rmtree(src)
        ready = stage / "ready.json.tmp"
        ready.write_text(json.dumps({"version": tag, "commit": self._git("rev-list", "-n", "1", tag)}))
        ready.rename(stage / "ready.json")

    def _designated_requirement(self, app: Path) -> str:
        """What macOS ties the user's permissions to. An ad-hoc signature's (a `# designated => cdhash …` comment)
        changes with every build, so it counts as none."""
        try:
            out = self._run(["codesign", "-d", "-r-", str(app)], self.root, {}).strip()
        except UpdateError:
            return ""
        return out if out.startswith("designated =>") else ""

    def _check_signature(self, staged: Path) -> None:
        """build_app.sh falls back to an ad-hoc signature, which would make macOS ask for every permission again."""
        live = self.root / "native" / "Ippoko.app"
        required = self._designated_requirement(live) if live.exists() else ""
        try:
            self._run(["codesign", "--verify", "--deep", "--strict", str(staged)], self.root, {})
        except UpdateError as exc:
            raise UpdateError("the new version isn't signed like the installed one", exc.detail) from exc
        if required and (got := self._designated_requirement(staged)) != required:
            raise UpdateError("the new version isn't signed like the installed one", f"installed: {required}\nnew: {got}")

    def install(self) -> tuple[str, str] | None:
        """Move the checkout to the staged release (always the user's call). Returns (from, to) versions, or None."""
        with self._exclusive(wait=True) as mine:
            release = self.status.latest
            if not mine or self.status.phase != Phase.READY or release is None:
                return None
            tag, before = release.version, self.status.current
            self._set(Phase.INSTALLING)
            try:
                if problem := self._install_problem(tag):
                    raise UpdateError(problem)
                journal = Install(tag, self._staged_commit(tag), self._git("rev-parse", "HEAD"), before)
                self._write_journal(journal)
                self._finish(journal)
            except Exception as exc:
                self._fail(exc, by_user=True)
                return None
            log.info("Installed %s (was %s)", tag, before)
            return before, tag

    def resume(self) -> None:
        """Settle an install that a crash or quit cut short. Checks do this too; call it at startup."""
        with self._exclusive(wait=True):
            try:
                self._resume()
            except Exception as exc:
                self._fail(exc, by_user=True)

    def _staged_commit(self, tag: str) -> str:
        """The commit the staged bundle was built from. A tag that moved since names other sources: stage it again."""
        stage = self.updates_dir / tag
        try:
            commit = json.loads((stage / "ready.json").read_text())["commit"]
        except FileNotFoundError:
            raise UpdateError(f"{tag} isn't downloaded yet") from None
        if commit != self._git("rev-parse", f"{tag}^{{commit}}"):
            shutil.rmtree(stage, ignore_errors=True)
            raise UpdateError(f"{tag} changed since it was downloaded. Check for updates to download it again")
        return commit

    @property
    def _journal(self) -> Path:
        return self.updates_dir / "install.json"

    def _write_journal(self, journal: Install) -> None:
        partial = self._journal.with_suffix(".partial")
        partial.write_text(json.dumps(dataclasses.asdict(journal)))
        partial.replace(self._journal)

    def _resume(self) -> None:
        """An install journal outliving its run means the run was cut short. Settle it from what is on disk: finish
        while the new bundle is still staged or already live, otherwise undo."""
        try:
            journal = Install(**json.loads(self._journal.read_text()))
        except FileNotFoundError:
            return
        if self._git("rev-parse", "HEAD") not in (journal.old_head, journal.commit):
            log.warning("The checkout moved since the update to %s was cut short; leaving it as it is", journal.tag)
            self._journal.unlink()
        elif (self.updates_dir / journal.tag / "Ippoko.app").exists() or self._live_bundle_version() == journal.tag:
            log.warning("Finishing the update to %s that was cut short", journal.tag)
            self._finish(journal)
        else:
            log.warning("Undoing the update to %s that was cut short", journal.tag)
            self._roll_back(journal, resync=True)
        self._set(Phase.IDLE)

    def _live_bundle_version(self) -> str:
        try:
            with (self.root / "native" / "Ippoko.app" / "Contents" / "Info.plist").open("rb") as f:
                return f"v{plistlib.load(f)['CFBundleShortVersionString']}"
        except (OSError, plistlib.InvalidFileException, KeyError):
            return ""

    def _finish(self, journal: Install) -> None:
        """Each step is a no-op once done, so this also completes an install a crash cut short."""
        try:
            if self._git("rev-parse", "HEAD") != journal.commit:
                detached = not self._succeeds("symbolic-ref", "-q", "HEAD")
                self._git(*(["checkout", "--detach", journal.commit] if detached else ["merge", "--ff-only", journal.commit]))
            self._run([_uv(), "sync", "--frozen"], self.root, {})
            self._swap_bundle(journal.tag)
        except Exception:
            try:
                self._roll_back(journal)
            except Exception as exc:
                log.error("Undoing the update to %s failed too; the next start tries again", journal.tag, exc_info=exc)
            raise
        shutil.rmtree(self.updates_dir / journal.tag, ignore_errors=True)
        self._journal.unlink()
        self._on_installed(journal.previous, journal.tag)

    def _roll_back(self, journal: Install, *, resync: bool = False) -> None:
        """Undoes only what ran. The bundle swap is the last step and undoes itself, so this is git and the venv.
        `reset --keep` refuses rather than overwrite an edit; the journal then stays for the next start."""
        if self._git("rev-parse", "HEAD") != journal.old_head:
            self._git("reset", "--keep", journal.old_head)
            resync = True
        if resync:
            self._run([_uv(), "sync", "--frozen"], self.root, {})
        self._journal.unlink()

    def _swap_bundle(self, tag: str) -> None:
        stage, live = self.updates_dir / tag, self.root / "native" / "Ippoko.app"
        staged, old = stage / "Ippoko.app", stage / "Ippoko.old.app"
        if not staged.exists():
            return
        # The sources were just checked out, so they are newer than the binary; mark the bundle as built from them so
        # the relaunch doesn't rebuild it. Done first, so nothing can fail once the bundle is swapped.
        os.utime(staged / "Contents" / "MacOS" / "IppokoApp")
        if live.exists():
            live.rename(old)
        try:
            staged.rename(live)
        except OSError:
            if old.exists():
                old.rename(live)
            raise

    def run_forever(self, stop: threading.Event) -> None:
        """Automatic checks: the first shortly after launch, then every few hours, until `stop` is set."""
        if stop.wait(FIRST_CHECK_DELAY_SEC):
            return
        while True:
            self.check()
            if stop.wait(CHECK_INTERVAL_SEC):
                return

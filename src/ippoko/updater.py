"""Updates from the repo's GitHub Releases, installed side by side.

The app home (~/Library/Application Support/Ippoko) holds `versions/<tag>/`, each a complete install: the release's
source, its own .venv, a signed native/Ippoko.app and a VERSION file. `.staging` is written first and swapped for
`.ready` last. `current` is a symlink to the version the LaunchAgent runs and `previous` to the last good version before
it. Downloading builds the next version
beside the running one; "Restart to Update" repoints `current` with one rename and relaunches. Every app bundle is
signed with the same local identity, so macOS privacy grants carry over. Code running from anywhere else, such as a git
clone, is a development checkout and updates with git. The user's data (IPPOKO_HOME) never moves.

A version is on trial until its daemon first comes online and writes `.good`. The app rolls back from a version still on
trial once its backend has crashed 3 times or 10 minutes have passed, and adds it to the app home's `failed` list, which
nothing activates again. While the app runs from a version it holds a shared lock on that version's `.inuse`, so cleanup
never deletes it.
"""

from __future__ import annotations

import fcntl
import http.client
import json
import logging
import os
import re
import shlex
import shutil
import signal
import subprocess
import tarfile
import threading
import tomllib
import urllib.request
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from ippoko import CODE_ROOT, release_tag

log = logging.getLogger("ippoko.updater")

FEED_ENV = "IPPOKO_RELEASES_URL"
APP_HOME_ENV = "IPPOKO_APP_HOME"
FIRST_CHECK_DELAY_SEC = 60.0
CHECK_INTERVAL_SEC = 6 * 3600.0
CURRENT, PREVIOUS, READY = "current", "previous", ".ready"
STAGING = ".staging"
"""In a version from the start of its build until `.ready`, so a half-built version never counts as ready."""
GOOD = ".good"
"""Written by the daemon into its version once it is fully online, which ends that version's trial."""
FAILED = "failed"
"""In the app home: the versions the app rolled back from, one tag per line. It outlives their version dirs."""
INUSE = ".inuse"
"""Share-locked by the app running from that version (native/Sources/IppokoApp/Install.swift)."""
DATA_HOME = "data-home"
"""In the app home: the user's data home, for running an installed copy by hand without IPPOKO_HOME."""
_TAG = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")
_GITHUB_REPO = re.compile(r"github\.com[:/]([^/]+)/([^/]+?)(?:\.git)?/?$")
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
    tarball_url: str = ""


@dataclass(frozen=True)
class UpdateStatus:
    phase: Phase
    current: str
    latest: Release | None = None
    message: str = ""

    def to_dict(self) -> dict[str, str]:
        return {"phase": self.phase.value, "current": self.current, "latest": self.latest.version if self.latest else "",
                "message": self.message}


class UpdateError(Exception):
    """`str()` is one plain line for the user; `detail` is what the log keeps."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(reason)
        self.detail = detail


class Cancelled(Exception):
    """A download stopped on purpose, because automatic updates were turned off."""


Runner = Callable[..., str]
"""`(args, cwd, env, cancel=None) -> stdout`, like `run_command`."""
Source = Callable[[Path], None]
"""Writes a version's source tree into its empty directory."""


def run_command(args: list[str], cwd: Path, env: dict[str, str], cancel: threading.Event | None = None) -> str:
    """Runs a command with extra `env`. A failure names the step ("uv sync failed") and keeps the output as detail.
    Setting `cancel` stops the command and everything it started (a Swift build runs many processes) and raises
    Cancelled."""
    if cancel is not None and cancel.is_set():
        raise Cancelled
    full_env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"} | env
    with subprocess.Popen(args, cwd=cwd, env=full_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                          start_new_session=True) as proc:
        try:
            while True:
                try:
                    out, err = proc.communicate(timeout=0.25)
                    break
                except subprocess.TimeoutExpired:
                    if cancel is not None and cancel.is_set():
                        _stop_group(proc)
                        raise Cancelled from None
        except BaseException:
            if proc.poll() is None:
                _stop_group(proc)
            raise
    if cancel is not None and cancel.is_set():
        raise Cancelled
    if proc.returncode != 0:
        step = " ".join(Path(a).name for a in args[:2] if Path(a).name != "zsh")
        tail = (err or out).strip()[-2000:]
        raise UpdateError(f"{step} failed", f"{shlex.join(args)} exited {proc.returncode} in {cwd}\n{tail}")
    return out


def _stop_group(proc: subprocess.Popen[str]) -> None:
    for sig, grace in ((signal.SIGTERM, 5.0), (signal.SIGKILL, None)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        try:
            proc.communicate(timeout=grace)
            break
        except subprocess.TimeoutExpired:
            continue


def version_key(tag: str) -> tuple[int, int, int]:
    m = _TAG.match(tag)
    return (int(m[1]), int(m[2]), int(m[3])) if m else (-1, -1, -1)


def parse_releases(data: object) -> list[Release]:
    """GitHub's /releases JSON → published `vX.Y.Z` releases, newest first."""
    items = data if isinstance(data, list) else []
    out = [Release(str(r["tag_name"]), str(r.get("published_at") or "")[:10], str(r.get("body") or ""),
                   str(r.get("tarball_url") or ""))
           for r in items if isinstance(r, dict) and _TAG.match(str(r.get("tag_name", "")))
           and not r.get("draft") and not r.get("prerelease")]
    return sorted(out, key=lambda r: version_key(r.version), reverse=True)


def _open(url: str, timeout: float) -> http.client.HTTPResponse:
    req = urllib.request.Request(url, headers={"User-Agent": "ippoko-updater", "Accept": "application/vnd.github+json"})
    return urllib.request.urlopen(req, timeout=timeout)


def fetch_releases(url: str) -> list[Release]:
    try:
        with _open(url, 10) as resp:
            return parse_releases(json.load(resp))
    except (OSError, http.client.HTTPException, ValueError) as exc:
        raise UpdateError("couldn't load the list of releases", f"{url}: {exc}") from exc


def _extract(archive: Path, dest: Path) -> None:
    """Unpacks a source tarball into `dest` without its one top directory (GitHub's `<owner>-<repo>-<sha>/`)."""
    def strip(name: str) -> str:
        return name.partition("/")[2]

    with tarfile.open(archive) as tar:
        members = [m.replace(name=strip(m.name), linkname=strip(m.linkname) if m.islnk() else m.linkname, deep=False)
                   for m in tar.getmembers() if strip(m.name)]
        tar.extractall(dest, members=members, filter="data")
    archive.unlink()


def release_tarball(url: str, cancel: threading.Event | None = None) -> Source:
    def write(dest: Path) -> None:
        if cancel is not None and cancel.is_set():
            raise Cancelled
        archive = dest / ".source.tar.gz"
        try:
            with _open(url, 60) as resp, archive.open("wb") as f:
                while chunk := resp.read(1 << 16):
                    if cancel is not None and cancel.is_set():
                        raise Cancelled
                    f.write(chunk)
        except (OSError, http.client.HTTPException) as exc:
            raise UpdateError("couldn't download the release", f"{url}: {exc}") from exc
        _extract(archive, dest)
    return write


def git_archive(clone: Path, run: Runner = run_command) -> Source:
    """The committed tree of a local clone's HEAD (edits that aren't committed stay behind)."""
    def write(dest: Path) -> None:
        archive = dest / ".source.tar"
        run(["git", "archive", "--format=tar", "--prefix=ippoko/", "-o", str(archive), "HEAD"], clone, {})
        _extract(archive, dest)
    return write


def app_home() -> Path:
    if env := os.environ.get(APP_HOME_ENV):
        return Path(env).expanduser()
    return Path.home() / "Library" / "Application Support" / "Ippoko"


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(text)
    tmp.replace(path)


@dataclass(frozen=True)
class AppHome:
    path: Path

    @property
    def versions(self) -> Path:
        return self.path / "versions"

    def version(self, tag: str) -> Path:
        return self.versions / tag

    def is_ready(self, tag: str) -> bool:
        return (self.version(tag) / READY).exists() and not (self.version(tag) / STAGING).exists()

    def is_good(self, tag: str) -> bool:
        return (self.version(tag) / GOOD).exists()

    def on_trial(self, tag: str) -> bool:
        """True while `tag` has not yet proved good and has a `previous` version the app could roll back to."""
        return not self.is_good(tag) and self.linked(PREVIOUS) is not None

    def has_failed(self, tag: str) -> bool:
        return tag in self.failed()

    def failed(self) -> list[str]:
        """The versions the app rolled back from (native/Sources/IppokoApp/Install.swift appends to the list)."""
        try:
            lines = (self.path / FAILED).read_text().split()
        except FileNotFoundError:
            return []
        return sorted(set(lines), key=version_key)

    def linked(self, link: str) -> str | None:
        """The tag `current` or `previous` points at."""
        try:
            return Path(os.readlink(self.path / link)).name
        except OSError:
            return None

    def data_home(self) -> Path:
        """The user's data home that installed this copy, else the clone the app looks for by default."""
        try:
            return Path((self.path / DATA_HOME).read_text().strip())
        except OSError:
            return Path.home() / "code" / "ippoko"

    def holds(self, code_root: Path) -> bool:
        """Whether `code_root` is one of these versions, i.e. an install that updates itself."""
        return code_root.resolve().parent == self.versions.resolve()

    def _point(self, link: str, tag: str) -> None:
        tmp = self.path / f"{link}.tmp"
        tmp.unlink(missing_ok=True)
        tmp.symlink_to(Path("versions") / tag)
        tmp.replace(self.path / link)

    def switch_to(self, tag: str) -> None:
        """Repoints `current` with one rename, so a crash leaves either the old version or the new one. `previous`
        moves to the version `current` left only once that version proved good, so a rollback lands on one that ran."""
        if (left := self.linked(CURRENT)) and left != tag and self.is_good(left):
            self._point(PREVIOUS, left)
        self._point(CURRENT, tag)

    def clean(self, *keep: str) -> None:
        """Deletes the version dirs other than `current`, `previous`, `keep` and any an app still runs from. Anything not
        named like a tag is never touched."""
        self._remove(lambda tag: tag not in keep)

    def remove_unfinished(self) -> None:
        """Deletes the downloads that never finished. Complete versions stay, and so does anything `clean` keeps."""
        self._remove(lambda tag: not self.is_ready(tag))

    def _remove(self, wanted: Callable[[str], bool]) -> None:
        kept = {self.linked(CURRENT), self.linked(PREVIOUS)}
        if not self.versions.is_dir():
            return
        for entry in self.versions.iterdir():
            if not (_TAG.match(entry.name) and entry.name not in kept and wanted(entry.name)
                    and entry.is_dir() and not entry.is_symlink()):
                continue
            with (entry / INUSE).open("a") as inuse:
                try:
                    fcntl.flock(inuse, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    log.info("Keeping %s: an app still runs from it", entry.name)
                    continue
                (entry / READY).unlink(missing_ok=True)
                shutil.rmtree(entry)

    @contextmanager
    def lock(self, *, wait: bool) -> Iterator[bool]:
        """One stage, install, rollback or cleanup at a time, across processes (the app and the CLI). Each holder opens
        the file itself, so threads of one process exclude each other too. Yields False when busy and not `wait`."""
        self.path.mkdir(parents=True, exist_ok=True)
        with (self.path / ".lock").open("a") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
            except BlockingIOError:
                yield False
                return
            yield True


def mark_good(code_root: Path = CODE_ROOT, home: AppHome | None = None) -> None:
    """Ends the trial of the installed version at `code_root`, once its daemon is fully online. Waits for the lock, so
    it never races the app's rollback, and a version the app already rolled back from stays failed."""
    home = home or AppHome(app_home())
    if not home.holds(code_root):
        return
    try:
        with home.lock(wait=True):
            if home.has_failed(code_root.name):
                log.warning("Not marking %s good: the app already rolled back from it", code_root.name)
                return
            _write_atomic(code_root / GOOD, "")
    except OSError as exc:
        log.warning("Couldn't mark %s good, so the app will roll back from it: %s", code_root.name, exc)


def _uv() -> str:
    """launchd's PATH usually lacks ~/.local/bin, where uv installs itself."""
    home_uv = Path.home() / ".local" / "bin" / "uv"
    return shutil.which("uv") or (str(home_uv) if home_uv.exists() else "uv")


class Updater:
    def __init__(self, code_root: Path = CODE_ROOT, home: AppHome | None = None, *, run: Runner = run_command,
                 on_change: Callable[[UpdateStatus], None] = lambda status: None,
                 notify: Callable[[str], None] = lambda body: None) -> None:
        """`code_root` is where the running code lives. `notify` tells the user about a failed update they asked for,
        even with the menu closed."""
        self.code_root = code_root
        self.home = home or AppHome(app_home())
        self.managed = self.home.holds(code_root)
        self.current = release_tag(code_root)
        self._run = run
        self._on_change = on_change
        self._notify = notify
        self._stopped = threading.Event()
        """Set while automatic downloads are off: a download in progress stops, and only a click starts another."""
        self._idle = threading.Event()
        self._idle.set()
        self.status = (UpdateStatus(Phase.IDLE, self.current) if self.managed
                       else UpdateStatus(Phase.UNSUPPORTED, self.current, message=DEV_CHECKOUT))

    def _set(self, phase: Phase, *, latest: Release | None = None, message: str = "") -> UpdateStatus:
        self.status = UpdateStatus(phase, self.current, latest or self.status.latest, message)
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
        still = f"Still on {self.current}."
        status = self._set(Phase.FAILED, message=f"Update failed: {reason}. {still}")
        if by_user:
            self._notify(f"{reason}. {still}")
        return status

    def feed_url(self) -> str:
        if url := os.environ.get(FEED_ENV):
            return url
        try:
            repo = tomllib.loads((self.code_root / "pyproject.toml").read_text())["project"]["urls"]["Repository"]
        except (OSError, KeyError, tomllib.TOMLDecodeError):
            repo = ""
        if (m := _GITHUB_REPO.search(repo)) is None:
            raise UpdateError("this copy of Ippoko doesn't name its GitHub repository")
        return f"https://api.github.com/repos/{m[1]}/{m[2]}/releases?per_page=20"

    def releases(self) -> list[Release]:
        return fetch_releases(self.feed_url())

    def _assess(self) -> UpdateStatus:
        """Where the running version stands against the newest release. Never changes the install."""
        latest = next(iter(self.releases()), None)
        if not self.managed:
            return UpdateStatus(Phase.UNSUPPORTED, self.current, latest, DEV_CHECKOUT)
        if latest is None or version_key(latest.version) <= version_key(self.current):
            return UpdateStatus(Phase.UP_TO_DATE, self.current, latest)
        if self.home.has_failed(latest.version):
            return UpdateStatus(Phase.UP_TO_DATE, self.current, latest,
                                f"{latest.version} didn't start here, so Ippoko stays on {self.current}.")
        return UpdateStatus(Phase.READY if self.home.is_ready(latest.version) else Phase.AVAILABLE, self.current, latest)

    def check(self, *, download: bool = True, by_user: bool = False) -> UpdateStatus:
        """Check for a newer release; with `download`, stage it right away. `by_user`: a click, not the schedule."""
        with self.home.lock(wait=by_user) as mine:
            if not mine:
                return self.status
            self._idle.clear()
            try:
                if by_user:
                    self._stopped.clear()
                self._set(Phase.CHECKING)
                tag = ""
                try:
                    found = self._assess()
                    self._set(found.phase, latest=found.latest, message=found.message)
                    if not (download and found.phase == Phase.AVAILABLE and found.latest):
                        return self.status
                    if self.managed and self.home.on_trial(self.current):
                        log.info("Skipping download of %s while %s is still on trial", found.latest.version, self.current)
                        return self.status
                    self._set(Phase.DOWNLOADING)
                    tag = found.latest.version
                    self._stage(tag, release_tarball(found.latest.tarball_url, self._stopped))
                    self.home.clean(tag, self.current)
                except Cancelled:
                    try:
                        self.home.remove_unfinished()
                    except OSError as exc:
                        log.warning("Couldn't clean up cancelled download %s: %s", tag, exc)
                    log.info("Stopped downloading %s and deleted what it had written", tag)
                    return self._set(Phase.AVAILABLE)
                except Exception as exc:
                    return self._fail(exc, by_user=by_user)
                log.info("Update %s is ready to install", tag)
                return self._set(Phase.READY)
            finally:
                self._idle.set()

    def stop(self, *, wait: bool = True, timeout: float = 10.0) -> None:
        """Stop any in-progress download; with `wait`, let its child process group exit first."""
        self._stopped.set()
        if wait:
            self._idle.wait(timeout)

    def allow_downloads(self, allowed: bool) -> None:
        """Follows the automatic-updates setting. Turning it off stops a download in progress and deletes every
        unfinished one; "Check for Updates" still downloads."""
        if allowed:
            self._stopped.clear()
            return
        self._stopped.set()
        if self.managed:
            with self.home.lock(wait=True):  # a download in progress gives the lock up as soon as it stops
                self.home.remove_unfinished()

    def _stage(self, tag: str, source: Source) -> None:
        """Builds versions/<tag> at its final path, since the venv's scripts and its editable install embed it. A ready
        version is kept as it is; any other dir is a crashed attempt, so it starts over. Caller holds the lock."""
        dest = self.home.version(tag)
        if self.home.is_ready(tag):
            return
        if dest.exists():
            # `.ready` goes first: a deletion cut short must not leave a `.ready` the source brought without `.staging`.
            (dest / READY).unlink(missing_ok=True)
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        (dest / STAGING).touch()
        source(dest)
        for marker in (READY, GOOD, INUSE):
            (dest / marker).unlink(missing_ok=True)
        self._run([_uv(), "sync", "--frozen"], dest, {"UV_PROJECT_ENVIRONMENT": str(dest / ".venv")}, cancel=self._stopped)
        app = dest / "native" / "Ippoko.app"
        self._run(["/bin/zsh", str(dest / "native" / "build_app.sh"), str(app)], dest, {"IPPOKO_VERSION": tag},
                  cancel=self._stopped)
        shutil.rmtree(dest / "native" / ".build", ignore_errors=True)
        self._check_signature(app)
        (dest / "VERSION").write_text(f"{tag}\n")
        (dest / STAGING).unlink()
        (dest / READY).touch()

    def _designated_requirement(self, app: Path) -> str:
        """What macOS ties the user's permissions to. An ad-hoc signature's (a `# designated => cdhash …` comment)
        changes with every build, so it counts as none."""
        try:
            out = self._run(["codesign", "-d", "-r-", str(app)], self.code_root, {}).strip()
        except UpdateError:
            return ""
        return out if out.startswith("designated =>") else ""

    def _check_signature(self, staged: Path) -> None:
        """build_app.sh falls back to an ad-hoc signature, which would make macOS ask for every permission again."""
        running = self.code_root / "native" / "Ippoko.app"
        required = self._designated_requirement(running) if running.exists() else ""
        try:
            self._run(["codesign", "--verify", "--deep", "--strict", str(staged)], self.code_root, {})
        except UpdateError as exc:
            raise UpdateError("the new version isn't signed like the installed one", exc.detail) from exc
        if required and (got := self._designated_requirement(staged)) != required:
            raise UpdateError("the new version isn't signed like the installed one", f"installed: {required}\nnew: {got}")

    def install(self, version: str) -> tuple[str, str] | None:
        """Switch `current` to `version`, the staged release the user chose. Returns (from, to) versions, or None. The
        caller restarts the app to run it."""
        with self.home.lock(wait=True):
            release = self.status.latest
            if self.status.phase != Phase.READY or release is None or release.version != version:
                log.warning("Not installing %s: the updater is %s for %s", version, self.status.phase,
                            release and release.version)
                self._notify(f"{version} isn't ready to install. Still on {self.current}.")
                self._on_change(self.status)
                return None
            self._set(Phase.INSTALLING)
            try:
                if not self.home.is_ready(release.version):
                    raise UpdateError(f"{release.version} isn't downloaded yet")
                if self.home.has_failed(release.version):
                    raise UpdateError(f"{release.version} didn't start here before")
                self.home.switch_to(release.version)
            except Exception as exc:
                self._fail(exc, by_user=True)
                return None
            log.info("Installed %s (was %s)", release.version, self.current)
            return self.current, release.version

    def rollback(self) -> tuple[str, str] | None:
        """Switch `current` back to the previous version. Returns (from, to) versions, or None without one, or when that
        version is one the app rolled back from."""
        with self.home.lock(wait=True):
            back, now = self.home.linked(PREVIOUS), self.home.linked(CURRENT)
            if not back or back == now or not self.home.is_ready(back) or self.home.has_failed(back):
                return None
            self.home.switch_to(back)
            log.info("Rolled back to %s (was %s)", back, now)
            return now or "", back

    def bootstrap(self, clone: Path, data_home: Path) -> str:
        """Make `current` an install of `clone`'s HEAD for the LaunchAgent to run. A ready version is reused, and a
        newer `current` (an update since) is kept. A version the app rolled back from is never made current again.
        Returns the tag `current` points at."""
        tag = release_tag(clone)
        with self.home.lock(wait=True):
            now = self.home.linked(CURRENT)
            keep = bool(now and self.home.is_ready(now) and not self.home.has_failed(now)
                        and version_key(now) >= version_key(tag))
            if not keep:
                if self.home.has_failed(tag):
                    raise UpdateError(f"{tag} didn't start on this Mac before, so it won't be installed again. Commit a fix "
                                      f"and tag a newer version, or remove {tag} from {self.home.path / FAILED} to try it "
                                      "once more")
                self._stage(tag, git_archive(clone, self._run))
            # Before the switch, so a failure here leaves `current` as it was.
            _write_atomic(self.home.path / DATA_HOME, str(data_home))
            if not keep:
                self.home.switch_to(tag)
                now = tag
        return now

    def run_forever(self, stop: threading.Event, enabled: Callable[[], bool] = lambda: True) -> None:
        """Automatic checks: the first shortly after launch, then every few hours, until `stop` is set. `enabled` is
        asked before each one, so turning automatic updates off or on takes effect without a restart."""
        if stop.wait(FIRST_CHECK_DELAY_SEC):
            return
        while True:
            if enabled():
                try:
                    self.check()
                except Exception:
                    log.exception("Automatic update check failed unexpectedly")
            if stop.wait(CHECK_INTERVAL_SEC):
                return

from __future__ import annotations

import contextlib
import ctypes
import json
import logging
import re
import subprocess
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

log = logging.getLogger("ippoko.screens")

FILE_PREFIX = "checkin-"
MAX_DISPLAYS = 6

ACTIVITY_VALUES = ("work", "non_work", "unclear")

WORK_EXAMPLES = (
    "code editors (Cursor, VS Code, Xcode), terminals, T3 Code or other AI coding agents, localhost or dev "
    "pages, résumé or job-application editing, documents, design tools, work email or chat"
)
NON_WORK_EXAMPLES = "YouTube or streaming video, social feeds (X, Reddit, Instagram, TikTok), games, shopping"

SCREEN_READ_PROMPT = (
    "This is a screenshot of one of the user's displays. On the first line, say in under 25 words which apps "
    "and what content are on screen. On the second line write exactly one word: work, non_work or unclear.\n"
    f"work: {WORK_EXAMPLES}. Music players never count against them.\n"
    f"non_work: {NON_WORK_EXAMPLES}, with no work visible anywhere on this screen.\n"
    "unclear: blank, locked, a desktop with nothing open, or you can't tell."
)

SCREEN_DESCRIBE_PROMPT = (
    "This is a screenshot of one of the user's displays. They asked you to look at it and share your thoughts. "
    "In under 90 words, describe what's on it: the apps, and the actual content (headings, text, code, images, "
    "what the page or document is about). Be concrete and quote short bits of visible text."
)


def screen_describe_prompt(question: str = "") -> str:
    """The vision prompt for a screenshot the user asked about; `question` is what they said, when there is one."""
    if not question.strip():
        return SCREEN_DESCRIBE_PROMPT
    return (
        "This is a screenshot of one of the user's displays. They asked (speech recognition, may be garbled): "
        f"\"{' '.join(question.split())}\"\n"
        "Answer that question directly from what is visibly written on this screenshot. Quote the exact visible "
        "names, dates, times, titles, fields or error messages that bear on it.\n"
        "Say which app is the front, active window and which windows are behind it, and never mix them up: text in "
        "a background window does not belong to the front app.\n"
        "If something they ask about is not visible on this screen, say plainly that it is not visible. Never guess, "
        "infer or invent text or UI elements that are not there.\n"
        "Under 180 words."
    )

@dataclass
class Screenshot:
    path: Path
    label: str
    seen: str = ""
    activity: str = ""


_VERDICT_TAIL_RE = re.compile(r"[\s;,.:*`-]*\b(non[_ -]?work|work|unclear)\b[\s.*`]*$", re.IGNORECASE)


def parse_screen_reading(raw: str) -> tuple[str, str]:
    text = " ".join(raw.split())
    m = _VERDICT_TAIL_RE.search(text)
    if m is None:
        return text[:200], "unclear"
    verdict = "non_work" if m.group(1).lower().startswith("non") else m.group(1).lower()
    return text[: m.start()].strip()[:200], verdict


def overall_activity(shots: list[Screenshot]) -> str:
    verdicts = {s.activity for s in shots if s.activity}
    return next((v for v in ACTIVITY_VALUES if v in verdicts), "unclear" if verdicts else "")


_requested_access = False


def _cg_call(symbol: str) -> bool | None:
    try:
        fn = getattr(ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"), symbol)
        fn.restype = ctypes.c_bool
        return bool(fn())
    except Exception:
        return None


def screen_capture_allowed() -> bool | None:
    return _cg_call("CGPreflightScreenCaptureAccess")


def request_screen_capture_access_once() -> None:
    global _requested_access
    if not _requested_access:
        _requested_access = True
        _cg_call("CGRequestScreenCaptureAccess")


def _run(cmd: list[str], timeout: float) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout


def _display_pixels() -> tuple[set[tuple[int, int]], int]:
    try:
        data = json.loads(_run(["system_profiler", "SPDisplaysDataType", "-json"], 8) or "{}")
    except Exception:
        return set(), 0
    displays = [d for gpu in data.get("SPDisplaysDataType") or [] for d in gpu.get("spdisplays_ndrvs") or []]
    builtin = set()
    for d in displays:
        m = re.match(r"\s*(\d+)\s*x\s*(\d+)", str(d.get("_spdisplays_pixels") or ""))
        if m and str(d.get("spdisplays_connection_type") or "") == "spdisplays_internal":
            builtin.add((int(m.group(1)), int(m.group(2))))
    return builtin, len(displays)


def _image_size(path: Path) -> tuple[int, int] | None:
    try:
        out = _run(["sips", "-g", "pixelWidth", "-g", "pixelHeight", str(path)], 5)
        w, h = (re.search(rf"{k}:\s*(\d+)", out) for k in ("pixelWidth", "pixelHeight"))
        return (int(w.group(1)), int(h.group(1))) if w and h else None
    except Exception:
        return None


def label_screens(sizes: list[tuple[int, int] | None], builtin: set[tuple[int, int]]) -> list[str]:
    if len(sizes) == 1:
        return ["their only screen"]
    is_builtin = [s is not None and s in builtin for s in sizes]
    return [
        "built-in laptop screen" if b else "external monitor, their main work screen" if any(is_builtin) else f"display {i}"
        for i, b in enumerate(is_builtin, start=1)
    ]


# macOS asks now and then (and after a rebuild) whether Ippoko may keep capturing without the system picker. The capture
# succeeds immediately; replayd shows the prompt ~0.5s later and logs "+[SCAlert showAlertWithTitle:...]:140" (shown) and
# "...:156 user acknowledgement refused" (answered). The log text is undocumented: if Apple changes it we never notice
# the prompt, and capture works exactly as before.

CAPTURE_PROMPT_EXPLANATION = (
    "That popup is just macOS re-checking my screenshot access for check-ins. Click Allow if you want me to "
    "know what you're working on when I check in with you. The screenshot is sent to the local model only "
    "(to tell me what's on the screen), so it never leaves this computer."
)
PROMPT_LOG_PREDICATE = 'process == "replayd" AND eventMessage CONTAINS "SCAlert showAlert"'
PROMPT_APPEAR_SEC = 6.0
PROMPT_ANSWER_SEC = 600.0
PROMPT_CAPTURE_SEC = 30.0  # longest a capture may take before the watch gives up (screencapture times out at 20s)
PROMPT_READY_SEC = 2.0

_watchers: set[CapturePromptWatcher] = set()
_watchers_lock = threading.Lock()


def classify_prompt_event(message: str) -> str:
    if "showAlertWithTitle" not in message:
        return ""
    return "answered" if "acknowledgement" in message.lower() else "shown"


def _prompt_answer(message: str) -> str:
    low = message.lower()
    if "refused" in low or "denied" in low:
        return "refused"
    return "allowed" if any(w in low for w in ("accepted", "allowed", "approved", "granted")) else "answered"


class CapturePromptWatcher:
    def __init__(
        self,
        on_shown: Callable[[], None],
        *,
        appear_sec: float = PROMPT_APPEAR_SEC,
        answer_sec: float = PROMPT_ANSWER_SEC,
        capture_sec: float = PROMPT_CAPTURE_SEC,
        ready_sec: float = PROMPT_READY_SEC,
        popen: Callable[..., subprocess.Popen] = subprocess.Popen,
    ) -> None:
        self._on_shown = on_shown
        self._appear_sec, self._answer_sec, self._capture_sec, self._ready_sec = appear_sec, answer_sec, capture_sec, ready_sec
        self._popen = popen
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._timer: threading.Timer | None = None
        self._ready = threading.Event()
        self._stopped = threading.Event()
        self.shown = False
        self.outcome = ""

    @property
    def running(self) -> bool:
        return not self._stopped.is_set()

    def start(self) -> bool:
        minutes = int((self._capture_sec + self._appear_sec + self._answer_sec) // 60) + 2
        cmd = ["/usr/bin/log", "stream", "--style", "ndjson", "--timeout", f"{minutes}m", "--predicate", PROMPT_LOG_PREDICATE]
        try:
            self._proc = self._popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, text=True)
        except Exception as exc:
            log.debug("Can't watch for the screen-capture prompt: %s", exc)
            self._finish("error")
            return False
        with _watchers_lock:
            _watchers.add(self)
        self._arm(self._capture_sec)
        threading.Thread(target=self._read, name="capture-prompt-log", daemon=True).start()
        # `log stream` prints a "Filtering the log data..." header once it's attached
        if not self._ready.wait(self._ready_sec) or self._stopped.is_set():
            log.debug("Screen-capture prompt watch didn't attach in time; capturing without it")
            self.stop("error")
            return False
        return True

    def capture_done(self) -> None:
        self._arm(self._appear_sec, unless_shown=True)

    def stop(self, outcome: str = "stopped") -> None:
        proc = self._finish(outcome)
        if proc is None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=2)
        except Exception:
            with contextlib.suppress(Exception):
                proc.kill()

    def _arm(self, seconds: float, *, unless_shown: bool = False) -> None:
        timer = threading.Timer(seconds, lambda: self.stop("unanswered" if self.shown else "no_prompt"))
        timer.daemon = True
        with self._lock:
            if self._stopped.is_set() or (unless_shown and self.shown):
                return
            if self._timer is not None:
                self._timer.cancel()
            self._timer = timer
            timer.start()

    def _finish(self, outcome: str) -> subprocess.Popen | None:
        with self._lock:
            if self._stopped.is_set():
                return None
            self._stopped.set()
            self.outcome = outcome
            proc, self._proc = self._proc, None
            if self._timer is not None:
                self._timer.cancel()
        with _watchers_lock:
            _watchers.discard(self)
        log.info("Screen-capture prompt watch ended: %s", outcome)
        return proc

    def _read(self) -> None:
        proc = self._proc
        try:
            for raw in proc.stdout if proc is not None and proc.stdout is not None else []:
                line = raw.strip()
                if not line.startswith("{"):
                    self._ready.set()
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if event.get("finished"):
                    break
                message = str(event.get("eventMessage") or "")
                kind = classify_prompt_event(message)
                with self._lock:
                    first_shown, self.shown = kind == "shown" and not self.shown, self.shown or kind == "shown"
                if first_shown:
                    log.info("macOS is showing the screen-capture prompt for Ippoko")
                    self._arm(self._answer_sec)
                    threading.Thread(target=self._notify, name="capture-prompt-notify", daemon=True).start()
                elif kind:
                    return self.stop(_prompt_answer(message))
        except Exception as exc:
            log.debug("Screen-capture prompt watch failed: %s", exc)
        finally:
            self._ready.set()
        self.stop("error")

    def _notify(self) -> None:
        try:
            self._on_shown()
        except Exception as exc:
            log.warning("Couldn't explain the screen-capture prompt: %s", exc)


def stop_prompt_watchers() -> None:
    with _watchers_lock:
        active = list(_watchers)
    for w in active:
        w.stop()


def _capture_permitted() -> bool:
    if screen_capture_allowed() is not False:
        return True
    log.warning(
        "No Screen Recording permission for Ippoko; check-ins can't see your screens. Allow Ippoko in "
        "System Settings > Privacy & Security > Screen & System Audio Recording."
    )
    request_screen_capture_access_once()
    return False


def _screencapture(args: list[str], on_prompt: Callable[[], None] | None) -> subprocess.CompletedProcess | None:
    """Run `screencapture` silently while watching for macOS's permission prompt; None if it couldn't run."""
    watcher = CapturePromptWatcher(on_prompt) if on_prompt is not None else None
    if watcher is not None and not watcher.start():
        watcher = None
    try:
        proc = subprocess.run(["screencapture", "-x", *args], capture_output=True, text=True, timeout=20)
    except Exception as exc:
        log.warning("Screenshot failed: %s", exc)
        if watcher is not None:
            watcher.stop("error")
        return None
    if watcher is not None:
        watcher.capture_done()
    return proc


def capture_window(window_id: int, path: Path, *, max_px: int = 1600, on_prompt: Callable[[], None] | None = None) -> bool:
    """Save a picture of that one window, and nothing else on screen, to `path`."""
    if not _capture_permitted() or _screencapture(["-o", f"-l{window_id}", "-t", "jpg", str(path)], on_prompt) is None:
        return False
    if not path.exists() or path.stat().st_size == 0:
        return False
    if max_px > 0:
        subprocess.run(["sips", "-Z", str(max_px), str(path)], capture_output=True, timeout=10)
    return True


def capture_screens(
    out_dir: Path, now: datetime | None = None, *, max_px: int = 1600, on_prompt: Callable[[], None] | None = None
) -> list[Screenshot]:
    now = now or datetime.now()
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        log.warning("Can't create %s for check-in screenshots: %s", out_dir, exc)
        return []
    for old in out_dir.glob(f"{FILE_PREFIX}*"):
        with contextlib.suppress(OSError):
            old.unlink()
    if not _capture_permitted():
        return []

    builtin, count = _display_pixels()
    stamp = now.strftime("%Y%m%d-%H%M%S")
    paths = [out_dir / f"{FILE_PREFIX}{stamp}-{i}.jpg" for i in range(1, max(1, min(MAX_DISPLAYS, count or MAX_DISPLAYS)) + 1)]
    proc = _screencapture(["-t", "jpg", *map(str, paths)], on_prompt)
    if proc is None:
        return []
    taken = [p for p in paths if p.exists() and p.stat().st_size > 0]
    if not taken:
        log.warning("Check-in screenshot produced no images (rc=%s): %s", proc.returncode, (proc.stderr or "").strip()[:200])
        return []
    labels = label_screens([_image_size(p) for p in taken], builtin)
    if max_px > 0:
        for p in taken:
            subprocess.run(["sips", "-Z", str(max_px), str(p)], capture_output=True, timeout=10)
    shots = [Screenshot(path=p, label=lbl) for p, lbl in zip(taken, labels)]
    log.info("Check-in screenshots: %s", ", ".join(f"{s.path.name} ({s.label})" for s in shots))
    return shots


def frontmost_app() -> str:
    try:
        asn = _run(["lsappinfo", "front"], 2).strip()
        out = _run(["lsappinfo", "info", "-only", "name", asn], 2) if asn else ""
        m = re.search(r'"([^"]+)"\s*ASN', out) or re.search(r'"LSDisplayName"\s*=\s*"([^"]+)"', out)
        return m.group(1).strip() if m else ""
    except Exception:
        return ""


_LOCKED_RE = re.compile(r'"(?:CGSSessionScreenIsLocked|IOConsoleLocked)"\s*=\s*Yes')


def screen_is_locked() -> bool:
    with contextlib.suppress(Exception):
        if _LOCKED_RE.search(_run(["ioreg", "-n", "Root", "-d1"], 2)):
            return True
    return frontmost_app().strip().lower() == "loginwindow"


_WORK_APP = re.compile(
    r"\b(cursor|code|visual studio|xcode|terminal|iterm\d*|ghostty|warp|alacritty|kitty|wezterm|t3|zed|sublime|"
    r"pycharm|intellij|webstorm|goland|rider|clion|android studio|nova|bbedit|textedit|figma|sketch|pages|"
    r"keynote|numbers|word|excel|powerpoint|notion|obsidian|linear|github|tower|fork|docker|postman|insomnia|"
    r"simulator|claude|chatgpt|codex|preview)\b",
    re.IGNORECASE,
)
_MUSIC_APP = re.compile(r"\b(spotify|music|tidal|deezer|soundcloud|podcasts)\b", re.IGNORECASE)


def classify_front_app(name: str) -> str:
    name = (name or "").strip()
    if name and _MUSIC_APP.search(name):
        return "music"
    return "work" if name and _WORK_APP.search(name) else "unknown"

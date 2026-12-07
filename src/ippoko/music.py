from __future__ import annotations

import logging
import random
import re
import shutil
import subprocess
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import partial

from ippoko.audio import run_osascript
from ippoko.config import MusicConfig
from ippoko.stt import has_repetition_loop

log = logging.getLogger("ippoko.music")

_MUSIC_ARTIFACT_RE = re.compile(
    r"(?:♪|♫|\[(?:music|singing|applause|laughter|instrumental|cheering)[^\]]*\]|\((?:music|singing|instrumental)[^)]*\))",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class NowPlaying:
    playing: bool = False
    artist: str = ""
    track: str = ""
    app: str = ""

    @property
    def track_key(self) -> str:
        return f"{self.artist.lower().strip()}::{self.track.lower().strip()}"

    @property
    def label(self) -> str:
        if self.track and self.artist:
            return f'"{self.track}" by {self.artist}'
        return f'"{self.track}"' if self.track else ""


def _query_nowplaying_cli() -> NowPlaying | None:
    if not shutil.which("nowplaying-cli"):
        return None
    try:
        out = subprocess.check_output(
            ["nowplaying-cli", "get", "playbackRate", "artist", "title"], text=True, timeout=2
        )
        rate, artist, title = [ln.strip() for ln in out.splitlines()][:3]
        if rate and rate != "null" and float(rate) > 0:
            artist, title = ("" if v == "null" else v for v in (artist, title))
            if artist or title:
                return NowPlaying(playing=True, artist=artist, track=title, app="MediaRemote")
    except Exception:
        pass
    return None


def _query_scriptable_player(process: str, app: str) -> NowPlaying | None:
    # pgrep first: telling a closed app anything over AppleScript launches it
    if subprocess.run(["pgrep", "-x", process], capture_output=True, timeout=2, check=False).returncode != 0:
        return None
    out = run_osascript(
        f'tell application "{process}" to if player state is playing then '
        'return (artist of current track) & "|||" & (name of current track)',
        timeout=2.0,
    )
    if out and "|||" in out:
        artist, track = out.split("|||", 1)
        return NowPlaying(playing=True, artist=artist.strip(), track=track.strip(), app=app)
    return None


def get_now_playing() -> NowPlaying:
    spotify = partial(_query_scriptable_player, "Spotify", "Spotify")
    apple_music = partial(_query_scriptable_player, "Music", "Apple Music")
    for query in (_query_nowplaying_cli, spotify, apple_music):
        try:
            res = query()
        except Exception:
            res = None
        if res and res.playing:
            return res
    return NowPlaying(playing=False)


def looks_like_music_noise(text: str) -> bool:
    if not text:
        return True
    if _MUSIC_ARTIFACT_RE.search(text) and len(_MUSIC_ARTIFACT_RE.sub("", text).strip(" .,!?-")) < 4:
        return True
    if has_repetition_loop(text):
        return True
    words = re.findall(r"[a-z']+", text.lower())
    return len(words) >= 4 and len(set(words)) <= 2


_EVENTED_APPS = ("Spotify", "Apple Music")


class MusicMonitor:
    def __init__(
        self,
        *,
        settings: MusicConfig | None = None,
        enabled: bool = True,
        occasional_comments: bool = True,
        cooldown_minutes: int = 5,
        comment_chance: float = 0.40,
    ) -> None:
        self.settings = settings or MusicConfig(
            enabled=enabled,
            occasional_comments=occasional_comments,
            comment_cooldown_minutes=cooldown_minutes,
            comment_chance=comment_chance,
        )
        self._cached = NowPlaying(playing=False)
        self._last_poll: datetime | None = None
        self._last_track_key = ""
        self._last_comment_at: datetime | None = None
        self._evented = False
        self._listeners: list[Callable[[NowPlaying], None]] = []
        self._poll_lock = threading.Lock()
        self._polling = False
        self._update_gen = 0

    @property
    def enabled(self) -> bool:
        return bool(self.settings.enabled)

    @property
    def occasional_comments(self) -> bool:
        return bool(self.settings.occasional_comments)

    @property
    def cooldown_minutes(self) -> int:
        return max(5, int(self.settings.comment_cooldown_minutes))

    @property
    def comment_chance(self) -> float:
        return max(0.0, min(1.0, float(self.settings.comment_chance)))

    def on_change(self, listener: Callable[[NowPlaying], None]) -> None:
        self._listeners.append(listener)

    def update(self, info: NowPlaying) -> None:
        changed = False
        with self._poll_lock:
            self._evented = True
            self._update_gen += 1
            if info != self._cached:
                self._cached = info
                changed = True
        if changed:
            self._notify(info)

    def _notify(self, info: NowPlaying) -> None:
        log.info("Now Playing (%s): %s", info.app or "?", info.label if info.playing else "paused / stopped")
        for listener in list(self._listeners):
            try:
                listener(info)
            except Exception as exc:
                log.debug("Now Playing listener failed: %s", exc)

    def _poll(self, gen: int, evented: bool) -> None:
        with self._poll_lock:
            if self._update_gen != gen:
                return
        info = (_query_nowplaying_cli() or NowPlaying(playing=False)) if evented else get_now_playing()
        notify_info: NowPlaying | None = None
        with self._poll_lock:
            if self._update_gen != gen:
                return
            if not evented:
                self._cached = info
                return
            if (info.playing or self._cached.playing) and info != self._cached:
                self._cached = info
                notify_info = info
        if notify_info is not None:
            self._notify(notify_info)

    def _start_poll(self, gen: int, evented: bool) -> None:
        def run() -> None:
            try:
                self._poll(gen, evented)
            finally:
                with self._poll_lock:
                    self._polling = False

        threading.Thread(target=run, name="now-playing-poll", daemon=True).start()

    def current(self, *, max_age_sec: float = 8.0, now: datetime | None = None, poll: bool = True) -> NowPlaying:
        """`poll=False` never blocks or calls listeners on this thread: a due poll runs in the background."""
        if not self.enabled:
            return NowPlaying(playing=False)
        run_sync = run_async = False
        gen, evented = 0, False
        with self._poll_lock:
            cached = self._cached
            if self._evented and cached.playing and cached.app in _EVENTED_APPS:
                return cached
            now = now or datetime.now()
            due = self._last_poll is None or (now - self._last_poll).total_seconds() >= max_age_sec
            if due:
                self._last_poll = now
                gen, evented = self._update_gen, self._evented
                if poll:
                    run_sync = True
                elif not self._polling:
                    self._polling = True
                    run_async = True
        if run_sync:
            self._poll(gen, evented)
        elif run_async:
            self._start_poll(gen, evented)
        with self._poll_lock:
            return self._cached

    def check_for_comment_opportunity(
        self, *, now: datetime | None = None, rng: random.Random | None = None
    ) -> NowPlaying | None:
        if not (self.enabled and self.occasional_comments):
            return None
        now = now or datetime.now()
        np_info = self.current(max_age_sec=10.0, now=now)
        key = np_info.track_key
        if not np_info.playing or not (np_info.artist or np_info.track) or key == self._last_track_key:
            return None
        self._last_track_key = key
        if self._last_comment_at and now - self._last_comment_at < timedelta(minutes=self.cooldown_minutes):
            return None
        if (rng or random).random() <= self.comment_chance:
            self._last_comment_at = now
            return np_info
        return None

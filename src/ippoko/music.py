from __future__ import annotations

import logging
import random
import re
import subprocess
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


def _is_running(process: str) -> bool:
    """Ask before telling a player anything: AppleScript launches a closed app."""
    return subprocess.run(["pgrep", "-x", process], capture_output=True, timeout=2, check=False).returncode == 0


def _query_scriptable_player(process: str, app: str) -> NowPlaying | None:
    if not _is_running(process):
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
    for query in (spotify, apple_music):
        try:
            res = query()
        except Exception:
            res = None
        if res and res.playing:
            return res
    return NowPlaying(playing=False)


_PLAYER_COMMANDS = {"play": "play", "pause": "pause", "next": "next track", "previous": "previous track"}


def control_player(action: str) -> tuple[str, bool] | None:
    """
    Tell Spotify or Apple Music to `action`: (app, whether it took it). None when that isn't for them: neither is running, or
    neither is playing and they want to pause or skip what is, such as a video.
    """
    player = {"Spotify": "Spotify", "Apple Music": "Music"}.get(get_now_playing().app)
    if player is None and action == "play":
        player = next((process for process in ("Spotify", "Music") if _is_running(process)), None)
    if player is None:
        return None
    return player, run_osascript(f'tell application "{player}" to {_PLAYER_COMMANDS[action]}') is not None


def looks_like_music_noise(text: str) -> bool:
    if not text:
        return True
    if _MUSIC_ARTIFACT_RE.search(text) and len(_MUSIC_ARTIFACT_RE.sub("", text).strip(" .,!?-")) < 4:
        return True
    if has_repetition_loop(text):
        return True
    words = re.findall(r"[a-z']+", text.lower())
    return len(words) >= 4 and len(set(words)) <= 2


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
        self._evented = True
        if info == self._cached:
            return
        self._cached = info
        log.info("Now Playing (%s): %s", info.app or "?", info.label if info.playing else "paused / stopped")
        for listener in list(self._listeners):
            try:
                listener(info)
            except Exception as exc:
                log.debug("Now Playing listener failed: %s", exc)

    def current(self, *, max_age_sec: float = 8.0, now: datetime | None = None) -> NowPlaying:
        if not self.enabled:
            return NowPlaying(playing=False)
        if self._evented:
            return self._cached
        now = now or datetime.now()
        if self._last_poll is None or (now - self._last_poll).total_seconds() >= max_age_sec:
            self._cached = get_now_playing()
            self._last_poll = now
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

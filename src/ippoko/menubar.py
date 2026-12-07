from __future__ import annotations

import subprocess
import threading
from datetime import time

import rumps

from ippoko.cli import STATE_ICONS
from ippoko.config import IppokoConfig, ensure_macos, fmt_clock
from ippoko.daemon import DaemonState, IppokoDaemon
from ippoko.tts import VOICE_PRESETS
from ippoko.voice_settings import MODES, focus_label, next_in, set_voice_preset


class IppokoMenuBarApp(rumps.App):
    def __init__(self, config: IppokoConfig) -> None:
        ensure_macos()
        self.config = config
        self._initial = (config.assistant.name.strip()[:1] or "J").upper()
        super().__init__(f"{self._initial}…", quit_button=None)
        name = config.assistant.name.strip() or "Dopa"
        item = rumps.MenuItem
        self.status_item, self.mode_item = item(f"Starting {name}..."), item(f"Mode: {config.conversation.mode}", callback=self._cycle_mode)
        self.focus_item, self.agents_item = item("Focus: Voice Hub (LOW)"), item("Background Builds: 0 running")
        self.music_item, self.usage_item = item("Music: None detected"), item("Today: 0 local · 0 low · 0 high")
        self.voice_menu = item(f"Voice: {config.tts.voice_preset}")
        for key, preset in VOICE_PRESETS.items():
            self.voice_menu.add(item(f"{key} — {preset.description[:34]}", callback=lambda _s, key=key: self._set_voice(key)))
        actions = [
            ("Talk Now", lambda _: self.daemon.trigger_manual_listen("the menu bar")),
            ("Confirm I'm Awake Today", self._confirm_awake),
            ("Switch Focus → Voice Hub (LOW)", self._focus_hub),
            ("Mute Microphone", self._toggle_mute),
            None,
            ("Open Goals (goals.md)", lambda _: self._open(config.goals_path)),
            ("Open Rolling Context (context.md)", lambda _: self._open(config.context_path)),
            ("Open Config (config.toml)", lambda _: self._open(config.root_dir / "config.toml")),
            ("Test Morning Pester", lambda _: threading.Thread(
                target=self.daemon.scheduler.trigger_wake_pester, kwargs={"manual": True}, daemon=True
            ).start()),
            ("Start Fresh Voice Hub Thread", self._reset_thread),
            None,
            (f"Quit {name}", self._quit),
        ]
        items = [a and item(a[0], callback=a[1]) for a in actions]
        self.menu = [self.status_item, self.mode_item, self.focus_item, self.agents_item, self.music_item, self.usage_item, None,
                     *items[:4], self.voice_menu, *items[4:]]
        self._muted = False
        self.daemon = IppokoDaemon(config, on_state=self._on_state, on_changed=self._on_settings_changed)
        threading.Thread(target=self.daemon.run_forever, daemon=True).start()
        self._ui_timer = rumps.Timer(self._refresh_meta, 5)
        self._ui_timer.start()

    def _notify(self, title: str, message: str) -> None:
        rumps.notification(self.daemon.assistant_name, title, message)

    def _set_voice(self, key: str) -> None:
        set_voice_preset(self.config, key, source="menu bar")
        self.voice_menu.title = f"Voice: {key}"
        threading.Thread(target=self.daemon.tts.warmup_backchannels, daemon=True).start()
        self._notify("Voice Updated", f"Switched to '{key}'.")

    def _cycle_mode(self, _sender: object) -> None:
        nxt = next_in(MODES, self.config.conversation.mode)
        self.daemon.set_mode(nxt, source="menu bar")
        self._refresh_meta()
        self._notify("Listening Mode", f"Switched to '{nxt}'.")

    def _set_title(self, state: DaemonState, active: int) -> None:
        icon = "💤" if state == DaemonState.IDLE and self.config.conversation.mode == "wake_word" else STATE_ICONS.get(state, "🎙️")
        self.title = f"{icon} {self._initial}" + (f" [{active}]" if active else "")

    def _refresh_meta(self, _timer: object = None) -> None:
        try:
            reg, cfg = self.daemon.registry, self.config
            focus, active, usage = reg.get_focus(), reg.list_active_workers(), reg.load_usage()
            playing = self.daemon.music.current(max_age_sec=15.0)
            self.mode_item.title = f"Mode: {cfg.conversation.mode} · now {self.daemon.live_listen['live_label']} (click to switch)"
            self.focus_item.title = f"Focus: {focus_label(focus, cfg)}"
            self.agents_item.title = (f"Background Builds: {len(active)} ({', '.join(t.title[:18] for t in active[:2])})" if active
                                      else "Background Builds: 0 running")
            self.music_item.title = f"Music: {playing.label[:42]}" if playing.playing and playing.label else "Music: None detected"
            self.usage_item.title = f"Today: {usage.local_turns} local · {usage.low_turns} low · {usage.high_turns} high"
            self._set_title(self.daemon.state, len(active))
        except Exception:
            pass

    def _on_state(self, state: DaemonState, detail: str) -> None:
        self._set_title(state, len(self.daemon.registry.list_active_workers()))
        label = state.value.replace("_", " ").title()
        self.status_item.title = f"{label}: {detail[:55]}" if detail else label
        self._refresh_meta()

    def _on_settings_changed(self) -> None:
        self.voice_menu.title = f"Voice: {self.config.tts.voice_preset}"
        self._refresh_meta()

    def _focus_hub(self, _sender: object) -> None:
        self.daemon.registry.set_focus(None)
        self._refresh_meta()
        self._notify("Focus Switched", "Voice now routes to the fast LOW Voice Hub.")

    def _toggle_mute(self, sender: rumps.MenuItem) -> None:
        self._muted = not self._muted
        self.daemon.set_muted(self._muted)
        sender.title = "Unmute Microphone" if self._muted else "Mute Microphone"

    def _confirm_awake(self, _sender: object) -> None:
        self.daemon.confirm_awake()
        pester = self.config.morning_pester
        start = fmt_clock(time(pester.start_hour, pester.start_minute))
        self._notify("Awake Confirmed", f"Morning wake-up pestering paused until tomorrow {start}.")

    def _open(self, path: object) -> None:
        subprocess.Popen(["open", str(path)])

    def _reset_thread(self, _sender: object) -> None:
        self.daemon.t3.reset_thread()
        self._refresh_meta()
        self._notify("Hub Reset", "Next voice command starts a fresh LOW Voice Hub thread.")

    def _quit(self, _sender: object) -> None:
        self.daemon.stop()
        rumps.quit_application()


def run_menubar(config: IppokoConfig) -> None:
    IppokoMenuBarApp(config).run()

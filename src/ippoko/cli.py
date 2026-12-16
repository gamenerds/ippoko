from __future__ import annotations

import argparse
import logging
import os
import plistlib
import signal
import subprocess
import sys
from datetime import datetime, time
from pathlib import Path
from typing import Any, Callable

from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress
from rich.prompt import Confirm
from rich.table import Table

from ippoko import CODE_ROOT
from ippoko.audio import list_devices, select_input_device
from ippoko.config import IppokoConfig, ensure_config_file, ensure_macos, fmt_clock, hide_name, load_config, update_toml_value
from ippoko.daemon import DaemonState, IppokoDaemon
from ippoko.local_llm import LocalBrain
from ippoko.memory import MemoryStore
from ippoko.models import current_local_model
from ippoko.music import NowPlaying, get_now_playing
from ippoko.registry import ThreadRegistry
from ippoko.router import route_utterance
from ippoko.scheduler import ProactiveScheduler, restore_wake_volume
from ippoko.t3_client import PERSONALITY_PROMPTS, T3CodeClient
from ippoko.tts import VOICE_PRESETS, SpeechSynthesizer, resolve_voice_settings
from ippoko.updater import APP_HOME_ENV, CURRENT, Phase, UpdateError, Updater, UpdateStatus, app_home
from ippoko.voice_settings import MODES, apply_setting, parse_settings, switch_model
from ippoko.wake_train import (
    WAKE_TRAIN_TIERS,
    TrainingCancelled,
    delete_training_data,
    delete_wake_model,
    train_wake_model,
    wake_model_status,
)
from ippoko.watcher import ThreadWatcher

console = Console()

LAUNCHAGENT_LABEL = "com.ippoko.assistant"
LAUNCHAGENT_PATH = Path.home() / "Library" / "LaunchAgents" / f"{LAUNCHAGENT_LABEL}.plist"

STATE_ICONS = {
    DaemonState.DOWNLOADING: "⬇️", DaemonState.STARTING: "⏳", DaemonState.IDLE: "🎙️", DaemonState.SESSION: "💬",
    DaemonState.RECORDING: "🟢", DaemonState.TRANSCRIBING: "✍️", DaemonState.THINKING: "🧠", DaemonState.SPEAKING: "🔊",
    DaemonState.MUTED: "🔇", DaemonState.STOPPED: "⏹️",
}


def _panel(body: str, title: str, style: str, subtitle: str | None = None) -> None:
    console.print(Panel(body, title=title, subtitle=subtitle, border_style=style))


def _kv(*pairs: tuple[str, Any]) -> str:
    return "\n".join(f"[bold]{k}:[/bold] {v}" for k, v in pairs)


def _table(title: str, columns: list[str | tuple[str, dict]], rows: list[tuple]) -> None:
    table = Table(title=title)
    for col in columns:
        name, kw = (col, {}) if isinstance(col, str) else col
        table.add_column(name, **kw)
    for row in rows:
        table.add_row(*row)
    console.print(table)


def _write(config: IppokoConfig, *changes: tuple[str, str, Any]) -> Path:
    path, _ = ensure_config_file(config)
    for section, key, value in changes:
        update_toml_value(path, section, key, value)
    return path


def _t3(config: IppokoConfig, *, local_brain: LocalBrain | None = None) -> tuple[MemoryStore, ThreadRegistry, T3CodeClient]:
    memory, registry = MemoryStore(config), ThreadRegistry(config)
    return memory, registry, T3CodeClient(config, memory, registry, local_brain=local_brain)


def _speak(config: IppokoConfig, text: str, silent: bool = False) -> None:
    if not silent:
        SpeechSynthesizer(config).speak(text)


class _NamelessFormatter(logging.Formatter):
    """Keeps the assistant's name out of the logs, except in the line that records a rename."""

    def __init__(self, config: IppokoConfig) -> None:
        super().__init__("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        self.config = config

    def format(self, record: logging.LogRecord) -> str:
        line = super().format(record)
        return line if record.getMessage().startswith("Setting assistant.name:") else hide_name(self.config, line)


def _setup_logging(verbose: bool, config: IppokoConfig) -> None:
    handlers = [logging.FileHandler(config.logs_dir / "ippoko.log", encoding="utf-8"),
                logging.StreamHandler(sys.stderr) if verbose else logging.NullHandler()]
    for handler in handlers:
        handler.setFormatter(_NamelessFormatter(config))
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO, handlers=handlers)


def _claim_brain(config: IppokoConfig) -> bool:
    from ippoko import instance_lock

    path = instance_lock.lock_path(config.data_dir)
    if instance_lock.acquire(path, wait=False):
        return True
    console.print(f"[red]Ippoko is already running (pid {instance_lock.holder_pid(path) or '?'}). Quit it first; only one may run at a time.[/red]")
    return False


def _cmd_setup(config: IppokoConfig, args: argparse.Namespace) -> int | None:
    from ippoko.setup_wizard import run_setup

    build_native = True if args.build_native else (False if args.no_build_native else None)
    return run_setup(
        config, console=console, model=args.model, yes=args.yes, no_download=args.no_download, build_native=build_native
    )


def _cmd_run(config: IppokoConfig, args: argparse.Namespace) -> int | None:
    ensure_config_file(config)
    if getattr(args, "bridge", False):
        from ippoko.native_host import run_native_bridge

        return run_native_bridge(config, args.audio_sock, args.ctrl_sock)
    if not _claim_brain(config):
        return 1
    name, conv = config.assistant.name.strip() or "Dopa", config.conversation
    daemon = IppokoDaemon(
        config,
        on_state=lambda state, detail: console.print(
            f"[dim]{datetime.now().strftime('%H:%M:%S')}[/dim] {STATE_ICONS.get(state, '•')} [bold]{state.value}[/bold] {detail}"),
        on_transcript=lambda text: _panel(text, "You", "cyan"),
        on_reply=lambda text, tid: _panel(text, name, "green", f"T3 Thread: {tid}" if tid else "Local (0 tokens)"),
    )
    spec, speed, _ = resolve_voice_settings(config)
    hub_mode_line = f"Local ({config.local_llm.model})" if config.uses_local_hub else f"Cloud ({config.t3.chat_thought_level})"
    _panel(
        f"[bold]{name} is starting on macOS[/bold] (personality: [cyan]{config.assistant.personality}[/cyan])\n"
        f"Listening mode: [green]{conv.mode}[/green] ({'no wake word needed!' if conv.mode == 'always_on' else f'wake: {name}'})\n"
        f"Local model: [cyan]{config.local_llm.model if config.local_llm.enabled else 'heuristics only'}[/cyan]\n"
        f"Voice: [yellow]{config.tts.voice_preset}[/yellow] ({spec}, {speed:.2f}x) · Backchannels: {conv.backchannels_enabled}\n"
        f"Routing: [green]Voice Hub ({hub_mode_line})[/green] · [magenta]Build ({config.t3.build_thought_level}, T3 async)[/magenta]\n"
        f"Mic: [yellow]{daemon.input_device_name}[/yellow] · Music awareness: {config.music.enabled}",
        name, "blue",
    )

    def _sigint(_signum: int, _frame: Any) -> None:
        console.print(f"\n[yellow]Shutting down {name}...[/yellow]")
        daemon.stop()

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, _sigint)
    daemon.run_forever()


def _cmd_menubar(config: IppokoConfig, _args: argparse.Namespace) -> int | None:
    from ippoko.menubar import run_menubar

    ensure_config_file(config)
    if not _claim_brain(config):
        return 1
    run_menubar(config)


def _cmd_model(config: IppokoConfig, args: argparse.Namespace) -> int | None:
    from ippoko.models import CATALOG, current, resolve

    query = " ".join(args.name).strip()
    if not query:
        cur = current(config)
        _table("AI Models (T3 Code)", ["", "Model", "Provider", "Say / type"],
               [("★" if c.key == cur.key else "", c.label, c.provider_label, ", ".join(c.aliases[:2])) for c in CATALOG])
        console.print("Switch: [cyan]uv run ippoko model sonnet[/cyan] (or say \"switch to Sonnet\")")
        return
    choice = resolve(query)
    if choice is None:
        console.print(f"[red]Unknown model '{query}'.[/red] Run [cyan]uv run ippoko model[/cyan] to list them.")
        return 1
    if not switch_model(config, choice, lambda: _t3(config)[2].reset_thread()):
        console.print(f"Already on {choice.label}.")
        return
    console.print(f"[green]Switched to {choice.label}[/green] ({choice.key}). Next chat starts a fresh Voice Hub thread.")
    console.print("The running Ippoko picks this up after a restart; Settings / voice switch apply live.")


def _cmd_rename(config: IppokoConfig, args: argparse.Namespace) -> int | None:
    new_name = " ".join(args.name).strip()
    if not new_name:
        console.print("[red]Please provide a new name.[/red]")
        return 1
    changes = [("assistant", "name", new_name)]
    changes += [("assistant", "personality", args.personality)] if args.personality else []
    changes += [("tts", "voice_preset", args.voice), ("tts", "kokoro_voice", "")] if args.voice else []
    path = _write(config, *changes)
    _t3(config)[2].reset_thread()
    console.print(f"[green]Renamed assistant to [bold]{new_name}[/bold] in {path}![/green]\n"
                  f"Restart the running service to apply live: [cyan]uv run ippoko service install --native[/cyan]")


def _cmd_mode(config: IppokoConfig, args: argparse.Namespace) -> int | None:
    path = _write(config, ("conversation", "mode", args.mode))
    name = config.assistant.name.strip() or "Dopa"
    console.print(f"[green]Set conversation mode to [bold]{args.mode}[/bold] in {path}.[/green]\n"
                  f"A running {name} picks it up within a couple of seconds, and the menu bar follows.")


def _cmd_voices(config: IppokoConfig, _args: argparse.Namespace) -> int | None:
    _table("Built-in Voice Presets (Local Kokoro ONNX)", [("Preset", {"style": "cyan"}), "Voice Spec / Blend", "Speed", "Vibe"],
           [(f"{k}{' ★' if k == config.tts.voice_preset else ''}", p.voice_spec, f"{p.speed:.2f}x", p.description) for k, p in VOICE_PRESETS.items()])
    console.print(
        "\nSwitch preset: [cyan]uv run ippoko voice anime --preview[/cyan]\n"
        "Or blend any Kokoro voices: [cyan]uv run ippoko voice \"af_sky:0.7+jf_nezumi:0.3\" --preview[/cyan]"
    )


def _cmd_voice(config: IppokoConfig, args: argparse.Namespace) -> int | None:
    target = args.voice.strip()
    if target.lower() in VOICE_PRESETS:
        key = target.lower()
        _write(config, ("tts", "voice_preset", key), ("tts", "kokoro_voice", ""))
        config.tts.voice_preset, config.tts.kokoro_voice = key, ""
        console.print(f"[green]Switched voice preset to [bold]{key}[/bold].[/green]")
    else:
        _write(config, ("tts", "kokoro_voice", target))
        config.tts.kokoro_voice = target
        console.print(f"[green]Set custom Kokoro voice spec to [bold]{target}[/bold].[/green]")
    if args.preview:
        _speak(config, f"Hey! I'm {config.assistant.name.strip() or 'Dopa'}. Come on, let's get started on something fun today!")


def _cmd_music(_config: IppokoConfig, _args: argparse.Namespace) -> int | None:
    np_info = get_now_playing()
    if not np_info.playing:
        console.print("[yellow]No music currently detected (checks Spotify, Apple Music).[/yellow]")
        return
    _panel(_kv(("Track", np_info.track or "(unknown)"), ("Artist", np_info.artist or "(unknown)"), ("Source", np_info.app)),
           "Now Playing (Detected Locally)", "magenta")


def _cmd_gate(config: IppokoConfig, args: argparse.Namespace) -> int | None:
    text = " ".join(args.transcript).strip()
    artist, _, track = args.music.partition(" - ")
    np_info = (NowPlaying(playing=True, artist=artist.strip(), track=track.strip(), app="Test") if args.music
               else get_now_playing() if config.music.enabled else None)
    with console.status("Running local Qwen3-VL turn-gate..."):
        res = LocalBrain(config).evaluate_turn(
            text, assistant_name=config.assistant.name, in_session=args.in_session, listen_mode=args.listen_mode,
            last_assistant_line=args.last_line or "", speech_sec=args.speech_sec, pause_sec=args.pause_sec,
            now_playing=np_info, backchannels_allowed=True,
        )
    _panel(_kv(("Transcript", text), ("Action", f"[cyan]{res.action}[/cyan] (reason: {res.reason})"), ("Backchannel", res.backchannel),
               ("Now Playing", np_info.label if np_info and np_info.playing else "(none)")),
           "Local Qwen3-VL Turn-Gate Dry-Run (0 cloud tokens)", "cyan")


def _cmd_ask(config: IppokoConfig, args: argparse.Namespace) -> int | None:
    brain = LocalBrain(config)
    memory, registry, t3 = _t3(config, local_brain=brain)
    prompt = " ".join(args.message).strip()
    if not prompt:
        console.print("[red]Provide a message to send.[/red]")
        return 1
    if commands := parse_settings(prompt, config, brain):
        reply_text = " ".join(apply_setting(c, config, reset_thread=t3.reset_thread).reply for c in commands)
        _panel(reply_text, config.assistant.name, "green", "Local settings (0 tokens)")
        console.print("[dim]The running Ippoko picks this up after a restart; saying it out loud applies live.[/dim]")
        _speak(config, reply_text, args.silent)
        return
    decision = route_utterance(prompt, config, memory, registry, force_tier=None if args.tier == "auto" else args.tier,
                               force_project=args.project, local_brain=brain)
    decision.async_run = decision.async_run and not args.wait
    console.print(f"[dim]Route: [{decision.tier.upper()}] {decision.action} ({decision.reason})[/dim]")
    with console.status(f"Running ({decision.tier.upper()})..."):
        reply = t3.execute_route(decision, force_new_thread=args.new_thread)
    lc = reply.listen_control
    subtitle = (f"{reply.thought_level.upper()} · next={lc.listen_mode}/{lc.session_timeout_sec}s · {reply.thread_id}"
                if reply.thread_id else "Local (0 tokens)")
    _panel(reply.reply or "(done on screen)", config.assistant.name, "green", subtitle)
    if reply.reply:
        _speak(config, reply.reply, args.silent)


def _cmd_route(config: IppokoConfig, args: argparse.Namespace) -> int | None:
    text = " ".join(args.message).strip()
    brain = LocalBrain(config)
    if commands := parse_settings(text, config, brain):
        changes = [("Setting", f"{c.setting} = {c.value or f'(unknown: {c.heard})'} (via {c.source})") for c in commands]
        _panel(_kv(("Input", text), *changes), "Local Settings Change Dry-Run (0 tokens)", "cyan")
        return
    d = route_utterance(text, config, MemoryStore(config), ThreadRegistry(config), local_brain=brain, dry_run=True)
    rows = [
        ("Input", text), ("Tier", f"{d.tier.upper()} (thought_level={d.thought_level})"), ("Action", f"{d.action} (async={d.async_run})"),
        ("Reason", d.reason), ("Project", f"{d.project.name} ({d.project.path})" if d.project else "(none)"),
        ("Target Thread", f"{d.target_thread.title} [{d.target_thread.thread_id}]" if d.target_thread else "(new / hub)"),
        ("Cleaned Message", d.cleaned_message), *([("Local Reply", d.local_reply)] if d.local_reply else []),
    ]
    _panel(_kv(*rows), "Router Dry-Run", "cyan")


def _cmd_threads(config: IppokoConfig, args: argparse.Namespace) -> int | None:
    registry = ThreadRegistry(config)
    if args.refresh:
        t3 = T3CodeClient(config, MemoryStore(config), registry)
        with console.status("Refreshing thread statuses from T3 Code..."):
            ThreadWatcher(config, registry, t3, on_announce=lambda *_: None, is_busy=lambda: True).refresh_all_recent(limit=12)
    focus, hub = registry.get_focus(), registry.get_hub_thread()
    focused_id = focus.thread_id if focus else hub.thread_id if hub else None
    _table("Tracked T3 Code Threads",
           [("Focus", {"width": 5}), ("Role", {"style": "cyan"}), "Tier", "Status", "Project", "Title", ("Thread ID", {"style": "dim"})],
           [("★" if t.thread_id == focused_id else "", t.role, "[magenta]high[/magenta]" if t.thought_level == "high" else "[green]low[/green]",
             t.status, t.project_name, t.title[:40], t.thread_id) for t in registry.list_threads(include_hub=True, limit=25)])


def _cmd_focus(config: IppokoConfig, args: argparse.Namespace) -> int | None:
    registry = ThreadRegistry(config)
    target = " ".join(args.target).strip()
    if target.lower() in ("hub", "chat", "dopa", "ippoko", config.assistant.name.lower(), "default", "none"):
        registry.set_focus(None)
        console.print("[green]Focus returned to Voice Hub (LOW reasoning).[/green]")
        return
    found = registry.find_thread_by_query(target)
    if not found:
        console.print(f"[red]No tracked thread matching '{target}'. Run `ippoko threads` to list them.[/red]")
        return 1
    registry.set_focus(found.thread_id)
    console.print(f"[green]Focused:[/green] {found.title} ({found.project_name}, {found.thought_level}) [{found.thread_id}]")


def _cmd_stats(config: IppokoConfig, _args: argparse.Namespace) -> int | None:
    st = ThreadRegistry(config).load_usage()
    total = st.local_turns + st.low_turns + st.high_turns
    pct_saved = int(round(((st.local_turns + st.low_turns) / total) * 100)) if total else 100
    _panel(
        f"[bold]Today ({st.date}):[/bold]\n"
        f"  Tier 0 — Local (0 tokens):      [green]{st.local_turns}[/green] turns (+ {st.local_pesters} local morning pesters)\n"
        f"  Tier 1 — Voice Hub (LOW):       [cyan]{st.low_turns}[/cyan] turns (compactions: {st.hub_compactions})\n"
        f"  Tier 2 — Build Workers (HIGH):  [magenta]{st.high_turns}[/magenta] turns\n"
        f"  Avoided HIGH reasoning on:      [bold]{pct_saved}%[/bold] of today's turns\n\n"
        f"[bold]All-Time Totals:[/bold]\n"
        f"  Local: {st.total_local_turns} · Low: {st.total_low_turns} · High: {st.total_high_turns}",
        "Token & Routing Efficiency", "green",
    )


def _cmd_say(config: IppokoConfig, args: argparse.Namespace) -> int | None:
    _speak(config, " ".join(args.text).strip())


def _cmd_pronounce(config: IppokoConfig, args: argparse.Namespace) -> int | None:
    from ippoko.pronounce import BUILTIN_WORDS, Pronouncer
    from ippoko.tts import split_sentences

    pron, words, path = Pronouncer(config.pronunciations_path), list(args.words or []), config.pronunciations_path
    text = " ".join(words).strip()
    usage = {"add": ('add WORD "how to say it"  (IPA: "/tʃwˈɛn/")', len(words) >= 2), "remove": ("remove WORD", bool(words)),
             "test": ('test "text to check" [--speak]', bool(text))}
    if args.action in usage and not usage[args.action][1]:
        console.print(f"[red]Usage: ippoko pronounce {usage[args.action][0]}[/red]")
        return 1
    if args.action == "add":
        pron.save_word(words[0], " ".join(words[1:]))
        console.print(f"[green]Saved:[/green] {words[0]} → {' '.join(words[1:])}  ({path})")
        return
    if args.action == "remove":
        ok = pron.remove_word(words[0])
        console.print(f"[green]Removed {words[0]}.[/green]" if ok else f"[yellow]{words[0]} isn't in your table.[/yellow]")
        return 0 if ok else 1
    if args.action == "test":
        for sentence in split_sentences(text, pron.apply):
            console.print(f"  {sentence}")
        _speak(config, text, not args.speak)
        return
    user = pron.user_table()
    _table("Pronunciations", [("Word", {"style": "cyan"}), "Said as", ("From", {"style": "dim"})],
           [(w, said, "you" if w in user else "built-in" if w in BUILTIN_WORDS else "") for w, said in sorted(pron.table().items(), key=lambda kv: kv[0].lower())])
    console.print(f"[dim]Your table: {path}. Built-in rules also fix clock times, dates, ranges and résumé.[/dim]")


def _cmd_memory_tidy(config: IppokoConfig, args: argparse.Namespace) -> int | None:
    from ippoko.memory_tidy import tidy_memory

    use_llm = not args.no_llm and config.memory_tidy.use_local_llm and config.local_llm.enabled
    result = tidy_memory(config, judge_fn=LocalBrain(config).judge_memory_pair if use_llm else None, dry_run=args.dry_run)
    if result.skipped:
        console.print(f"[yellow]Skipped: {result.skipped}[/yellow]")
        return
    for r in result.removed:
        console.print(f"[red]- tier {r.tier}[/red] ({r.reason}) {r.entry.text[:140]}")
    for q in result.queued:
        console.print(f"[yellow]? review[/yellow] {q[:200]}")
    if not result.removed and not result.queued:
        console.print("[green]memory.md is already tidy.[/green]")
    elif args.dry_run:
        console.print("[dim]Dry run: nothing written.[/dim]")
    else:
        if result.backup:
            console.print(f"[dim]Backup: {result.backup}[/dim]")
        if result.queued:
            console.print(f"[dim]Review queue: {config.memory_review_path}[/dim]")


def _cmd_activity(config: IppokoConfig, _args: argparse.Namespace) -> int | None:
    from ippoko.activity import read_samples, summarize

    now, cfg = datetime.now(), config.activity
    samples = read_samples(config, now.date())
    console.print(f"Tracking is {'on' if cfg.enabled else 'off'}. Stored in {config.activity_dir}, kept {cfg.keep_days} days.", soft_wrap=True)
    console.print(summarize(samples, now, cfg.interval_minutes) or "Nothing recorded today.", markup=False, soft_wrap=True)
    for s in samples:
        parts = ["away" if s.away else "", s.app, s.title, s.seen, s.activity]
        console.print(f"{s.at:%H:%M}  {' | '.join(p for p in parts if p)}", markup=False, highlight=False, soft_wrap=True)


def _print_update_status(s: UpdateStatus) -> None:
    latest = f", latest {s.latest.version}" if s.latest else ""
    console.print(f"{s.phase.value}: current {s.current}{latest}" + (f". {s.message}" if s.message else ""), markup=False, soft_wrap=True)


def _cmd_update(config: IppokoConfig, args: argparse.Namespace) -> int | None:
    installed = app_home() / CURRENT
    updater = Updater(installed.resolve() if installed.exists() else CODE_ROOT, on_change=_print_update_status)
    if args.rollback:
        if moved := updater.rollback():
            console.print(f"Rolled back {moved[0]} → {moved[1]}. Restart Ippoko to run it.", markup=False)
            return 0
        console.print("No earlier version to roll back to.")
        return 1
    if args.notes:
        try:
            releases = updater.releases()
        except UpdateError as exc:
            console.print(str(exc), markup=False)
            return 1
        if not releases:
            console.print("No releases yet.")
        for r in releases:
            console.print(f"\n{r.version}  {r.date}" + ("  (installed)" if r.version == updater.status.current else ""), style="bold", markup=False)
            console.print(r.notes_md.strip(), markup=False, soft_wrap=True)
        return 0
    status = updater.check(download=args.download or args.install)
    if args.install and status.phase == Phase.READY and status.latest and (moved := updater.install(status.latest.version)):
        console.print(f"Updated {moved[0]} → {moved[1]}. Restart Ippoko to run it.", markup=False)
    return 1 if updater.status.phase in (Phase.FAILED, Phase.UNSUPPORTED) else 0


def _cmd_train_wake(config: IppokoConfig, args: argparse.Namespace) -> int | None:
    name = (args.name or config.assistant.name).strip() or "Dopa"
    if args.delete_data:
        freed = delete_training_data(config.models_dir)
        size = f"{freed / 1e9:.1f} GB" if freed >= 1e9 else f"{freed / 1e6:.0f} MB"
        console.print(f"[green]Freed {size} of cached wake word training data. Trained wake words keep working.[/green]" if freed
                      else "[yellow]No cached wake word training data.[/yellow]")
        return 0
    if args.delete:
        removed = delete_wake_model(config.models_dir, name)
        console.print(f"[green]Deleted the fast wake word for “Hey {name}”.[/green]" if removed else f"[yellow]No trained wake word for “Hey {name}”.[/yellow]")
        return 0
    spec = WAKE_TRAIN_TIERS[args.tier]
    status = wake_model_status(config.models_dir, name)
    cached = next(t["cached"] for t in status["tiers"] if t["id"] == spec.id)
    download = "already downloaded" if cached else f"{spec.download_mb:,} MB download"
    _panel(_kv(
        ("Wake word", f"Hey {name} / Okay {name}"),
        ("Why", "Wakes on-device without running Whisper, so Transcribe 2 and always-on mode get a fast wake word"),
        ("Tier", f"{spec.label}: {spec.summary}"),
        ("Negatives", download),
        ("Time", spec.est_minutes),
        ("Replaces", "your current trained model" if status["status"] == "custom" else "nothing (first trained model)"),
    ), "Train a Fast Wake Word", "cyan")
    if not args.yes and not Confirm.ask("Start training?", default=True):
        return 1
    with Progress(console=console) as bar:
        task = bar.add_task("Starting...", total=1.0)
        try:
            meta = train_wake_model(config.models_dir, name, args.tier,
                                    on_progress=lambda stage, detail, frac: bar.update(task, description=detail, completed=frac))
        except (TrainingCancelled, KeyboardInterrupt):
            console.print("[yellow]Training cancelled; nothing was written.[/yellow]")
            return 1
        except RuntimeError as exc:
            console.print(f"[red]{exc}[/red]")
            return 1
    console.print(f"[green]Trained “Hey {name}” ({meta.holdout_fp_per_hr:.2f} false wakes/hr on held-out audio, "
                  f"{meta.onnx_bytes // 1024} KB). A running Ippoko picks it up the next time it starts.[/green]")
    return 0


def _cmd_devices(config: IppokoConfig, _args: argparse.Namespace) -> int | None:
    selected = select_input_device(config.audio.input_device)[0]
    _table("macOS Input Devices (Microphones)", [("Idx", {"style": "cyan"}), "Name", "Rate", "Type"],
           [(str(d["index"]), f"{d['name']}{' ★ selected' if d['index'] == selected else ''}", f"{int(d['samplerate'])} Hz",
             "[dim]virtual (skipped)[/dim]" if d["virtual"] else "[green]physical[/green]") for d in list_devices("input")])
    _table("macOS Output Devices (Speakers)", [("Idx", {"style": "cyan"}), "Name", "Rate"],
           [(str(d["index"]), d["name"], f"{int(d['samplerate'])} Hz") for d in list_devices("output")])


def _cmd_status(config: IppokoConfig, _args: argparse.Namespace) -> int | None:
    memory, registry = MemoryStore(config), ThreadRegistry(config)
    state, hub, focus = memory.load_state(), registry.get_hub_thread(), registry.get_focus()
    spec, speed, _ = resolve_voice_settings(config)
    today, conv, t3 = datetime.now().date().isoformat(), config.conversation, config.t3
    local_label = current_local_model(config).label
    hub_line = (
        local_label
        if config.uses_local_hub
        else (f"{hub.thread_id} ({hub.turn_count}/{config.routing.hub_max_turns} turns)" if hub else "(starts fresh on next chat)")
    )
    _panel(_kv(
        ("Assistant", f"{config.assistant.name} (personality={config.assistant.personality})"),
        ("Listening Mode", f"{conv.mode} (session timeout={conv.default_session_timeout_sec}s, barge_in={conv.barge_in})"),
        ("Local Model", local_label if config.local_llm.enabled else "(disabled)"),
        ("Voice Hub Backend", f"{config.routing.hub_backend} ({hub_line})"),
        ("Voice", f"{config.tts.voice_preset} ({spec}, {speed:.2f}x, engine={config.tts.engine})"),
        ("T3 Build Target", f"{t3.provider} / {t3.model} (build={t3.build_thought_level}, cloud chat={t3.chat_thought_level})"),
        ("Current Focus", f"{focus.title} [{focus.thought_level}]" if focus else ("Voice Hub (LOCAL)" if config.uses_local_hub else "Voice Hub (LOW)")),
        ("Active Background Builds", len(registry.list_active_workers())),
        (f"Awake Today ({today})", f"{'YES' if state.awake_confirmed_date == today else 'NO'} "
                                   f"(pesters today: {state.wake_pester_count if state.wake_pester_date == today else 0})"),
        ("Goals / Context / Threads", config.data_dir),
    ), f"{config.assistant.name} Status", "blue")


def _cmd_awake(config: IppokoConfig, args: argparse.Namespace) -> int | None:
    memory = MemoryStore(config)
    if args.reset:
        memory.reset_wake_today()
        console.print("[yellow]Reset today's wake confirmation. Morning pestering re-armed.[/yellow]")
    else:
        memory.confirm_awake()
        pester = config.morning_pester
        start = fmt_clock(time(pester.start_hour, pester.start_minute))
        console.print(f"[green]Confirmed awake for today! Morning pestering paused until tomorrow {start}.[/green]")


def _scheduler(config: IppokoConfig, title: str, style: str, silent: bool, *, after: Callable[[], None] | None = None) -> ProactiveScheduler:
    brain = LocalBrain(config)
    memory, registry, t3 = _t3(config, local_brain=brain)
    tts = SpeechSynthesizer(config)

    def speak(text: str, _listen: bool, _chime: str | None) -> None:
        _panel(text, f"{config.assistant.name} {title}", style)
        try:
            if not silent:
                tts.speak(text)
        finally:
            if after:
                after()

    return ProactiveScheduler(config, memory, t3, registry=registry, on_speak_proactive=speak, is_busy=lambda: False, local_brain=brain)


def _cmd_pester_now(config: IppokoConfig, args: argparse.Namespace) -> int | None:
    memory = MemoryStore(config)
    _scheduler(config, "Morning Pester", "yellow", args.silent, after=lambda: restore_wake_volume(memory)).trigger_wake_pester(
        attempt=args.attempt, manual=True
    )


def _cmd_nudge(config: IppokoConfig, args: argparse.Namespace) -> int | None:
    from ippoko.nudges import reset_nudges_if_new_day, should_nudge, tone_level

    now, state, nc = datetime.now(), MemoryStore(config).load_state(), config.nudges
    reset_nudges_if_new_day(state, now)
    decision = should_nudge(config, state, now)
    _panel(_kv(
        ("Enabled", f"{nc.enabled and config.checkin.enabled}  every {nc.interval_minutes} min, "
                    f"{nc.work_start}-{nc.work_end} ({nc.days}), quiet {nc.quiet_hours or 'none'}"),
        ("Now", f"{'FIRE' if decision.fire else 'wait'} — {decision.reason}"),
        ("Today", f"{state.nudge_count} nudges, {state.nudge_no_progress_streak} without progress "
                  f"(tone {tone_level(config, state.nudge_no_progress_streak)}), {state.nudge_unanswered_streak} unanswered, "
                  f"snoozed until {state.nudge_snoozed_until or '-'}"),
        ("Last", f"{state.last_nudge_at or '-'}  {state.last_nudge_text}"),
    ), f"{config.assistant.name} Accountability Nudges", "magenta")
    if args.now:
        if args.local:
            config.nudges.use_llm = False
        _scheduler(config, "Check-In", "magenta", args.silent).trigger_nudge(now=now)


def _cmd_reset_thread(config: IppokoConfig, _args: argparse.Namespace) -> int | None:
    _t3(config)[2].reset_thread()
    console.print("[green]Cleared active Voice Hub thread. Next chat starts a fresh LOW thread.[/green]")


def _launchctl(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["launchctl", *args], check=False, capture_output=True, text=True)


def _cmd_service(config: IppokoConfig, args: argparse.Namespace) -> int | None:
    domain, plist_path = f"gui/{os.getuid()}", str(LAUNCHAGENT_PATH)
    if args.action == "uninstall":
        _launchctl("bootout", domain, plist_path)
        LAUNCHAGENT_PATH.unlink(missing_ok=True)
        console.print(f"[green]Uninstalled LaunchAgent {LAUNCHAGENT_LABEL}.[/green]")
        return
    if args.action == "status":
        res = _launchctl("print", f"{domain}/{LAUNCHAGENT_LABEL}")
        if res.returncode != 0:
            console.print(f"[yellow]LaunchAgent {LAUNCHAGENT_LABEL} is not loaded.[/yellow]")
            return
        console.print(f"[green]LaunchAgent {LAUNCHAGENT_LABEL} is loaded.[/green]")
        for line in res.stdout.splitlines()[:12]:
            console.print(f"  {line}")
        return

    ensure_config_file(config)
    mode_cmd = "native" if args.native else ("menubar" if args.menubar else "run")
    app_exe = Path("native") / "Ippoko.app" / "Contents" / "MacOS" / "IppokoApp"
    if args.native and not args.dev:
        updater = Updater()
        console.print(f"[yellow]Installing Ippoko into {updater.home.path} (the first time builds it)...[/yellow]")
        try:
            tag = updater.bootstrap(CODE_ROOT, config.root_dir)
        except UpdateError as exc:
            console.print(f"[red]Install failed: {exc}[/red]\n{exc.detail}", highlight=False)
            return 1
        console.print(f"Running {tag}; it updates itself from GitHub Releases.", markup=False)
        program = [str(updater.home.path / CURRENT / app_exe)]
    elif args.native:
        if not (CODE_ROOT / app_exe).exists():
            console.print("[yellow]Building native/Ippoko.app first...[/yellow]")
            res = subprocess.run(["zsh", str(CODE_ROOT / "native" / "build_app.sh")], check=False)
            if res.returncode != 0 or not (CODE_ROOT / app_exe).exists():
                console.print("[red]Native build failed; see output above.[/red]")
                return 1
        program = [str(CODE_ROOT / app_exe)]
    else:
        uv_bin = Path.home() / ".local" / "bin" / "uv"
        program = [str(uv_bin) if uv_bin.exists() else "uv", "run", "--directory", str(CODE_ROOT), "ippoko", mode_cmd]
    LAUNCHAGENT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LAUNCHAGENT_PATH.open("wb") as f:
        plistlib.dump({
            "Label": LAUNCHAGENT_LABEL,
            "ProgramArguments": program,
            "WorkingDirectory": str(config.root_dir),
            "RunAtLoad": True,
            "KeepAlive": {"SuccessfulExit": False},
            "StandardOutPath": str(config.logs_dir / "launchd.stdout.log"),
            "StandardErrorPath": str(config.logs_dir / "launchd.stderr.log"),
            "EnvironmentVariables": {
                "PATH": os.environ.get("PATH", "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"),
                "HOME": str(Path.home()), "OMP_NUM_THREADS": "1", "IPPOKO_HOME": str(config.root_dir),
                **({APP_HOME_ENV: os.environ[APP_HOME_ENV]} if os.environ.get(APP_HOME_ENV) else {}),
            },
        }, f)
    _launchctl("bootout", domain, plist_path)
    res = _launchctl("bootstrap", domain, plist_path)
    if res.returncode != 0:
        console.print(f"[yellow]Wrote {LAUNCHAGENT_PATH}, launchctl returned: {res.stderr.strip()}[/yellow]")
    else:
        console.print(f"[green]Installed & started macOS LaunchAgent ({mode_cmd} mode): {LAUNCHAGENT_PATH}[/green]")


def _a(*flags: str, **kw: Any) -> tuple[tuple[str, ...], dict[str, Any]]:
    return flags, kw


_FLAG = {"action": "store_true"}
COMMANDS: list[tuple[str, Callable[[IppokoConfig, argparse.Namespace], int | None], str, list]] = [
    ("setup", _cmd_setup, "First-run setup: create config.toml, download base + chat models, build native app", [
        _a("--model", default=None, help="Conversational MLX model ID or alias (e.g. '4b', '8b', 'mistral')"),
        _a("-y", "--yes", **_FLAG, help="Accept defaults without interactive prompts"),
        _a("--no-download", **_FLAG, help="Configure config.toml without downloading model weights"),
        _a("--build-native", **_FLAG, help="Build native/Ippoko.app"),
        _a("--no-build-native", **_FLAG, help="Skip building native/Ippoko.app")]),
    ("run", _cmd_run, "Run the always-on voice daemon in the terminal", [
        _a("--bridge", **_FLAG, help="Run as the brain of native Ippoko.app (Swift owns mic/speaker + AEC)"),
        _a("--audio-sock", default=None), _a("--ctrl-sock", default=None)]),
    ("menubar", _cmd_menubar, "Run as a native macOS Menu Bar app", []),
    ("rename", _cmd_rename, "Rename your assistant (and optionally set personality/voice)", [
        _a("name", nargs="+", help="New assistant name (e.g. Yuki, Nova)"),
        _a("--personality", choices=list(PERSONALITY_PROMPTS), default=None), _a("--voice", choices=list(VOICE_PRESETS), default=None)]),
    ("mode", _cmd_mode, "Set listening mode (always_on, session, wake_word)", [_a("mode", choices=list(MODES))]),
    ("voices", _cmd_voices, "List built-in voice presets (including cute anime blends)", []),
    ("voice", _cmd_voice, "Switch voice preset or custom Kokoro voice/blend", [
        _a("voice", help="Preset name (e.g. anime, ippoko) or blend (e.g. af_sky:0.7+jf_nezumi:0.3)"),
        _a("--preview", **_FLAG, help="Speak a preview line right now")]),
    ("music", _cmd_music, "Show currently detected Now Playing music on macOS", []),
    ("gate", _cmd_gate, "Dry-run the local Qwen3-VL turn-gate on a transcript", [
        _a("transcript", nargs="+", help="Sample spoken transcript"), _a("--in-session", **_FLAG, help="Simulate active conversation session"),
        _a("--listen-mode", default="conversation"), _a("--last-line", default=""), _a("--speech-sec", type=float, default=3.0),
        _a("--pause-sec", type=float, default=1.6),
        _a("--music", default="", help="Simulate playing track, e.g. 'Red Hot Chili Peppers - Under the Bridge'")]),
    ("ask", _cmd_ask, "Send a text message through the smart router", [
        _a("message", nargs="+", help="Message to send"), _a("--tier", choices=["auto", "low", "high"], default="auto"),
        _a("--project", default=None), _a("--new-thread", **_FLAG), _a("--wait", **_FLAG), _a("--silent", **_FLAG)]),
    ("route", _cmd_route, "Dry-run the local router on a phrase (0 tokens)", [_a("message", nargs="+")]),
    ("threads", _cmd_threads, "List all tracked T3 Code threads", [_a("--refresh", **_FLAG)]),
    ("focus", _cmd_focus, "Switch active voice focus to 'hub' or a tracked thread", [_a("target", nargs="+")]),
    ("stats", _cmd_stats, "Show local / low / high token routing efficiency", []),
    ("say", _cmd_say, "Test local TTS voice", [_a("text", nargs="+")]),
    ("model", _cmd_model, "List AI models or switch (e.g. `ippoko model sonnet`)", [_a("name", nargs="*")]),
    ("train-wake", _cmd_train_wake, "Train a fast on-device wake word for your assistant's name", [
        _a("--tier", choices=list(WAKE_TRAIN_TIERS), default="basic", help="basic: ~185 MB background audio; full: ~17.5 GB, fewest false wakes"),
        _a("--name", default=None, help="Assistant name to train (default: the configured name)"),
        _a("--delete", **_FLAG, help="Delete the trained wake word for that name"),
        _a("--delete-data", **_FLAG, help="Delete cached wake-word training data to free disk space"),
        _a("-y", "--yes", **_FLAG, help="Skip the confirmation prompt")]),
    ("devices", _cmd_devices, "List macOS microphones and speakers", []),
    ("status", _cmd_status, "Show assistant status, mode, voice, and active threads", []),
    ("awake", _cmd_awake, "Confirm you are awake today (stops morning pestering)", [_a("--reset", **_FLAG)]),
    ("pester-now", _cmd_pester_now, "Test a morning wake-up pester right now", [_a("--attempt", type=int, default=1), _a("--silent", **_FLAG)]),
    ("nudge", _cmd_nudge, "Show accountability-nudge status, or fire one now (--now)", [
        _a("--now", **_FLAG, help="Fire a check-in right now (counts toward today)"),
        _a("--local", **_FLAG, help="Use a 0-token local line instead of the hub"), _a("--silent", **_FLAG)]),
    ("reset-thread", _cmd_reset_thread, "Reset the active Voice Hub thread", []),
    ("pronounce", _cmd_pronounce, "List, add, remove or test TTS pronunciation fixes", [
        _a("action", nargs="?", choices=["list", "add", "remove", "test"], default="list"),
        _a("words", nargs="*", help='add: WORD "how to say it" | remove: WORD | test: TEXT'),
        _a("--speak", **_FLAG, help="test: also speak the text")]),
    ("memory-tidy", _cmd_memory_tidy, "Tidy data/memory.md now (on-device; backups in data/memory_backups/)", [
        _a("--dry-run", **_FLAG, help="Show what would change without writing"),
        _a("--no-llm", **_FLAG, help="Only placeholders and exact duplicates (no local model)")]),
    ("activity", _cmd_activity, "Show today's activity timeline: the summary and every stored line", []),
    ("update", _cmd_update, "Check GitHub Releases for a new Ippoko and print where this install stands", [
        _a("--download", **_FLAG, help="Also download and build the new version beside the running one"),
        _a("--install", **_FLAG, help="Download if needed, then switch to the new version"),
        _a("--rollback", **_FLAG, help="Switch back to the version installed before the last update"),
        _a("--notes", **_FLAG, help="Print the release notes of recent versions")]),
    ("service", _cmd_service, "Manage macOS LaunchAgent for auto-start on login", [
        _a("action", choices=["install", "uninstall", "status"]), _a("--menubar", **_FLAG, help="Legacy Python rumps menu bar"),
        _a("--native", **_FLAG, help="Native Swift Ippoko.app (hardware AEC, SwiftUI, hotkeys), installed so it updates itself"),
        _a("--dev", **_FLAG, help="With --native: run this checkout's own native/Ippoko.app (update it with git)")]),
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ippoko", description="Always-on macOS natural voice assistant powered by local Qwen3-VL + T3 Code.")
    parser.add_argument("--config", help="Path to config.toml", default=None)
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose debug logging")
    sub = parser.add_subparsers(dest="command")
    for name, handler, help_text, arguments in COMMANDS:
        p = sub.add_parser(name, help=help_text)
        p.set_defaults(handler=handler)
        for flags, kw in arguments:
            p.add_argument(*flags, **kw)
    return parser


def main(argv: list[str] | None = None) -> int:
    ensure_macos()
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    _setup_logging(args.verbose, config)
    return getattr(args, "handler", _cmd_run)(config, args) or 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta
from datetime import time as dt_time
from functools import partial
from typing import Any, Callable

from ippoko import screens
from ippoko.activity import ActivityTracker, timeline_for_local_hub
from ippoko.audio import (
    get_macos_idle_seconds,
    get_macos_volume,
    is_macos_output_muted,
    send_macos_notification,
    set_macos_volume,
    unmute_macos_output,
)
from ippoko.config import IppokoConfig, fmt_clock, parse_iso, stamp
from ippoko.memory import IppokoState, MemoryStore
from ippoko.memory_tidy import tidy_memory
from ippoko.nudges import (
    REPLY_WINDOW_MIN,
    NudgeContext,
    NudgeReply,
    big_picture,
    block_label,
    block_start,
    build_nudge_prompt,
    classify_nudge_reply,
    compose_local_nudge,
    current_and_next_block,
    done_count,
    extend_until,
    held_by_user,
    reset_nudges_if_new_day,
    should_nudge,
    today_blocks,
    tone_level,
    unchecked_priorities,
)
from ippoko.registry import ThreadRegistry
from ippoko.screens import frontmost_app, screen_is_locked
from ippoko.t3_client import T3CodeClient
from ippoko.wake_schedule import wake_active, wake_pending, wake_window

log = logging.getLogger("ippoko.scheduler")

IDLE_AWAY_SEC = 900
TIDY_RETRY = timedelta(minutes=15)


def _checkin_activity(screen_verdict: str, front_class: str) -> str:
    verdict = (screen_verdict or "").strip().lower()
    if verdict in screens.ACTIVITY_VALUES and verdict != "unclear":
        return verdict
    return "work" if front_class == "work" else "unclear"


def _in_time_window(now: datetime, start_h: int, start_m: int, end_h: int, end_m: int) -> bool:
    t, start, end = now.time(), dt_time(start_h, start_m), dt_time(end_h, end_m)
    return start <= t <= end if start <= end else (t >= start or t <= end)


def _first_goal_line(goals_md: str) -> str:
    return next(iter(unchecked_priorities(goals_md, limit=1)), "")


_WAKE_LINES = (
    "Good morning! It's {t}.{anchor}{overnight} Come on, sit up, put your feet on the floor, and tell me you're up.",
    "Hey, round two—it's {t} and I haven't heard from you.{anchor} Don't negotiate with the blanket. Stand up, grab water, and say I'm up.",
    "Nope, still not letting you off the hook. It's {t}.{anchor} You literally told me to fight back when you're stalling. Feet on the floor—talk to me.",
    "Attempt number {n}, and it's {t}. I am infinitely more stubborn than your bed.{anchor} Say I'm up, or tell me to snooze ten minutes if you really need it.",
)


def compose_local_wake_pester(memory: MemoryStore, registry: ThreadRegistry | None, *, attempt: int, now: datetime) -> str:
    block = next(
        (lbl for b in today_blocks(memory.read_schedule(), now, ("pending", "todo", "")) if (lbl := block_label(b))), ""
    )
    goal = _first_goal_line(memory.read_goals())
    anchor = f" You've got {block} on deck." if block else f" Top priority today is {goal}." if goal else ""
    overnight = ""
    if registry is not None and attempt == 1:
        since = (now - timedelta(days=1)).date().isoformat()
        done = [t for t in registry.list_threads(include_hub=False, limit=3) if t.status == "completed" and t.created_date >= since]
        overnight = f" Also, your background build {done[0].title} finished." if done else ""
    line = _WAKE_LINES[attempt - 1] if 1 <= attempt <= 3 else _WAKE_LINES[3]
    return line.format(t=fmt_clock(now, meridiem=False), anchor=anchor, overnight=overnight, n=attempt)


def should_pester_morning(config: IppokoConfig, memory: MemoryStore, now: datetime) -> tuple[bool, int]:
    state = memory.load_state()
    if not wake_active(config, state, now.date()):
        return False, 0
    window = wake_window(config, state, now.date())
    if not _in_time_window(now, window.start.hour, window.start.minute, window.end.hour, window.end.minute):
        return False, 0
    today = now.date().isoformat()
    snoozed_until = parse_iso(state.snoozed_until)
    if state.awake_confirmed_date == today or (snoozed_until and now < snoozed_until):
        return False, 0
    count, last_pester = state.pesters_on(today)
    if count == 0 or last_pester is None:
        return True, 1
    if now - last_pester >= timedelta(minutes=max(1, config.morning_pester.interval_minutes)):
        return True, count + 1
    return False, count


def find_due_schedule_block(memory: MemoryStore, now: datetime) -> tuple[str, dict] | None:
    sched = memory.read_schedule()
    today = now.date().isoformat()
    if str(sched.get("date") or "").strip() not in ("", today):
        return None
    notified = set(memory.load_state().notified_schedule_keys)
    for idx, block in enumerate(sched.get("blocks") or []):
        if not isinstance(block, dict) or str(block.get("status") or "pending").lower() not in ("pending", "todo", "upcoming"):
            continue
        start = block_start(block, now)
        if start is not None and 0.0 <= (now - start).total_seconds() / 60.0 <= 10.0:
            key = f"{today}:{str(block.get('time')).strip()}:{block.get('title', idx)}"
            if key not in notified:
                return key, block
    return None


def user_replied_since_last_pester(state: Any, mp: Any, now: datetime) -> bool:
    last_user = parse_iso(state.last_user_interaction_at)
    if last_user is None:
        return False
    last_pester = parse_iso(state.last_wake_pester_at) if state.wake_pester_date == now.date().isoformat() else None
    if last_pester is not None and last_user >= last_pester:
        return True
    return timedelta(0) <= now - last_user <= timedelta(minutes=max(1, mp.interval_minutes))


def wake_volume_level(mp: Any, step: int) -> int:
    step = min(max(step, 0), 4) if mp.escalate_volume else 0
    return int(mp.min_volume + (mp.max_volume - mp.min_volume) * (step / 4.0))


def next_wake_volume_step(state: Any, mp: Any, now: datetime) -> int | None:
    if user_replied_since_last_pester(state, mp, now):
        return None
    prev = state.wake_volume_step if state.wake_pester_date == now.date().isoformat() else -1
    return min(max(prev, -1) + 1, 4)


def ensure_wake_audible(mp: Any, step: int | None) -> tuple[int | None, int | None]:
    if step is None:
        return None, None
    if is_macos_output_muted() is not False:
        unmute_macos_output()
    target_vol = wake_volume_level(mp, step)
    cur_vol = get_macos_volume()
    if cur_vol is None or cur_vol < target_vol:
        set_macos_volume(target_vol)
        return cur_vol, target_vol
    return None, None


def restore_wake_volume(memory: MemoryStore) -> bool:
    with memory.edit_state() as state:
        saved, set_to = state.wake_saved_volume, state.wake_set_volume
        state.wake_saved_volume = state.wake_set_volume = None
    if saved is None:
        return False
    cur = get_macos_volume()
    if set_to is not None and cur is not None and abs(cur - set_to) > 2:
        log.info("Wake alarm volume: user changed it to %d, leaving it (was %d before the alarm).", cur, saved)
        return False
    set_macos_volume(saved)
    log.info("Wake alarm volume: restored the user's volume %d (alarm had set %s).", saved, set_to)
    return True


STANDBY_MODE_NOTE = (
    "[The mic is in standby (wake-word mode): right after you speak, the user can reply briefly without saying "
    "the assistant's name; after that short window it only hears them when they say the name. The mode only "
    "changes when the user asks, so don't promise to keep listening. Use listen_mode conversation; "
    "use standby if they ask you to go quiet, are talking to someone else, or if the transcript looks like ambient "
    "noise / gibberish so the mic closes immediately.]"
)


@dataclass
class NudgeReplyOutcome:
    reply: NudgeReply
    context_note: str
    local_reply: str = ""
    snoozed_until: datetime | None = None


def should_tidy_memory(config: IppokoConfig, state: IppokoState, now: datetime) -> bool:
    cfg = config.memory_tidy
    today = now.date()
    if not cfg.enabled or state.memory_tidy_date == today.isoformat() or now.hour < cfg.after_hour:
        return False
    last = parse_iso(state.last_user_interaction_at)
    if last is not None and now - last < timedelta(minutes=max(0, cfg.idle_minutes)):
        return False
    if wake_pending(config, state, now):
        win = wake_window(config, state, today)
        if datetime.combine(today, win.start) - timedelta(minutes=30) <= now < datetime.combine(today, win.end):
            return False
    return True


class ProactiveScheduler:
    def __init__(
        self, config: IppokoConfig, memory: MemoryStore, t3: T3CodeClient, *, registry: ThreadRegistry | None = None,
        on_speak_proactive: Callable[[str, bool, str | None], None], is_busy: Callable[[], bool],
        is_engaged: Callable[[], bool] | None = None, local_brain: Any | None = None,
        is_in_pomodoro: Callable[[], bool] | None = None,
    ) -> None:
        self.config, self.memory, self.t3 = config, memory, t3
        self.registry = registry or t3.registry
        self._on_speak_proactive = on_speak_proactive
        self._is_busy = is_busy
        self._is_engaged = is_engaged or (lambda: False)
        self._is_in_pomodoro = is_in_pomodoro or (lambda: False)
        self._local_brain = local_brain
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._tidy_thread: threading.Thread | None = None
        self._tidy_retry_at = datetime.min
        self._held_for_lock = False
        self._skip_reason = ""
        self._activity = ActivityTracker(config, local_brain, self._explain_capture_prompt)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="ippoko-scheduler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        screens.stop_prompt_watchers()
        if self._thread:
            self._thread.join(timeout=3.0)

    def _explain_capture_prompt(self) -> None:
        self._on_speak_proactive(screens.CAPTURE_PROMPT_EXPLANATION, False, None)

    def _loop(self) -> None:
        if self._stop.wait(5.0):
            return
        while not self._stop.is_set():
            try:
                self.tick()
            except Exception as exc:
                log.exception("Scheduler tick error: %s", exc)
            if self._stop.wait(25.0):
                break

    @property
    def _standby(self) -> bool:
        return self.config.conversation.mode == "wake_word"

    @property
    def nudges_active(self) -> bool:
        return bool(self.config.nudges.enabled and self.config.checkin.enabled)

    def tick(self, now: datetime | None = None) -> None:
        now = now or datetime.now()
        self._activity.record(
            now, is_locked=screen_is_locked, is_idle=lambda: (get_macos_idle_seconds() or 0) > IDLE_AWAY_SEC,
        )
        if self._is_busy():
            return
        do_pester, attempt = should_pester_morning(self.config, self.memory, now)
        if do_pester:
            self.trigger_wake_pester(attempt=attempt, now=now)
            return
        self._maybe_tidy_memory(now)
        ci = self.config.checkin
        due = find_due_schedule_block(self.memory, now) if ci.enabled and ci.schedule_reminders else None
        if due is not None:
            key, block = due
            if self._block_reminder_held(now):
                return
            self._mark_block_notified(key)
            if self.nudges_active and self.config.nudges.block_nudges:
                self.trigger_nudge(now=now, block=block)
            else:
                self._trigger_schedule_reminder(block, now)
        elif self.nudges_active:
            self._maybe_nudge(now)
        elif ci.enabled and ci.idle_checkin_minutes > 0 and _in_time_window(now, ci.active_start_hour, 0, ci.active_end_hour, 0):
            self._maybe_trigger_idle_checkin(now)

    def _ask_hub(self, prompt: str):  # noqa: ANN202
        return self.t3.send_proactive_prompt(f"{prompt}\n{STANDBY_MODE_NOTE}" if self._standby else prompt)

    def _speak_line(
        self, title: str, use_llm: bool, prompt: str, local: Callable[[], str], now: datetime, *, usage: str = "local",
        skip_on_error: bool = False, listen: bool = True, chime: str | None = "chime",
    ) -> None:
        if use_llm:
            try:
                spoken = self._ask_hub(prompt).reply
            except Exception as exc:
                log.warning("Voice Hub unavailable for a proactive line (%s); %s.", exc, "skipping it" if skip_on_error else "using a local one")
                if skip_on_error:
                    return
                spoken = local()
        else:
            self.registry.record_usage(usage, now=now)
            spoken = local()
        if chime == "wake_alarm" and self.memory.is_awake_confirmed(now):
            restore_wake_volume(self.memory)
            return
        self._deliver(title, spoken, listen, chime)

    def _deliver(self, title: str, spoken: str, listen: bool = True, chime: str | None = "chime") -> None:
        send_macos_notification(title, spoken)
        self._on_speak_proactive(spoken, listen, chime)

    def trigger_wake_pester(self, *, attempt: int | None = None, now: datetime | None = None, manual: bool = False) -> None:
        now = now or datetime.now()
        today = now.date().isoformat()
        state = self.memory.load_state()
        mp = self.config.morning_pester
        if attempt is None:
            attempt = state.pesters_on(today)[0] + 1
        step = next_wake_volume_step(state, mp, now)
        original_vol, set_vol = ensure_wake_audible(mp, step)
        with self.memory.edit_state() as state:
            state.wake_pester_date, state.wake_pester_count, state.last_wake_pester_at = today, attempt, stamp(now)
            state.wake_volume_step = -1 if step is None else step
            if set_vol is not None:
                if state.wake_saved_volume is None and original_vol is not None:
                    state.wake_saved_volume = original_vol
                state.wake_set_volume = set_vol
        raised = f"{original_vol} -> {set_vol}" if set_vol is not None else "already loud enough"
        vol = "user is answering, volume left alone" if step is None else f"step {step}, volume {raised}"
        log.info("Wake-up pester #%d: %s", attempt, vol)
        prompt = ""
        if mp.use_llm:
            idle_sec = get_macos_idle_seconds()
            idle_desc = f"Mac keyboard/mouse has been idle for {int(idle_sec // 60)} minutes." if idle_sec is not None else "Mac idle time unknown."
            prompt = (
                f"It is {now.strftime('%I:%M %p')} on {now.strftime('%A, %B %d')}, and the user still has NOT confirmed awake today. "
                f"Wake-up pester attempt #{attempt}. {idle_desc} "
                f"Give a short, punchy 2-sentence spoken wake-up nudge as their blunt, warm ADHD friend referencing one priority if present."
            )
        local = partial(compose_local_wake_pester, self.memory, self.registry, attempt=attempt, now=now)
        self._speak_line("Ippoko — Wake Up!", mp.use_llm, prompt, local, now, usage="local_pester",
                         listen=mp.listen_after_pester, chime="wake_alarm_test" if manual else "wake_alarm")

    def _maybe_tidy_memory(self, now: datetime) -> None:
        if self._tidy_thread is not None and self._tidy_thread.is_alive():
            return
        if now < self._tidy_retry_at or self._is_engaged() or not should_tidy_memory(self.config, self.memory.load_state(), now):
            return
        self._tidy_thread = threading.Thread(target=self._tidy_for_today, args=(now,), name="ippoko-memory-tidy", daemon=True)
        self._tidy_thread.start()

    def _tidy_for_today(self, now: datetime) -> None:
        result = self.run_memory_tidy()
        if result is None or result.retry:
            self._tidy_retry_at = now + TIDY_RETRY
            return
        with self.memory.edit_state() as state:
            state.memory_tidy_date = now.date().isoformat()

    def run_memory_tidy(self, *, dry_run: bool = False):  # noqa: ANN201
        brain = self._local_brain if self.config.memory_tidy.use_local_llm else None
        judge = brain.judge_memory_pair if brain is not None and self.config.local_llm.enabled else None
        try:
            result = tidy_memory(self.config, judge_fn=judge, dry_run=dry_run)
        except Exception as exc:
            log.warning("Memory tidy failed: %s", exc)
            return None
        log.info("Memory tidy: %s", result.summary())
        return result


    def _skipped(self, reason: str) -> None:
        """Log why check-ins are not firing, once per reason: the scheduler asks every 25 s."""
        if reason != self._skip_reason:
            log.info("Check-ins: %s", reason)
        self._skip_reason = reason

    def _maybe_nudge(self, now: datetime) -> None:
        if self._is_engaged():
            self._skipped("held while you're in a conversation")
            return
        state = self.memory.load_state()
        if reset_nudges_if_new_day(state, now):
            self.memory.save_state(state)
        decision = should_nudge(self.config, state, now)
        if not decision.fire:
            self._skipped(decision.reason)
        elif not self._nudges_held(now):
            self.trigger_nudge(now=now)

    def _block_reminder_held(self, now: datetime) -> bool:
        if self._is_engaged():
            self._skipped("held while you're in a conversation")
            return True
        held = held_by_user(self.config, self.memory.load_state(), now)
        if held is not None:
            self._skipped(held.reason)
            return True
        return self._nudges_held(now)

    def _nudges_held(self, now: datetime) -> bool:
        if self._is_in_pomodoro():
            self._skipped("held while you're in a pomodoro sprint")
            return True
        until = parse_iso(self.memory.load_state().standby_quiet_until)
        if until is not None and now < until:
            self._skipped(f"held, standby quiet until {until.strftime('%H:%M')}")
            return True
        locked = bool(self.config.nudges.skip_when_screen_locked and screen_is_locked())
        if locked and not self._held_for_lock:
            log.info("Check-in due but the screen is locked; holding it until you're back.")
        self._held_for_lock = locked
        return locked

    def quiet_for_standby(self, *, now: datetime | None = None, minutes: int | None = None) -> datetime | None:
        minutes = self.config.nudges.standby_quiet_minutes if minutes is None else minutes
        if not minutes or minutes <= 0:
            return None
        until = (now or datetime.now()) + timedelta(minutes=minutes)
        with self.memory.edit_state() as state:
            extend_until(state, "standby_quiet_until", until)
            state.nudge_awaiting_reply = False
            state.nudge_unanswered_streak = 0
        return until

    def clear_standby_quiet(self) -> None:
        if self.memory.load_state().standby_quiet_until is not None:
            with self.memory.edit_state() as state:
                state.standby_quiet_until = None

    def trigger_nudge(self, *, now: datetime | None = None, block: dict | None = None) -> str:
        now = now or datetime.now()
        self._skip_reason = ""
        cfg = self.config.nudges
        goals = self.memory.read_goals()
        sched = self.memory.read_schedule()
        with self.memory.edit_state() as state:
            reset_nudges_if_new_day(state, now)
            done = done_count(goals, sched, now)
            if state.progress_done_count is not None and done > state.progress_done_count:
                state.nudge_no_progress_streak = 0
                state.last_progress_at = stamp(now)
            state.progress_done_count = done
            if state.nudge_awaiting_reply:
                state.nudge_unanswered_streak += 1
            state.nudge_count += 1
            (current, nxt), (north_star, why) = current_and_next_block(sched, now), big_picture(goals)
            ctx = NudgeContext(
                now=now, count=state.nudge_count, no_progress_streak=state.nudge_no_progress_streak,
                unanswered_streak=state.nudge_unanswered_streak, tone=tone_level(self.config, state.nudge_no_progress_streak),
                priorities=unchecked_priorities(goals), current_block=current, next_block=nxt, block=block, north_star=north_star, why=why,
            )
            state.last_nudge_at = stamp(now)
            state.nudge_awaiting_reply = True

        use_llm = cfg.use_llm and ctx.unanswered_streak < max(0, cfg.local_after_unanswered)
        if cfg.include_frontmost_app:
            ctx.front_app = frontmost_app()
        front = screens.classify_front_app(ctx.front_app)
        brain = self._local_brain if cfg.screen_reader == "local" and self.config.local_llm.enabled else None
        if cfg.capture_screens and (use_llm or brain is not None):
            ctx.screens = screens.capture_screens(self.config.screens_dir, now, max_px=cfg.screenshot_max_px, on_prompt=self._explain_capture_prompt)
            if brain is not None:
                for shot in ctx.screens:
                    shot.seen, shot.activity = brain.read_screen(shot.path)
        verdict = screens.overall_activity(ctx.screens)
        spoken = ""
        if use_llm:
            ctx.timeline = timeline_for_local_hub(self.config, now)
            try:
                reply = self._ask_hub(build_nudge_prompt(ctx))
                spoken = (reply.reply or "").strip()
                verdict = verdict or str(getattr(reply, "screen_activity", "") or "")
            except Exception as exc:
                log.warning("Voice Hub unavailable for nudge (%s); using a local line.", exc)
        if not spoken:
            if front in ("work", "music") or verdict == "work":
                ctx.tone = 0
            spoken = compose_local_nudge(ctx)
            self.registry.record_usage("local", now=now)
        activity = _checkin_activity(verdict, front)
        with self.memory.edit_state() as state:
            state.last_nudge_text = spoken[:400]
            state.last_checkin_activity = activity
            if activity == "work":
                state.nudge_no_progress_streak = 0
                state.last_work_seen_at = stamp(now)
            elif activity == "non_work":
                state.nudge_no_progress_streak += 1
        log.info(
            "Nudge #%d (%s, tone %d, off-task streak %d, unanswered %d, %s, %d screen(s), activity %s): %s",
            ctx.count, "block" if block else "periodic", ctx.tone, ctx.no_progress_streak, ctx.unanswered_streak,
            "llm" if use_llm else "local", len(ctx.screens), activity,
            "(about their day, not logged)" if ctx.timeline else spoken,
        )
        name = self.config.assistant.name
        self._deliver(f"{name} — {block.get('title', 'Time to start')}" if block else f"{name} Check-In", spoken)
        return spoken

    def handle_user_reply(self, text: str, *, now: datetime | None = None, goodbye: bool = False) -> NudgeReplyOutcome | None:
        now = now or datetime.now()
        state = self.memory.load_state()
        if not state.nudge_awaiting_reply:
            return None
        last = parse_iso(state.last_nudge_at)
        in_window = last is not None and now - last <= timedelta(minutes=REPLY_WINDOW_MIN)
        cfg = self.config.nudges
        # Ask the model before taking the state lock: an answer can take a while.
        reply = classify_nudge_reply(text, default_snooze=cfg.not_now_snooze_minutes, brain=self._local_brain) if in_window else None
        with self.memory.edit_state() as state:
            state.nudge_awaiting_reply = False
            state.nudge_unanswered_streak = 0
            if reply is None:
                return None
            if reply.progress:
                state.nudge_no_progress_streak = 0
                state.last_progress_at = stamp(now)
            minutes = cfg.not_now_snooze_minutes if reply.not_now_minutes is None and goodbye else reply.not_now_minutes
            until = now + timedelta(minutes=minutes) if minutes else None
            if until is not None:
                state.nudge_snoozed_until = stamp(until)
            nudge_text, count = state.last_nudge_text, state.nudge_count

        notes = [
            "They report progress: celebrate it in a few words." if reply.progress else
            "They sound stuck: shrink the first step until it's almost silly-small." if reply.stuck else "",
            f"Check-ins are paused until {fmt_clock(until)}; don't push." if until is not None else "",
        ]
        listen = (
            "The mic is in standby (wake-word mode) and stays there, but they can reply briefly right after "
            "you speak. Use listen_mode conversation; standby only if they ask you to go quiet.]"
            if self._standby
            else "Stay in listen_mode conversation; use standby only if they ask you to go quiet or are talking to someone else.]"
        )
        note = (
            f"[Daemon note: The user is answering your accountability check-in #{count} (\"{nudge_text}\"). "
            + " ".join(n for n in notes if n)
            + " Keep it short and help them commit to ONE tiny first step. "
            + listen
        )
        local_reply = ""
        if until is not None and not reply.stuck and len(text.split()) <= 12:
            opener = "Love that. I'll leave you to it and" if reply.progress else "Okay, backing off. I'll"
            local_reply = f"{opener} check back around {fmt_clock(until)}."
        return NudgeReplyOutcome(reply=reply, context_note=note, local_reply=local_reply, snoozed_until=until)

    def back_off_nudges(self, *, now: datetime | None = None, minutes: int | None = None) -> datetime:
        until = (now or datetime.now()) + timedelta(minutes=minutes or self.config.nudges.not_now_snooze_minutes)
        with self.memory.edit_state() as state:
            extend_until(state, "nudge_snoozed_until", until)
        return until

    def _mark_block_notified(self, notify_key: str) -> None:
        with self.memory.edit_state() as state:
            if notify_key not in state.notified_schedule_keys:
                state.notified_schedule_keys = (state.notified_schedule_keys + [notify_key])[-100:]


    def _trigger_schedule_reminder(self, block: dict, now: datetime) -> None:
        title, notes = block.get("title", "your scheduled task"), block.get("notes", "")
        prompt = (
            f"It is {now.strftime('%I:%M %p')}. The user's schedule block '{title}' ({block.get('time', '')}) is starting now. "
            f"{f'Notes: {notes}' if notes else ''} "
            f"Give a short 2-sentence ADHD task-initiation nudge to help them start the first 2-minute step."
        )
        local = f"Hey, it's {fmt_clock(now, meridiem=False)}. Time for {title}. Don't overthink it, just open it up and do the first two minutes."
        self._speak_line(f"Ippoko — {title}", self.config.checkin.use_llm, prompt, lambda: local, now)

    def _maybe_trigger_idle_checkin(self, now: datetime) -> None:
        state = self.memory.load_state()
        if wake_pending(self.config, state, now):
            return
        hid_idle = get_macos_idle_seconds()
        if hid_idle is not None and hid_idle > IDLE_AWAY_SEC:
            return
        minutes = self.config.checkin.idle_checkin_minutes
        anchor = max((t for t in (parse_iso(state.last_user_interaction_at), parse_iso(state.last_idle_checkin_at)) if t), default=None)
        if anchor is not None and now - anchor < timedelta(minutes=minutes):
            return
        with self.memory.edit_state() as state:
            state.last_idle_checkin_at = stamp(now)
        if anchor is None:
            return
        goal = _first_goal_line(self.memory.read_goals())
        extra = f" Still moving on {goal}, or did you fall down a rabbit hole?" if goal else " Still on track, or did you get pulled into a side quest?"
        prompt = (
            f"It is {now.strftime('%I:%M %p')}. It's been {minutes} minutes since you heard from the user "
            f"while they're active at their Mac. Do a brief 2-sentence ADHD check-in asking what they're working on right now."
        )
        local = f"Quick check-in—it's {fmt_clock(now, meridiem=False)}.{extra}"
        self._speak_line("Ippoko Check-In", self.config.checkin.use_llm, prompt, lambda: local, now, skip_on_error=True)

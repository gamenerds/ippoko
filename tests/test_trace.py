"""The Activity window's events: the daemon's own log lines, sorted by what they decide."""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from ippoko.config import IppokoConfig
from ippoko.native_host import NativeHost
from ippoko.trace import TraceLog


def _named(tmp_path: Path, name: str = "Mika") -> IppokoConfig:
    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.assistant.name = name
    return cfg


def _record(logger: str, msg: str, level: int = logging.INFO) -> logging.LogRecord:
    return logging.LogRecord(logger, level, __file__, 0, msg, None, None)


@pytest.mark.parametrize(
    ("logger", "text", "kind"),
    [
        ("ippoko.wake", "Standby heard 'hello' / prompted '' (rms=0.0123; no wake)", "listen"),
        ("ippoko.wake", "Wake detected via local Whisper ('Hey Mika.'; unprompted 'Mika.'; exact)", "listen"),
        ("ippoko.daemon", "No reply in 10s — closing the follow-up window, back to standby.", "listen"),
        ("ippoko.daemon", "Barge-in detected — stopping TTS and capturing user.", "listen"),
        ("ippoko.daemon", "Sent from the orb after 0.6s.", "listen"),
        ("ippoko.daemon", "Listening: started by the orb", "listen"),
        ("ippoko.daemon", "User said (local_llm: complete turn): why don't you", "turn"),
        ("ippoko.daemon", "Ignored (local_llm: background/music): 'la la la'", "turn"),
        ("ippoko.daemon", "Turn ended with nothing to send (empty, clear voice heard: False).", "turn"),
        ("ippoko.daemon", "Routed [LOW/hub_chat] -> No project (everyday talk/planning -> local voice hub)", "route"),
        ("ippoko.daemon", "Mika [LOW | next=conversation/150s] (local): Oh! Testing out the UI elements?", "reply"),
        ("ippoko.daemon", "Mika [LOCAL]: Muted.", "reply"),
        ("ippoko.daemon", "Mika online | mode=wake_word (standby) | mic=MacBook Pro Microphone", "system"),
        ("ippoko.local_hub", "Planner: chose volume", "model"),
        ("ippoko.local_llm", "Local model ready (Cydonia 24B v4.3)", "model"),
        ("ippoko.scheduler", "Nudge #2 (level 1): Still on the résumé?", "checkin"),
        ("ippoko.native", "Native mic healthy: 177 frames in 15s, peak RMS 0.0016", "system"),
    ],
)
def test_each_line_gets_the_kind_of_decision_it_records(tmp_path: Path, logger: str, text: str, kind: str) -> None:
    trace = TraceLog(_named(tmp_path))
    trace.handle(_record(logger, text))
    (ev,) = trace.history()
    assert (ev["kind"], ev["source"], ev["text"], ev["level"]) == (kind, logger.removeprefix("ippoko."), text, "info")


def test_warnings_and_errors_keep_their_level(tmp_path: Path) -> None:
    trace = TraceLog(_named(tmp_path))
    trace.handle(_record("ippoko.local_hub", "Tool planning failed (boom); the chat model decides this turn.", logging.WARNING))
    trace.handle(_record("ippoko.daemon", "Mic delivers no audio", logging.ERROR))
    assert [e["level"] for e in trace.history()] == ["warning", "error"]


def test_only_the_newest_events_are_kept(tmp_path: Path) -> None:
    trace = TraceLog(_named(tmp_path), maxlen=3)
    for i in range(5):
        trace.handle(_record("ippoko.daemon", f"line {i}"))
    assert [e["text"] for e in trace.history()] == ["line 2", "line 3", "line 4"]


def test_a_line_logged_while_passing_an_event_on_does_not_loop(tmp_path: Path) -> None:
    sent: list[dict] = []

    def on_event(ev: dict) -> None:
        sent.append(ev)
        logging.getLogger("ippoko.bridge").warning("send failed")
        raise OSError("socket closed")

    trace, lg = TraceLog(_named(tmp_path), on_event=on_event), logging.getLogger("ippoko")
    old_level = lg.level
    lg.addHandler(trace)
    lg.setLevel(logging.INFO)
    try:
        logging.getLogger("ippoko.daemon").info("Sent from the orb after 0.6s.")
    finally:
        lg.removeHandler(trace)
        lg.setLevel(old_level)
    assert [e["text"] for e in sent] == ["Sent from the orb after 0.6s."]
    assert [e["text"] for e in trace.history()] == ["Sent from the orb after 0.6s."]


def test_history_starts_from_the_log_file_with_the_name_filled_in(tmp_path: Path) -> None:
    log_file = tmp_path / "ippoko.log"
    log_file.write_text(
        "tail of a line cut in half\n"
        "2026-12-03 23:31:47,725 [INFO] ippoko.wake: Wake detected via local Whisper ('A {assistant_name}.'; exact)\n"
        "2026-12-03 23:32:24,492 [INFO] ippoko.daemon: {assistant_name} [LOW | next=conversation/150s] (local): First line.\n"
        "Second line of the same reply.\n"
        '2026-12-03 23:32:25,000 [INFO] httpx: HTTP Request: GET https://huggingface.co/api/models "HTTP/1.1 200 OK"\n'
        "2026-12-03 23:32:26,000 [DEBUG] ippoko.daemon: TurnGate [WAIT] (pause=0.4s, speech=1.0s): 'so'\n"
        "continuation of a skipped line\n"
        "2026-12-03 23:32:30,001 [WARNING] ippoko.local_hub: Local Voice Hub returned non-JSON; attempting one repair pass.\n",
        encoding="utf-8",
    )
    trace = TraceLog(_named(tmp_path))
    trace.handle(_record("ippoko.daemon", "Listening: started by the orb"))
    trace.seed(log_file)
    assert trace.history()[:3] == [
        {"ts": "23:31:47", "kind": "listen", "level": "info", "source": "wake", "text": "Wake detected via local Whisper ('A Mika.'; exact)"},
        {"ts": "23:32:24", "kind": "reply", "level": "info", "source": "daemon",
         "text": "Mika [LOW | next=conversation/150s] (local): First line.\nSecond line of the same reply."},
        {"ts": "23:32:30", "kind": "model", "level": "warning", "source": "local_hub",
         "text": "Local Voice Hub returned non-JSON; attempting one repair pass."},
    ]
    assert trace.history()[-1]["text"] == "Listening: started by the orb", "lines seen live stay newest"


def test_empty_standby_hearings_are_dropped_live_and_from_seeded_logs(tmp_path: Path) -> None:
    log_file = tmp_path / "ippoko.log"
    log_file.write_text(
        "2026-12-06 12:30:01,000 [INFO] ippoko.wake: Standby heard '' (rms=0.0338, 3.20s; no wake)\n"
        "2026-12-06 12:30:05,000 [INFO] ippoko.wake: Standby heard 'hello' / prompted '' (rms=0.0200, 1.10s; no wake)\n",
        encoding="utf-8",
    )
    trace = TraceLog(_named(tmp_path))
    trace.seed(log_file)
    trace.handle(_record("ippoko.wake", "Standby heard '' (rms=0.0338, 3.20s; no wake)"))
    assert [e["text"] for e in trace.history()] == [
        "Standby heard 'hello' / prompted '' (rms=0.0200, 1.10s; no wake)",
    ]


def test_a_missing_log_file_starts_an_empty_history(tmp_path: Path) -> None:
    trace = TraceLog(_named(tmp_path))
    trace.seed(tmp_path / "nope.log")
    assert trace.history() == []


def test_the_app_gets_the_history_before_the_daemon_is_up(tmp_path: Path) -> None:
    host = NativeHost(_named(tmp_path), str(tmp_path / "a.sock"), str(tmp_path / "c.sock"))
    host.bridge.send = MagicMock()
    host.trace.handle(_record("ippoko.daemon", "Sent from the orb after 0.6s."))
    host.bridge.send.assert_called_with({"type": "trace", "event": host.trace.history()[0]})
    host._on_message({"type": "trace_history"})
    host.bridge.send.assert_called_with({"type": "trace_history", "events": host.trace.history()})
    assert host._pending == [], "answered now, not queued for the daemon"


def test_trace_history_and_live_events_never_cross(tmp_path: Path) -> None:
    import threading

    order: list[str] = []
    in_emit, release_emit = threading.Event(), threading.Event()

    def on_event(ev: dict[str, str]) -> None:
        if ev["text"] == "second":
            in_emit.set()
            release_emit.wait(2.0)
        order.append(f"live:{ev['text']}")

    trace = TraceLog(_named(tmp_path), on_event=on_event)
    trace.handle(_record("ippoko.daemon", "first"))
    order.clear()

    t_live = threading.Thread(target=trace.handle, args=(_record("ippoko.daemon", "second"),))
    t_live.start()
    assert in_emit.wait(2.0)

    t_hist = threading.Thread(
        target=trace.send_history,
        args=(lambda events: order.append("history:" + ",".join(e["text"] for e in events)),),
    )
    t_hist.start()
    release_emit.set()
    t_live.join(2.0)
    t_hist.join(2.0)
    assert order == ["live:second", "history:first,second"]

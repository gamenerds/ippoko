"""The apps a play's screen capture leaves out."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from ippoko.pointer import mac
from ippoko.pointer.view import Point, Rect

SWIFT = Path(__file__).resolve().parents[1] / "native" / "Sources" / "IppokoApp" / "PrivacyShield.swift"


@pytest.mark.parametrize(
    ("name", "bundle", "protected"),
    [
        ("1Password", "com.1password.1password", True),
        ("1Password 7", "", True),
        ("/Applications/Bitwarden.app", "", True),
        ("Tresor", "in.sinew.Enpass-Desktop", True),
        ("", "com.apple.SecurityAgent", True),
        ("Signal", "org.whispersystems.signal-desktop", True),
        ("", "", False),
        ("Signalling", "com.example.signal", False),
        ("Safari", "com.apple.Safari", False),
        ("Ippoko", "com.ippoko.assistant.app", False),
    ],
)
def test_which_apps_are_protected(name: str, bundle: str, protected: bool) -> None:
    assert mac.is_protected_app(name, bundle) is protected


def test_the_app_and_the_pointer_protect_the_same_apps() -> None:
    lists = re.findall(r"static let (?:systemSecurityBundles|sensitivePrefixes).*?= \[\n(.*?)\n    \]", SWIFT.read_text(), re.DOTALL)
    assert len(lists) == 2
    assert set(re.findall(r'"([^"]+)"', "".join(lists))) == set(mac.PROTECTED_APP_PREFIXES)


def test_the_capture_leaves_protected_apps_out(monkeypatch: pytest.MonkeyPatch) -> None:
    def app(name: str | None, bundle: str | None) -> SimpleNamespace:
        return SimpleNamespace(applicationName=lambda: name, bundleIdentifier=lambda: bundle)

    class FilterMadeError(Exception):
        pass

    def make_filter(display: object, excluded: list, windows: list) -> None:
        raise FilterMadeError(excluded)

    rect = Rect(0, 0, 100, 100)
    frame = SimpleNamespace(origin=SimpleNamespace(x=0, y=0), size=SimpleNamespace(width=100, height=100))
    secret = app("1Password", "com.1password.1password")
    content = SimpleNamespace(
        displays=lambda: [SimpleNamespace(frame=lambda: frame)],
        applications=lambda: [app("Safari", "com.apple.Safari"), secret, app(None, None)],
    )
    content_filter = SimpleNamespace(initWithDisplay_excludingApplications_exceptingWindows_=make_filter)
    monkeypatch.setattr(mac, "_await", lambda call, name: content)
    monkeypatch.setattr(mac.SCK, "SCContentFilter", SimpleNamespace(alloc=lambda: content_filter), raising=False)
    with pytest.raises(FilterMadeError) as made:
        mac.ScreenStream(rect).start()
    assert made.value.args[0] == [secret]


def test_pointer_refuses_to_click_a_concealed_protected_window() -> None:
    def win(owner: str, pid: int, x: int, y: int, w: int, h: int, *, layer: int = 0, alpha: float = 1.0) -> dict:
        return {
            "kCGWindowOwnerName": owner,
            "kCGWindowOwnerPID": pid,
            "kCGWindowLayer": layer,
            "kCGWindowAlpha": alpha,
            "kCGWindowBounds": {"X": x, "Y": y, "Width": w, "Height": h},
        }

    bundles = {10: "com.1password.1password", 20: "com.apple.Safari"}
    protected_on_top = [win("1Password", 10, 100, 100, 300, 200), win("Safari", 20, 0, 0, 800, 600)]
    safari_on_top = [win("Safari", 20, 0, 0, 800, 600), win("1Password", 10, 100, 100, 300, 200)]

    assert mac.point_in_protected_window(Point(150, 150), protected_on_top, bundles.get) is True
    assert mac.point_in_protected_window(Point(50, 50), protected_on_top, bundles.get) is False
    assert mac.point_in_protected_window(Point(150, 150), safari_on_top, bundles.get) is False
    assert mac.point_in_protected_window(Point(150, 150), [win("1Password", 10, 100, 100, 300, 200, alpha=0.0)], bundles.get) is False


def test_user_mouse_watch_ignores_tiny_jitter_but_stops_on_real_move_or_click() -> None:
    watch = mac.UserMouseWatch()
    # Small hand drift after clicking the orb stays below the takeover threshold.
    assert watch.record_user_event(mac.Quartz.kCGEventMouseMoved, dx=3.0, dy=4.0, now=1.0) is False
    assert watch.record_user_event(mac.Quartz.kCGEventMouseMoved, dx=5.0, dy=0.0, now=1.05) is False
    assert watch.take() is False
    # After a quiet gap, small drift resets; intentional motion across ticks still accumulates and triggers takeover.
    assert watch.record_user_event(mac.Quartz.kCGEventMouseMoved, dx=8.0, dy=0.0, now=2.0) is False
    assert watch.take() is False
    assert watch.record_user_event(mac.Quartz.kCGEventMouseMoved, dx=8.0, dy=0.0, now=2.03) is False
    assert watch.take() is False
    assert watch.record_user_event(mac.Quartz.kCGEventMouseMoved, dx=8.0, dy=0.0, now=2.06) is True
    assert watch.take() is True
    # Any click or scroll takes over immediately.
    assert watch.record_user_event(mac.Quartz.kCGEventLeftMouseDown, now=2.1) is True
    assert watch.take() is True


def test_front_window_center_prefers_front_app_and_skips_ippoko() -> None:
    def win(owner: str, pid: int, x: int, y: int, w: int, h: int, *, layer: int = 0) -> dict:
        return {
            "kCGWindowOwnerName": owner,
            "kCGWindowOwnerPID": pid,
            "kCGWindowLayer": layer,
            "kCGWindowAlpha": 1.0,
            "kCGWindowBounds": {"X": x, "Y": y, "Width": w, "Height": h},
        }

    bundles = {1: "com.ippoko.assistant.app", 2: "com.surfshark.vpnclient.macos", 3: "com.google.Chrome"}
    windows = [win("Ippoko", 1, 10, 10, 200, 200), win("Surfshark", 2, 2000, 200, 400, 600), win("Chrome", 3, 0, 0, 1400, 900)]
    assert mac.front_window_center(windows, front_pid=2, bundle_for_pid=bundles.get) == Point(2200, 500)
    # When Ippoko's orb briefly holds focus, fall back to the topmost non-Ippoko window.
    assert mac.front_window_center(windows, front_pid=1, bundle_for_pid=bundles.get) == Point(2200, 500)

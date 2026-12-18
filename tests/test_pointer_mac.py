"""The apps a play's screen capture leaves out."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from ippoko.pointer import mac
from ippoko.pointer.view import Rect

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

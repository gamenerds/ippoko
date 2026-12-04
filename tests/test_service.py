from __future__ import annotations

import argparse
import plistlib
from pathlib import Path

import pytest

import ippoko.cli as cli
import ippoko.config as config_mod
from ippoko.config import load_config
from ippoko.updater import APP_HOME_ENV, CURRENT, FEED_ENV, AppHome

APP_EXE = Path("native") / "Ippoko.app" / "Contents" / "MacOS" / "IppokoApp"


@pytest.fixture()
def service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """A clone at v0.4.0 (code and data home) with its app built, and an app home whose path has a space. The
    LaunchAgent plist goes to a temp path and launchctl only records what it was asked."""
    clone, home = tmp_path / "ippoko", AppHome(tmp_path / "Application Support" / "Ippoko")
    (clone / APP_EXE).parent.mkdir(parents=True)
    (clone / APP_EXE).write_text("built")
    (clone / "VERSION").write_text("v0.4.0\n")
    monkeypatch.setattr(cli, "CODE_ROOT", clone)
    monkeypatch.setenv("IPPOKO_HOME", str(clone))
    monkeypatch.setenv(APP_HOME_ENV, str(home.path))
    monkeypatch.setattr(cli, "LAUNCHAGENT_PATH", tmp_path / "agent.plist")
    launchctl: list[tuple[str, ...]] = []
    monkeypatch.setattr(cli, "_launchctl", lambda *args: launchctl.append(args) or argparse.Namespace(returncode=0, stderr=""))
    return {"clone": clone, "home": home, "plist": tmp_path / "agent.plist", "launchctl": launchctl}


def install(*flags: str) -> int | None:
    return cli._cmd_service(load_config(None), argparse.Namespace(action="install", menubar=False, native="--native" in flags,
                                                                  dev="--dev" in flags))


def test_native_service_runs_the_installed_copy_with_the_clone_as_data_home(service: dict) -> None:
    home, clone = service["home"], service["clone"]
    ready = home.version("v0.4.0")
    ready.mkdir(parents=True)
    (ready / ".ready").touch()  # built before, so the install reuses it

    assert install("--native") is None
    agent = plistlib.loads(service["plist"].read_bytes())
    assert agent["ProgramArguments"] == [str(home.path / CURRENT / APP_EXE)]
    assert agent["WorkingDirectory"] == str(clone)
    assert agent["EnvironmentVariables"]["IPPOKO_HOME"] == str(clone)
    assert agent["EnvironmentVariables"][APP_HOME_ENV] == str(home.path)
    assert home.linked(CURRENT) == "v0.4.0"
    assert (clone / "config.toml").exists(), "config stays in the data home"
    assert (home.path / "data-home").read_text() == str(clone)
    assert [args[0] for args in service["launchctl"]] == ["bootout", "bootstrap"]


def test_dev_service_runs_the_clones_own_app(service: dict) -> None:
    assert install("--native", "--dev") is None
    agent = plistlib.loads(service["plist"].read_bytes())
    assert agent["ProgramArguments"] == [str(service["clone"] / APP_EXE)]
    assert agent["EnvironmentVariables"]["IPPOKO_HOME"] == str(service["clone"])
    assert not service["home"].path.exists(), "a dev service installs nothing"


def test_native_service_refuses_a_version_the_app_rolled_back_from(service: dict) -> None:
    failed = service["home"].version("v0.4.0")
    failed.mkdir(parents=True)
    (failed / ".ready").touch()
    (service["home"].path / "failed").write_text("v0.4.0\n")

    assert install("--native") == 1
    assert not service["plist"].exists() and service["launchctl"] == []
    assert service["home"].linked(CURRENT) is None


def ready_version(home: AppHome, tag: str) -> Path:
    root = home.version(tag)
    root.mkdir(parents=True)
    (root / "VERSION").write_text(f"{tag}\n")
    (root / ".ready").touch()
    return root


def test_update_run_from_the_clone_acts_on_the_installed_copy(service: dict, tmp_path: Path,
                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    home = service["home"]
    (ready_version(home, "v0.4.0") / ".good").touch()
    home.switch_to("v0.4.0")
    ready_version(home, "v0.5.0")
    feed = tmp_path / "releases.json"
    feed.write_text('[{"tag_name": "v0.5.0", "published_at": "2026-12-01T10:00:00Z"}]')
    monkeypatch.setenv(FEED_ENV, feed.as_uri())

    flags = argparse.Namespace(download=False, install=True, rollback=False, notes=False)
    assert cli._cmd_update(load_config(None), flags) == 0
    assert (home.linked(CURRENT), home.linked("previous")) == ("v0.5.0", "v0.4.0")


def test_an_installed_copy_run_by_hand_keeps_its_data_in_the_data_home(service: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    home, clone = service["home"], service["clone"]
    ready_version(home, "v0.4.0")
    assert install("--native") is None

    monkeypatch.delenv("IPPOKO_HOME")
    monkeypatch.setattr(config_mod, "CODE_ROOT", home.path / CURRENT)
    assert load_config(None).root_dir == clone

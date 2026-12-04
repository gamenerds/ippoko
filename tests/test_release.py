from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "release.py"
_spec = importlib.util.spec_from_file_location("release", _SCRIPT)
release = importlib.util.module_from_spec(_spec)
sys.modules["release"] = release
_spec.loader.exec_module(release)
Commit, Release, plan_release = release.Commit, release.Release, release.plan_release


@pytest.mark.parametrize(("last_tag", "subjects", "version"), [
    ("v0.4.0", ["fix: crash on wake"], "v0.4.1"),
    ("v0.4.0", ["perf(tts): cache voices"], "v0.4.1"),
    ("v0.4.0", ["fix: a", "feat: b"], "v0.4.1"),
    ("v0.4.3", ["feat(updater): restart to update"], "v0.4.4"),
    ("v0.4.3", ["feat!: new config format"], "v0.4.4"),
    ("v0.4.3", ["refactor(bridge)!: new socket protocol"], "v0.4.4"),
    ("v0.4.9", ["fix: x"], "v0.4.10"),
    ("v1.2.3", ["feat!: new config format"], "v1.2.4"),
    ("v0.4.0", ["docs: readme", "test: more", "chore: bump", "ci: cache", "Merge branch 'x'"], None),
    ("v0.4.0", [], None),
])
def test_every_release_bumps_the_patch_number(last_tag: str, subjects: list[str], version: str | None) -> None:
    planned = plan_release(last_tag, [Commit(s) for s in subjects])
    assert (planned.version if planned else None) == version


def test_breaking_change_footer_releases_like_a_bang() -> None:
    planned = plan_release("v0.4.2", [Commit("docs: drop the old flag", "BREAKING CHANGE: --old is gone")])
    assert planned.version == "v0.4.3"


def test_notes_group_user_facing_commits_and_strip_their_prefix() -> None:
    commits = [
        Commit("feat(updater): restart to update"),
        Commit("test: cover the updater"),
        Commit("fix(bridge): wait for the real end of playback"),
        Commit("feat: speak a reply from its first sentence"),
        Commit("perf: start the mic sooner"),
        Commit("refactor!: rename config keys"),
    ]
    assert plan_release("v0.4.0", commits) == Release("v0.4.1", (
        "### New\n- Restart to update\n- Speak a reply from its first sentence\n\n"
        "### Fixed\n- Wait for the real end of playback\n\n"
        "### Faster\n- Start the mic sooner\n\n"
        "### Changed\n- Rename config keys\n"
    ))


def test_first_release_is_seeded_from_the_last_twenty_user_facing_commits() -> None:
    commits = [Commit(f"feat: thing {i}") for i in range(25)] + [Commit("docs: ignored")]
    planned = plan_release(None, [Commit("chore: noise")] + commits)
    assert planned.version == "v0.4.0"
    assert planned.notes.splitlines() == ["### New", *[f"- Thing {i}" for i in range(20)]]


def test_no_first_release_without_user_facing_commits() -> None:
    assert plan_release(None, [Commit("chore: init"), Commit("docs: readme")]) is None


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def _commit(repo: Path, subject: str) -> None:
    _git(repo, "commit", "--allow-empty", "-q", "-m", subject)


def test_cli_plans_from_the_last_tag_and_skips_a_tagged_head(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    _commit(repo, "feat: old")
    _git(repo, "tag", "v0.4.0")
    _commit(repo, "fix: wake crash")
    monkeypatch.chdir(repo)
    notes = tmp_path / "notes.md"

    assert release.main(["--notes-file", str(notes)]) == 0
    assert capsys.readouterr().out == "v0.4.1\n"
    assert notes.read_text() == "### Fixed\n- Wake crash\n"

    _git(repo, "tag", "v0.4.1")
    notes.unlink()
    assert release.main(["--notes-file", str(notes)]) == 0
    assert capsys.readouterr().out == ""
    assert not notes.exists()


def test_cli_plans_nothing_on_a_commit_behind_the_newest_release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                  capsys: pytest.CaptureFixture[str]) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    _commit(repo, "feat: old")
    _git(repo, "tag", "v0.4.0")
    _commit(repo, "fix: wake crash")
    older = _git(repo, "rev-parse", "HEAD")
    _commit(repo, "fix: mic stall")
    _git(repo, "tag", "v0.4.1")
    _git(repo, "checkout", "-q", "--detach", older)  # CI re-run of a push that was released by a later one
    monkeypatch.chdir(repo)

    assert release.main(["--notes-file", str(tmp_path / "notes.md")]) == 0
    assert capsys.readouterr().out == ""

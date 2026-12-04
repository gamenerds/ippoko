"""Plan the next release from conventional commits since the last `vX.Y.Z` tag.

CI runs this on every push to main. It prints the new tag (nothing when there is nothing to release) and writes the
release notes to --notes-file. Stdlib only, so it runs before any dependency is installed.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

SEED_VERSION = "v0.4.0"
SEED_NOTES_LIMIT = 20
SECTIONS = {"feat": "New", "fix": "Fixed", "perf": "Faster"}
BREAKING_SECTION = "Changed"  # a breaking commit of any other type still belongs in the notes
_SUBJECT = re.compile(r"^(?P<type>[a-z]+)(?:\([^)]*\))?(?P<bang>!)?:\s*(?P<text>.+)$")
_TAG = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")


@dataclass(frozen=True)
class Commit:
    subject: str
    body: str = ""


@dataclass(frozen=True)
class Release:
    version: str
    notes: str


@dataclass(frozen=True)
class _Change:
    kind: str
    text: str
    breaking: bool


def _parse(commit: Commit) -> _Change | None:
    m = _SUBJECT.match(commit.subject.strip())
    if m is None:
        return None
    text = m["text"].strip()
    return _Change(m["type"], text[:1].upper() + text[1:], bool(m["bang"]) or "BREAKING CHANGE" in commit.body)


def _heading(change: _Change) -> str | None:
    return SECTIONS.get(change.kind) or (BREAKING_SECTION if change.breaking else None)


def _bump(version: str, changes: list[_Change]) -> str | None:
    m = _TAG.match(version)
    if m is None:
        raise ValueError(f"not a release tag: {version}")
    major, minor, patch = map(int, m.groups())
    if any(c.breaking for c in changes):
        return f"v{major}.{minor + 1}.0" if major == 0 else f"v{major + 1}.0.0"
    if any(c.kind == "feat" for c in changes):
        return f"v{major}.{minor + 1}.0"
    if any(c.kind in SECTIONS for c in changes):
        return f"v{major}.{minor}.{patch + 1}"
    return None


def _notes(changes: list[_Change]) -> str:
    blocks = []
    for heading in [*SECTIONS.values(), BREAKING_SECTION]:
        bullets = [f"- {c.text}" for c in changes if _heading(c) == heading]
        if bullets:
            blocks.append(f"### {heading}\n" + "\n".join(bullets))
    return "\n\n".join(blocks) + "\n"


def plan_release(last_tag: str | None, commits: list[Commit]) -> Release | None:
    """`commits` are those after `last_tag` (all of them when there is no tag), newest first as `git log` lists them."""
    changes = [c for c in map(_parse, commits) if c is not None]
    if last_tag is None:
        seed = [c for c in changes if _heading(c)][:SEED_NOTES_LIMIT]
        return Release(SEED_VERSION, _notes(seed)) if seed else None
    version = _bump(last_tag, changes)
    return Release(version, _notes(changes)) if version else None


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout


def _newest_tag(*filters: str) -> str | None:
    tags = [t for t in _git("tag", "--list", "v*", *filters).split() if _TAG.match(t)]
    return max(tags, key=lambda t: tuple(map(int, _TAG.match(t).groups())), default=None)


def _commits_since(tag: str | None) -> list[Commit]:
    log = _git("log", "--format=%s%x1f%b%x1e", *([f"{tag}..HEAD"] if tag else ["HEAD"]))
    return [Commit(*(entry.strip("\n").split("\x1f", 1) + [""])[:2]) for entry in log.split("\x1e") if entry.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notes-file", type=Path, required=True)
    args = parser.parse_args(argv)
    if any(_TAG.match(t) for t in _git("tag", "--points-at", "HEAD").split()):
        return 0
    last = _newest_tag("--merged", "HEAD")
    if _newest_tag() != last:  # HEAD is behind a published release, as when CI re-runs an older push
        return 0
    release = plan_release(last, _commits_since(last))
    if release is None:
        return 0
    args.notes_file.write_text(release.notes)
    print(release.version)
    return 0


if __name__ == "__main__":
    sys.exit(main())

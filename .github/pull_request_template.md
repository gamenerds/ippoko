<!--
Read CONTRIBUTING.md before opening a PR. Review capacity is limited, and meeting
these guidelines does not guarantee review or merge. Keep each PR focused on one
bug fix or one well-scoped, tested feature.
Use a conventional commit title in plain language, such as "fix(audio): keep AEC active across wake".
-->

## Problem or motivation

<!-- Explain the bug or feature motivation in a sentence or two. Include expected behavior
and reproduction steps or macOS/hardware details where relevant. -->

## Change

<!-- Explain how this fixes the bug or implements the feature. If it spans Python, Swift,
tests, and docs, explain why those changes belong together. Split independent changes. -->

## Scope

<!-- Link the related issue or discussion if there is one. Note whether this is a bug fix
or a new feature, and confirm it stays macOS-only. -->

## Verification

<!-- Describe the focused tests and manual checks you ran on macOS and what you observed.
State anything you could not check. "Tests pass" alone is not enough.

- `uv run ruff check src/ tests/`
- `uv run pytest`
- `cd native && swift test`

For UI changes, include before/after screenshots (`IppokoApp --render-ui /tmp/ippoko-ui`).
For audio, orb, or timing changes, include a short clip or log excerpt.
Upload evidence to GitHub and embed or link it here. Never commit PR-only assets. -->

<!-- If you used an AI coding agent, end with the tool and model that did the work. -->

# Contributing

Ippoko is an always-on macOS voice assistant built around local Apple Silicon inference (MLX, Whisper, Kokoro) and optional T3 Code build escalation.

We welcome **bug fixes** and **well-scoped, tested feature PRs**.

Review capacity is finite. Reviewing a PR almost always takes more effort than opening one, so following these guidelines helps your work land faster. Meeting every guideline still does not guarantee review or merge.

## Explicit non-goal

- **Non-macOS platforms (Windows, Linux, iOS, Android):** Ippoko depends heavily on Apple Silicon MLX, Core Audio Voice Processing (hardware AEC), macOS Quartz window APIs, and `launchd`. PRs adding cross-platform ports will be closed.

## Before you open a PR

- Search open issues and PRs first. A `+1`, reproduction note, or test comment on an existing PR is better than opening a duplicate.
- For non-trivial features or architectural changes, open an issue or discussion first so we can align on design before you spend time building it.
- Small bug fixes and focused, clearly useful features do not need prior approval.

## PR rules

### One problem or feature per PR

Keep each PR focused on a single bug fix or feature. Include every change it needs across Python (`src/ippoko/`), Swift (`native/`), tests, and docs. Put unrelated cleanups or refactors in separate PRs.

### Include focused tests

- Python changes should include unit tests under `tests/` that run fast without downloading weights (`uv run pytest`). Mark tests that require real local MLX/Whisper models with `@pytest.mark.integration`.
- Test behavior, code flow and integration, never exact wording. Don't assert on the text of prompts, replies, notifications or log messages: rewording or translating them must not break a test. Check what happened instead, such as which call was made, what was saved or which state changed. Data the test supplies and formats that code parses are fine to check.
- Swift audio or routing changes should include unit tests under `native/Tests/` (`cd native && swift test`).
- Run `uv run ruff check src/ tests/` before pushing.

### Show that it works

Explain what you changed, how you tested it, and what you observed. `"Tests pass"` alone is not enough.

- **UI changes (`native/`):** include before and after screenshots. You can render them with `native/.build/release/IppokoApp --render-ui /tmp/ippoko-ui`. Upload images to GitHub in the PR body; never commit PR-only screenshots.
- **Audio, orb, or timing changes:** include a short clip or log excerpt demonstrating the behavior on real macOS hardware.

### Keep it clean and manageable

- **3 open PRs per person:** get one merged or closed before opening a fourth.
- **Keep your branch mergeable:** PRs that conflict with `main` for 7 days without activity may be closed.
- **AI-assisted PRs:** using coding agents is fine, provided you understand, test, and verify the diff yourself. End the PR description with the tool and model used. Automated low-effort PR spam will be closed and blocked.

### Commit messages are the release notes

Every `feat:`, `fix:`, or `perf:` commit that lands on `main` ships in a GitHub release that CI cuts automatically (`scripts/release.py`), and its subject becomes a line in What's New. Write the subject for users: `fix(audio): keep the mic after the Mac wakes`, not `fix: handle nil`. Each release bumps only the patch number (v0.4.1 → v0.4.2), breaking changes included. Other types (`docs`, `test`, `refactor`, `ci`, `chore`) don't release on their own.

## Local development

```bash
uv sync --dev
uv run ruff check src/ tests/ scripts/
uv run pytest -n 6 --dist loadgroup   # as CI runs it; plain `uv run pytest` works too
cd native && swift test
```

To run integration tests that exercise real local MLX/Whisper weights already cached on your Mac:

```bash
uv run pytest -m integration
```

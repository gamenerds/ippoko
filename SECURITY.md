# Security Policy

## Reporting a vulnerability

Do not open a public GitHub issue for a security or privacy vulnerability.

Use GitHub's private vulnerability reporting on this repository (**Security -> Advisories -> Report a vulnerability**). Include reproduction steps, affected files or versions, and potential impact. We will acknowledge reports promptly and coordinate a fix before public disclosure.

## Local privacy and trust model

Ippoko is designed to run on-device on macOS:

- **Voice and audio:** Wake-word checks, speech-to-text (MLX Whisper), turn-gating (Qwen3-VL 4B), local chat, and Kokoro TTS run on your Mac. Audio and control sockets between `Ippoko.app` and the Python daemon live in a user-private (`0700`) runtime directory with `0600` permissions.
- **Screen checks and activity timeline:** Screen capture requires macOS **Screen Recording** permission. By default (`screen_reader = "local"`), screenshots are analyzed on-device and only the latest set is kept under `data/screens/` (git-ignored). Activity timeline (`[activity]`) is off by default, writes `0600` JSONL files under `data/activity/` (`0700`), skips password managers and user-configured `private_apps`, and is never sent to cloud backends or build workers.
- **Cloud / build escalation:** When you switch `routing.hub_backend = "cloud"` or trigger a T3 Code build worker, prompts are sent to your configured T3 Code provider. Private activity logs and `context.md` are excluded from build worker prompts.
- **Local code signing:** `native/build_app.sh` creates a local self-signed signing identity (`Ippoko Local Code Signing`) in a dedicated keychain under `~/Library/Application Support/Ippoko/signing/` (`0700`, password file `0600`). This keeps macOS privacy approvals stable across local rebuilds without needing an Apple Developer certificate. You can delete that folder at any time to remove the local keychain and fall back to ad-hoc signing.

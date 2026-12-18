# Ippoko

An always-on, natural-conversation macOS voice assistant and ADHD accountability partner powered by on-device Apple Silicon inference (**MLX Qwen3-VL**, **MLX Whisper**, **Kokoro Neural TTS**) with optional **T3 Code** escalation for background coding tasks.

## Requirements

- **macOS 14 (Sonoma) or newer** on **Apple Silicon** (M1/M2/M3/M4)
- **RAM:** 16 GB+ unified memory recommended (8 GB works with the 4B base model; larger chat models run alongside the 4B utility worker)
- **Disk:** ~3.9 GB for base assets (Kokoro TTS + Smart Turn v3 + Whisper STT + Qwen3-VL 4B), plus the size of any separate conversational model you choose
- **Tools:** [uv](https://docs.astral.sh/uv/) (manages Python 3.12 automatically) and Xcode Command Line Tools (`xcode-select --install`, for Swift 6 to build `native/Ippoko.app`)
- **Optional:** [T3 Code](https://github.com/pingdotgg/t3code) CLI (`~/.t3/bin/t3`) only if you want background coding workers or cloud Voice Hub mode (`routing.hub_backend = "cloud"`). Everyday voice chat runs 100% locally by default.

## Quickstart

1. **Clone and install Python dependencies:**

   ```bash
   git clone https://github.com/gamenerds/ippoko.git
   cd ippoko
   uv sync
   ```

2. **Run first-time setup:**

   ```bash
   uv run ippoko setup
   ```

   `ippoko setup` creates `config.toml` from `config.example.toml`, checks which base models are already cached on your Mac (Kokoro TTS ~0.34 GB, Smart Turn v3 ~9 MB, MLX Whisper ~0.48 GB, Qwen3-VL 4B ~3.1 GB), lets you pick a conversational MLX model with total disk usage shown up front, downloads only what is missing, and optionally builds `native/Ippoko.app`. On a fresh `config.toml` on an 8 GB Mac it picks the lighter Whisper Base. Optional Cohere Transcribe 2 models (Nano 4-bit, Nano 8-bit, 2B) are more accurate in noise and with accents but ignore the wake prompt. Switch any time in Settings → AI Model → Speech Model.

3. **Start Ippoko:**

   - **Recommended — native macOS menu bar app (hardware echo cancellation, floating orb, global hotkeys, auto-start on login):**

     ```bash
     uv run ippoko service install --native
     ```

   - **Or run directly in your terminal:**

     ```bash
     uv run ippoko run
     ```

4. **Approve macOS permissions when prompted:**
   - **Microphone:** required for voice capture.
   - **Screen Recording:** optional; required only if you keep screen-aware check-ins (`nudges.capture_screens = true`) or enable the local Activity Timeline.
   - **Automation (Spotify / Apple Music / your browser):** optional; used to ignore song lyrics while music plays, and to go to a website's open tab in Safari, Chrome, Brave or Arc instead of opening another.

## Local models

Model weights are never committed to this repository. They are cached locally under `models/` (Kokoro & Smart Turn v3 ONNX) and your Hugging Face cache (`~/.cache/huggingface/hub/`).

The base utility model (`mlx-community/Qwen3-VL-4B-Instruct-4bit`) stays loaded for turn-gating, tool routing, and on-device screenshot reading. You can use it for chat as well (0 extra GB) or select a separate conversational model via `ippoko setup`, **Settings → AI Model → Local Voice Model**, or `local_llm.model` in `config.toml`:

| Model | Hugging Face Repo | Vision | Model Size | Est. RAM |
|---|---|---|---|---|
| Qwen3-VL 4B *(base / default)* | `mlx-community/Qwen3-VL-4B-Instruct-4bit` | Yes | ~3.1 GB (included in base) | ~5 GB |
| Qwen3-VL 8B | `mlx-community/Qwen3-VL-8B-Instruct-4bit` | Yes | ~5.8 GB | ~8 GB (+4B util) |
| Llama 3.1 8B | `mlx-community/Llama-3.1-8B-Instruct-4bit` | Via 4B util | ~4.5 GB | ~7 GB (+4B util) |
| Qwen3 14B | `mlx-community/Qwen3-14B-4bit` | Via 4B util | ~8.3 GB | ~10 GB (+4B util) |
| Mistral Small 3.2 24B | `mlx-community/Mistral-Small-3.2-24B-Instruct-2506-4bit` | Yes | ~13.3 GB | ~15 GB (+4B util) |
| Qwen3 30B-A3B MoE | `mlx-community/Qwen3-30B-A3B-4bit` | Via 4B util | ~17.2 GB | ~19 GB (+4B util) |

Any compatible Hugging Face MLX repo ID can also be set directly in `config.toml` under `[local_llm] model = "..."`. To choose which models Settings and `ippoko setup` offer, list them in `model_choices` in the same section, as `"org/repo"` or `"Any Name (note) = org/repo"`.

## Highlights

- **Natural always-on conversation (`mode = "always_on"`):**
  - No wake word or stop phrase required (also supports `"session"` and `"wake_word"` modes via the menu bar or `uv run ippoko mode session`).
  - **Smart Turn v3** (~9 MB int8 ONNX, ~12 ms on CPU) detects acoustic turn ends directly on raw 16 kHz audio — skipping speech recognition and the LLM on mid-thought pauses and sending confident quiet in-session replies immediately, while **Qwen3-VL 4B** handles ambient chatter, music lyrics, noisy rooms, ambiguous pauses, and `BACKCHANNEL` clips (`"Right..."`, `"Go on."`) during long thoughts.
- **Model-directed listening control:**
  - Every Voice Hub reply returns structured `listen_mode` (`conversation`, `extended_think`, `confirm`, `standby`), `session_timeout_sec`, `pause_tolerance_sec`, and `checkin_phrase`.
  - Local-hub replies are spoken from their first finished sentence, while the model still writes the rest. Interrupting the speech also stops the model. Replies that start a build are spoken once they are complete.
  - Barge-in interrupts playback the moment you speak (automatically enabled on headphones/AirPods and whenever hardware AEC is active).
- **Music awareness (`src/ippoko/music.py`):**
  - Reads live macOS Now Playing from Spotify and Apple Music so song lyrics are ignored and Ippoko can drop an occasional 1-sentence comment on a new track.
- **Renameable + expressive voices (`src/ippoko/tts.py`):**
  - Ships with **Dopa** as the default assistant and wake word (chosen for reliable wake detection), and can be renamed to anything (`uv run ippoko rename Nova --personality cozy_pal --voice cozy`).
  - Built-in Kokoro voice presets and blends (`ippoko`, `anime`, `anime_warm`, `anime_soft`, `cozy`, `playful`, `bro`). `playful` is the default.
- **Model-driven routing & optional T3 Code build workers:**
  - The local model decides every turn: the local Voice Hub (or optional low-reasoning cloud hub) for talk, async high-reasoning T3 Code build workers watched by `ThreadWatcher` for builds.

## Quick commands

```bash
# First-run wizard (config, base assets, chat model, native app)
uv run ippoko setup

# Rename and pick a personality + voice
uv run ippoko rename Nova --personality cozy_pal --voice cozy
uv run ippoko voices
uv run ippoko voice cozy --preview

# Switch listening mode anytime
uv run ippoko mode always_on
uv run ippoko mode session
uv run ippoko mode wake_word

# Train a fast on-device wake word for your assistant's name (basic ~185 MB, or --tier full)
uv run ippoko train-wake

# Dry-run the local turn-gate, Now Playing, router, threads, and stats
uv run ippoko gate "The first thing is" --in-session
uv run ippoko gate "Under the bridge downtown is where I drew some blood" --music "Red Hot Chili Peppers - Under the Bridge"
uv run ippoko music
uv run ippoko route "in my-web-app, fix the hero spacing"
uv run ippoko threads --refresh
uv run ippoko stats

# Manage the macOS LaunchAgent
uv run ippoko service install --native
uv run ippoko service status
uv run ippoko service uninstall
```

## Voice settings (on-device, 0 cloud tokens)

Say a settings change and Ippoko applies it locally (`src/ippoko/voice_settings.py`): a command grammar handles common phrases immediately, and the local Qwen3-VL 4B parses looser phrasing. Changes apply live and persist to `config.toml`.

| Say | Changes |
|---|---|
| “switch model to Claude Opus / Sonnet / GPT / Gemini” | Cloud T3 Code model (fresh Voice Hub thread) |
| “switch voice to cozy”, “can you sound like a guy”, “different voice” | Voice preset |
| “switch mode to wake word / session / always on” | Listening mode |
| “turn the volume up”, “increase volume 25%”, “double the volume”, “set volume to 60” | Mac output volume |
| “talk faster / slower”, “talk at normal speed” | Speech speed |
| “set (build) reasoning to high” | Chat or build reasoning level |
| “switch personality to cozy pal”, “change your name to Nova” | Persona, name, and wake word |
| “wake me up at 8 tomorrow”, “get me up at 9:30” | Next-morning wake-up time override |
| “set my alarm for 6:30 every day”, “from now on wake me at 6” | Everyday wake-up time (`[morning_pester]`) |
| “turn off backchannels / music comments / check-ins / morning pestering” | Feature toggles |
| “start tracking”, “pause / stop tracking” | Activity timeline (off by default) |
| “stop listening”, “mute yourself” | Pause mic until push-to-talk or unmute hotkey |

If Ippoko starts after today's wake-up time, it counts you as awake and the alarm stays silent until tomorrow. Asking for a later wake-up today ("wake me up at 9") still rings.

## Standby (wake word only)

Ippoko enters **standby** only when you ask or imply it (`"go to standby"`, `"go quiet"`, `"I wasn't talking to you"`). In standby the mic listens for the wake word only, even in `always_on` mode.

- User-requested standby is **sticky** (`standby_sticky` in `state.json`): scheduled check-ins still speak and open a follow-up window, then return to standby until you say the wake word, use push-to-talk, or explicitly resume conversation (`"you can listen again"`).
- Saying goodbye, good night, or stepping away ends the session without locking into standby, and pauses check-ins for `standby_quiet_minutes` (30 by default).
- Wake candidates are judged on an unprompted transcript so prompt echo or ambient noise does not false-wake. With a Whisper speech model, near matches get a second, name-prompted pass. Candidates are logged to `data/wake_log.jsonl` (last 300 entries, git-ignored).

### Fast wake word

Whisper handles wake words best, including unusual names like Dopa. Transcribe 2 is much faster and cleaner in noise, but ignores wake hints, so it suits always-on mode, push-to-talk, common names, or a trained fast wake word.

A fast wake word is a small openWakeWord model trained on your Mac for "Hey <name>" and "Okay <name>", in any assistant name. It scores every 80 ms of audio without running speech recognition. Train it with `uv run ippoko train-wake` or **Settings → Assistant → Fast Wake Word**:

| Tier | Download | Time | Background audio |
|---|---|---|---|
| Basic | ~185 MB | 2–3 min | ~11 hrs of real speech and music |
| Full | ~17.5 GB | 6–12 min + download | 2,000 hrs (ACAV100M); fewest false wakes around TV and chatter |

Kokoro and the built-in macOS voices speak the wake word and look-alike phrases. Real speech and music features from [openwakeword_features](https://huggingface.co/datasets/davidscripka/openwakeword_features) teach it what to ignore, cached in `models/wake/features/` so retraining skips the download. The model is written to `models/wake/hey_<name>.onnx` and is used ahead of any pretrained openWakeWord model. `uv run ippoko train-wake --delete` removes it. `uv run ippoko train-wake --delete-data`, or **Delete Training Data** in Settings, frees the cached features (~185 MB Basic, ~17.5 GB Full) and keeps the trained model working.

## Daytime accountability nudges

Once you are awake, the daemon checks in every `interval_minutes` (35 by default) during working hours (`src/ippoko/nudges.py`, `[nudges]` in `config.toml`) against open items in `data/goals.md` or your current `data/schedule.json` block.

- **Skips** mid-conversation, while muted, within 10 minutes of your last reply, during `quiet_hours`, while snoozed, during standby quiet pauses, and while the screen is locked.
- **Screen-aware (`screen_reader = "local"` by default):** before a check-in, Ippoko captures each display and analyzes it on-device with Qwen3-VL 4B. Code editors, terminals, localhost dev servers, documents, and music apps count as work or neutral. Tone escalates only on consecutive non-work checks.
- **Inspect or test:** `uv run ippoko nudge` shows when the next check-in will fire; `uv run ippoko nudge --now [--local] [--silent]` triggers one.

## Activity timeline (off by default, on-device)

When enabled (`"start tracking"` or `[activity] enabled = true`), Ippoko records a local 5-minute summary (`data/activity/YYYY-MM-DD.jsonl`, `0600` file permissions, `0700` folder, git-ignored) of the front app, window title, and a one-line local vision summary.

- Password managers and any app listed in `activity.private_apps` are recorded only as `"Private"` with no title and no screen look.
- The timeline is never sent to cloud backends or build workers.
- Inspect today's log with `uv run ippoko activity`.

## Computer use (on-device)

Tell Ippoko what to do on your Mac in your own words, one thing or several at once:

- "close Spotify", "pull up Figma", "take me to Reddit"
- "close this tab", "undo that", "make it full screen", "lock the screen", "type see you tomorrow"
- "next song", "pause the music", "turn it down a little"
- "click reply", "star the email from Ana", "scroll down to the comments", "drag the photo into the trash"

A small on-device model decides whether you gave an order or were just talking, and which action you meant. It always looks at the names of the buttons in the front window first, so "go back to the inbox" finds the link that does it. Everyday actions without a button, such as undo, save, zoom or scroll, come from a list in `src/ippoko/mac/actions.py`; any other keyboard shortcut is pressed only if you name its keys, as in "press command K". Commands in the menu bar, as in "export it as a PDF", are used without opening the menu. In apps that don't share their button names, Ippoko reads the words on the screen and clicks them. What has no words on it, and dragging, is left to Steelman Labs' Dexter-1 0.8B model, which finds the target by eye and moves the mouse. An order that gets done happens on screen without a word. Ippoko speaks only when it needs a yes first, when something couldn't be done, or when the order also had a part off the screen, such as saving a note or starting a build.

- **It asks first:** before anything that deletes, sends or pays, Ippoko says what it is about to do, such as *Press "Delete", the 2nd of 5, next to "Invoice"?* Only a clear yes within a minute does it, and only if the screen is still the same. It also asks before quitting an app, unless you named it or said "quit". If you didn't ask for anything like that, it doesn't press the button and tells you so. Typing never presses return; a line break in a chat app is Shift+Return.
- **Apps it leaves alone:** password managers, authenticators, Signal, crypto wallets and macOS security prompts. Ippoko doesn't read, click or type in them, and the Dexter model sees the screen without them.
- **On by default:** turn it off in **Settings → Computer Use → Control this Mac by voice**, or set `[computer_use] enabled = false` in `config.toml`. Dragging, and clicking things that have neither a name nor words on them, needs a Mac with about 16 GB of RAM. `timeout_s` (15) caps one gesture of the Dexter model, and `idle_minutes` (5) is how long it stays loaded after your last command.
- **Permissions:** Device Control and Data Access (called Accessibility before macOS 27), in System Settings → Privacy & Security, for Ippoko. Clicking words on the screen and the Dexter model also need Screen Recording; with it, Ippoko also sees when the screen has settled between two steps instead of waiting a fixed time. Ippoko says which one is missing.
- **Memory:** the Dexter model runs in its own process, separate from the voice models, and it is loaded only while you use it. That process holds about 0.9 GB and peaks near 2 GB during a gesture. Ippoko starts it only when about 4 GB is free, and otherwise tells you so. The first command after it unloads takes a few seconds longer.

## Pronunciation fixes

`src/ippoko/pronounce.py` normalizes clock times, ISO dates, numeric ranges, dashed model names, abbreviations, and custom words (`data/pronunciations.json`, plain respelling or `/IPA/`):

```bash
uv run ippoko pronounce
uv run ippoko pronounce add Kyiv "Keev"
uv run ippoko pronounce test "Back at 9:05, e.g. after your resume" --speak
uv run ippoko pronounce remove Kyiv
```

## Memory tidy (daily, on-device)

Once per day during idle hours, `src/ippoko/memory_tidy.py` removes placeholders and exact/subset duplicates from `data/memory.md` locally, queues ambiguous updates in `data/memory_review.md`, and keeps backups in `data/memory_backups/`. Run manually with `uv run ippoko memory-tidy --dry-run`.

## Native macOS app (`native/`)

`native/Ippoko.app` is a Swift companion that owns the microphone, speaker, menu bar UI, floating status orb, and global hotkeys, while spawning `ippoko run --bridge` as its Python brain.

- **Hardware echo cancellation:** `AVAudioEngine` with Apple Voice Processing captures the mic and plays Kokoro TTS + chimes through the same audio unit so Ippoko cancels its own voice on MacBook speakers.
- **Audio worker isolation:** Core Audio runs in a headless `--audio-worker` subprocess so device or AEC switches replace only the audio worker without restarting the menu bar UI or Python brain.
- **Orb clicks:** Click to talk, or to send what Ippoko has heard so far. Right-click while it's listening or thinking to drop the turn. A build that has already started keeps running, and a note or volume change already made stays.
- **Avatar (on by default):** A cel-shaded 3D character (bust only) stands on the floating status orb. Turn it off in **Settings → Avatar → Show avatar** or the menu bar popover. It blinks, nods while you talk, and lip-syncs Ippoko's replies. The first launch picks one of Shino's outfits at random and keeps it. Switch any time in Settings or the menu bar popover. The characters are Shino (School Uniform, Tailored Coat, Cozy Hoodie, Track Jacket, Stage Jacket or Apron Dress), Darkness, Vita, Victoria Rubin and Sakurada Fumiriya (School Vest or White Hoodie). The character doesn't change the voice or personality. It renders offline and never uses a camera; the mouth follows playback, not the mic. Adding outfits and characters: [native/Avatar/README.md](native/Avatar/README.md).
- **Local code signing:** `native/build_app.sh` creates a local self-signed identity (`Ippoko Local Code Signing`) in a user-only keychain under `~/Library/Application Support/Ippoko/signing/` (`0700`). Stable code signatures stop macOS from re-prompting for Microphone access after every local rebuild. See [SECURITY.md](SECURITY.md) for details.
- **Global hotkeys** (rebindable in **Settings**, no Accessibility permission required):

  | Default | Action |
  |---|---|
  | `⌥Space` | Talk now / interrupt a reply |
  | `⌥⇧M` | Mute / unmute |
  | `⌥⇧N` | Cycle listening mode (Always-On → Session → Wake Word) |
  | `⌥⇧L` | Toggle listening on/off |
  | `` ⌥` `` (hold) | Hold to talk (works even when listening is off) |

- **Scriptable triggers** (Shortcuts, Raycast, Stream Deck):

  ```bash
  osascript -l JavaScript -e 'ObjC.import("Foundation"); $.NSDistributedNotificationCenter.defaultCenter.postNotificationNameObjectUserInfoDeliverImmediately("com.ippoko.toggleListening", $(), $(), true)'
  ```

  Supported names: `com.ippoko.talk`, `com.ippoko.mute`, `com.ippoko.cycleMode`, `com.ippoko.toggleListening`, `com.ippoko.holdToTalk`, `com.ippoko.holdToTalk.release`, `com.ippoko.openSettings`.

- **Build & UI snapshots:**
  - Build bundle: `zsh native/build_app.sh`
  - Render UI snapshots: `native/.build/release/IppokoApp --render-ui /tmp/ippoko-ui`
  - Check and capture the avatar: `native/.build/release/IppokoApp --render-avatar /tmp/ippoko-avatar`
  - Logs: `data/logs/launchd.stderr.log` and `data/logs/ippoko.log`

## Updates

Each release is a `vX.Y.Z` tag with notes on [GitHub Releases](https://github.com/gamenerds/ippoko/releases). Ippoko checks for one a minute after launch, then every 6 hours, or when you click **Check for Updates** in the menu bar popover.

`ippoko service install --native` installs a copy of your clone's current version into `~/Library/Application Support/Ippoko/versions/<tag>/` (its own source, `.venv` and signed `Ippoko.app`) and points `current` at it; the LaunchAgent runs `current`. A new release downloads and builds beside it in the background. Click **Restart to Update** to switch `current` to it and relaunch into **What's New**. Every version is signed with the same local identity, so Microphone, Screen Recording, and Automation permissions carry over. If the new version's brain keeps crashing, or doesn't come online within 10 minutes, the app switches back on its own and never offers that version again. Your clone keeps `config.toml`, `data/` and `models/`; updates never touch it.

Running from the clone itself (`uv run ippoko run`, or `service install --native --dev`) is a development checkout: update it with `git pull`. Turn the automatic checks off with `[updates] enabled = false` in `config.toml`.

```bash
uv run ippoko update             # check and print where this install stands
uv run ippoko update --download  # also download and build the new version
uv run ippoko update --install   # then switch to it (restart Ippoko to run it)
uv run ippoko update --rollback  # switch back to the version before the last update
uv run ippoko update --notes     # release notes of recent versions
```

## Development & contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for PR rules and verification standards, and [SECURITY.md](SECURITY.md) for vulnerability reporting and privacy details.

```bash
uv sync --dev
uv run ruff check src/ tests/ scripts/
uv run pytest
cd native && swift test
```

## License

MIT. See [LICENSE](LICENSE). The bundled avatar models are CC0 and their renderer is MIT; see [native/Resources/Avatars/LICENSES.md](native/Resources/Avatars/LICENSES.md).

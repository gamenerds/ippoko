#!/bin/zsh
set -euo pipefail

# Usage: build_app.sh [OUTPUT.app]   (default: native/Ippoko.app)
# The bundle is built and signed beside the output, then renamed over it: launchd refuses to spawn a bundle that is
# rewritten in place (OS_REASON_CODESIGNING), and a running copy keeps its own files until it exits.
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TARGET="${1:-$SCRIPT_DIR/Ippoko.app}"
[[ "$TARGET" = /* ]] || TARGET="$PWD/$TARGET"
mkdir -p "$(dirname "$TARGET")"
APP_BUNDLE="$(mktemp -d "$(dirname "$TARGET")/.Ippoko-build.XXXXXX")/Ippoko.app"
trap 'rm -rf "$(dirname "$APP_BUNDLE")"' EXIT
CONTENTS="$APP_BUNDLE/Contents"
# The release tag is the version (an update builds from a `git archive` with no .git, so it passes IPPOKO_VERSION).
VERSION="${IPPOKO_VERSION:-$(git -C "$SCRIPT_DIR" describe --tags --match 'v[0-9]*' --abbrev=0 2>/dev/null || echo v0.0.0)}"
VERSION="${VERSION#v}"

echo "Building IppokoApp $VERSION (release, arm64)..."
cd "$SCRIPT_DIR"
swift build -c release
mkdir -p "$CONTENTS/MacOS" "$CONTENTS/Resources"
cp "$(swift build -c release --show-bin-path)/IppokoApp" "$CONTENTS/MacOS/IppokoApp"
[[ -f Resources/AppIcon.icns ]] || swift make_icon.swift
cp Resources/AppIcon.icns "$CONTENTS/Resources/AppIcon.icns"
cp -R Resources/Avatars "$CONTENTS/Resources/Avatars"

cat > "$CONTENTS/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key><string>Ippoko</string>
    <key>CFBundleDisplayName</key><string>Ippoko</string>
    <key>CFBundleIdentifier</key><string>com.ippoko.assistant.app</string>
    <key>CFBundleVersion</key><string>$VERSION</string>
    <key>CFBundleShortVersionString</key><string>$VERSION</string>
    <key>CFBundleExecutable</key><string>IppokoApp</string>
    <key>CFBundleIconFile</key><string>AppIcon</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>LSMinimumSystemVersion</key><string>14.0</string>
    <key>LSUIElement</key><true/>
    <key>NSMicrophoneUsageDescription</key>
    <string>Ippoko uses the microphone with Apple hardware echo cancellation for natural always-on voice conversations.</string>
    <key>NSAppleEventsUsageDescription</key>
    <string>Ippoko checks what is playing in Spotify and Apple Music so it ignores song lyrics while you listen to music.</string>
</dict>
</plist>
PLIST

# Sign with a stable self-signed identity. Ad-hoc signatures are identified by binary hash, so every rebuild
# looked like a new app to macOS privacy (TCC) and re-prompted for the microphone. A fixed certificate keeps
# the designated requirement stable, so one approval survives rebuilds.
SIGN_DIR="$HOME/Library/Application Support/Ippoko/signing"
SIGN_KC="$SIGN_DIR/ippoko-signing.keychain-db"
SIGN_NAME="Ippoko Local Code Signing"
ensure_signing_identity() {
    mkdir -p "$SIGN_DIR"
    chmod 700 "$SIGN_DIR"
    # Concurrent first builds would each create the keychain and password, and the loser's cleanup would delete
    # the winner's identity. A linked lock file carries the owner PID from creation, so a live build never loses
    # its lock while one left by a killed build is reclaimed once its owner exits.
    local lock="$SIGN_DIR/.signing.lock"
    local mine="$SIGN_DIR/.signing.lock.$$"
    local reclaim="$SIGN_DIR/.signing.reclaim"
    local held=0 stale_empty=0
    print -r -- "$$" > "$mine"
    {
        while ! ln "$mine" "$lock" 2>/dev/null; do
            if [[ -d "$lock" ]]; then
                rmdir "$lock" 2>/dev/null || true
                continue
            fi
            local owner=""
            { read -r owner < "$lock"; } 2>/dev/null || true
            if [[ -n "$owner" && "$owner" != *[!0-9]* ]] && (( owner > 0 )); then
                stale_empty=0
                if ! kill -0 "$owner" 2>/dev/null && mkdir "$reclaim" 2>/dev/null; then
                    {
                        local current=""
                        { read -r current < "$lock"; } 2>/dev/null || true
                        if [[ "$current" == "$owner" ]] && ! kill -0 "$owner" 2>/dev/null; then
                            rm -f "$lock"
                        fi
                    } always {
                        rmdir "$reclaim" 2>/dev/null || true
                    }
                    continue
                fi
            elif (( ++stale_empty > 20 )) && mkdir "$reclaim" 2>/dev/null; then
                {
                    local current=""
                    { read -r current < "$lock"; } 2>/dev/null || true
                    if [[ -f "$lock" ]] && { [[ -z "$current" || "$current" == *[!0-9]* ]] || (( current <= 0 )); }; then
                        rm -f "$lock"
                    fi
                } always {
                    rmdir "$reclaim" 2>/dev/null || true
                }
                stale_empty=0
                continue
            fi
            sleep 0.1
        done
        held=1
        rm -f "$mine"
        prepare_signing_identity
    } always {
        rm -f "$mine"
        if (( held )); then
            rm -f "$lock"
        fi
    }
}

prepare_signing_identity() {
    if [[ ! -f "$SIGN_DIR/keychain.pass" ]]; then
        LC_ALL=C tr -dc 'A-Za-z0-9' </dev/urandom | head -c 32 > "$SIGN_DIR/keychain.pass"
        chmod 600 "$SIGN_DIR/keychain.pass"
    fi
    local kcpass; kcpass="$(cat "$SIGN_DIR/keychain.pass")"
    if [[ ! -f "$SIGN_KC" ]]; then
        echo "Creating local code-signing identity ($SIGN_NAME)..."
        local tmp created_kc=0; tmp="$(mktemp -d)"
        chmod 700 "$tmp"
        {
            cat > "$tmp/cert.cnf" <<CNF
[req]
distinguished_name = dn
x509_extensions = ext
prompt = no
[dn]
CN = $SIGN_NAME
[ext]
basicConstraints = critical,CA:false
keyUsage = critical,digitalSignature
extendedKeyUsage = critical,codeSigning
CNF
            openssl req -x509 -newkey rsa:2048 -nodes -days 3650 -config "$tmp/cert.cnf" \
                -keyout "$tmp/key.pem" -out "$tmp/cert.pem" >/dev/null 2>&1 &&
            openssl pkcs12 -export -inkey "$tmp/key.pem" -in "$tmp/cert.pem" -name "$SIGN_NAME" \
                -passout pass:"$kcpass" -out "$tmp/id.p12" >/dev/null 2>&1 &&
            security create-keychain -p "$kcpass" "$SIGN_KC" &&
            created_kc=1 &&
            security set-keychain-settings "$SIGN_KC" &&
            security import "$tmp/id.p12" -k "$SIGN_KC" -P "$kcpass" -T /usr/bin/codesign >/dev/null &&
            security set-key-partition-list -S apple-tool:,apple: -s -k "$kcpass" "$SIGN_KC" >/dev/null
        } always {
            rm -rf "$tmp"
        } || {
            echo "Could not create the code-signing identity" >&2
            # Only a keychain this run created is ours to delete; any other one may hold a working identity.
            if (( created_kc )); then
                security delete-keychain "$SIGN_KC" 2>/dev/null || rm -f "$SIGN_KC"
            fi
            return 1
        }
    fi
    security unlock-keychain -p "$kcpass" "$SIGN_KC"
}

if ensure_signing_identity && codesign --force --deep --keychain "$SIGN_KC" --sign "$SIGN_NAME" \
        --identifier com.ippoko.assistant.app "$APP_BUNDLE"; then
    echo "Signed with stable identity: $SIGN_NAME"
else
    echo "WARNING: stable signing failed; falling back to ad-hoc (macOS will re-ask for mic after each rebuild)"
    codesign --force --deep --sign - "$APP_BUNDLE" >/dev/null 2>&1 || true
fi

OLD_BUNDLE="$(dirname "$APP_BUNDLE")/Ippoko.old.app"
if [[ -e "$TARGET" ]]; then mv "$TARGET" "$OLD_BUNDLE"; fi
if ! mv "$APP_BUNDLE" "$TARGET"; then
    # The EXIT trap deletes the temp dir, so put the installed app back before it does.
    if [[ -e "$OLD_BUNDLE" ]]; then mv "$OLD_BUNDLE" "$TARGET"; fi
    echo "ERROR: couldn't move the new app into place; kept the installed one" >&2
    exit 1
fi
echo "Built native macOS app bundle: $TARGET"

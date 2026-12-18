// Adapted from Benson (MIT, Kenvero): Sources/Jarvis/Hands/AccessibilityEngine.swift
import Foundation

/// Apps Ippoko never reads, clicks or types in, itself among them. `PROTECTED_APP_PREFIXES` in src/ippoko/pointer/mac.py is the same list.
enum PrivacyShield {
    static let ownBundle = "com.ippoko.assistant.app"

    static let systemSecurityBundles: Set<String> = [
        "com.apple.securityagent", "com.apple.localauthentication.uiagent", "com.apple.coreservicesuiagent", "com.apple.keychainaccess",
    ]

    /// Lowercase app names and bundle ids. Each also covers what follows it after a dot, dash or space.
    static let sensitivePrefixes: [String] = [
        // Password managers and authenticators
        "passwords", "com.apple.passwords", "icloud passwords", "keychain access",
        "1password", "1password7", "1password8", "com.1password", "com.agilebits.onepassword", "com.agilebits.onepassword4",
        "com.agilebits.onepassword7",
        "bitwarden", "com.bitwarden",
        "keepass", "keepass2", "keepassxc", "org.keepassxc",
        "dashlane", "com.dashlane",
        "lastpass", "com.lastpass",
        "proton pass", "protonpass", "me.proton.pass", "ch.protonmail.pass",
        "enpass", "in.sinew.enpass",
        "roboform", "com.siber.roboform",
        "nordpass", "com.nordpass", "com.nordsec.nordpass",
        "keeper", "keeperpasswordmanager", "com.callpod", "com.keepersecurity",
        "authy", "com.authy", "com.twilio.authy",
        "ente auth", "ente_auth", "io.ente.auth",
        "yubico authenticator", "com.yubico",
        "strongbox", "com.strongboxsafe", "com.markmcguill.strongbox",
        "macpass", "com.hicknhacksoftware.macpass",
        "secrets", "com.outercorner.secrets",
        // Private messengers
        "signal", "org.whispersystems.signal-desktop",
        // Crypto wallets
        "ledger live", "ledger wallet", "com.ledger.live",
        "trezor suite", "io.trezor.trezorsuite",
        "exodus", "com.exodus", "io.exodus",
        "phantom", "app.phantom",
        "electrum", "org.electrum",
    ]

    static func isSystemSecurityOrSelf(bundleID: String) -> Bool {
        let bundle = bundleID.lowercased()
        return bundle == ownBundle || systemSecurityBundles.contains(bundle)
    }

    static func isProtected(appName: String, bundleID: String) -> Bool {
        isSystemSecurityOrSelf(bundleID: bundleID) || [appName, bundleID].map(normalized).contains { name in
            sensitivePrefixes.contains { prefix in
                name == prefix || [".", "-", " "].contains { name.hasPrefix(prefix + $0) }
            }
        }
    }

    /// `/Applications/1Password.app` is `1password`.
    private static func normalized(_ name: String) -> String {
        let last = name.lowercased().split(separator: "/").last.map(String.init) ?? ""
        return (last.hasSuffix(".app") ? String(last.dropLast(4)) : last).trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

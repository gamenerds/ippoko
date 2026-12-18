@testable import IppokoApp
import XCTest

final class PrivacyShieldTests: XCTestCase {
    private func isProtected(_ name: String, _ bundle: String = "") -> Bool { PrivacyShield.isProtected(appName: name, bundleID: bundle) }

    func testProtectsByNameHoweverItIsWritten() {
        for name in ["1Password", "1Password 7", "1password.app", "/Applications/1Password.app", "/Applications/Bitwarden.app/", " KeePassXC ", "Keychain Access",
                     "Passwords", "Proton Pass", "Keeper Password Manager", "Ente Auth", "Yubico Authenticator", "Signal", "Ledger Live", "Electrum-4.5"] {
            XCTAssertTrue(isProtected(name), name)
        }
    }

    func testProtectsByBundleWhateverTheNameIs() {
        for bundle in ["com.1password.1password", "com.agilebits.onepassword7", "com.apple.Passwords", "com.bitwarden.desktop", "org.keepassxc.keepassxc",
                       "in.sinew.Enpass-Desktop", "me.proton.pass.electron", "com.callpod.keepermac.lite", "com.markmcguill.strongbox.mac",
                       "org.whispersystems.signal-desktop", "com.ledger.live", "io.trezor.TrezorSuite"] {
            XCTAssertTrue(isProtected("Tresor", bundle), bundle)
        }
    }

    func testProtectsMacOSSecurityPrompts() {
        for bundle in ["com.apple.SecurityAgent", "com.apple.LocalAuthentication.UIAgent", "com.apple.coreservicesuiagent", "com.apple.keychainaccess"] {
            XCTAssertTrue(isProtected("", bundle), bundle)
            XCTAssertTrue(PrivacyShield.isSystemSecurityOrSelf(bundleID: bundle), bundle)
        }
        XCTAssertTrue(PrivacyShield.isSystemSecurityOrSelf(bundleID: "com.ippoko.assistant.app"))
        XCTAssertTrue(isProtected("Ippoko", "com.ippoko.assistant.app"))
        XCTAssertFalse(PrivacyShield.isSystemSecurityOrSelf(bundleID: "com.1password.1password"))
    }

    func testLeavesOtherAppsAlone() {
        for (name, bundle) in [("", ""), ("Safari", "com.apple.Safari"), ("Signalling", "com.example.signal"), ("Keepers", "com.example.keepers"),
                               ("Notes", "com.apple.Notes"), ("Phantoms", ""), ("My Passwords", ""), ("Slack", "com.tinyspeck.slackmacgap")] {
            XCTAssertFalse(isProtected(name, bundle), "\(name) \(bundle)")
        }
    }
}

import AppKit
import IppokoAvatarCore
@testable import IppokoApp
import XCTest

final class ChildProcessTests: XCTestCase {
    func testEveryChildProcessIsListed() throws {
        let sleepers = try (0..<2).map { _ -> Process in
            let process = Process()
            process.executableURL = URL(fileURLWithPath: "/bin/sleep")
            process.arguments = ["30"]
            try process.run()
            return process
        }
        defer { sleepers.forEach { $0.terminate() } }

        XCTAssertEqual(Set(AppMemory.children(of: getpid())).intersection(sleepers.map(\.processIdentifier)),
                       Set(sleepers.map(\.processIdentifier)))
    }
}

@MainActor
final class AvatarPreviewTests: XCTestCase {
    private let catalog = try! AvatarCatalog(directory: URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        .appendingPathComponent("Resources/Avatars"))

    func testEachPreviewIsDecodedOnce() throws {
        for outfit in catalog.characters.flatMap(\.outfits) {
            let first = try XCTUnwrap(AvatarAssets.preview(outfit.preview, in: catalog), outfit.preview)
            XCTAssertGreaterThan(first.size.width, 0)
            XCTAssertTrue(AvatarAssets.preview(outfit.preview, in: catalog) === first, outfit.preview)
        }
    }

    func testAPathOutsideTheCatalogHasNoPreview() {
        XCTAssertNil(AvatarAssets.preview("missing.png", in: catalog))
        XCTAssertNil(AvatarAssets.preview("../../Package.swift", in: catalog))
    }
}

@MainActor
final class EditShortcutTests: XCTestCase {
    private func key(_ characters: String, _ modifiers: NSEvent.ModifierFlags) -> NSEvent {
        NSEvent.keyEvent(with: .keyDown, location: .zero, modifierFlags: modifiers, timestamp: 0, windowNumber: 0, context: nil,
                         characters: characters, charactersIgnoringModifiers: characters, isARepeat: false, keyCode: 0)!
    }

    func testStandardShortcutsMapToTheirActions() {
        let expected: [(String, NSEvent.ModifierFlags, String)] = [
            ("x", .command, "cut:"), ("c", .command, "copy:"), ("v", .command, "paste:"), ("a", .command, "selectAll:"),
            ("z", .command, "undo:"), ("Z", [.command, .shift], "redo:"), ("w", .command, "performClose:"),
            ("c", [.command, .capsLock], "copy:"),
        ]
        for (characters, modifiers, action) in expected {
            XCTAssertEqual(EditShortcut.action(for: key(characters, modifiers)).map(NSStringFromSelector), action, "\(modifiers) \(characters)")
        }
    }

    func testOtherKeysAreLeftAlone() {
        for (characters, modifiers) in [("c", NSEvent.ModifierFlags()), ("c", [.command, .option]), ("q", .command), ("w", [.command, .shift])] {
            XCTAssertNil(EditShortcut.action(for: key(characters, modifiers)), "\(modifiers) \(characters)")
        }
    }

    func testTheMainMenuAnswersEveryShortcut() {
        let items = EditShortcut.mainMenu().items.compactMap(\.submenu).flatMap(\.items)
        for command in EditShortcut.edit + [EditShortcut.close] {
            XCTAssertTrue(items.contains { $0.keyEquivalent == command.key && $0.keyEquivalentModifierMask == command.modifiers && $0.action == command.action },
                          command.title)
        }
    }

    func testSelectAllAndCloseReachTheKeyWindow() {
        _ = NSApplication.shared
        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 200, height: 100), styleMask: [.titled, .closable], backing: .buffered, defer: true)
        window.isReleasedWhenClosed = false
        let text = NSTextView(frame: window.contentLayoutRect)
        text.string = "hello there"
        window.contentView = text
        window.orderFront(nil)
        window.makeFirstResponder(text)

        XCTAssertTrue(EditShortcut.perform(key("a", .command), in: window))
        XCTAssertEqual(text.selectedRange(), NSRange(location: 0, length: 11))
        XCTAssertTrue(EditShortcut.perform(key("w", .command), in: window))
        XCTAssertFalse(window.isVisible)
    }
}

@MainActor
final class AppStateRecoveryTests: XCTestCase {
    override func setUp() { AppState.persistEnabled = false }

    func testResettingTheChatForgetsTheLastExchange() {
        let state = AppState()
        state.lastTranscript = "what's the weather"
        state.lastReply = "sunny"
        state.showEmoji("☀️")
        state.updateTranscript { $0.receiveFullText(replyId: "r1", text: "sunny") }
        XCTAssertTrue(state.orbTooltipHasReply)

        state.clearConversation()

        XCTAssertEqual([state.lastTranscript, state.lastReply, state.emoji, state.orbTooltipText], ["", "", "", ""])
        XCTAssertFalse(state.orbTooltipHasReply)
    }

    func testBackendStateCannotHideTheMicPermissionWarning() {
        let state = AppState()
        state.micDenied = true
        let warning = state.shownDetail
        state.stateDetail = "Listening"
        XCTAssertEqual(state.shownDetail, warning)

        state.micDenied = false
        XCTAssertEqual(state.shownDetail, "Listening")
    }
}

final class BridgeAudioBackpressureTests: XCTestCase {
    /// A backend that stops reading the audio socket must not wedge the sender, or `stop()` and reconnects
    /// (which take the same lock) hang behind it.
    func testABackendThatStopsReadingIsDroppedPromptly() {
        var fds: [Int32] = [-1, -1]
        XCTAssertEqual(socketpair(AF_UNIX, SOCK_STREAM, 0, &fds), 0)
        let backend = fds[1]
        defer { close(backend) }
        let server = BridgeServer()
        server.attachAudioClient(fds[0])
        let frame = [Float](repeating: 0.5, count: 1 << 20) // 4 MB, far past the socket buffer

        let sent = expectation(description: "sends return")
        let started = Date()
        DispatchQueue.global().async {
            server.sendAudioFrame(frame)
            server.sendAudioFrame(frame)
            sent.fulfill()
        }
        wait(for: [sent], timeout: 3)
        XCTAssertLessThan(Date().timeIntervalSince(started), 1)

        var timeout = timeval(tv_sec: 1, tv_usec: 0)
        setsockopt(backend, SOL_SOCKET, SO_RCVTIMEO, &timeout, socklen_t(MemoryLayout<timeval>.size))
        var chunk = [UInt8](repeating: 0, count: 65536)
        var n = 0
        repeat { n = recv(backend, &chunk, chunk.count, 0) } while n > 0
        XCTAssertEqual(n, 0, "the stalled backend's connection should be closed")
    }

    /// A backend that pauses for a couple of seconds (MLX model load, a GIL hold) must keep its mic feed.
    func testABackendThatPausesBrieflyKeepsEveryFrame() {
        var fds: [Int32] = [-1, -1]
        XCTAssertEqual(socketpair(AF_UNIX, SOCK_STREAM, 0, &fds), 0)
        let backend = fds[1]
        defer { close(backend) }
        let server = BridgeServer()
        server.attachAudioClient(fds[0])
        let frameCount = 25 // 2 s of 16 kHz mic audio, 128 KB

        for i in 0..<frameCount { server.sendAudioFrame([Float](repeating: Float(i), count: 1280)) }
        server.sendAudioFrame([Float](repeating: -1, count: 1280))

        var timeout = timeval(tv_sec: 1, tv_usec: 0)
        setsockopt(backend, SOL_SOCKET, SO_RCVTIMEO, &timeout, socklen_t(MemoryLayout<timeval>.size))
        for i in 0...frameCount {
            var frame = [Float](repeating: .nan, count: 1280)
            let byteCount = frame.count * MemoryLayout<Float>.size
            var got = 0
            while got < byteCount {
                let n = frame.withUnsafeMutableBytes { recv(backend, $0.baseAddress! + got, byteCount - got, 0) }
                guard n > 0 else { return XCTFail("audio client dropped after \(i) of \(frameCount + 1) frames") }
                got += n
            }
            XCTAssertEqual(Set(frame), [i == frameCount ? -1 : Float(i)], "frame \(i)")
        }
    }
}

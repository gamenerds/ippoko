import AppKit
import IppokoAvatarCore
import WebKit

/// `--render-avatar <dir>`: shows the real orb panel with every look in the catalog, puts it through each activity and
/// saves what is on screen. Exits non-zero if a look fails to appear, the face moves between outfits, the character doesn't nod
/// while hearing you, or the mouth moves without speech. Doesn't touch the microphone, the backend or saved
/// settings. The `closeup-*-in_conversation.png` files are what the outfit cards in Settings show.
enum AvatarRenderCheck {
    /// `avatar.inspect()` in `Avatar/renderer/src/avatar.js`.
    private struct Pose: Decodable {
        let activity: String
        let mouth, roll, nod, lids: Double
        let headOnScreen: [Double]
    }

    private static let scenes = [("listening", "always_on"), ("in_conversation", "conversation"), ("hearing_you", "conversation"),
                                 ("thinking", "conversation"), ("speaking", "conversation"), ("muted", "muted")]

    static func run(to dir: String) -> Never {
        AppState.persistEnabled = false
        let app = NSApplication.shared
        app.setActivationPolicy(.accessory)
        try? FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        guard let catalog = AvatarAssets.catalog else { fail("no catalog") }
        let state = AppState()
        state.assistantName = "Mika"
        state.showFloatingOrb = true
        state.showAvatar = true
        state.avatarLook = catalog.characters[0].looks[0].key
        let controller = FloatingOrbController(state: state, onTap: {}, onRightClick: {})
        controller.setVisible(true)
        guard let panel = app.windows.first(where: { $0.isVisible && $0.contentView is HoverTrackingView }),
              let webView = panel.contentView.flatMap(findWebView), let stage = webView.navigationDelegate as? AvatarStage else { fail("no avatar in the panel") }

        Task { @MainActor in
            var faces: [String: [Double]] = [:]
            for look in catalog.characters.flatMap(\.looks) {
                let name = look.key.replacingOccurrences(of: "/", with: "-")
                state.avatarLook = look.key
                guard await waitUntil(seconds: 15, { stage.shownLook == look.key }) else { fail("\(look.key) never appeared") }
                for (daemonState, mode) in scenes {
                    state.liveMode = mode
                    state.daemonState = daemonState
                    if daemonState == "speaking" { state.avatarSpeech.send(.clip(LipFrames(samples: vowels, sampleRate: 24000), delay: 0)) }
                    var poses: [Pose] = []
                    let start = Date()
                    // Half-closed lids are a resting pose, more than that is a blink, which would hide the eyes in a preview.
                    while Date().timeIntervalSince(start) < (poses.last.map { $0.lids > 0.3 } ?? true ? 2.4 : 1.6) {
                        try? await Task.sleep(for: .milliseconds(40))
                        guard let json = try? await webView.evaluateJavaScript("JSON.stringify(avatar.inspect())") as? String,
                              let pose = try? JSONDecoder().decode(Pose.self, from: Data(json.utf8)) else { fail("\(name) can't be inspected") }
                        poses.append(pose)
                    }
                    let pose = poses.last!, mouth = poses.map(\.mouth).max()!, nod = poses.map(\.nod).max()!
                    print(String(format: "%@ %@ → %@: panel %.0fx%.0f, roll %.2f, deepest nod %.2f, widest mouth %.2f, head at %.3f, %.3f", name, daemonState,
                                 pose.activity, panel.frame.width, panel.frame.height, pose.roll, nod, mouth, pose.headOnScreen[0], pose.headOnScreen[1]))
                    if daemonState == "hearing_you" && nod < 0.05 { fail("\(name) doesn't nod") }
                    if daemonState == "speaking" ? mouth < 0.2 : mouth > 0.01 { fail("\(name) has its mouth \(mouth) open while \(daemonState)") }
                    let face = faces[look.character.id + daemonState] ?? pose.headOnScreen
                    faces[look.character.id + daemonState] = face
                    if zip(face, pose.headOnScreen).contains(where: { abs($0 - $1) > 0.02 }) { fail("\(name) moved the face") }
                    let closeUp = WKSnapshotConfiguration()
                    closeUp.snapshotWidth = 380
                    if let image = try? await webView.takeSnapshot(configuration: closeUp) { save(image, "\(dir)/closeup-\(name)-\(daemonState).png") }
                    capture(panel, "\(dir)/\(name)-\(daemonState).png")
                    state.avatarSpeech.send(.stopped)
                    try? await Task.sleep(for: .milliseconds(daemonState == "speaking" ? 400 : 0))
                }
            }
            print("OK")
            exit(0)
        }
        app.run()
        exit(0)
    }

    /// A voiced, syllable-like test tone.
    private static let vowels: [Float] = (0..<48_000).map { i in
        let t = Float(i) / 24_000
        return 0.35 * sin(2 * .pi * 220 * t) * (0.6 + 0.4 * sin(2 * .pi * 600 * t)) * max(0.3, sin(2 * .pi * 2 * t))
    }

    private static func fail(_ why: String) -> Never {
        print("FAILED: \(why)")
        exit(1)
    }

    private static func findWebView(in view: NSView) -> WKWebView? {
        view as? WKWebView ?? view.subviews.lazy.compactMap(findWebView).first
    }

    private static func waitUntil(seconds: Double, _ done: @MainActor () -> Bool) async -> Bool {
        let deadline = Date().addingTimeInterval(seconds)
        while Date() < deadline {
            if await done() { return true }
            try? await Task.sleep(for: .milliseconds(50))
        }
        return await done()
    }

    private static func save(_ image: NSImage, _ path: String) {
        guard let tiff = image.tiffRepresentation, let png = NSBitmapImageRep(data: tiff)?.representation(using: .png, properties: [:]) else { return }
        try? png.write(to: URL(fileURLWithPath: path))
    }

    /// WebKit draws in another process, so only the window server has the finished picture.
    private static func capture(_ window: NSWindow, _ path: String) {
        let task = Process()
        task.executableURL = URL(fileURLWithPath: "/usr/sbin/screencapture")
        task.arguments = ["-x", "-o", "-l", "\(window.windowNumber)", path]
        try? task.run()
        task.waitUntilExit()
    }
}

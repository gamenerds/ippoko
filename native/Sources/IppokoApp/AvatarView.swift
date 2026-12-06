import Combine
import IppokoAvatarCore
import SwiftUI
import WebKit

enum AvatarAssets {
    /// The app bundle's copy, or the repo's when running straight from `.build`.
    static let catalog: AvatarCatalog? = {
        let folders = [Bundle.main.resourceURL?.appendingPathComponent("Avatars"),
                       URL(fileURLWithPath: IppokoPaths.codeRoot + "/native/Resources/Avatars")].compactMap { $0 }
        guard let folder = folders.first(where: { FileManager.default.fileExists(atPath: $0.appendingPathComponent("catalog.json").path) }) else {
            NSLog("[IppokoAvatar] No avatar catalog found")
            return nil
        }
        do { return try AvatarCatalog(directory: folder) } catch {
            NSLog("[IppokoAvatar] Ignoring the catalog in %@: %@", folder.path, "\(error)")
            return nil
        }
    }()

    private static var previews: [URL: NSImage] = [:]

    /// A preview read from disk once. Settings re-renders on every mic level tick, so decoding there would stall it.
    @MainActor static func preview(_ path: String, in catalog: AvatarCatalog) -> NSImage? {
        guard let file = catalog.file(path) else { return nil }
        if let image = previews[file] { return image }
        let image = NSImage(contentsOf: file)
        previews[file] = image
        return image
    }
}

/// `delay` counts from now, and is negative for a clip queued while paused that starts at the pause.
enum AvatarSpeech {
    case clip(LipFrames, delay: TimeInterval)
    case paused, resumed
    case stopped
}

/// The character's bust on a transparent background. WebKit renders the VRM with the three-vrm page bundled in
/// `Resources/Avatars/renderer`; everything is served from the app bundle and the page may not reach the network.
struct AvatarView: NSViewRepresentable {
    static let size = CGSize(width: 190, height: 190)

    let catalog: AvatarCatalog
    let look: AvatarCatalog.Look
    let activity: AvatarActivity
    let speech: AnyPublisher<AvatarSpeech, Never>

    func makeCoordinator() -> AvatarStage { AvatarStage(catalog: catalog, speech: speech) }
    func makeNSView(context: Context) -> NSView { context.coordinator.webView }
    func updateNSView(_ view: NSView, context: Context) { context.coordinator.show(look, activity) }
    static func dismantleNSView(_ view: NSView, coordinator: AvatarStage) { coordinator.close() }
}

final class AvatarStage: NSObject, WKScriptMessageHandler, WKNavigationDelegate, WKURLSchemeHandler {
    /// Clicks, drags and right-clicks belong to the orb, so the page never sees the mouse.
    private final class ClickThroughWebView: WKWebView {
        override func hitTest(_ point: NSPoint) -> NSView? { nil }
    }

    private static let scheme = "ippoko-avatar"
    private static let page = URL(string: "\(scheme)://app/renderer/avatar.html")!
    private static let contentTypes = ["html": "text/html", "js": "text/javascript", "vrm": "model/gltf-binary"]

    private(set) var webView: WKWebView!
    private(set) var shownLook: String?
    private let catalog: AvatarCatalog
    private var look: AvatarCatalog.Look?
    private var activity = AvatarActivity.idle
    private var isReady = false
    private var speechSub: AnyCancellable?

    init(catalog: AvatarCatalog, speech: AnyPublisher<AvatarSpeech, Never>) {
        self.catalog = catalog
        super.init()
        let configuration = WKWebViewConfiguration()
        configuration.websiteDataStore = .nonPersistent()
        configuration.setURLSchemeHandler(self, forURLScheme: Self.scheme)
        configuration.userContentController.add(self, name: "avatar")
        webView = ClickThroughWebView(frame: NSRect(origin: .zero, size: AvatarView.size), configuration: configuration)
        webView.navigationDelegate = self
        webView.setValue(false, forKey: "drawsBackground")
        webView.setAccessibilityElement(false)
        speechSub = speech.sink { [weak self] in self?.speak($0) }
        webView.load(URLRequest(url: Self.page))
    }

    /// Also breaks the retain cycle the configuration's handlers make.
    func close() {
        speechSub = nil
        webView.configuration.userContentController.removeAllScriptMessageHandlers()
        webView.removeFromSuperview()
        webView = nil
    }

    func show(_ look: AvatarCatalog.Look, _ activity: AvatarActivity) {
        if look != self.look {
            self.look = look
            sendLook()
        }
        if activity != self.activity {
            self.activity = activity
            sendActivity()
        }
    }

    private func sendLook() {
        guard let look else { return }
        call("show", look.key, "\(Self.scheme)://app/\(look.outfit.model)", ["above": look.character.framing.above, "below": look.character.framing.below])
    }

    private func sendActivity() { call("setActivity", activity.rawValue) }

    private func speak(_ speech: AvatarSpeech) {
        switch speech {
        case .clip(let frames, let delay): call("speak", frames.values, LipFrames.frameRate, delay)
        case .paused: call("pause")
        case .resumed: call("resume")
        case .stopped: call("hush")
        }
    }

    private func call(_ function: String, _ arguments: Any...) {
        guard isReady, let json = try? JSONSerialization.data(withJSONObject: arguments) else { return }
        webView.evaluateJavaScript("avatar.\(function)(...\(String(decoding: json, as: UTF8.self))); null") { _, error in
            if let error { NSLog("[IppokoAvatar] %@ failed: %@", function, error.localizedDescription) }
        }
    }

    func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage) {
        guard let body = message.body as? [String: String] else { return }
        switch body["type"] {
        case "ready":
            isReady = true
            sendLook()
            sendActivity()
        case "shown": shownLook = body["id"]
        case "failed": NSLog("[IppokoAvatar] Could not load %@: %@", body["id"] ?? "?", body["reason"] ?? "?")
        default: break
        }
    }

    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        NSLog("[IppokoAvatar] The renderer stopped; reloading it")
        isReady = false
        webView.load(URLRequest(url: Self.page))
    }

    func webView(_ webView: WKWebView, start task: WKURLSchemeTask) {
        guard let url = task.request.url, let file = catalog.file(String(url.path.dropFirst())), let data = try? Data(contentsOf: file) else {
            return task.didFailWithError(URLError(.fileDoesNotExist))
        }
        let headers = ["Content-Type": Self.contentTypes[file.pathExtension] ?? "application/octet-stream", "Content-Length": "\(data.count)"]
        task.didReceive(HTTPURLResponse(url: url, statusCode: 200, httpVersion: nil, headerFields: headers)!)
        task.didReceive(data)
        task.didFinish()
    }

    func webView(_ webView: WKWebView, stop task: WKURLSchemeTask) {}
}

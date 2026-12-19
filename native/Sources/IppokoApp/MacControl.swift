import AppKit
import ApplicationServices
import Carbon.HIToolbox

/// src/ippoko/mac/link.py says what each error, request and reply means.
enum MacError: String {
    case noPermission = "no_permission", noWindow = "no_window", noField = "no_field", notFound = "not_found", stillOpen = "still_open"
    case changed, covered, failed
}

struct MacFailure: Error {
    let error: MacError
    var detail = ""
}

enum ClickKind: String {
    case click, double, right
}

struct MacPermissions: OptionSet {
    let rawValue: Int
    static let accessibility = MacPermissions(rawValue: 1), screenRecording = MacPermissions(rawValue: 2)
}

enum MacRequest: Equatable {
    case readScreen, apps
    case click(snapshot: Int, control: Int, ClickKind)
    case scroll(ScrollDirection)
    case pressKeys(KeyPress)
    case typeText(String)
    case openApp(bundle: String), quitApp(bundle: String)
    case openURL(URL, reuseOnly: Bool = false)
    case media(MediaKey)
    case menu(item: String)
    case readOCR
    case waitSettle(maxMs: Int)

    init(_ fields: [String: Any]) throws {
        func get<T>(_ name: String) throws -> T {
            guard let value = fields[name] as? T else { throw MacFailure(error: .failed, detail: "the request has no usable \(name)") }
            return value
        }
        func known<T>(_ value: T?, _ what: String) throws -> T {
            guard let value else { throw MacFailure(error: .notFound, detail: "no such \(what)") }
            return value
        }
        func words(_ name: String) throws -> String {
            let text = (try get(name) as String).trimmingCharacters(in: .whitespacesAndNewlines)
            guard !text.isEmpty else { throw MacFailure(error: .failed, detail: "the request has no usable \(name)") }
            return text
        }
        func clickKind() throws -> ClickKind {
            guard let kind = ClickKind(rawValue: try get("kind")) else { throw MacFailure(error: .failed, detail: "no such kind of click") }
            return kind
        }
        switch try get("op") as String {
        case "read_screen": self = .readScreen
        case "apps": self = .apps
        case "click": self = .click(snapshot: try get("snapshot"), control: try get("control"), try clickKind())
        case "scroll": self = .scroll(try known(ScrollDirection(rawValue: try get("direction")), "direction"))
        case "press_keys": self = .pressKeys(try known(KeyPress(try get("combo")), "key"))
        case "type_text": self = .typeText(try get("text"))
        case "open_app": self = .openApp(bundle: try get("bundle"))
        case "quit_app": self = .quitApp(bundle: try get("bundle"))
        case "open_url":
            guard let url = URL(string: try get("url")), ["http", "https"].contains(url.scheme?.lowercased()), url.host?.nonEmpty != nil else {
                throw MacFailure(error: .failed, detail: "only web addresses can be opened")
            }
            self = .openURL(url, reuseOnly: (fields["reuse_only"] as? Bool) ?? false)
        case "media": self = .media(try known(MediaKey(rawValue: try get("action")), "media key"))
        case "menu": self = .menu(item: try words("item"))
        case "read_ocr": self = .readOCR
        case "wait_settle":
            let maxMs: Int = try get("max_ms")
            guard (100...4000).contains(maxMs) else { throw MacFailure(error: .failed, detail: "max_ms is out of range") }
            self = .waitSettle(maxMs: maxMs)
        default: throw MacFailure(error: .failed, detail: "this version of Ippoko.app doesn't know that request")
        }
    }

    var requiredPermissions: MacPermissions {
        switch self {
        case .apps, .openApp, .quitApp, .openURL: []
        case .readScreen, .click, .scroll, .pressKeys, .typeText, .media, .menu: .accessibility
        case .readOCR: [.accessibility, .screenRecording]
        case .waitSettle: .screenRecording
        }
    }

    var needsPermission: Bool { !requiredPermissions.isEmpty }
}

struct MacScreen {
    let snapshot: Int, app: String, bundle: String, window: String, labelled: Bool
    let controls: [(kind: ControlKind, name: String, box: Box)], texts: [ScreenText]
}

enum MacReply {
    case done, failure(MacFailure)
    case screen(MacScreen)
    case apps(front: String, running: [MacApp], installed: [MacApp], windows: [String] = [], tabs: [OpenBrowserTab] = [])
    case matched(String)

    func message(id: String) -> [String: Any] {
        var fields: [String: Any] = ["type": "mac_reply", "id": id, "error": "", "detail": ""]
        switch self {
        case .done: break
        case .failure(let failure): fields.merge(["error": failure.error.rawValue, "detail": failure.detail]) { $1 }
        case .screen(let s):
            let controls = s.controls.enumerated().map { ["id": $0, "kind": $1.kind.rawValue, "name": $1.name, "box": $1.box.list] as [String: Any] }
            let texts = s.texts.map { ["text": $0.text, "box": $0.box.list] as [String: Any] }
            fields.merge(["snapshot": s.snapshot, "app": s.app, "bundle": s.bundle, "window": s.window, "labelled": s.labelled,
                          "controls": controls, "texts": texts]) { $1 }
        case .apps(let front, let running, let installed, let windows, let tabs):
            fields.merge(["front": front, "running": running.map(\.fields), "installed": installed.map(\.fields)]) { $1 }
            if !windows.isEmpty { fields["windows"] = windows }
            if !tabs.isEmpty { fields["tabs"] = tabs.map(\.fields) }
        case .matched(let name): fields["matched"] = name
        }
        return fields
    }
}

enum MacPermission {
    static func name(macOS major: Int = ProcessInfo.processInfo.operatingSystemVersion.majorVersion) -> String {
        major >= 27 ? "Device Control and Data Access" : "Accessibility"
    }

    static let settingsPane = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility")!
    static var isOn: Bool { AXIsProcessTrusted() }

    /// Has macOS show its own prompt, once per launch.
    static let ask: Void = {
        _ = AXIsProcessTrustedWithOptions([kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String: true] as CFDictionary)
    }()
    static let askScreenRecording: Void = { _ = CGRequestScreenCaptureAccess() }()

    static func check(_ request: MacRequest) throws {
        let needed = request.requiredPermissions
        if needed.contains(.accessibility), !isOn {
            ask
            throw MacFailure(error: .noPermission, detail: name())
        }
        if needed.contains(.screenRecording), !CGPreflightScreenCaptureAccess() {
            if case .readOCR = request { askScreenRecording }  // the brain can do without waiting, so that never asks
            throw MacFailure(error: .noPermission, detail: "screen_recording")
        }
    }
}

/// Carries out what the brain asks, one request at a time and off the main thread: an app that hangs holds up each
/// Accessibility call until it times out.
final class MacControl {
    private let queue = DispatchQueue(label: "com.ippoko.mac-control", qos: .userInitiated)
    private let labels = LabelSwitch()
    private let installed = InstalledApps()
    private let browserTabs = BrowserTabs()
    private let menuBar = MacMenuBar()
    private var observers: [NSObjectProtocol] = []
    /// The app the user was in before Ippoko's own window or orb took the front.
    private var lastFront: NSRunningApplication?
    private var askedForLabels: [pid_t: Date] = [:]
    private enum SnapshotTargets {
        case ax([ScreenWalk<AXUIElement>.Control])
        case ocr([OCRHit])
    }

    private var snapshots: [(id: Int, app: pid_t, window: AXUIElement?, targets: SnapshotTargets)] = []
    private var lastSnapshot: Int
    /// When the brain stops waiting for the request being carried out.
    private var deadline = Date.distantPast

    /// Snapshot numbers start from the clock, so one the brain kept from before a restart can't match a new one.
    init(lastSnapshot: Int = Int(Date().timeIntervalSince1970)) { self.lastSnapshot = lastSnapshot }

    func start() {
        AXUIElementSetMessagingTimeout(AXUIElementCreateSystemWide(), AX.timeout)
        func observe(_ name: Notification.Name, _ handler: @escaping (MacControl, NSRunningApplication) -> Void) {
            observers.append(NSWorkspace.shared.notificationCenter.addObserver(forName: name, object: nil, queue: nil) { [weak self] note in
                guard let self, let app = note.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication else { return }
                self.queue.async { handler(self, app) }
            })
        }
        observe(NSWorkspace.didActivateApplicationNotification) { $0.cameToFront($1) }
        observe(NSWorkspace.didTerminateApplicationNotification) {
            $0.labels.forget($1.processIdentifier)
            $0.askedForLabels[$1.processIdentifier] = nil
        }
        if let app = NSWorkspace.shared.frontmostApplication { queue.async { self.cameToFront(app) } }
    }

    /// Labels are switched on ahead of time only while computer use is on, and put back when it goes off.
    func setComputerUse(_ on: Bool) {
        queue.async {
            guard on else { return self.labels.stop() }
            self.labels.start()
            if CGPreflightScreenCaptureAccess() { ScreenVision.prepareToRead() }
            if let app = self.frontApp { self.askAhead(app) }
        }
    }

    /// Puts the labels back before the app exits, without waiting long for an app that hangs.
    func stop() {
        let done = DispatchSemaphore(value: 0)
        DispatchQueue.global(qos: .userInitiated).async { [labels] in
            labels.stop()
            done.signal()
        }
        _ = done.wait(timeout: .now() + 2)
    }

    func handle(_ message: Data, reply: @escaping ([String: Any]) -> Void) {
        guard let fields = try? JSONSerialization.jsonObject(with: message) as? [String: Any] else { return }
        let received = Date()
        queue.async { reply(self.answer(fields, received: received)) }
    }

    func answer(_ fields: [String: Any], received: Date) -> [String: Any] {
        let started = Date(), result: MacReply
        do {
            let request = try MacRequest(fields)
            guard let within = fields["within"] as? Double else { throw MacFailure(error: .failed, detail: "the request has no usable within") }
            deadline = received.addingTimeInterval(within)
            try checkStillWanted()
            try MacPermission.check(request)
            result = try perform(request)
        } catch {
            result = .failure(error as? MacFailure ?? MacFailure(error: .failed, detail: "error \((error as NSError).code)"))
        }
        let message = result.message(id: fields["id"] as? String ?? "")
        NSLog("[IppokoMac] %@: %@ in %d ms", fields["op"] as? String ?? "?", (message["error"] as? String)?.nonEmpty ?? "ok",
              Int(Date().timeIntervalSince(started) * 1000))
        return message
    }

    /// A click held up by an app that hangs must not land after the user was told it didn't work.
    private func checkStillWanted() throws {
        guard Date() < deadline else { throw MacFailure(error: .failed, detail: "too late") }
    }

    private func perform(_ request: MacRequest) throws -> MacReply {
        switch request {
        case .readScreen: return .screen(try readScreen())
        case .click(let snapshot, let control, let kind): try click(snapshot, control, kind)
        case .scroll(let direction): try scroll(direction)
        case .pressKeys(let key): try pressKeys(key)
        case .typeText(let text): try type(text)
        case .media(let key): Input.press(key)
        case .menu(let item): return .matched(try useMenu(item))
        case .readOCR: return .screen(try readOCR())
        case .waitSettle(let maxMs):
            try ScreenVision.waitForSettle(maxMs: maxMs, preferredWindowFrame: frontWindowFrame, cursorPoint: Self.cursor, deadline: deadline)
        case .apps:
            let running = NSWorkspace.shared.runningApplications.filter { $0.activationPolicy == .regular }
            return .apps(front: frontApp?.localizedName ?? "", running: running.compactMap(Self.listed), installed: installed.list(),
                         windows: visibleWindows(), tabs: browserTabs.listOpenTabs(front: frontApp))
        case .openApp(let bundle): try open(bundle)
        case .quitApp(let bundle): try quit(bundle)
        case .openURL(let url, let reuseOnly):
            if browserTabs.openOrReuse(url, front: frontApp, reuseOnly: reuseOnly) { break }
            if reuseOnly { throw MacFailure(error: .notFound, detail: "no matching tab is open") }
            try checkStillWanted()
            try wait { NSWorkspace.shared.open(url, configuration: .init(), completionHandler: $0) }
        }
        return .done
    }

    // MARK: The front app

    private var frontApp: NSRunningApplication? {
        let front = NSWorkspace.shared.frontmostApplication
        return front?.bundleIdentifier == PrivacyShield.ownBundle ? lastFront.flatMap { $0.isTerminated ? nil : $0 } : front
    }

    private func isProtected(_ app: NSRunningApplication) -> Bool {
        PrivacyShield.isProtected(appName: app.localizedName ?? "", bundleID: app.bundleIdentifier ?? "")
    }

    private func checkNotProtected() throws {
        if let app = frontApp, isProtected(app) { throw MacFailure(error: .failed, detail: "protected app") }
    }

    private func cameToFront(_ app: NSRunningApplication) {
        guard app.bundleIdentifier != PrivacyShield.ownBundle else { return }
        lastFront = app
        askAhead(app)
    }

    private func askAhead(_ app: NSRunningApplication) {
        guard labels.isOn, MacPermission.isOn, !isProtected(app) else { return }
        let pid = app.processIdentifier
        if labels.isChromeBased(pid, bundle: app.bundleURL) {
            if let shown = AX.look(AXUIElementCreateApplication(pid)), shown.walk.web > 0 { return }
            if labels.ask(pid) { return askedForLabels[pid] = Date() }
        }
        // An app that is still starting doesn't answer yet.
        guard Date().timeIntervalSince(app.launchDate ?? .distantPast) < 15 else { return }
        queue.asyncAfter(deadline: .now() + 1) { [weak self] in
            if let self, self.lastFront == app, !app.isTerminated { self.askAhead(app) }
        }
    }

    /// Keys go to whatever is in front, so Ippoko's own window hands the front back first.
    private func bringForward() throws {
        guard NSWorkspace.shared.frontmostApplication?.bundleIdentifier == PrivacyShield.ownBundle else { return }
        guard let app = frontApp else { throw MacFailure(error: .noWindow) }
        DispatchQueue.main.async {
            NSApp.yieldActivation(to: app)
            app.activate()
        }
        guard Self.poll(for: 1, until: { NSWorkspace.shared.frontmostApplication == app }) else {
            throw MacFailure(error: .failed, detail: "Ippoko's own window stayed in front")
        }
    }

    /// Checks every 50 ms; false when `seconds` passed first.
    private static func poll(for seconds: TimeInterval, until done: () -> Bool) -> Bool {
        let end = Date().addingTimeInterval(seconds)
        while !done() {
            if Date() > end { return false }
            Thread.sleep(forTimeInterval: 0.05)
        }
        return true
    }

    // MARK: Reading

    private func readScreen() throws -> MacScreen {
        try checkNotProtected()
        guard let app = frontApp else { throw MacFailure(error: .noWindow) }
        let front = AX.frontWindow(AXUIElementCreateApplication(app.processIdentifier))
        guard let (window, walk) = look(app) else { throw MacFailure(error: .noWindow) }
        lastSnapshot += 1
        snapshots = snapshots.suffix(3) + [(lastSnapshot, app.processIdentifier, front, .ax(walk.controls))]
        NSLog("[IppokoMac] %@: %d elements, %d controls, %d texts%@", app.localizedName ?? "?", walk.read, walk.controls.count, walk.texts.count,
              walk.cut ? ", cut short" : "")
        return MacScreen(snapshot: lastSnapshot, app: app.localizedName ?? "", bundle: app.bundleIdentifier ?? "", window: window.title.oneLine(160),
                         labelled: walk.labelled, controls: walk.controls.map { ($0.kind, $0.name, Box($0.box)) }, texts: walk.texts)
    }

    /// Reads the window. A Chrome-based app takes up to about 2 s to build its labels after being asked, and then they
    /// come in parts, so they are read until two looks in a row agree.
    private func look(_ app: NSRunningApplication) -> (ElementInfo<AXUIElement>, ScreenWalk<AXUIElement>)? {
        let pid = app.processIdentifier, element = AXUIElementCreateApplication(pid)
        guard var shown = AX.look(element) else { return nil }
        guard labels.isChromeBased(pid, bundle: app.bundleURL) else { return shown }
        // A window without web content, such as an Open dialog, would otherwise cost the full wait on every read.
        if shown.walk.web == 0, Date().timeIntervalSince(askedForLabels[pid] ?? .distantPast) > 30, labels.ask(pid) { askedForLabels[pid] = Date() }
        let end = (askedForLabels[pid] ?? .distantPast).addingTimeInterval(3)
        var before = -1
        while Date() < end, shown.walk.web == 0 || shown.walk.web != before {
            before = shown.walk.web
            Thread.sleep(forTimeInterval: 0.1)
            shown = AX.look(element) ?? shown
        }
        return shown
    }

    // MARK: Acting

    private func click(_ snapshot: Int, _ control: Int, _ kind: ClickKind) throws {
        try checkNotProtected()
        guard let shot = snapshots.first(where: { $0.id == snapshot }) else {
            throw MacFailure(error: .changed, detail: "that screen is no longer remembered")
        }
        switch shot.targets {
        case .ax(let controls):
            guard controls.indices.contains(control) else {
                throw MacFailure(error: .changed, detail: "that screen is no longer remembered")
            }
            let was = controls[control]
            var walk = AX.walk()
            guard let now = walk.again(was) else { throw MacFailure(error: .changed, detail: "the control is gone or is something else now") }
            let point = ClickPoint.choose(now.box, target: now.element, at: AX.element(at:), parent: { AX.element($0, kAXParentAttribute) }, isControl: { element in
                let info = AX.info(element)
                return ControlKind(role: info.role, subrole: info.subrole, web: now.place.web) != nil && !info.isText(row: now.kind == .row, focused: false)
            })
            try checkStillWanted()
            // Pressing a button in an app the user has left can answer "done" while nothing happens.
            guard frontApp?.processIdentifier == shot.app else { throw MacFailure(error: .changed, detail: "another app is in front now") }
            guard AX.frontWindow(AXUIElementCreateApplication(shot.app)) == shot.window else {
                throw MacFailure(error: .changed, detail: "another window is in front now")
            }
            if let point { return Input.click(point, kind) }
            // Pressing a field doesn't put the cursor in it.
            guard kind == .click, now.kind != .field, AX.supportsPress(now.element) else { throw MacFailure(error: .covered) }
            let error = AXUIElementPerformAction(now.element, kAXPressAction as CFString)
            // A button that opens a menu answers only after the menu closes, so no answer in time is not a failure.
            guard error == .success || error == .cannotComplete else { throw MacFailure(error: .failed, detail: "press error \(error.rawValue)") }
        case .ocr(let hits):
            guard hits.indices.contains(control) else {
                throw MacFailure(error: .changed, detail: "that screen is no longer remembered")
            }
            let hit = hits[control]
            try bringForward()
            guard frontApp?.processIdentifier == shot.app,
                  AX.frontWindow(AXUIElementCreateApplication(shot.app)) == shot.window else {
                throw MacFailure(error: .changed, detail: "another window is in front now")
            }
            // The picture leaves protected apps and Ippoko out, and shows background windows too.
            guard let owner = AX.element(at: hit.center).flatMap(AX.app), !isProtected(owner) else {
                throw MacFailure(error: .failed, detail: "protected app")
            }
            guard owner.processIdentifier == shot.app else {
                throw MacFailure(error: .covered, detail: "another app is on top of it")
            }
            try checkStillWanted()
            Input.click(hit.center, kind)
        }
    }

    private func useMenu(_ item: String) throws -> String {
        try checkNotProtected()
        try bringForward()
        guard let app = frontApp else { throw MacFailure(error: .noWindow) }
        try checkStillWanted()
        return try menuBar.invoke(item, in: app)
    }

    private static var cursor: CGPoint? { CGEvent(source: nil)?.location }

    private var frontWindowFrame: CGRect? {
        guard let app = frontApp, let window = AX.frontWindow(AXUIElementCreateApplication(app.processIdentifier)) else { return nil }
        let box = AX.info(window).box
        return box.isEmpty ? nil : box
    }

    /// Reads the visible text in the front window via Vision OCR, for apps that don't expose every button to Accessibility.
    private func readOCR() throws -> MacScreen {
        try checkNotProtected()
        guard let app = frontApp, let window = AX.frontWindow(AXUIElementCreateApplication(app.processIdentifier)) else {
            throw MacFailure(error: .noWindow)
        }
        let info = AX.info(window)
        let windowFrame = info.box.isEmpty ? nil : info.box
        let hits = try ScreenVision.readTextOnScreen(preferredWindowFrame: windowFrame, cursorPoint: Self.cursor, deadline: deadline)
        lastSnapshot += 1
        snapshots = snapshots.suffix(3) + [(lastSnapshot, app.processIdentifier, window, .ocr(hits))]
        NSLog("[IppokoMac] %@: %d OCR texts", app.localizedName ?? "?", hits.count)
        return MacScreen(snapshot: lastSnapshot, app: app.localizedName ?? "", bundle: app.bundleIdentifier ?? "", window: info.title.oneLine(160),
                         labelled: !hits.isEmpty, controls: hits.map { (.label, $0.text, Box($0.box)) },
                         texts: hits.map { ScreenText(text: $0.text, box: Box($0.box)) })
    }

    private func pressKeys(_ key: KeyPress) throws {
        try checkNotProtected()
        try bringForward()
        try checkStillWanted()
        Input.press(key)
    }

    private func scroll(_ direction: ScrollDirection) throws {
        try checkNotProtected()
        try bringForward()
        guard let app = frontApp, let (window, walk) = AX.look(AXUIElementCreateApplication(app.processIdentifier)) else {
            throw MacFailure(error: .noWindow)
        }
        let area = walk.scrollAreas.max { $0.width * $0.height < $1.width * $1.height } ?? window.box
        try checkStillWanted()
        Input.scroll(over: CGPoint(x: area.midX, y: area.midY), direction.steps(height: area.height))
    }

    private func type(_ text: String) throws {
        // A password field has the keyboard, in whatever app.
        if IsSecureEventInputEnabled() { throw MacFailure(error: .noField, detail: "secure input active") }
        try checkNotProtected()
        try bringForward()
        guard let app = frontApp else { throw MacFailure(error: .noField) }
        let element = AXUIElementCreateApplication(app.processIdentifier)
        // Right after a click the app can take a moment to move the cursor. Loose letters are shortcuts in many apps.
        guard Self.poll(for: 0.6, until: { AX.element(element, kAXFocusedUIElementAttribute).map(AX.isEditableField) ?? false }) else {
            throw MacFailure(error: .noField)
        }
        try checkStillWanted()
        if IsSecureEventInputEnabled() { throw MacFailure(error: .noField, detail: "secure input active") }
        try checkNotProtected()
        guard frontApp?.processIdentifier == app.processIdentifier else { throw MacFailure(error: .changed, detail: "another app is in front now") }
        guard AX.element(element, kAXFocusedUIElementAttribute).map(AX.isEditableField) ?? false else { throw MacFailure(error: .noField) }
        Input.type(text, appName: app.localizedName ?? "")
    }

    // MARK: Apps

    private func visibleWindows(limit: Int = 12) -> [String] {
        guard let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] else {
            return []
        }
        var seen: Set<String> = []
        var result: [String] = []
        for info in list {
            guard (info[kCGWindowLayer as String] as? Int ?? 0) == 0,
                  (info[kCGWindowAlpha as String] as? Double ?? 1) > 0,
                  let owner = info[kCGWindowOwnerName as String] as? String, !owner.isEmpty,
                  let bounds = info[kCGWindowBounds as String] as? [String: Any],
                  (bounds["Width"] as? Double ?? 0) >= 100, (bounds["Height"] as? Double ?? 0) >= 100 else { continue }
            let pid = info[kCGWindowOwnerPID as String] as? pid_t ?? 0
            let bundle = pid > 0 ? (NSRunningApplication(processIdentifier: pid)?.bundleIdentifier ?? "") : ""
            if bundle == PrivacyShield.ownBundle || PrivacyShield.isProtected(appName: owner, bundleID: bundle) { continue }
            let title = (info[kCGWindowName as String] as? String ?? "").oneLine(60)
            let label = title.isEmpty ? owner : "\(owner): \(title)"
            guard seen.insert(label).inserted else { continue }
            result.append(label)
            if result.count >= limit { break }
        }
        return result
    }

    private static func listed(_ app: NSRunningApplication) -> MacApp? {
        guard let name = app.localizedName, let bundle = app.bundleIdentifier, bundle != PrivacyShield.ownBundle else { return nil }
        return MacApp(name: name, bundle: bundle)
    }

    private func open(_ bundle: String) throws {
        guard let url = NSWorkspace.shared.urlForApplication(withBundleIdentifier: bundle) else { throw MacFailure(error: .notFound, detail: "no such app") }
        try wait { NSWorkspace.shared.openApplication(at: url, configuration: .init(), completionHandler: $0) }
        _ = Self.poll(for: 1.5) { NSWorkspace.shared.frontmostApplication?.bundleIdentifier == bundle }  // keys may come next
    }

    /// An app that takes longer than this to start is on its way, which is all that was asked.
    private func wait(_ start: (@escaping (NSRunningApplication?, Error?) -> Void) -> Void) throws {
        let done = DispatchSemaphore(value: 0)
        var failure: NSError?
        start {
            failure = $1 as NSError?
            done.signal()
        }
        guard done.wait(timeout: .now() + 8) == .success, let failure else { return }
        throw MacFailure(error: .failed, detail: "\(failure.domain) \(failure.code)")  // its text can hold the address
    }

    static func canQuit(_ bundle: String) -> Bool { ![PrivacyShield.ownBundle, "com.apple.finder"].contains(bundle) }

    private func quit(_ bundle: String) throws {
        let running = NSRunningApplication.runningApplications(withBundleIdentifier: bundle)
        guard Self.canQuit(bundle), !running.isEmpty else { throw MacFailure(error: .notFound, detail: "no such app to quit") }
        running.forEach { $0.terminate() }
        guard Self.poll(for: 2, until: { running.allSatisfy(\.isTerminated) }) else { throw MacFailure(error: .stillOpen) }
    }
}

#if MAC_REQUEST_TOOL
/// For trying things on a real Mac: `swift build -Xswiftc -DMAC_REQUEST_TOOL`. Never in the app people run, where any
/// program could start it and click with Ippoko's permission.
extension MacControl {
    /// `--mac-request`: carries out the requests on standard input for real, one per line, without the bridge, orb, audio
    /// or brain, and writes each reply as a line. Start it with `open --stdin … --stdout …`, so macOS sees Ippoko itself.
    static func runFromStandardInput() -> Never {
        NSApplication.shared.setActivationPolicy(.prohibited)
        let control = MacControl()
        control.start()
        control.setComputerUse(true)
        DispatchQueue.global(qos: .userInitiated).async {
            while let line = readLine() {
                guard let request = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any] else { continue }
                let answer = control.queue.sync { control.answer(request, received: Date()) }
                guard let out = try? JSONSerialization.data(withJSONObject: answer) else { continue }
                FileHandle.standardOutput.write(out + Data("\n".utf8))
            }
            control.stop()
            exit(0)
        }
        NSApplication.shared.run()  // the front app is only kept current while the main thread runs
        exit(0)
    }
}
#endif

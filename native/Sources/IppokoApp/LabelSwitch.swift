import ApplicationServices
import Foundation

/// Chrome-based apps hide their web content from Accessibility until asked. This asks, and puts back what it switched.
final class LabelSwitch {
    /// Only Electron has the first, and it keeps reading 0 after it worked. The other Chrome-based apps take the second.
    private static let names = ["AXManualAccessibility", "AXEnhancedUserInterface"]

    private struct Turned: Hashable { let pid: pid_t, name: String }

    private let flag: (pid_t, String) -> Int?
    private let set: (pid_t, String, Bool) -> AXError
    /// Quitting puts the switches back from its own thread while the control queue may still be reading.
    private let lock = NSLock()
    private var on = false
    private var turned: Set<Turned> = []

    init(flag: @escaping (pid_t, String) -> Int? = { (AX.attribute(AXUIElementCreateApplication($0), $1) as? NSNumber)?.intValue },
         set: @escaping (pid_t, String, Bool) -> AXError = {
             let app = AXUIElementCreateApplication($0)
             AXUIElementSetMessagingTimeout(app, 2)  // an app can answer only after it built its labels
             return AXUIElementSetAttributeValue(app, $1 as CFString, $2 ? kCFBooleanTrue : kCFBooleanFalse)
         }) {
        (self.flag, self.set) = (flag, set)
    }

    var isOn: Bool { lock.withLock { on } }

    func start() { lock.withLock { on = true } }

    /// Asks the app to show its labels. False when it didn't answer, as while it is still starting.
    func ask(_ pid: pid_t) -> Bool {
        lock.withLock {
            guard on else { return false }
            for name in Self.names {
                guard let stood = flag(pid, name) else { continue }
                if stood != 0 { return true }
                let error = set(pid, name, true)
                turned.insert(Turned(pid: pid, name: name))
                return error != .cannotComplete
            }
            return false
        }
    }

    /// The app quit, and another one can get its process id.
    func forget(_ pid: pid_t) { lock.withLock { turned = turned.filter { $0.pid != pid } } }

    func stop() {
        lock.withLock {
            on = false
            for switched in turned { _ = set(switched.pid, switched.name, false) }
            turned = []
        }
    }

    /// Electron answers to a switch of its own. The others carry Chromium's page process: "Spotify Helper (Renderer).app".
    func isChromeBased(_ pid: pid_t, bundle: URL?) -> Bool {
        bundle.map(Self.hasPageProcess) == true || flag(pid, Self.names[0]) != nil
    }

    static func hasPageProcess(_ bundle: URL) -> Bool {
        func names(_ folder: URL) -> [String] { (try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? [] }
        let frameworks = bundle.appendingPathComponent("Contents/Frameworks"), inside = names(frameworks)
        let helpers = inside.filter { $0.hasSuffix(".framework") }.flatMap { names(frameworks.appendingPathComponent("\($0)/Helpers")) }
        return (inside + helpers).contains { $0.hasSuffix("(Renderer).app") }
    }
}

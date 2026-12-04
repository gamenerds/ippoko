import Darwin
import Foundation

/// Where Ippoko's code and the user's data live. The code root holds the Python package, its .venv and native/. In an
/// installed copy it is `<app home>/versions/<tag>`, and the updater switches versions by repointing
/// `<app home>/current`. The data home (config.toml, data/, models/) is the user's clone and never moves.
enum IppokoPaths {
    /// In `versions/<tag>/` when that version's backend never started (src/ippoko/updater.py reads it too).
    static let failedMarker = ".failed"
    static let appHome = ProcessInfo.processInfo.environment["IPPOKO_APP_HOME"]?.nonEmpty
        ?? NSHomeDirectory() + "/Library/Application Support/Ippoko"

    /// The checkout this app bundle sits in, with symlinks resolved: `current` is read once, at launch.
    private static let bundleRoot: String? = {
        var cur = Bundle.main.bundleURL.resolvingSymlinksInPath()
        for _ in 0..<6 {
            if isCheckout(cur) { return cur.path }
            let parent = cur.deletingLastPathComponent()
            if parent.path == cur.path { break }
            cur = parent
        }
        return nil
    }()

    /// The release tag of an installed copy; nil when running from a development checkout.
    static let installedTag: String? = {
        guard let root = bundleRoot.map(URL.init(fileURLWithPath:)) else { return nil }
        let versions = URL(fileURLWithPath: appHome + "/versions").resolvingSymlinksInPath()
        return root.deletingLastPathComponent().path == versions.path ? root.lastPathComponent : nil
    }()

    static let dataHome: String = {
        if let env = ProcessInfo.processInfo.environment["IPPOKO_HOME"]?.nonEmpty { return env }
        if installedTag == nil, let root = bundleRoot { return root }
        let cwd = URL(fileURLWithPath: FileManager.default.currentDirectoryPath).standardizedFileURL
        return isCheckout(cwd) ? cwd.path : NSHomeDirectory() + "/code/ippoko"
    }()

    static let codeRoot: String = bundleRoot ?? dataHome

    private static func isCheckout(_ url: URL) -> Bool {
        let fm = FileManager.default
        return fm.fileExists(atPath: url.appendingPathComponent("pyproject.toml").path)
            && fm.fileExists(atPath: url.appendingPathComponent("src/ippoko").path)
    }

    /// Share-locks `versions/<tag>/.inuse` until the process exits, so the updater's cleanup, which needs that lock
    /// exclusively, never deletes the version this app runs from.
    static func holdRunningVersion() {
        guard let tag = installedTag else { return }
        let fd = open("\(appHome)/versions/\(tag)/.inuse", O_RDONLY | O_CREAT | O_CLOEXEC, 0o600)
        if fd >= 0 { flock(fd, LOCK_SH) }
    }

    /// Points `current` back at `versions/<tag>` with one rename, holding the updater's lock. False when that version
    /// isn't complete or the switch failed.
    static func switchCurrent(to tag: String) -> Bool {
        guard FileManager.default.fileExists(atPath: "\(appHome)/versions/\(tag)/.ready") else { return false }
        let fd = open(appHome + "/.lock", O_RDWR | O_CREAT | O_CLOEXEC, 0o600)
        guard fd >= 0 else { return false }
        defer { close(fd) }
        flock(fd, LOCK_EX)
        let tmp = appHome + "/current.tmp"
        unlink(tmp)
        return symlink("versions/" + tag, tmp) == 0 && rename(tmp, appHome + "/current") == 0
    }
}

/// A broken Python can't roll itself back, so after a relaunch into an update the app gives the new version's backend
/// 90 seconds to connect. If it never does, `current` goes back to the version the update came from and the app
/// relaunches into it.
enum UpdateWatchdog {
    static let deadline: TimeInterval = 90

    static func arm(updatedFrom tag: String, backendConnected: @escaping () -> Bool, relaunch: @escaping () -> Void) {
        guard let failed = IppokoPaths.installedTag else { return }
        DispatchQueue.main.asyncAfter(deadline: .now() + deadline) {
            guard !backendConnected() else { return }
            NSLog("[IppokoApp] %@ never connected its Python backend; rolling back to %@", failed, tag)
            DispatchQueue.global(qos: .userInitiated).async {
                let switched = IppokoPaths.switchCurrent(to: tag)
                DispatchQueue.main.async {
                    guard switched else { return NSLog("[IppokoApp] Rolling back to %@ failed", tag) }
                    // The updater skips a version marked so, instead of offering "Restart to Update" for it again.
                    FileManager.default.createFile(atPath: "\(IppokoPaths.appHome)/versions/\(failed)/\(IppokoPaths.failedMarker)", contents: nil)
                    notify(title: "Ippoko — Update Failed", body: "\(failed) didn't start, so Ippoko went back to \(tag).")
                    relaunch()
                }
            }
        }
    }

    /// The same banner the Python side posts for a failed update.
    private static func notify(title: String, body: String) {
        func quoted(_ s: String) -> String { "\"" + s.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "\"", with: "\\\"") + "\"" }
        let task = Process()
        task.executableURL = URL(fileURLWithPath: "/usr/bin/osascript")
        task.arguments = ["-e", "display notification \(quoted(body)) with title \(quoted(title))"]
        try? task.run()
    }
}

import Darwin
import Foundation
import IppokoUpdateCore

/// Where Ippoko's code and the user's data live. The code root holds the Python package, its .venv and native/. In an
/// installed copy it is `<app home>/versions/<tag>`, and the updater switches versions by repointing
/// `<app home>/current`. The data home (config.toml, data/, models/) is the user's clone and never moves.
enum IppokoPaths {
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

    /// The tag `current` or `previous` points at.
    static func linked(_ link: String) -> String? {
        (try? FileManager.default.destinationOfSymbolicLink(atPath: "\(appHome)/\(link)")).map { ($0 as NSString).lastPathComponent }
    }

    static func markers(_ tag: String) -> VersionMarkers {
        let dir = "\(appHome)/versions/\(tag)/"
        let files: [(String, VersionMarkers)] = [(".ready", .ready), (".good", .good), (".failed", .failed)]
        return VersionMarkers(files.filter { FileManager.default.fileExists(atPath: dir + $0.0) }.map(\.1))
    }
}

/// A broken Python can't roll itself back. A version is on trial until its daemon comes fully online and writes `.good`.
/// If it still hasn't 90 seconds after launch, the app marks it `.failed`, points `current` back at `previous` and
/// relaunches into it.
enum UpdateWatchdog {
    static let deadline: TimeInterval = 90

    static func armIfOnTrial(relaunch: @escaping () -> Void) {
        guard let running = IppokoPaths.installedTag, rollbackTarget(from: running) != nil else { return }
        NSLog("[IppokoApp] %@ is on trial until its brain comes online", running)
        DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + deadline) {
            guard let back = rollBack(from: running) else { return }
            DispatchQueue.main.async {
                notify(title: "Ippoko — Update Failed", body: "\(running) didn't start, so Ippoko went back to \(back).")
                relaunch()
            }
        }
    }

    private static func rollbackTarget(from running: String) -> String? {
        let previous = IppokoPaths.linked("previous")
        return UpdateTrial.rollbackTarget(running: running, markers: IppokoPaths.markers(running), current: IppokoPaths.linked("current"),
                                          previous: previous, previousMarkers: previous.map(IppokoPaths.markers) ?? [])
    }

    /// Decides again under the updater's lock, so an install, rollback or `.good` since launch wins. Returns the version
    /// `current` now points at, or nil when it did nothing.
    private static func rollBack(from running: String) -> String? {
        let home = IppokoPaths.appHome
        let fd = open(home + "/.lock", O_RDWR | O_CREAT | O_CLOEXEC, 0o600)
        guard fd >= 0 else { return nil }
        defer { close(fd) }
        flock(fd, LOCK_EX)
        guard let back = rollbackTarget(from: running) else { return nil }
        NSLog("[IppokoApp] %@ never brought its brain online; rolling back to %@", running, back)
        // The updater skips a version marked so, instead of offering "Restart to Update" for it again.
        FileManager.default.createFile(atPath: "\(home)/versions/\(running)/.failed", contents: nil)
        let tmp = home + "/current.tmp"
        unlink(tmp)
        guard symlink("versions/" + back, tmp) == 0, rename(tmp, home + "/current") == 0 else {
            NSLog("[IppokoApp] Rolling back to %@ failed: %s", back, strerror(errno))
            return nil
        }
        return back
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

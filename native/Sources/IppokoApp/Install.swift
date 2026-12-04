import Darwin
import Foundation
import IppokoUpdateCore

/// Where Ippoko's code and the user's data live. The code root holds the Python package, its .venv and native/. In an
/// installed copy it is `<app home>/versions/<tag>`, and the updater switches versions by repointing
/// `<app home>/current`. The data home (config.toml, data/, models/) is the user's clone and never moves; installing
/// records it in `<app home>/data-home`.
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
        if installedTag != nil, let recorded = try? String(contentsOfFile: appHome + "/data-home", encoding: .utf8),
           let path = recorded.trimmingCharacters(in: .whitespacesAndNewlines).nonEmpty { return path }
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
        VersionMarkers(files: Set((try? FileManager.default.contentsOfDirectory(atPath: "\(appHome)/versions/\(tag)")) ?? []))
    }

    static var failedPath: String { appHome + "/failed" }

    static func failedVersions() -> Set<String> {
        FailedVersions.parse((try? String(contentsOfFile: failedPath, encoding: .utf8)) ?? "")
    }
}

/// A broken Python can't roll itself back. A version is on trial until its daemon comes fully online and writes `.good`.
/// Once the trial is over without it (the backend crashed `UpdateTrial.crashLimit` times, or `UpdateTrial.timeLimit`
/// passed), the app adds the version to the failed list, points `current` back at `previous` and relaunches into it.
/// Everything here runs on the main thread except the rollback itself, which waits for the updater's lock.
enum UpdateWatchdog {
    /// `launched` is system uptime, which a clock change can't move.
    private static var trial: (running: String, launched: TimeInterval, relaunch: () -> Void)?
    private static var crashes = 0

    static func armIfOnTrial(relaunch: @escaping () -> Void) {
        guard let running = IppokoPaths.installedTag, rollbackTarget(from: running) != nil else { return }
        NSLog("[IppokoApp] %@ is on trial until its brain comes online", running)
        trial = (running, ProcessInfo.processInfo.systemUptime, relaunch)
        DispatchQueue.main.asyncAfter(deadline: .now() + UpdateTrial.timeLimit) { considerRollback() }
    }

    /// Counted from BridgeServer relaunching the backend after it exited.
    static func backendExited() {
        guard trial != nil else { return }
        crashes += 1
        considerRollback()
    }

    private static func considerRollback() {
        guard let (running, launched, relaunch) = trial else { return }
        let crashes = crashes
        DispatchQueue.global(qos: .utility).async {
            guard let back = rollBack(from: running, crashes: crashes, launched: launched) else { return }
            DispatchQueue.main.async {
                notify(title: "Ippoko — Update Failed", body: "\(running) didn't start, so Ippoko went back to \(back).")
                relaunch()
            }
        }
    }

    private static func rollbackTarget(from running: String) -> String? {
        let previous = IppokoPaths.linked("previous")
        return UpdateTrial.rollbackTarget(running: running, markers: IppokoPaths.markers(running), current: IppokoPaths.linked("current"),
                                          previous: previous, previousMarkers: previous.map(IppokoPaths.markers) ?? [],
                                          failed: IppokoPaths.failedVersions())
    }

    /// Decides again under the updater's lock, so an install, rollback or `.good` since launch wins. Returns the version
    /// `current` now points at, or nil when it did nothing.
    private static func rollBack(from running: String, crashes: Int, launched: TimeInterval) -> String? {
        let home = IppokoPaths.appHome
        let fd = open(home + "/.lock", O_RDWR | O_CREAT | O_CLOEXEC, 0o600)
        guard fd >= 0 else { return nil }
        defer { close(fd) }
        flock(fd, LOCK_EX)
        guard UpdateTrial.isOver(crashes: crashes, elapsed: ProcessInfo.processInfo.systemUptime - launched),
              let back = rollbackTarget(from: running) else { return nil }
        NSLog("[IppokoApp] %@ never brought its brain online (%d crashes); rolling back to %@", running, crashes, back)
        // The updater skips a version on this list, instead of offering "Restart to Update" for it again.
        let failed = (try? String(contentsOfFile: IppokoPaths.failedPath, encoding: .utf8)) ?? ""
        do {
            try FailedVersions.adding(running, to: failed).write(toFile: IppokoPaths.failedPath, atomically: true, encoding: .utf8)
        } catch {
            NSLog("[IppokoApp] Couldn't record %@ as failed: %@", running, error.localizedDescription)
        }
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

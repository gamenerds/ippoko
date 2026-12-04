import Darwin
import Foundation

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
}

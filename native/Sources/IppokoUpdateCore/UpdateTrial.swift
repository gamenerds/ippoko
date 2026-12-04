import Foundation

/// The marker files in `versions/<tag>/`, all written by src/ippoko/updater.py: `.staging` while a version is built,
/// `.ready` once it is complete and `.good` once its daemon is fully online.
public struct VersionMarkers: OptionSet, Sendable {
    public let rawValue: Int
    public init(rawValue: Int) { self.rawValue = rawValue }

    public static let ready = VersionMarkers(rawValue: 1)
    public static let good = VersionMarkers(rawValue: 2)

    /// From the names of the files in a version's dir. A version still `.staging` isn't ready, whatever else it holds.
    public init(files: Set<String>) {
        self = []
        if files.contains(".ready") && !files.contains(".staging") { insert(.ready) }
        if files.contains(".good") { insert(.good) }
    }
}

/// `<app home>/failed`: the versions the app rolled back from, one tag per line. The updater never activates them again.
public enum FailedVersions {
    public static func parse(_ text: String) -> Set<String> {
        Set(text.split(whereSeparator: \.isWhitespace).map(String.init))
    }

    /// The file's text with `tag` added once.
    public static func adding(_ tag: String, to text: String) -> String {
        if parse(text).contains(tag) { return text }
        return text + (text.isEmpty || text.hasSuffix("\n") ? "" : "\n") + tag + "\n"
    }
}

/// A version is on trial until it has `.good`.
public enum UpdateTrial {
    public static let crashLimit = 3
    public static let timeLimit: TimeInterval = 10 * 60

    /// Whether a version still on trial has had its chance: its backend exited `crashLimit` times since launch, or
    /// `timeLimit` passed. A healthy version downloading a big model at startup neither crashes nor takes that long.
    public static func isOver(crashes: Int, elapsed: TimeInterval) -> Bool {
        crashes >= crashLimit || elapsed >= timeLimit
    }

    /// The version to go back to if the running one is still on trial: `current` still points at it, it has no `.good`,
    /// and `previous` is complete and never failed. The app asks at launch and again, with fresh reads, once the trial
    /// is over.
    public static func rollbackTarget(running: String, markers: VersionMarkers, current: String?, previous: String?,
                                      previousMarkers: VersionMarkers, failed: Set<String>) -> String? {
        guard current == running, !markers.contains(.good), let previous, previous != running,
              previousMarkers.contains(.ready), !failed.contains(previous) else { return nil }
        return previous
    }
}

/// The tag next to a release in What's New.
public enum ReleaseBadge: Equatable, Sendable {
    case installed, didntStart, available, new

    /// `offered` is the version the update row offers, `failed` the ones the app rolled back from, `updatedFrom` the
    /// version an update just came from.
    public static func of(_ version: String, current: String, offered: String?, failed: [String], updatedFrom: String?) -> ReleaseBadge? {
        if version == current { return .installed }
        if failed.contains(version) { return .didntStart }
        if version == offered { return .available }
        if let from = updatedFrom, key(from).lexicographicallyPrecedes(key(version)),
           key(version).lexicographicallyPrecedes(key(current)) { return .new }
        return nil
    }

    /// `v1.2.3` → [1, 2, 3], so versions compare in numeric order.
    static func key(_ version: String) -> [Int] { version.drop { $0 == "v" }.split(separator: ".").map { Int($0) ?? 0 } }
}

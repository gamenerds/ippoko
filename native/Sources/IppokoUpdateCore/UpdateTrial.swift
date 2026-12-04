/// The marker files in `versions/<tag>/`: src/ippoko/updater.py writes `.ready` once a version is built and `.good` once
/// its daemon is fully online; the app writes `.failed` when it rolls back from a version that never got `.good`.
public struct VersionMarkers: OptionSet, Sendable {
    public let rawValue: Int
    public init(rawValue: Int) { self.rawValue = rawValue }

    public static let ready = VersionMarkers(rawValue: 1)
    public static let good = VersionMarkers(rawValue: 2)
    public static let failed = VersionMarkers(rawValue: 4)
}

/// A version is on trial until it has `.good`.
public enum UpdateTrial {
    /// The version to go back to if the running one is still on trial: `current` still points at it, it has no `.good`,
    /// and `previous` is complete and never failed. The app asks at launch and again, with fresh reads, at the deadline.
    public static func rollbackTarget(running: String, markers: VersionMarkers, current: String?, previous: String?,
                                      previousMarkers: VersionMarkers) -> String? {
        guard current == running, !markers.contains(.good), let previous, previous != running,
              previousMarkers.contains(.ready), !previousMarkers.contains(.failed) else { return nil }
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

/// Work hours as the orb shows them: a compact 12-hour clock, `09:00`–`20:00` as `9:00` over `8:00`.
public enum WorkHoursDisplay {
    /// Strict `HH:MM` in, `h:mm` out, with no leading zero and no AM/PM. Nil for anything else.
    public static func compactClock(_ hhmm: String) -> String? {
        let parts = hhmm.split(separator: ":", omittingEmptySubsequences: false)
        guard parts.count == 2, parts.allSatisfy({ $0.count == 2 && $0.allSatisfy { ("0"..."9").contains($0) } }),
              let hour = Int(parts[0]), let minute = Int(parts[1]), (0...23).contains(hour), (0...59).contains(minute) else { return nil }
        return "\(hour % 12 == 0 ? 12 : hour % 12):\(parts[1])"
    }

    public static func labels(enabled: Bool, start: String, end: String) -> (start: String, end: String)? {
        guard enabled, let start = compactClock(start), let end = compactClock(end) else { return nil }
        return (start, end)
    }
}

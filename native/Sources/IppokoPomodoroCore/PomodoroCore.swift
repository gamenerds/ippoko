import Foundation

public enum PomodoroPhase: String, Equatable, Decodable, Sendable {
    case idle, work, `break`
}

public enum PomodoroStatus: String, Equatable, Decodable, Sendable {
    case idle, running, paused
}

/// The backend's timer, as the `pomodoro` field of a `state` message (decoded with `.convertFromSnakeCase`).
/// `endsAt` is Unix epoch seconds and set only while running; `remainingSec` is the frozen value otherwise.
public struct PomodoroSnapshot: Equatable, Decodable, Sendable {
    public static let minuteRange = 1...60

    public var phase: PomodoroPhase
    public var status: PomodoroStatus
    public var workMinutes: Int
    public var breakMinutes: Int
    public var totalSec: Int
    public var remainingSec: Int
    public var endsAt: Double?
    public var completed: Int

    public init(phase: PomodoroPhase = .idle, status: PomodoroStatus = .idle, workMinutes: Int = 15, breakMinutes: Int = 5,
                totalSec: Int = 0, remainingSec: Int = 0, endsAt: Double? = nil, completed: Int = 0) {
        (self.phase, self.status, self.workMinutes, self.breakMinutes) = (phase, status, workMinutes, breakMinutes)
        (self.totalSec, self.remainingSec, self.endsAt, self.completed) = (totalSec, remainingSec, endsAt, completed)
    }

    private enum CodingKeys: String, CodingKey {
        case phase, status, workMinutes, breakMinutes, totalSec, remainingSec, endsAt, completed
    }

    /// Forgiving: a missing key, an unknown phase or a wrong type falls back to the default, so a newer or broken
    /// backend never drops the whole `state` message this rides on.
    public init(from decoder: Decoder) throws {
        self.init()
        guard let c = try? decoder.container(keyedBy: CodingKeys.self) else { return }
        func value<T: Decodable>(_ key: CodingKeys, _ fallback: T) -> T { ((try? c.decodeIfPresent(T.self, forKey: key)) ?? nil) ?? fallback }
        phase = PomodoroPhase(rawValue: value(.phase, "")) ?? phase
        status = PomodoroStatus(rawValue: value(.status, "")) ?? status
        workMinutes = value(.workMinutes, workMinutes)
        breakMinutes = value(.breakMinutes, breakMinutes)
        totalSec = value(.totalSec, totalSec)
        remainingSec = value(.remainingSec, remainingSec)
        endsAt = value(.endsAt, endsAt)
        completed = value(.completed, completed)
    }

    public var isActive: Bool { status != .idle }

    public func minutes(for phase: PomodoroPhase) -> Int { phase == .break ? breakMinutes : workMinutes }

    public func remainingSeconds(at now: TimeInterval) -> Int {
        switch status {
        case .idle: return 0
        case .paused: return remainingSec
        case .running: return endsAt.map { max(0, Int(ceil($0 - now))) } ?? remainingSec
        }
    }

    public func progress(at now: TimeInterval) -> Double {
        guard isActive, totalSec > 0 else { return 0 }
        return min(1, max(0, Double(remainingSeconds(at: now)) / Double(totalSec)))
    }

    public static func formatCountdown(_ seconds: Int) -> String {
        let s = max(0, seconds)
        return String(format: "%02d:%02d", s / 60, s % 60)
    }

    /// The status item's title: `14:32` for focus, `☕ 04:58` for a break, `⏸ ` in front while paused; nil when idle.
    public func menuBarLabel(at now: TimeInterval) -> String? {
        guard isActive else { return nil }
        let clock = Self.formatCountdown(remainingSeconds(at: now))
        return (status == .paused ? "⏸ " : "") + (phase == .break ? "☕ " : "") + clock
    }

    /// The optimistic result of `command`, shown until the backend echoes its own state.
    public func applying(_ command: PomodoroCommand, now: TimeInterval) -> PomodoroSnapshot {
        var next = self
        switch command {
        case let .start(phase, minutes):
            guard phase != .idle else { return self }
            let sec = Self.clamp(minutes) * 60
            (next.phase, next.status, next.totalSec, next.remainingSec, next.endsAt) = (phase, .running, sec, sec, now + Double(sec))
        case .pause:
            guard status == .running else { return self }
            (next.status, next.remainingSec, next.endsAt) = (.paused, remainingSeconds(at: now), nil)
        case .resume:
            guard status == .paused else { return self }
            (next.status, next.endsAt) = (.running, now + Double(remainingSec))
        case .stop:
            return PomodoroSnapshot(workMinutes: workMinutes, breakMinutes: breakMinutes, completed: completed)
        case .skip:
            switch phase {
            case .idle: return self
            case .work: return applying(.start(phase: .break, minutes: breakMinutes), now: now)
            case .break: return applying(.stop, now: now)
            }
        case let .setRemaining(minutes):
            guard isActive else { return self }
            let sec = Self.clamp(minutes) * 60, elapsed = max(0, totalSec - remainingSeconds(at: now))
            (next.totalSec, next.remainingSec) = (elapsed + sec, sec)
            next.endsAt = status == .running ? now + Double(sec) : nil
        case let .setDefault(phase, minutes):
            if phase == .work { next.workMinutes = Self.clamp(minutes) }
            if phase == .break { next.breakMinutes = Self.clamp(minutes) }
        }
        return next
    }

    static func clamp(_ minutes: Int) -> Int { min(max(minutes, minuteRange.lowerBound), minuteRange.upperBound) }
}

/// What the app asks of the backend's timer, and the control message that carries it.
public enum PomodoroCommand: Equatable, Sendable {
    case start(phase: PomodoroPhase, minutes: Int)
    case pause, resume, stop, skip
    /// Turn the running (or paused) timer to `minutes` left.
    case setRemaining(minutes: Int)
    /// The length a phase starts with.
    case setDefault(phase: PomodoroPhase, minutes: Int)

    public var wireType: String {
        switch self {
        case .start: return "pomodoro_start"
        case .pause: return "pomodoro_pause"
        case .resume: return "pomodoro_resume"
        case .stop: return "pomodoro_stop"
        case .skip: return "pomodoro_skip"
        case .setRemaining, .setDefault: return "pomodoro_set"
        }
    }

    public var wireFields: [String: AnyHashable] {
        switch self {
        case let .start(phase, minutes): return ["phase": phase.rawValue, "minutes": PomodoroSnapshot.clamp(minutes)]
        case .pause, .resume, .stop, .skip: return [:]
        case let .setRemaining(minutes): return ["minutes": PomodoroSnapshot.clamp(minutes)]
        case let .setDefault(phase, minutes):
            return phase == .idle ? [:] : ["\(phase.rawValue)_minutes": PomodoroSnapshot.clamp(minutes)]
        }
    }
}

/// A 60-minute rotary dial: 12 o'clock is 0°, clockwise is positive, 6° per minute.
public enum PomodoroDialMath {
    public static func angleDegrees(forMinutes minutes: Int) -> Double { Double(PomodoroSnapshot.clamp(minutes)) * 6 }

    public static func angleDegrees(forSeconds seconds: Int) -> Double { Double(min(max(seconds, 0), 3600)) / 10 }

    /// `0..<360` clockwise from 12 o'clock, for a vector from the dial's center in SwiftUI coordinates (+y is down).
    public static func rawAngleDegrees(dx: Double, dy: Double) -> Double {
        let degrees = atan2(dx, -dy) * 180 / .pi
        let normalized = degrees < 0 ? degrees + 360 : degrees
        return normalized >= 360 ? 0 : normalized
    }

    /// The minute under the pointer. The knob has hard stops at 1 and 60: swinging past 12 o'clock from either end
    /// holds at that end instead of jumping to the other.
    public static func minutes(forPoint dx: Double, dy: Double, previousMinutes: Int) -> Int {
        let angle = rawAngleDegrees(dx: dx, dy: dy)
        if previousMinutes >= 50 && angle < 30 { return 60 }
        if previousMinutes <= 10 && angle >= 330 { return 1 }
        return PomodoroSnapshot.clamp(Int((angle / 6).rounded()))
    }

    /// How many minute detents a turn crossed, one haptic click each.
    public static func dialTickDelta(from oldMinutes: Int, to newMinutes: Int) -> Int { abs(newMinutes - oldMinutes) }
}

import Foundation

/// Mouth movement for a clip of Ippoko's own speech. Microphone audio never comes through here.
public struct LipFrames: Equatable {
    public static let frameRate = 30.0
    /// RMS that counts as a fully open mouth.
    private static let loudSpeech: Float = 0.16
    private static let silence: Float = 0.012
    /// Zero crossings per second that count as a fully bright sound, such as "ee" or "s".
    private static let brightCrossings: Float = 4500

    /// `[open, bright, open, bright, …]`, each 0...1. A dull vowel such as "oo" has a low `bright`.
    public let values: [Float]

    public init(samples: [Float], sampleRate: Double) {
        let hop = max(1, Int(sampleRate / Self.frameRate))
        values = stride(from: 0, to: samples.count, by: hop).flatMap { start -> [Float] in
            let window = samples[start..<min(start + hop, samples.count)]
            let rms = (window.reduce(0) { $0 + $1 * $1 } / Float(window.count)).squareRoot()
            let crossings = zip(window, window.dropFirst()).reduce(0) { $0 + (($1.0 < 0) != ($1.1 < 0) ? 1 : 0) }
            let open = min(1, max(0, rms - Self.silence) / Self.loudSpeech)
            let bright = min(1, Float(crossings) / Float(window.count) * Float(sampleRate) / Self.brightCrossings)
            return [open.squareRoot(), bright]
        }
    }
}

/// Works out when each queued clip is heard. Clips play back to back, so a clip starts when the ones before it end.
public struct SpeechTimeline {
    /// Typical time from handing a clip over to hearing it on speakers or wired headphones.
    public static let outputLatency = 0.08
    /// A clip reported done this much before its end was interrupted or never played.
    private static let cutShortMargin = 0.25

    private var ends: [String: TimeInterval] = [:]
    private var pausedAt: TimeInterval?

    public init() {}

    public var isPaused: Bool { pausedAt != nil }

    /// Seconds until the clip is heard.
    public mutating func enqueue(id: String, duration: TimeInterval, now: TimeInterval) -> TimeInterval {
        let base = pausedAt ?? now
        let start = max(base + Self.outputLatency, ends.values.max() ?? 0)
        ends[id] = start + duration
        return start - now
    }

    public mutating func pause(at now: TimeInterval) {
        guard pausedAt == nil, !ends.isEmpty else { return }
        pausedAt = now
    }

    public mutating func resume(at now: TimeInterval) {
        guard let paused = pausedAt else { return }
        pausedAt = nil
        let shift = max(0, now - paused)
        guard shift > 0 else { return }
        for (id, end) in ends where end > paused { ends[id] = end + shift }
    }

    public mutating func stopAll() {
        ends.removeAll()
        pausedAt = nil
    }

    /// True when playback was cut short, which drops everything queued with it.
    public mutating func finished(id: String, now: TimeInterval) -> Bool {
        let effectiveNow = pausedAt.map { min(now, $0) } ?? now
        guard let end = ends.removeValue(forKey: id) else { return false }
        if ends.isEmpty { pausedAt = nil }
        guard effectiveNow < end - Self.cutShortMargin else { return false }
        ends.removeAll()
        pausedAt = nil
        return true
    }
}

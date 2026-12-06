import Foundation

public struct PlaybackClip: Equatable {
    public let id: String, sampleRate: Double, samples: [Float]

    public init(id: String, sampleRate: Double, samples: [Float]) {
        self.id = id
        self.sampleRate = sampleRate
        self.samples = samples
    }
}

/// Original PCM is retained until completion. Only the head can be partially heard.
public struct PlaybackQueue {
    private var clips: [PlaybackClip] = []
    private var playedSamples = 0
    private var playingSince: TimeInterval?

    public init() {}

    public var isEmpty: Bool { clips.isEmpty }
    public var isPlaying: Bool { playingSince != nil }
    public var count: Int { clips.count }

    public mutating func enqueue(_ clip: PlaybackClip, playing: Bool, now: TimeInterval) {
        if clips.isEmpty && playing { playingSince = now }
        clips.append(clip)
    }

    public mutating func markCompleted(id: String, now: TimeInterval) -> Bool {
        guard let index = clips.firstIndex(where: { $0.id == id }) else { return false }
        clips.remove(at: index)
        if index == 0 {
            playedSamples = 0
            if playingSince != nil { playingSince = clips.isEmpty ? nil : now }
        }
        return true
    }

    public mutating func pause(at now: TimeInterval, rewind: TimeInterval = 0.25) -> [String] {
        guard let start = playingSince else { return [] }
        playingSince = nil
        var elapsed = max(0, now - start - rewind)
        var finished: [String] = []
        while elapsed > 0, let head = clips.first {
            let remaining = Double(head.samples.count - playedSamples) / head.sampleRate
            if remaining - elapsed >= 0.05 {
                playedSamples += Int(elapsed * head.sampleRate)
                break
            }
            finished.append(clips.removeFirst().id)
            playedSamples = 0
            elapsed -= remaining
        }
        return finished
    }

    public mutating func resume(at now: TimeInterval) -> [PlaybackClip] {
        markPlaying(at: now)
        return remainingClips
    }

    public var remainingClips: [PlaybackClip] {
        guard playedSamples > 0, let head = clips.first else { return clips }
        var samples = Array(head.samples.dropFirst(playedSamples))
        let fade = Int(min(Double(samples.count), ceil(head.sampleRate * 0.01)))
        for i in 0..<fade { samples[i] *= Float(i) / Float(fade) }
        return [PlaybackClip(id: head.id, sampleRate: head.sampleRate, samples: samples)] + clips.dropFirst()
    }

    /// The current worker resumed its own buffers in place. The host only needs to restart its clock.
    public mutating func markPlaying(at now: TimeInterval) {
        playingSince = clips.isEmpty ? nil : now
    }

    public mutating func clear() -> [String] {
        let ids = clips.map(\.id)
        self = PlaybackQueue()
        return ids
    }
}

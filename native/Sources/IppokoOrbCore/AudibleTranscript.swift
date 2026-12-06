import Foundation

public enum TranscriptDisplayMode: Equatable { case audibleOnly, showAll }

/// One reply as the user hears it: the full text the model returned, and the spoken clips that reveal it word by word
/// in time with the audio. Times are seconds on one monotonic clock (`systemUptime`).
public struct AudibleTranscript: Equatable {
    public enum ClipPhase: Equatable {
        case scheduled, completed
        /// Playback ended at this time; the clip stays revealed up to there.
        case stoppedAt(TimeInterval)
    }

    public struct Clip: Equatable {
        public let id: String, text: String
        /// `activeStart...activeEnd` is when speech is audible, inside `startTime...endTime` when the clip plays.
        public let startTime, activeStart, activeEnd, endTime: TimeInterval
        public var phase: ClipPhase
    }

    /// A clip reported done this much before its end was interrupted or never played.
    private static let cutShortMargin = 0.25
    /// How long past its end a clip still counts as playing when its done report is late.
    private static let playbackGrace = 0.1
    private static let speechRMS: Float = 0.012
    private static let rmsWindow = 0.02

    public private(set) var replyId = ""
    public private(set) var fullText = ""
    public private(set) var mode: TranscriptDisplayMode = .audibleOnly
    public private(set) var clips: [Clip] = []
    private var pausedAt: TimeInterval?

    public init() {}

    private init(mode: TranscriptDisplayMode) { self.mode = mode }

    /// A reply from before a restart, all of it already heard.
    public static func seeded(_ text: String) -> AudibleTranscript {
        var transcript = AudibleTranscript()
        transcript.fullText = text
        if !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            transcript.clips = [Clip(id: "", text: text, startTime: 0, activeStart: 0, activeEnd: 0, endTime: 0, phase: .completed)]
        }
        return transcript
    }

    public var hasReply: Bool { !fullText.isEmpty || !clips.isEmpty }

    /// Forgets the reply and its clips; the display mode stays.
    public mutating func clearReply() {
        self = AudibleTranscript(mode: mode)
    }

    public mutating func receiveFullText(replyId: String, text: String) {
        let newReply = replyId.isEmpty ? !text.hasPrefix(fullText) : replyId != self.replyId
        if newReply { startReply(replyId) }
        fullText = text
    }

    public mutating func enqueueClip(id: String, replyId: String, text: String, startTime: TimeInterval, duration: TimeInterval,
                                     activeWindow: (start: TimeInterval, end: TimeInterval)? = nil) {
        guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
        if !replyId.isEmpty && replyId != self.replyId { startReply(replyId) }
        let window = activeWindow ?? (0, duration)
        let activeStart = min(max(0, window.start), duration), activeEnd = min(max(activeStart, window.end), duration)
        clips.append(Clip(id: id, text: text, startTime: startTime, activeStart: startTime + activeStart, activeEnd: startTime + activeEnd,
                          endTime: startTime + duration, phase: .scheduled))
    }

    /// A sentence spoken by a voice that reports no timing (macOS `say`): heard whole as soon as it is reported.
    public mutating func receiveAudibleChunk(replyId: String, text: String) {
        guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
        if !replyId.isEmpty && replyId != self.replyId { startReply(replyId) }
        clips.append(Clip(id: "", text: text, startTime: 0, activeStart: 0, activeEnd: 0, endTime: 0, phase: .completed))
    }

    /// A clip that ends early was cut off, and nothing queued after it plays.
    public mutating func clipFinished(id: String, now: TimeInterval) {
        guard let i = clips.firstIndex(where: { $0.id == id && $0.phase == .scheduled }) else { return }
        let effectiveNow = pausedAt.map { min(now, $0) } ?? now
        if effectiveNow < clips[i].endTime - Self.cutShortMargin {
            clips[i].phase = .stoppedAt(effectiveNow)
            for j in clips.indices.dropFirst(i + 1) where clips[j].phase == .scheduled { clips[j].phase = .stoppedAt(clips[j].startTime) }
        } else {
            clips[i].phase = .completed
        }
        if !clips.contains(where: { $0.phase == .scheduled }) { pausedAt = nil }
    }

    public mutating func pausePlayback(at now: TimeInterval) {
        if pausedAt == nil { pausedAt = now }
    }

    public mutating func resumePlayback(at now: TimeInterval) {
        guard let paused = pausedAt else { return }
        pausedAt = nil
        let shift = max(0, now - paused)
        guard shift > 0 else { return }
        for i in clips.indices where clips[i].phase == .scheduled && clips[i].endTime > paused {
            let c = clips[i]
            clips[i] = Clip(id: c.id, text: c.text, startTime: c.startTime + shift, activeStart: c.activeStart + shift,
                            activeEnd: c.activeEnd + shift, endTime: c.endTime + shift, phase: c.phase)
        }
    }

    public mutating func stopAll(at now: TimeInterval) {
        let stopTime = pausedAt.map { min(now, $0) } ?? now
        pausedAt = nil
        for i in clips.indices where clips[i].phase == .scheduled { clips[i].phase = .stoppedAt(stopTime) }
    }

    public mutating func toggleMode() { mode = mode == .audibleOnly ? .showAll : .audibleOnly }

    public func audibleText(at now: TimeInterval) -> String {
        let effectiveNow = pausedAt.map { min(now, $0) } ?? now
        return clips.map { Self.heard($0, at: effectiveNow).trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }.joined(separator: " ")
    }

    public func displayedText(at now: TimeInterval) -> String {
        mode == .showAll && !fullText.isEmpty ? fullText : audibleText(at: now)
    }

    /// Compares letters and digits only, so spacing and markdown the spoken sentences drop don't count as unheard.
    public func hasUnheardText(at now: TimeInterval) -> Bool {
        Self.alphanumericCount(fullText) > Self.alphanumericCount(audibleText(at: now))
    }

    public func hasActivePlayback(at now: TimeInterval) -> Bool {
        let effectiveNow = pausedAt.map { min(now, $0) } ?? now
        return clips.contains { $0.phase == .scheduled && effectiveNow < $0.endTime + Self.playbackGrace }
    }

    /// Where speech starts and ends inside a clip, so leading and trailing silence doesn't skew the word timing.
    public static func activeSpeechWindow(samples: [Float], sampleRate: Double) -> (start: TimeInterval, end: TimeInterval) {
        guard sampleRate.isFinite, sampleRate > 0 else { return (0, 0) }
        let duration = Double(samples.count) / sampleRate, hop = max(1, Int(sampleRate * rmsWindow))
        let loud = stride(from: 0, to: samples.count, by: hop).filter { start in
            let window = samples[start..<min(start + hop, samples.count)]
            return (window.reduce(0) { $0 + $1 * $1 } / Float(window.count)).squareRoot() > speechRMS
        }
        guard let first = loud.first, let last = loud.last else { return (0, duration) }
        return (Double(first) / sampleRate, Double(min(last + hop, samples.count)) / sampleRate)
    }

    private mutating func startReply(_ id: String) {
        replyId = id
        fullText = ""
        clips = []
        mode = .audibleOnly
    }

    private static func heard(_ clip: Clip, at now: TimeInterval) -> String {
        switch clip.phase {
        case .completed: return clip.text
        case .scheduled: return revealed(clip, at: now)
        case .stoppedAt(let stop): return revealed(clip, at: min(stop, now))
        }
    }

    /// The words begun by `time`. Each word takes time in proportion to its length plus a pause after punctuation.
    private static func revealed(_ clip: Clip, at time: TimeInterval) -> String {
        if time <= clip.activeStart { return "" }
        if time >= clip.activeEnd { return clip.text }
        let words = wordRanges(clip.text)
        let weights = words.map { range -> Double in
            let word = clip.text[range]
            return Double(word.count + 1) + pauseWeight(after: word.last)
        }
        let spoken = (time - clip.activeStart) / (clip.activeEnd - clip.activeStart) * weights.reduce(0, +)
        var elapsed = 0.0, end = clip.text.startIndex
        for (range, weight) in zip(words, weights) {
            guard elapsed < spoken else { break }
            end = range.upperBound
            elapsed += weight
        }
        return String(clip.text[..<end])
    }

    private static func pauseWeight(after last: Character?) -> Double {
        guard let last else { return 0 }
        if ".!?…".contains(last) { return 4 }
        return ",;:—–".contains(last) ? 2 : 0
    }

    private static func wordRanges(_ text: String) -> [Range<String.Index>] {
        var ranges: [Range<String.Index>] = [], start: String.Index?
        for i in text.indices {
            if text[i].isWhitespace {
                if let s = start { ranges.append(s..<i) }
                start = nil
            } else if start == nil {
                start = i
            }
        }
        if let s = start { ranges.append(s..<text.endIndex) }
        return ranges
    }

    private static func alphanumericCount(_ text: String) -> Int {
        text.unicodeScalars.filter(CharacterSet.alphanumerics.contains).count
    }
}

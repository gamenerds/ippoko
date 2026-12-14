import Combine
import Foundation
import IppokoAudioCore
import IppokoAvatarCore
import IppokoOrbCore
import IppokoPomodoroCore
import SwiftUI

struct ModelOption: Identifiable, Equatable, Decodable {
    let provider: String, model: String, label: String, group: String
    var id: String { "\(provider)/\(model)" }
    private enum CodingKeys: String, CodingKey { case provider, model, label, group }
    init(provider: String, model: String, label: String, group: String) {
        (self.provider, self.model, self.label, self.group) = (provider, model, label, group)
    }
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        provider = try c.decode(String.self, forKey: .provider)
        model = try c.decode(String.self, forKey: .model)
        label = (try? c.decodeIfPresent(String.self, forKey: .label)) ?? model
        group = (try? c.decodeIfPresent(String.self, forKey: .group)) ?? provider
    }
}

struct LocalModelOption: Identifiable, Equatable, Decodable {
    let id: String, label: String, note: String, quality: String, engine: String
    let sizeBytes: Int64
    /// Estimated RAM with this model loaded; 0 = unknown.
    let ramGb: Int
    /// The smallest Mac (total GB of RAM) this model runs on beside everything else; 0 = any, or not sized yet.
    let minRamGb: Int
    let downloaded: Bool, isUtility: Bool

    var title: String { note.isEmpty ? label : "\(label) (\(note))" }

    private enum CodingKeys: String, CodingKey { case id, label, note, quality, engine, sizeBytes, ramGb, minRamGb, downloaded, isUtility }

    init(id: String, label: String, note: String, quality: String, engine: String, sizeBytes: Int64, ramGb: Int, minRamGb: Int = 0,
         downloaded: Bool, isUtility: Bool) {
        (self.id, self.label, self.note, self.quality, self.engine) = (id, label, note, quality, engine)
        (self.sizeBytes, self.ramGb, self.minRamGb, self.downloaded, self.isUtility) = (sizeBytes, ramGb, minRamGb, downloaded, isUtility)
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(String.self, forKey: .id)
        label = try c.decode(String.self, forKey: .label)
        note = try c.decode(String.self, forKey: .note)
        quality = try c.decode(String.self, forKey: .quality)
        engine = try c.decode(String.self, forKey: .engine)
        sizeBytes = try c.decode(Int64.self, forKey: .sizeBytes)
        ramGb = try c.decode(Int.self, forKey: .ramGb)
        minRamGb = try c.decodeIfPresent(Int.self, forKey: .minRamGb) ?? 0  // a backend from before the RAM guard
        downloaded = try c.decode(Bool.self, forKey: .downloaded)
        isUtility = try c.decode(Bool.self, forKey: .isUtility)
    }

    static func formatBytes(_ bytes: Int64) -> String {
        let f = ByteCountFormatter()
        f.countStyle = .file
        f.isAdaptive = false  // three significant digits: "13.3 GB", not "13.31 GB"
        f.zeroPadsFractionDigits = true
        return f.string(fromByteCount: bytes)
    }
}

struct SpeechModelOption: Identifiable, Equatable, Decodable {
    let id: String, label: String, note: String
    /// RAM with this model loaded; 0 = unknown.
    let ramMb: Int
    let downloaded: Bool

    var ramLabel: String {
        ramMb >= 1000 ? String(format: "~%.1f GB", Double(ramMb) / 1000) : ramMb > 0 ? "~\(ramMb) MB" : "—"
    }
}

/// One training depth for the fast wake word, as the backend's `wake_model.tiers` lists it.
struct WakeTrainTierOption: Identifiable, Equatable, Decodable {
    let id: String, label: String, summary: String
    let downloadMb: Int
    let cached: Bool
    let estMinutes: String

    var downloadLabel: String {
        cached ? "Already downloaded" : downloadMb >= 1000 ? String(format: "~%.1f GB download", Double(downloadMb) / 1000) : "~\(downloadMb) MB download"
    }

    /// Mirrors `WAKE_TRAIN_TIERS` in wake_train.py, for a backend that hasn't sent its tiers yet.
    static let defaults = [
        WakeTrainTierOption(id: "basic", label: "Basic", summary: "Trained against ~11 hrs of real speech & music; fast to try",
                            downloadMb: 185, cached: false, estMinutes: "2–3 min"),
        WakeTrainTierOption(id: "full", label: "Full", summary: "Trained against 2,000 hrs of background audio; fewest false wakes around TV & chatter",
                            downloadMb: 17465, cached: false, estMinutes: "6–12 min + download"),
    ]
}

/// A running fast wake word training; `progress` is 0...1 within `stage`.
struct WakeTrainingProgress: Equatable, Decodable {
    let tier: String, name: String, stage: String, detail: String
    let progress: Double

    var stageTitle: String { stage.prefix(1).uppercased() + stage.dropFirst() }
}

/// The backend's `wake_model`: which "Hey <name>" detector is in use, and any training in progress.
struct WakeModelStatus: Equatable, Decodable {
    enum Kind: String, Decodable {
        case custom, builtin, none

        init(from decoder: Decoder) throws {
            self = Kind(rawValue: try decoder.singleValueContainer().decode(String.self)) ?? .none  // a newer backend's status
        }
    }

    let name: String
    let status: Kind
    let tier: String
    let trainedAt: String
    let holdoutFpPerHr: Double?
    let sizeKb: Int
    let tiers: [WakeTrainTierOption]
    let training: WakeTrainingProgress?
    /// Cached training features on disk (`models/wake/features/`); deleting them keeps the trained model.
    let trainingDataBytes: Int64

    private enum CodingKeys: String, CodingKey { case name, status, tier, trainedAt, holdoutFpPerHr, sizeKb, tiers, training, trainingDataBytes }

    init(name: String, status: Kind, tier: String, trainedAt: String, holdoutFpPerHr: Double?, sizeKb: Int, tiers: [WakeTrainTierOption],
         training: WakeTrainingProgress?, trainingDataBytes: Int64 = 0) {
        (self.name, self.status, self.tier, self.trainedAt, self.holdoutFpPerHr) = (name, status, tier, trainedAt, holdoutFpPerHr)
        (self.sizeKb, self.tiers, self.training, self.trainingDataBytes) = (sizeKb, tiers, training, trainingDataBytes)
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        name = try c.decode(String.self, forKey: .name)
        status = try c.decode(Kind.self, forKey: .status)
        tier = try c.decode(String.self, forKey: .tier)
        trainedAt = try c.decode(String.self, forKey: .trainedAt)
        holdoutFpPerHr = try c.decodeIfPresent(Double.self, forKey: .holdoutFpPerHr)
        sizeKb = try c.decode(Int.self, forKey: .sizeKb)
        tiers = try c.decode([WakeTrainTierOption].self, forKey: .tiers)
        training = try c.decodeIfPresent(WakeTrainingProgress.self, forKey: .training)
        trainingDataBytes = try c.decodeIfPresent(Int64.self, forKey: .trainingDataBytes) ?? 0  // a backend from before data deletion
    }

    var trainingDataLabel: String { LocalModelOption.formatBytes(trainingDataBytes) }

    var tierLabel: String { tiers.first { $0.id == tier }?.label ?? tier.capitalized }

    /// "Basic · 402 KB · <1 ms CPU · 0.93 false wakes/hr"
    var customDetail: String {
        var parts = [tierLabel, "\(sizeKb) KB", "<1 ms CPU"].filter { !$0.isEmpty }
        if let holdoutFpPerHr { parts.append(String(format: "%.2f false wakes/hr", holdoutFpPerHr)) }
        return parts.joined(separator: " · ")
    }
}

struct DownloadedModelPrompt: Identifiable, Equatable {
    let kind: String, id: String, label: String
}

/// Asks before a switch that needs more RAM than is free right now.
struct LowRamSwitchPrompt: Identifiable, Equatable {
    let model: LocalModelOption
    let additionalGb: Int
    let availableGb: Double
    var id: String { model.id }
}

struct LocalModelDownload: Equatable {
    let id: String, sizeBytes: Int64, totalBytes: Int64

    var text: String {
        let done = LocalModelOption.formatBytes(totalBytes > 0 ? min(sizeBytes, totalBytes) : sizeBytes)
        return totalBytes > 0 ? "Downloading… \(done) of \(LocalModelOption.formatBytes(totalBytes))" : "Downloading… \(done)"
    }
}

struct UsageCounts: Equatable, Decodable {
    var local = 0, low = 0, high = 0
}

final class AppState: ObservableObject {
    private static func stored<T>(_ key: String, _ fallback: T) -> T { UserDefaults.standard.object(forKey: key) as? T ?? fallback }
    /// Off for `--render-ui`, whose sample state would otherwise overwrite the real preferences.
    static var persistEnabled = true
    private static func persist(_ value: Any, _ key: String) {
        guard persistEnabled else { return }
        UserDefaults.standard.set(value, forKey: key)
    }

    @Published var assistantName = "Dopa"
    @Published var daemonState = "starting"
    @Published var stateDetail = "Starting native audio & MLX brain..."
    @Published var micDenied = false
    var shownDetail: String { micDenied ? "Mic permission needed: System Settings → Privacy → Microphone → Ippoko" : stateDetail }
    @Published var mode = "always_on"
    @Published var liveMode = ""
    @Published var liveLabel = ""
    @Published var voicePreset = "playful"
    @Published var personality = "blunt_friend"
    @Published var customPersona = ""
    @Published var focusLabel = "Voice Hub (LOW)"
    @Published var nowPlaying = ""
    @Published var usage = UsageCounts()
    @Published var pomodoro = PomodoroSnapshot()
    /// Whether the menu's Pomodoro card shows its rotary dial.
    @Published var pomodoroExpanded = false
    @Published var muted = false
    @Published var listeningEnabled = AppState.stored("listeningEnabled", true) { didSet { Self.persist(listeningEnabled, "listeningEnabled") } }
    @Published var pttHeld = false
    @Published var musicComments = true
    @Published var autoUpdate = true
    @Published var computerUse = ComputerUseState()
    @Published var controlAllowed = true
    @Published var wakeEnabled = true
    @Published var wakeTime = "07:00"
    @Published var wakeOnceTime = ""
    @Published var wakeOnceLabel = ""
    @Published var wakeEarliest = "03:00"
    @Published var wakeLatest = "14:00"
    @Published var workHoursEnabled = true
    @Published var workStart = "09:00"
    @Published var workEnd = "20:00"
    @Published var emoji = ""
    @Published var toast = ""
    @Published var aecEnabled = AppState.stored("aecEnabled", true) { didSet { Self.persist(aecEnabled, "aecEnabled") } }
    @Published var aecActive = false
    @Published var micName = "Auto"
    @Published var outputName = ""
    @Published var models: [ModelOption] = []
    @Published var modelKey = ""
    @Published var localModels: [LocalModelOption] = []
    @Published var localModelId = ""
    @Published var localModelDownload: LocalModelDownload?
    /// This Mac's RAM; `--render-ui` sets it to draw other Macs.
    var totalRamBytes: Int64 = AppMemory.totalRAMBytes()
    @Published var speechModels: [SpeechModelOption] = []
    @Published var speechModelId = ""
    @Published var speechDownloadingIds: Set<String> = []
    /// nil from a backend without fast wake word training.
    @Published var wakeModel: WakeModelStatus?
    @Published var pendingModelSwitch: DownloadedModelPrompt?
    @Published var deletingLocalModelIds: Set<String> = []
    @Published var micOptions: [AudioDeviceInfo] = []
    @Published var preferredMicUID = AppState.stored("preferredMicUID", "") { didSet { Self.persist(preferredMicUID, "preferredMicUID") } }
    @Published var audioLevel: Float = 0
    @Published var backendConnected = false
    @Published var restarting = false
    @Published var update = UpdateInfo()
    @Published var releases = ReleaseList()
    @Published var showFloatingOrb = AppState.stored("showFloatingOrb", true) { didSet { Self.persist(showFloatingOrb, "showFloatingOrb") } }
    @Published var showAvatar = AppState.stored("showAvatar", true) { didSet { Self.persist(showAvatar, "showAvatar") } }
    /// The worn `AvatarCatalog.Look`, as its key.
    @Published var avatarLook = AppState.stored("avatarLook", "") { didSet { Self.persist(avatarLook, "avatarLook") } }
    /// Ippoko's own speech as it is played, for the avatar's lips.
    let avatarSpeech = PassthroughSubject<AvatarSpeech, Never>()
    @Published var lastTranscript = ""
    let trace = TraceStore()
    @Published var lastReply = ""
    /// What was last heard of a reply, kept across restarts.
    private var lastSpoken = AppState.stored("lastSpoken", "") { didSet { Self.persist(lastSpoken, "lastSpoken") } }
    private var transcript = AudibleTranscript.seeded(AppState.stored("lastSpoken", ""))
    private var transcriptTimer: Timer?
    /// The reply as the orb's tooltip shows it, from `transcript`.
    @Published private(set) var orbTooltipText = ""
    @Published private(set) var orbTooltipMode: TranscriptDisplayMode = .audibleOnly
    @Published private(set) var orbTooltipHasUnheard = false
    @Published private(set) var orbTooltipHasReply = false

    let voicePresets: [(key: String, label: String)] = [
        ("ippoko", "Ippoko (British)"), ("anime", "Anime (Bright & Playful)"), ("anime_warm", "Anime Warm (Bestie)"),
        ("anime_soft", "Anime Soft (Gentle)"), ("cozy", "Cozy (US Warm)"), ("playful", "Playful (US Lively)"), ("bro", "Bro (US Chill)"),
    ]

    let personalityPresets: [(key: String, label: String, detail: String)] = [
        ("blunt_friend", "Blunt Friend", "Sharp, warm, dry humor, straight talk"),
        ("cute_anime", "Cute Anime", "Bright, lively, playfully teasing bestie"),
        ("cozy_pal", "Cozy Pal", "Warm, calm, gentle late-night friend"),
        ("custom", "Custom", "Your own personality instructions below"),
    ]

    var personalityDetail: String { personalityPresets.first { $0.key == personality }?.detail ?? "" }

    init() { syncTranscript(at: Self.uptime) }

    /// The clock clip times are on.
    static var uptime: TimeInterval { ProcessInfo.processInfo.systemUptime }

    /// Applies a change to the reply being spoken and shows it. While a clip plays, the tooltip keeps up with the voice.
    func updateTranscript(at now: TimeInterval = AppState.uptime, _ change: (inout AudibleTranscript) -> Void) {
        change(&transcript)
        syncTranscript(at: now)
    }

    func clearConversation() {
        lastTranscript = ""
        lastReply = ""
        lastSpoken = ""
        emoji = ""
        updateTranscript { $0.clearReply() }
    }

    func forgetBackendWork() {
        localModelDownload = nil
        speechDownloadingIds = []
        deletingLocalModelIds = []
        pttHeld = false
    }

    private func syncTranscript(at now: TimeInterval) {
        func set<T: Equatable>(_ field: ReferenceWritableKeyPath<AppState, T>, _ value: T) {
            if self[keyPath: field] != value { self[keyPath: field] = value }
        }
        set(\.orbTooltipText, transcript.displayedText(at: now))
        set(\.orbTooltipMode, transcript.mode)
        set(\.orbTooltipHasUnheard, transcript.hasUnheardText(at: now))
        set(\.orbTooltipHasReply, transcript.hasReply)
        let heard = transcript.audibleText(at: now)
        if !heard.isEmpty && heard != lastSpoken { lastSpoken = heard }
        guard transcript.hasActivePlayback(at: now) else {
            transcriptTimer?.invalidate()
            transcriptTimer = nil
            return
        }
        guard transcriptTimer == nil else { return }
        let timer = Timer(timeInterval: 0.06, repeats: true) { [weak self] _ in self?.syncTranscript(at: Self.uptime) }
        RunLoop.main.add(timer, forMode: .common)
        transcriptTimer = timer
    }

    private var emojiClearWork: DispatchWorkItem?
    private var toastWork: DispatchWorkItem?

    private static func schedule(_ work: inout DispatchWorkItem?, after seconds: Double, _ body: @escaping () -> Void) {
        work?.cancel()
        work = DispatchWorkItem(block: body)
        DispatchQueue.main.asyncAfter(deadline: .now() + seconds, execute: work!)
    }

    func showEmoji(_ e: String) {
        emojiClearWork?.cancel()
        emoji = e
    }

    func scheduleEmojiClearIfIdle() {
        guard !emoji.isEmpty, daemonState != "speaking" else { return }
        Self.schedule(&emojiClearWork, after: 6) { [weak self] in
            if let self, self.daemonState != "speaking" { self.emoji = "" }
        }
    }

    func flash(_ text: String, seconds: Double = 1.8) {
        toast = text
        Self.schedule(&toastWork, after: seconds) { [weak self] in self?.toast = "" }
    }

    static func date(fromHHMM hhmm: String) -> Date {
        let parts = hhmm.split(separator: ":").compactMap { Int($0) }
        let (h, m) = parts.count == 2 ? (parts[0], parts[1]) : (7, 0)
        return Calendar.current.date(bySettingHour: h, minute: m, second: 0, of: Date()) ?? Date()
    }

    static func hhmm(from date: Date) -> String {
        let c = Calendar.current.dateComponents([.hour, .minute], from: date)
        return String(format: "%02d:%02d", c.hour ?? 0, c.minute ?? 0)
    }

    static func clockLabel(_ hhmm: String) -> String { date(fromHHMM: hhmm).formatted(date: .omitted, time: .shortened) }

    var wakeTimeRange: ClosedRange<Date> {
        let lo = Self.date(fromHHMM: wakeEarliest), hi = Self.date(fromHHMM: wakeLatest)
        return lo <= hi ? lo...hi : hi...lo
    }

    static func modeLabel(_ mode: String) -> String {
        ["always_on": "Always-On", "session": "Session", "wake_word": "Standby"][mode] ?? mode
    }

    var modelGroups: [(name: String, models: [ModelOption])] {
        models.map(\.group).reduce(into: [String]()) { if !$0.contains($1) { $0.append($1) } }
            .map { g in (g, models.filter { $0.group == g }) }
    }

    var workHoursLabels: (start: String, end: String)? { WorkHoursDisplay.labels(enabled: workHoursEnabled, start: workStart, end: workEnd) }

    var initial: String { assistantName.trimmingCharacters(in: .whitespacesAndNewlines).prefix(1).uppercased().nonEmpty ?? "J" }

    var effectiveLiveMode: String { liveMode.nonEmpty ?? mode }

    var liveModeLabel: String {
        switch effectiveLiveMode {
        case "always_on": return "Always-On · just talk"
        case "session": return "Session · say \u{201C}\(assistantName)\u{201D} to start"
        case "wake_word": return "Standby · say \u{201C}\(assistantName)\u{201D}"
        case "conversation": return "In conversation · just talk"
        case "extended_think": return "Take your time · still listening"
        case "confirm": return "Waiting for yes / no"
        case "muted": return "Muted"
        case "off": return "Listening off · push-to-talk"
        default: return liveLabel.nonEmpty ?? Self.modeLabel(mode)
        }
    }

    var liveOverridesMode: Bool { ["conversation", "extended_think", "confirm"].contains(effectiveLiveMode) }

    var liveModeHint: String { liveOverridesMode && mode == "wake_word" ? "Reply window, then back to standby" : "" }

    private static let idleSymbols = ["wake_word": "moon.zzz.fill", "always_on": "ear.fill"]

    var liveSymbol: String {
        let symbols = ["muted": "mic.slash.fill", "off": "mic.slash"].merging(Self.idleSymbols) { $1 }
        return symbols[effectiveLiveMode] ?? (liveOverridesMode ? "bubble.left.and.bubble.right.fill" : "sparkles")
    }

    /// The avatar stands on the orb, so it only shows with it.
    var avatarVisible: Bool { showAvatar && showFloatingOrb && AvatarAssets.catalog != nil }

    var stateSymbol: String {
        switch daemonState {
        case "listening": return Self.idleSymbols[effectiveLiveMode] ?? "sparkles"
        case "in_conversation":
            return ["extended_think": "ellipsis.bubble.fill", "confirm": "questionmark.bubble.fill"][effectiveLiveMode]
                ?? "bubble.left.and.bubble.right.fill"
        default:
            return ["hearing_you": "waveform.circle.fill", "transcribing": "text.bubble.fill", "thinking": "brain.head.profile",
                    "speaking": "speaker.wave.2.fill", "muted": "mic.slash.fill", "listening_off": "mic.slash",
                    "downloading": "arrow.down.circle.fill", "starting": "hourglass"][daemonState] ?? "sparkles"
        }
    }

    var accentColor: Color {
        if daemonState == "listening" && effectiveLiveMode == "wake_word" { return .indigo }
        let colors: [String: Color] = ["hearing_you": .green, "in_conversation": .cyan, "transcribing": .teal, "thinking": .purple,
                                       "speaking": .blue, "downloading": .blue, "muted": .red, "listening_off": .secondary]
        return colors[daemonState] ?? .primary
    }
}

/// Controlling this Mac by voice: the user's choice, and what apps that don't label their controls need on top.
struct ComputerUseState: Decodable, Equatable {
    var enabled = true
    /// Why this Mac can never run the pointer model, which finds a button by looking at the screen; empty when it can.
    var unavailable = ""
    /// Free RAM the pointer model needs to start.
    var minFreeGb = 3.9

    /// Set when it's on but apps that don't label their buttons can't be clicked, ever or right now.
    func unlabelledAppsNote(availableBytes: Int64?) -> String? {
        guard enabled else { return nil }
        if !unavailable.isEmpty { return "Apps that don't label their buttons can't be clicked on this Mac. \(unavailable)" }
        guard let availableBytes else { return nil }
        let freeGb = Double(availableBytes) / 1_073_741_824
        guard freeGb < minFreeGb else { return nil }
        return String(format: "Clicking in apps that don't label their buttons needs about %.0f GB free, and only %.1f GB is free right now.",
                      minFreeGb.rounded(.up), freeGb)
    }
}

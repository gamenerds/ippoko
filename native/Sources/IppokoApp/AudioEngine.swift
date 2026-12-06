import AVFoundation
import CoreAudio
import CoreGraphics
import IppokoAudioCore

func screenIsLocked() -> Bool {
    (CGSessionCopyCurrentDictionary() as? [String: Any])?["CGSSessionScreenIsLocked"] as? Bool ?? false
}

struct InputSelection {
    let current: AudioDeviceInfo?, target: AudioDeviceInfo?, switchDefault: Bool
    let clearSavedOriginal: Bool
}

enum CoreAudioHelper {
    private static let system = AudioObjectID(kAudioObjectSystemObject)
    private static let physicalPriority = ["airpods", "headset", "headphone", "external", "usb", "yeti", "shure", "rode", "macbook", "built-in"]

    private static func address(_ selector: AudioObjectPropertySelector,
                                _ scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal) -> AudioObjectPropertyAddress {
        AudioObjectPropertyAddress(mSelector: selector, mScope: scope, mElement: kAudioObjectPropertyElementMain)
    }

    private static func property<T>(_ object: AudioObjectID, _ selector: AudioObjectPropertySelector, _ initial: T,
                                    scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal) -> T? {
        var addr = address(selector, scope), value = initial, size = UInt32(MemoryLayout<T>.size)
        let status = withUnsafeMutablePointer(to: &value) { AudioObjectGetPropertyData(object, &addr, 0, nil, &size, $0) }
        return status == noErr ? value : nil
    }

    private static func withPropertyData<R>(_ object: AudioObjectID, _ addr: AudioObjectPropertyAddress,
                                            _ body: (UnsafeMutableRawPointer, Int) -> R) -> R? {
        var addr = addr, size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(object, &addr, 0, nil, &size) == noErr, size > 0 else { return nil }
        let raw = UnsafeMutableRawPointer.allocate(byteCount: Int(size), alignment: 16)
        defer { raw.deallocate() }
        return AudioObjectGetPropertyData(object, &addr, 0, nil, &size, raw) == noErr ? body(raw, Int(size)) : nil
    }

    private static func string(_ id: AudioDeviceID, _ selector: AudioObjectPropertySelector) -> String? {
        property(id, selector, "" as CFString).map { $0 as String }
    }
    static func deviceName(_ id: AudioDeviceID) -> String? { string(id, kAudioDevicePropertyDeviceNameCFString) }

    private static func deviceUID(_ id: AudioDeviceID) -> String? { string(id, kAudioDevicePropertyDeviceUID) }

    private static func objectIDs(_ object: AudioObjectID, _ addr: AudioObjectPropertyAddress) -> [AudioObjectID] {
        withPropertyData(object, addr) {
            Array(UnsafeBufferPointer(start: $0.assumingMemoryBound(to: AudioObjectID.self), count: $1 / MemoryLayout<AudioObjectID>.size))
        } ?? []
    }

    private static func channelCount(_ id: AudioDeviceID, _ scope: AudioObjectPropertyScope) -> Int {
        withPropertyData(id, address(kAudioDevicePropertyStreamConfiguration, scope)) { raw, _ in
            UnsafeMutableAudioBufferListPointer(raw.assumingMemoryBound(to: AudioBufferList.self)).reduce(0) { $0 + Int($1.mNumberChannels) }
        } ?? 0
    }

    private static func terminalTypes(_ id: AudioDeviceID, _ scope: AudioObjectPropertyScope) -> [UInt32] {
        objectIDs(id, address(kAudioDevicePropertyStreams, scope)).map { property($0, kAudioStreamPropertyTerminalType, UInt32(0)) ?? 0 }
    }

    private static func transportType(_ id: AudioDeviceID) -> UInt32 { property(id, kAudioDevicePropertyTransportType, UInt32(0)) ?? 0 }

    static func allDevices() -> [AudioDeviceInfo] {
        objectIDs(system, address(kAudioHardwarePropertyDevices)).map { id in
            let canBeDefaultInput = property(id, kAudioDevicePropertyDeviceCanBeDefaultDevice, UInt32(0), scope: kAudioDevicePropertyScopeInput)
            return AudioDeviceInfo(id: id, uid: deviceUID(id) ?? "\(id)", name: deviceName(id) ?? "Unknown",
                                   inputChannels: channelCount(id, kAudioDevicePropertyScopeInput),
                                   outputChannels: channelCount(id, kAudioDevicePropertyScopeOutput),
                                   transportType: transportType(id),
                                   canBeDefaultInput: (canBeDefaultInput ?? 0) != 0,
                                   inputTerminalTypes: terminalTypes(id, kAudioDevicePropertyScopeInput))
        }
    }

    static func physicalInputs() -> [AudioDeviceInfo] { allDevices().filter(\.isPhysicalInput) }

    static func defaultDevice(isInput: Bool) -> AudioDeviceID? {
        let selector = isInput ? kAudioHardwarePropertyDefaultInputDevice : kAudioHardwarePropertyDefaultOutputDevice
        return property(system, selector, AudioDeviceID(0)).flatMap { $0 == 0 ? nil : $0 }
    }

    static func defaultDeviceUID(isInput: Bool) -> String? { defaultDevice(isInput: isInput).flatMap(deviceUID) }

    static func currentRoute() -> AudioRoute? {
        defaultDeviceUID(isInput: true).map { AudioRoute(inputUID: $0, outputUID: defaultDeviceUID(isInput: false) ?? "") }
    }

    static func defaultOutputInfo() -> AudioOutputInfo? {
        defaultDevice(isInput: false).map { id in
            AudioOutputInfo(name: deviceName(id) ?? "", transportType: transportType(id),
                            outputTerminalTypes: terminalTypes(id, kAudioDevicePropertyScopeOutput),
                            outputDataSource: property(id, kAudioDevicePropertyDataSource, UInt32(0), scope: kAudioDevicePropertyScopeOutput) ?? 0)
        }
    }

    static func setDefaultInput(_ id: AudioDeviceID) -> Bool {
        var addr = address(kAudioHardwarePropertyDefaultInputDevice), dev = id
        return AudioObjectSetPropertyData(system, &addr, 0, nil, UInt32(MemoryLayout<AudioDeviceID>.size), &dev) == noErr
    }

    static func observeSystemAudioChanges(_ handler: @escaping (String) -> Void) {
        let selectors = [(kAudioHardwarePropertyDevices, "devices changed"), (kAudioHardwarePropertyDefaultInputDevice, "default input changed"),
                         (kAudioHardwarePropertyDefaultOutputDevice, "default output changed")]
        for (selector, label) in selectors {
            var addr = address(selector)
            AudioObjectAddPropertyListenerBlock(system, &addr, DispatchQueue.main) { _, _ in handler(label) }
        }
    }

    /// `listener` runs on a Core Audio thread. A C function rather than a block: Swift wraps a block anew on every call, so
    /// AudioObjectRemovePropertyListenerBlock never finds the one that was added.
    static func addOutputDataSourceListener(_ id: AudioDeviceID, _ listener: AudioObjectPropertyListenerProc, _ context: UnsafeMutableRawPointer) {
        var addr = address(kAudioDevicePropertyDataSource, kAudioObjectPropertyScopeOutput)
        AudioObjectAddPropertyListener(id, &addr, listener, context)
    }

    static func removeOutputDataSourceListener(_ id: AudioDeviceID, _ listener: AudioObjectPropertyListenerProc, _ context: UnsafeMutableRawPointer) {
        var addr = address(kAudioDevicePropertyDataSource, kAudioObjectPropertyScopeOutput)
        AudioObjectRemovePropertyListener(id, &addr, listener, context)
    }

    // The audio worker saves these and may be killed right after; the app reads them to restore the input on quit.
    static var originalDefaultInputUID: String? {
        get { UserDefaults.standard.string(forKey: "originalDefaultInputUID") }
        set { setAndFlush(newValue, "originalDefaultInputUID") }
    }
    static var appliedDefaultInputUID: String? {
        get { UserDefaults.standard.string(forKey: "appliedDefaultInputUID") }
        set { setAndFlush(newValue, "appliedDefaultInputUID") }
    }
    private static func setAndFlush(_ value: String?, _ key: String) {
        UserDefaults.standard.set(value, forKey: key)
        UserDefaults.standard.synchronize()
    }
    static var autoFixDefaultInput: Bool { UserDefaults.standard.object(forKey: "autoFixDefaultInput") as? Bool ?? true }

    static func forgetSavedDefaultInput() {
        originalDefaultInputUID = nil
        appliedDefaultInputUID = nil
    }

    static func resolveInput(preferredUID: String) -> InputSelection {
        let devices = allDevices(), currentID = defaultDevice(isInput: true)
        let current = devices.first { $0.id == currentID }, physical = devices.filter(\.isPhysicalInput)
        if !preferredUID.isEmpty, let preferred = physical.first(where: { $0.uid == preferredUID }) {
            return InputSelection(current: current, target: preferred, switchDefault: preferred.id != currentID, clearSavedOriginal: false)
        }
        if let current, current.isPhysicalInput {
            let userOrOSSet = appliedDefaultInputUID.map { $0 != current.uid } ?? true
            return InputSelection(current: current, target: current, switchDefault: false, clearSavedOriginal: userOrOSSet)
        }
        guard autoFixDefaultInput else { return InputSelection(current: current, target: current, switchDefault: false, clearSavedOriginal: false) }
        let best = physicalPriority.lazy.compactMap { kw in physical.first { $0.name.lowercased().contains(kw) } }.first ?? physical.first ?? current
        return InputSelection(current: current, target: best, switchDefault: best != nil && best?.id != currentID, clearSavedOriginal: false)
    }

    /// Make the chosen mic the system default input (Voice Processing only captures from the default). Returns the mic in use.
    static func applyInputSelection(preferredUID: String) -> AudioDeviceInfo? {
        let sel = resolveInput(preferredUID: preferredUID)
        if !preferredUID.isEmpty && sel.target?.uid != preferredUID {
            NSLog("[IppokoAudio] Preferred mic %@ not connected; using automatic selection", preferredUID)
        }
        if sel.clearSavedOriginal { forgetSavedDefaultInput() }
        guard let mic = sel.target else { return sel.current }
        guard sel.switchDefault else {
            if sel.current?.isVirtual == true && !autoFixDefaultInput {
                NSLog("[IppokoAudio] Default input is virtual and autoFixDefaultInput is off; AEC will hear silence")
            }
            return mic
        }
        guard setDefaultInput(mic.id) else { return sel.current }
        if originalDefaultInputUID == nil { originalDefaultInputUID = sel.current?.uid }
        appliedDefaultInputUID = mic.uid
        NSLog("[IppokoAudio] Default input %@ -> %@ while Ippoko runs (restored on quit)", sel.current?.name ?? "?", mic.name)
        return mic
    }

    static func restoreDefaultInput() {
        UserDefaults.standard.synchronize()
        let appliedUID = appliedDefaultInputUID, origUID = originalDefaultInputUID
        forgetSavedDefaultInput()
        guard let orig = allDevices().first(where: { $0.uid == origUID }) else { return }
        if let appliedUID, let cur = defaultDevice(isInput: true), let curUID = deviceUID(cur), curUID != appliedUID {
            NSLog("[IppokoAudio] Keeping current default input (%@) on quit; it changed since Ippoko switched it", deviceName(cur) ?? curUID)
            return
        }
        if setDefaultInput(orig.id) { NSLog("[IppokoAudio] Restored original default input (%@)", orig.name) }
    }
}

final class NativeAudioEngine {
    static let targetFrameSamples = AudioWireMessage.captureFrameSamples
    private static let maxInProcessRecoveries = 5
    private static let maxInPlaceRewires = 3

    /// In priority order: a pending recovery is never replaced by a lesser one.
    private enum RecoveryKind: Comparable { case rewire, rebuild, relaunch }

    private var engine: AVAudioEngine?
    private var playerNode: AVAudioPlayerNode?
    private let playbackFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 24000, channels: 1, interleaved: false)!
    private let targetFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false)!
    private let audioQueue = DispatchQueue(label: "com.ippoko.native.audio")
    private var residual: [Float] = []
    private var converter: AVAudioConverter?
    private var isRunning = false
    private var configObserver: NSObjectProtocol?
    private var startGeneration: UInt64 = 0
    private var pendingRecovery: DispatchWorkItem?
    private var pendingRecoveryKind: RecoveryKind?
    /// The devices the engine was built for; nil while stopped. Touched only on audioQueue, like the recovery state around it.
    private var activeRoute: AudioRoute?
    private var activeVoiceProcessing: Bool?
    private var observedOutput: AudioDeviceID?
    private var rewireAttempts = 0
    private var lastAECEnabled = true
    private var preferredMicUID = UserDefaults.standard.string(forKey: "preferredMicUID") ?? ""
    private var stalledRecoveryAttempts = 0
    /// A capture started while the screen is locked gets silence (or nothing) from macOS until it's restarted
    private var startedWhileLocked = false
    private var diagFramesLogged = 0
    private let playbackLock = NSLock()
    private var playbackQueue = PlaybackQueue() // audioQueue only
    private var playbackGeneration: UInt64 = 0
    private var pausedAt: TimeInterval?
    private let diagLock = NSLock()
    private var _status = AudioStatus()
    private var lastInputBufferAt = Date.distantPast
    private var levelReportUntil = Date.distantPast
    private var levelReportSamples: [Float] = []
    private var startAttempt: UInt64 = 0
    private var startInProgress = false

    var onAudioFrame: (([Float]) -> Void)?
    var onAudioLevel: ((Float) -> Void)?
    var onPlaybackDone: ((String) -> Void)?
    var onStatusChange: ((AudioStatus) -> Void)?
    var onInputDead: (() -> Void)?
    var onDefaultInputRestored: (() -> Void)?
    var onPlaybackPaused: ((TimeInterval) -> Void)?
    var onPlaybackResumed: ((TimeInterval) -> Void)?
    /// The reason, whether Voice Processing failed and must stay off, and when playback paused.
    var onRelaunchNeeded: ((String, Bool, TimeInterval?) -> Void)?

    var status: AudioStatus { diagLock.withLock { _status } }
    private var lastInput: Date { diagLock.withLock { lastInputBufferAt } }

    func startLevelReport(seconds: Double) {
        diagLock.withLock {
            levelReportSamples.removeAll()
            levelReportUntil = Date().addingTimeInterval(seconds)
        }
    }

    /// `onAttempted` runs once this start returns, whether or not it worked.
    func start(aecEnabled: Bool, preferredMicUID: String, restoreOriginalDefault: Bool = false, onAttempted: @escaping () -> Void) {
        audioQueue.async { [weak self] in
            self?.preferredMicUID = preferredMicUID
            self?.startInternal(aecEnabled: aecEnabled, restoreOriginalDefault: restoreOriginalDefault)
            onAttempted()
        }
    }

    /// Replies from audioQueue, so it stays silent only while that queue is stuck inside Core Audio.
    func ping(_ reply: @escaping () -> Void) { audioQueue.async { reply() } }

    /// Bounded, because audioQueue can be stuck inside Core Audio and quitting must not wait for it.
    func stopSync(timeout: TimeInterval = 1.5) {
        let stopped = DispatchSemaphore(value: 0)
        audioQueue.async {
            self.stopInternal()
            self.playbackQueue.clear().forEach { self.onPlaybackDone?($0) }
            stopped.signal()
        }
        if stopped.wait(timeout: .now() + timeout) == .timedOut {
            NSLog("[IppokoAudio] Audio engine did not stop within %.1fs; exiting without it", timeout)
        }
    }

    private func requestRelaunch(_ reason: String, disableAEC: Bool = false) {
        NSLog("[IppokoAudio] %@; requesting a fresh audio process", reason)
        let interrupted = playbackLock.withLock { pausedAt }
        DispatchQueue.main.async { [weak self] in self?.onRelaunchNeeded?(reason, disableAEC, interrupted) }
    }

    private func cancelPendingRecovery() {
        pendingRecovery?.cancel()
        pendingRecovery = nil
        pendingRecoveryKind = nil
    }

    private func removeConfigObserver() {
        if let configObserver { NotificationCenter.default.removeObserver(configObserver) }
        configObserver = nil
    }

    /// Unretained: the engine lives as long as the worker process.
    private var listenerContext: UnsafeMutableRawPointer { Unmanaged.passUnretained(self).toOpaque() }

    /// The headphone jack can switch the data source of an output device that stays the default.
    private static let outputDataSourceChanged: AudioObjectPropertyListenerProc = { _, _, _, context in
        guard let context else { return noErr }
        Unmanaged<NativeAudioEngine>.fromOpaque(context).takeUnretainedValue().handleSystemRouteChange(reason: "output data source changed")
        return noErr
    }

    private func observeOutputDataSource(of device: AudioDeviceID?) {
        if let observedOutput { CoreAudioHelper.removeOutputDataSourceListener(observedOutput, Self.outputDataSourceChanged, listenerContext) }
        observedOutput = device
        if let device { CoreAudioHelper.addOutputDataSourceListener(device, Self.outputDataSourceChanged, listenerContext) }
    }

    private func stopInternal() {
        pausePlayback()
        cancelPendingRecovery()
        removeConfigObserver()
        observeOutputDataSource(of: nil)
        startGeneration &+= 1
        activeRoute = nil
        activeVoiceProcessing = nil
        autoreleasepool {
            if let engine {
                engine.stop()
                engine.inputNode.removeTap(onBus: 0)
                engine.reset()
                isRunning = false
                // Release the old engine before any default-input change: keeping a VPIO engine alive across
                // setDefaultInput triggers a Core Audio callback into AVAudioIOUnit during dealloc (SIGSEGV).
                self.engine = nil
                self.playerNode = nil
            }
        }
        residual.removeAll(keepingCapacity: true)
        converter = nil
    }

    /// AVAudioPlayerNode also completes discarded buffers when stopped. Invalidate them first.
    private func pausePlayback(at now: TimeInterval = ProcessInfo.processInfo.systemUptime) {
        let firstPause = playbackLock.withLock {
            guard pausedAt == nil else { return false }
            playbackGeneration &+= 1
            pausedAt = now
            return true
        }
        guard firstPause else { return }
        playbackQueue.pause(at: now).forEach { onPlaybackDone?($0) }
        onPlaybackPaused?(now)
        playerNode?.stop()
    }

    private func resumePlayback(on playerNode: AVAudioPlayerNode) {
        let now = ProcessInfo.processInfo.systemUptime
        playbackLock.withLock { pausedAt = nil }
        onPlaybackResumed?(now)
        let clips = playbackQueue.resume(at: now)
        if !clips.isEmpty { NSLog("[IppokoAudio] Resuming %d clips after engine restart", clips.count) }
        clips.forEach { schedule($0, on: playerNode) }
    }

    private func escalateStalledRecovery(reason: String) {
        if startedWhileLocked || pendingRecoveryKind == .relaunch { return }
        stalledRecoveryAttempts += 1
        if stalledRecoveryAttempts <= Self.maxInProcessRecoveries {
            NSLog("[IppokoAudio] Audio recovery (%@): in-process try %d of %d", reason, stalledRecoveryAttempts, Self.maxInProcessRecoveries)
            scheduleRebuild(reason: reason, delay: stalledRecoveryAttempts >= 3 ? 1.0 : 0.35)
            return
        }
        cancelPendingRecovery()
        guard MicStallRetries.take() else {
            NSLog("[IppokoAudio] Still no mic input after %d in-process tries and %d relaunches; giving up",
                  Self.maxInProcessRecoveries, MicStallRetries.limit)
            DispatchQueue.main.async { [weak self] in self?.onInputDead?() }
            return
        }
        requestRelaunch("Audio wedged (\(reason)) after \(Self.maxInProcessRecoveries) in-process tries, "
                        + "try \(MicStallRetries.count) of \(MicStallRetries.limit)")
    }

    /// macOS gives no mic input to a capture started while the screen is locked (e.g. a relaunch while away);
    /// once unlocked, restart if the mic has been silent.
    func restartIfInputStalled(reason: String, after seconds: Double = 2.0) {
        audioQueue.asyncAfter(deadline: .now() + seconds) { [weak self] in
            guard let self else { return }
            let quietFor = Date().timeIntervalSince(self.lastInput)
            guard self.startedWhileLocked || !self.isRunning || self.engine?.isRunning != true || quietFor > 3.0 else { return }
            NSLog("[IppokoAudio] Restarting mic after %@ (started while locked=%@, no input for %.0fs)",
                  reason, self.startedWhileLocked ? "yes" : "no", min(quietFor, 99999))
            self.stalledRecoveryAttempts = 0
            self.scheduleRebuild(reason: reason, delay: 0.25)
        }
    }

    func scheduleRestart(reason: String, delay: TimeInterval, preferredMicUID: String, restoreOriginalDefault: Bool) {
        audioQueue.async { [weak self] in
            self?.preferredMicUID = preferredMicUID
            self?.scheduleRebuild(reason: reason, delay: delay, restoreOriginalDefault: restoreOriginalDefault)
        }
    }

    private func scheduleRebuild(reason: String, delay: TimeInterval, restoreOriginalDefault: Bool = false) {
        scheduleRecovery(.rebuild, delay: delay) { engine in
            // The output may have switched since this was scheduled (same in scheduleRewire).
            guard engine.routeChangeAction() != .relaunch else { return engine.scheduleRelaunch(reason: reason) }
            NSLog("[IppokoAudio] Recovering audio engine in-process (%@)", reason)
            engine.startInternal(aecEnabled: engine.lastAECEnabled, restoreOriginalDefault: restoreOriginalDefault)
        }
    }

    private func scheduleRewire(reason: String, delay: TimeInterval) {
        scheduleRecovery(.rewire, delay: delay) { engine in
            guard engine.routeChangeAction() != .relaunch else { return engine.scheduleRelaunch(reason: reason) }
            engine.rewireInternal(reason: reason)
        }
    }

    /// Core Audio reports a disconnect before the new default output settles, so decide again once it has.
    private func scheduleRelaunch(reason: String) {
        pausePlayback()
        scheduleRecovery(.relaunch, delay: 0.4) { engine in
            switch engine.routeChangeAction() {
            case .relaunch: engine.requestRelaunch("Output or Voice Processing changed (\(reason))")
            case .rebuild: engine.scheduleRebuild(reason: reason, delay: 0)
            case .ignore:
                // A configuration change stops the engine even when the route comes straight back.
                if engine.engine?.isRunning == true, let player = engine.playerNode {
                    engine.resumePlayback(on: player)
                } else {
                    engine.rewireInternal(reason: reason)
                }
            }
        }
    }

    private func scheduleRecovery(_ kind: RecoveryKind, delay: TimeInterval, _ recover: @escaping (NativeAudioEngine) -> Void) {
        if let pendingRecoveryKind, pendingRecoveryKind > kind { return }
        cancelPendingRecovery()
        let work = DispatchWorkItem { [weak self] in
            guard let self else { return }
            self.cancelPendingRecovery()
            recover(self)
        }
        pendingRecovery = work
        pendingRecoveryKind = kind
        audioQueue.asyncAfter(deadline: .now() + delay, execute: work)
    }

    private var desiredVoiceProcessing: Bool {
        AudioRecoveryPolicy.shouldEnableVoiceProcessing(aecPreference: lastAECEnabled, output: CoreAudioHelper.defaultOutputInfo())
    }

    private func routeChangeAction() -> RouteChangeAction {
        // Without a mic the input counts as unchanged, so an output switch still shows.
        let inputUID = CoreAudioHelper.resolveInput(preferredUID: preferredMicUID).target?.uid ?? activeRoute?.inputUID
        let desiredRoute = inputUID.map { AudioRoute(inputUID: $0, outputUID: CoreAudioHelper.defaultDeviceUID(isInput: false) ?? "") }
        return AudioRecoveryPolicy.routeChangeAction(activeRoute: activeRoute, desiredRoute: desiredRoute,
                                                     activeVoiceProcessing: activeVoiceProcessing ?? lastAECEnabled,
                                                     desiredVoiceProcessing: desiredVoiceProcessing)
    }

    /// Recover only when the devices we want differ from the ones the engine was built for. Core Audio also notifies about
    /// our own default-input switch and the private aggregates Voice Processing creates.
    func handleSystemRouteChange(reason: String) {
        audioQueue.async { [weak self] in
            guard let self else { return }
            switch self.routeChangeAction() {
            case .relaunch: self.scheduleRelaunch(reason: reason)
            case .rebuild: if self.pendingRecoveryKind != .rebuild { self.scheduleRebuild(reason: reason, delay: 0.3) }
            case .ignore:
                // With AEC off, plugging in headphones needs no new engine, but Python's listening policy depends on it.
                if self.recordOutput(CoreAudioHelper.defaultOutputInfo()) {
                    self.onStatusChange?(self.status)
                }
            }
        }
    }

    /// Returns whether the output differs from the one last recorded.
    @discardableResult
    private func recordOutput(_ output: AudioOutputInfo?) -> Bool {
        diagLock.withLock {
            let name = output?.name ?? "", isHeadphones = output?.isHeadphones
            defer { (_status.outputName, _status.outputIsHeadphones) = (name, isHeadphones) }
            return name != _status.outputName || isHeadphones != _status.outputIsHeadphones
        }
    }

    /// Runs off audioQueue: a start stuck inside Core Audio blocks every recovery scheduled on it.
    private func armStartWatchdog() {
        let attempt = diagLock.withLock { () -> UInt64 in
            startAttempt &+= 1
            startInProgress = true
            return startAttempt
        }
        DispatchQueue.global().asyncAfter(deadline: .now() + 8.0) { [weak self] in
            guard let self, self.diagLock.withLock({ self.startInProgress && self.startAttempt == attempt }) else { return }
            self.requestRelaunch("Audio engine start wedged for >8s")
        }
    }

    private func startInternal(aecEnabled: Bool, restoreOriginalDefault: Bool = false) {
        armStartWatchdog()
        defer { diagLock.withLock { startInProgress = false } }
        stopInternal()
        rewireAttempts = 0
        lastAECEnabled = aecEnabled
        startedWhileLocked = screenIsLocked()
        if startedWhileLocked { NSLog("[IppokoAudio] Starting audio while the screen is locked; will restart it on unlock") }

        // 1) Voice Processing captures from the system default input: point it at the right mic first.
        let defaultBefore = CoreAudioHelper.defaultDevice(isInput: true)
        if restoreOriginalDefault {
            if let orig = CoreAudioHelper.originalDefaultInputUID, CoreAudioHelper.physicalInputs().contains(where: { $0.uid == orig }) {
                CoreAudioHelper.restoreDefaultInput()
            } else {
                CoreAudioHelper.forgetSavedDefaultInput()
            }
            onDefaultInputRestored?()
        }
        let mic = CoreAudioHelper.applyInputSelection(preferredUID: preferredMicUID)
        // Never nil once started, so a mic plugged in after a start without one still counts as a route change.
        activeRoute = AudioRoute(inputUID: mic?.uid ?? CoreAudioHelper.defaultDeviceUID(isInput: true) ?? "",
                                 outputUID: CoreAudioHelper.defaultDeviceUID(isInput: false) ?? "")
        observeOutputDataSource(of: CoreAudioHelper.defaultDevice(isInput: false))
        // Read after activeRoute: an output switch in between then still differs from activeRoute and triggers a restart.
        let outputInfo = CoreAudioHelper.defaultOutputInfo()
        let output = outputInfo?.name ?? ""
        recordOutput(outputInfo)
        if let mic { diagLock.withLock { _status.micName = mic.name } }
        if CoreAudioHelper.defaultDevice(isInput: true) != defaultBefore { Thread.sleep(forTimeInterval: 0.25) } // HAL settle

        // 2) A fresh engine + player on every start/device switch. Reusing a VP engine across device switches
        //    (e.g. 1ch External Mic -> 3ch MacBook Mic) keeps the old channel count and drives VPIO AGC into +35-42 dB noise.
        let engine = AVAudioEngine()
        let playerNode = AVAudioPlayerNode()
        self.engine = engine
        self.playerNode = playerNode
        var aecActive = false
        let useVP = AudioRecoveryPolicy.shouldEnableVoiceProcessing(aecPreference: aecEnabled, output: outputInfo)
        activeVoiceProcessing = useVP
        if aecEnabled && !useVP {
            NSLog("[IppokoAudio] Skipping Voice Processing AEC on %@ (%@) to avoid interrupting output",
                  output, outputInfo?.isHeadphones == true ? "headphones" : "Bluetooth")
        }
        if useVP {
            do {
                try engine.inputNode.setVoiceProcessingEnabled(true)
                // Keep Spotify / Apple Music / YouTube at full volume instead of ducking them.
                engine.inputNode.voiceProcessingOtherAudioDuckingConfiguration = .init(enableAdvancedDucking: false, duckingLevel: .min)
                aecActive = true
                NSLog("[IppokoAudio] Apple Hardware Voice Processing AEC enabled (ducking=.min) on %@ (out=%@)",
                      status.micName, output.isEmpty ? "default" : output)
            } catch {
                NSLog("[IppokoAudio] VoiceProcessing AEC unavailable (%@); continuing with standard AVAudioEngine", error.localizedDescription)
            }
        }
        diagLock.withLock { _status.aecActive = aecActive }
        engine.attach(playerNode)
        wireAndStartEngine(engine: engine, playerNode: playerNode, gen: startGeneration, aecActive: aecActive, isRewire: false)
    }

    /// Reconnect and restart the same engine without calling engine.reset() or creating a fresh AVAudioEngine.
    private func rewireInternal(reason: String) {
        guard activeRoute != nil, let engine, let playerNode else { return }
        armStartWatchdog()
        defer { diagLock.withLock { startInProgress = false } }
        rewireAttempts += 1
        cancelPendingRecovery()
        removeConfigObserver()
        pausePlayback()
        if engine.isRunning { engine.stop() }
        engine.inputNode.removeTap(onBus: 0)
        engine.disconnectNodeOutput(engine.mainMixerNode)
        engine.disconnectNodeOutput(playerNode)
        isRunning = false
        residual.removeAll(keepingCapacity: true)
        converter = nil
        if screenIsLocked() { startedWhileLocked = true }
        startGeneration &+= 1
        NSLog("[IppokoAudio] Rewiring audio engine in-place (%@, try %d of %d)", reason, rewireAttempts, Self.maxInPlaceRewires)
        wireAndStartEngine(engine: engine, playerNode: playerNode, gen: startGeneration, aecActive: status.aecActive, isRewire: true)
    }

    private func wireAndStartEngine(engine: AVAudioEngine, playerNode: AVAudioPlayerNode, gen: UInt64, aecActive: Bool, isRewire: Bool) {
        let outFormat = engine.outputNode.outputFormat(forBus: 0)
        if outFormat.sampleRate > 0 && outFormat.channelCount > 0 { engine.connect(engine.mainMixerNode, to: engine.outputNode, format: outFormat) }
        engine.connect(playerNode, to: engine.mainMixerNode, format: playbackFormat)

        let inputNode = engine.inputNode, hwFormat = inputNode.outputFormat(forBus: 0)
        guard hwFormat.sampleRate > 0, hwFormat.channelCount > 0 else {
            NSLog("[IppokoAudio] Invalid input format: sr=%f ch=%d", hwFormat.sampleRate, hwFormat.channelCount)
            escalateStalledRecovery(reason: "invalid input format")
            return
        }
        let monoFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: hwFormat.sampleRate, channels: 1, interleaved: false)!
        converter = AVAudioConverter(from: monoFormat, to: targetFormat)
        NSLog("[IppokoAudio] Formats: in=%.0f Hz %d ch, out=%.0f Hz %d ch (AEC=%@)",
              hwFormat.sampleRate, hwFormat.channelCount, outFormat.sampleRate, outFormat.channelCount, aecActive ? "on" : "off")
        diagFramesLogged = 0
        inputNode.installTap(onBus: 0, bufferSize: AVAudioFrameCount(hwFormat.sampleRate * 0.08), format: hwFormat) { [weak self] buf, _ in
            self?.handleInputBuffer(buf, monoFormat: monoFormat)
        }

        // Observe configuration changes BEFORE engine.start(): VPIO often settles its channel layout
        // right after start (e.g. built-in mic 1ch -> 3ch, aggregate 3ch -> 5ch), which stops the engine.
        let startTime = Date()
        configObserver = NotificationCenter.default.addObserver(forName: .AVAudioEngineConfigurationChange, object: engine, queue: nil) { [weak self] _ in
            let interrupted = ProcessInfo.processInfo.systemUptime
            self?.audioQueue.async { [weak self] in
                guard let self, self.startGeneration == gen else { return }
                self.pausePlayback(at: interrupted)
                switch AudioRecoveryPolicy.configChangeAction(activeRoute: self.activeRoute, currentRoute: CoreAudioHelper.currentRoute(),
                                                              activeVoiceProcessing: self.activeVoiceProcessing ?? self.lastAECEnabled,
                                                              desiredVoiceProcessing: self.desiredVoiceProcessing,
                                                              rewireAttempts: self.rewireAttempts, maxRewires: Self.maxInPlaceRewires,
                                                              receivedInput: self.lastInput >= startTime) {
                case .rewire:
                    self.scheduleRewire(reason: "audio configuration changed", delay: 0.15)
                case .rebuild(countAsStall: false):
                    self.stalledRecoveryAttempts = 0
                    self.scheduleRebuild(reason: "audio configuration changed", delay: 0.25)
                case .rebuild(countAsStall: true):
                    self.escalateStalledRecovery(reason: "audio configuration changed before input")
                case .relaunch:
                    self.scheduleRelaunch(reason: "audio configuration changed")
                }
            }
        }
        engine.prepare()
        do {
            try engine.start()
            isRunning = true
            // Publish the new echo-cancellation policy before the worker accepts or resumes speech.
            onStatusChange?(status)
            resumePlayback(on: playerNode)
            audioQueue.asyncAfter(deadline: .now() + 4.0) { [weak self] in
                guard let self, self.isRunning, self.startGeneration == gen else { return }
                if self.lastInput >= startTime {
                    self.stalledRecoveryAttempts = 0
                    self.rewireAttempts = 0
                    MicStallRetries.reset()
                } else {
                    let running = self.engine?.isRunning == true ? "yes" : "no"
                    self.escalateStalledRecovery(reason: "no mic input 4s after start (\(hwFormat.channelCount) ch, engineRunning=\(running))")
                }
            }
        } catch {
            NSLog("[IppokoAudio] Failed to start AVAudioEngine: %@", error.localizedDescription)
            removeConfigObserver()
            inputNode.removeTap(onBus: 0)
            if isRewire {
                escalateStalledRecovery(reason: "rewire engine.start failed")
            } else if aecActive {
                // The app saves AEC off and starts the next worker with a plain engine
                requestRelaunch("Voice Processing failed to start, turning hardware AEC off", disableAEC: true)
            } else {
                escalateStalledRecovery(reason: "engine.start failed")
            }
        }
    }

    private static func rms(_ p: UnsafePointer<Float>, _ n: Int) -> Float {
        sqrt((0..<n).reduce(Float(0)) { $0 + p[$1] * p[$1] } / Float(n))
    }

    private static func monoBuffer(_ format: AVAudioFormat, _ samples: UnsafePointer<Float>, count: Int) -> AVAudioPCMBuffer? {
        guard let buf = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count)) else { return nil }
        buf.frameLength = AVAudioFrameCount(count)
        memcpy(buf.floatChannelData![0], samples, count * MemoryLayout<Float>.size)
        return buf
    }

    private static func convert(_ input: AVAudioPCMBuffer, _ converter: AVAudioConverter, to format: AVAudioFormat) -> AVAudioPCMBuffer? {
        let capacity = AVAudioFrameCount(ceil(Double(input.frameLength) * format.sampleRate / input.format.sampleRate)) + 32
        guard let out = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: capacity) else { return nil }
        var consumed = false, error: NSError?
        let status = converter.convert(to: out, error: &error) { _, outStatus in
            if consumed {
                outStatus.pointee = .noDataNow
                return nil
            }
            consumed = true
            outStatus.pointee = .haveData
            return input
        }
        return status == .error || error != nil ? nil : out
    }

    private func handleInputBuffer(_ buffer: AVAudioPCMBuffer, monoFormat: AVAudioFormat) {
        let frameCount = Int(buffer.frameLength), now = Date()
        guard frameCount > 0, let channelData = buffer.floatChannelData else { return }
        diagFramesLogged += 1
        if diagFramesLogged == 40 {
            let parts = (0..<Int(buffer.format.channelCount)).map { String(format: "ch%d=%.5f", $0, Self.rms(channelData[$0], frameCount)) }
            NSLog("[IppokoAudio] Input RMS after ~3s: %@", parts.joined(separator: " "))
        }
        let finishedReport: [Float]? = diagLock.withLock {
            lastInputBufferAt = now
            if now < levelReportUntil {
                levelReportSamples.append(Self.rms(channelData[0], frameCount))
                return nil
            }
            defer { levelReportSamples.removeAll() }
            return levelReportSamples.isEmpty ? nil : levelReportSamples.sorted()
        }
        if let s = finishedReport {
            let db = { (x: Float) in 20 * log10(max(x, 1e-7)) }
            NSLog("[IppokoAudio] Level report (AEC=%@): median %.1f dBFS, p90 %.1f dBFS, max %.1f dBFS over %d buffers",
                  status.aecActive ? "on" : "off", db(s[s.count / 2]), db(s[Int(Double(s.count) * 0.9)]), db(s.last!), s.count)
        }
        guard let converter, let mono = Self.monoBuffer(monoFormat, channelData[0], count: frameCount),
              let out = Self.convert(mono, converter, to: targetFormat), out.frameLength > 0 else { return }
        residual.append(contentsOf: UnsafeBufferPointer(start: out.floatChannelData![0], count: Int(out.frameLength)))
        while residual.count >= Self.targetFrameSamples {
            let chunk = Array(residual.prefix(Self.targetFrameSamples))
            residual.removeFirst(Self.targetFrameSamples)
            // VPIO/converter can emit NaN, which must never reach SwiftUI layout through the meters
            let rms = chunk.withUnsafeBufferPointer { Self.rms($0.baseAddress!, $0.count) }
            let level = rms.isFinite ? min(1.0, rms * 14.0) : 0
            DispatchQueue.main.async { [weak self] in self?.onAudioLevel?(level) }
            onAudioFrame?(chunk)
        }
    }

    func playPCM(id: String, sampleRate: Double, samples: [Float]) {
        audioQueue.async { [weak self] in
            guard let self else { return }
            guard sampleRate.isFinite, sampleRate > 0, !samples.isEmpty else {
                self.onPlaybackDone?(id)
                return
            }
            let clip = PlaybackClip(id: id, sampleRate: sampleRate, samples: samples)
            if !self.isRunning || self.engine?.isRunning != true { self.pausePlayback() }
            let playing = self.playbackLock.withLock { self.pausedAt == nil }
            self.playbackQueue.enqueue(clip, playing: playing, now: ProcessInfo.processInfo.systemUptime)
            if playing, let player = self.playerNode { self.schedule(clip, on: player) }
        }
    }

    private func schedule(_ clip: PlaybackClip, on player: AVAudioPlayerNode) {
        let id = clip.id
        guard let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: clip.sampleRate, channels: 1, interleaved: false),
              let source = clip.samples.withUnsafeBufferPointer({ Self.monoBuffer(format, $0.baseAddress!, count: $0.count) }) else {
            return completePlayback(id)
        }
        let buffer: AVAudioPCMBuffer
        if abs(clip.sampleRate - playbackFormat.sampleRate) >= 1 {
            guard let converter = AVAudioConverter(from: format, to: playbackFormat),
                  let converted = Self.convert(source, converter, to: playbackFormat) else { return completePlayback(id) }
            buffer = converted
        } else {
            buffer = source
        }
        guard engine?.isRunning == true else { return pausePlayback() }
        guard let generation = playbackLock.withLock({ pausedAt == nil ? playbackGeneration : nil }) else { return }
        NSLog("[IppokoAudio] Playing %d samples @ %.0f Hz (id=%@)", clip.samples.count, clip.sampleRate, String(id.prefix(8)))
        player.scheduleBuffer(buffer, completionCallbackType: .dataPlayedBack) { [weak self] _ in
            self?.audioQueue.async { [weak self] in
                guard let self, self.playbackLock.withLock({ self.playbackGeneration == generation }) else { return }
                guard self.engine?.isRunning == true, self.playerNode?.isPlaying == true else { return self.pausePlayback() }
                self.completePlayback(id)
            }
        }
        if !player.isPlaying { player.play() }
    }

    private func completePlayback(_ id: String) {
        if playbackQueue.markCompleted(id: id, now: ProcessInfo.processInfo.systemUptime) { onPlaybackDone?(id) }
    }

    func stopPlayback() {
        audioQueue.async { [weak self] in
            guard let self else { return }
            self.playbackLock.withLock { self.playbackGeneration &+= 1 }
            self.playerNode?.stop()
            self.playbackQueue.clear().forEach { self.onPlaybackDone?($0) }
        }
    }
}

enum MicStallRetries {
    static let limit = 2
    private static let countKey = "micStallRetryCount", sinceKey = "micStallRetrySince"
    static var count: Int { UserDefaults.standard.integer(forKey: countKey) }

    static func take() -> Bool {
        let d = UserDefaults.standard, now = Date().timeIntervalSince1970
        if now - d.double(forKey: sinceKey) > 120 {
            d.set(now, forKey: sinceKey)
            d.set(0, forKey: countKey)
        }
        guard count < limit else { return false }
        d.set(count + 1, forKey: countKey)
        d.synchronize()
        return true
    }

    static func reset() {
        UserDefaults.standard.removeObject(forKey: countKey)
        UserDefaults.standard.removeObject(forKey: sinceKey)
    }
}

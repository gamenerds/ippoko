import AppKit
import AVFoundation
import Combine
import IppokoAudioCore
import IppokoAvatarCore
import IppokoOrbCore
import IppokoPomodoroCore
import SwiftUI

private struct BackendMessage: Decodable {
    struct Wake: Decodable {
        var enabled: Bool?
        var time, onceTime, onceLabel, earliest, latest: String?
    }
    struct WorkHours: Decodable {
        var enabled: Bool?
        var start, end: String?
    }
    var type: String
    var id: String?, sampleRate: Double?, b64F32: String?
    var models: [ModelOption]?
    var localModels: [LocalModelOption]?
    var speechModels: [SpeechModelOption]?
    var speechDownloading: [String]?
    var wakeModel: WakeModelStatus?
    var computerUse: ComputerUseState?
    var sizeBytes: Int64?, totalBytes: Int64?
    var state, detail, assistantName, mode, liveMode, liveLabel, voice, focus, music, model, localModel, speechModel: String?
    var kind, label: String?
    var personality, customPersona: String?
    var muted, listening, musicComments, speech, autoUpdate: Bool?
    var wake: Wake?
    var workHours: WorkHours?
    var usage: UsageCounts?
    var pomodoro: PomodoroSnapshot?
    var text, emoji, replyId: String?
    var event: TraceEvent?
    var events: [TraceEvent]?
    var update: UpdateInfo?
    var items: [ReleaseNote]?
    var failed: [String]?
    var current, error, from: String?

    static let decoder: JSONDecoder = {
        let d = JSONDecoder()
        d.keyDecodingStrategy = .convertFromSnakeCase
        return d
    }()
}

extension String {
    var nonEmpty: String? { isEmpty ? nil : self }
}

extension Published.Publisher {
    var changed: AnyPublisher<Void, Never> { map { _ in () }.eraseToAnyPublisher() }
}

final class IppokoAppDelegate: NSObject, NSApplicationDelegate {
    let appState = AppState()
    let hotkeySettings = HotkeySettings()
    private(set) var settingsWindow: SettingsWindowController!
    private var activityWindow: ActivityWindowController!
    private var whatsNewWindow: WhatsNewWindowController!
    private(set) var bridge: BridgeServer!
    private let macControl = MacControl()
    private var hotkeys: HotkeyManager?
    private var statusItem: NSStatusItem!
    private var popover: NSPopover!
    private var orbController: FloatingOrbController!
    private var audioEngine: AudioWorkerHost!
    private var cancellables = Set<AnyCancellable>()
    private var sigtermSource: DispatchSourceSignal?
    private var modeSeen = false
    private var speechTimeline = SpeechTimeline()
    /// Ticks the status item's countdown while a Pomodoro runs, and only then.
    private var pomodoroTicker: Timer?

    func applicationDidFinishLaunching(_ notification: Notification) {
        guard SingleInstance.claim() else {
            NSLog("[IppokoApp] Another Ippoko is already running; quitting this copy")
            exit(0)
        }
        IppokoPaths.holdRunningVersion()
        NSApp.setActivationPolicy(.accessory)
        NSApp.mainMenu = EditShortcut.mainMenu()
        // launchd stops us with SIGTERM; route it through NSApp.terminate so cleanup (and input restore) runs.
        signal(SIGTERM, SIG_IGN)
        sigtermSource = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .main)
        sigtermSource?.setEventHandler { NSApp.terminate(nil) }
        sigtermSource?.resume()

        audioEngine = AudioWorkerHost()
        bridge = BridgeServer()
        observeNowPlaying()
        if let catalog = AvatarAssets.catalog { appState.avatarLook = catalog.startupLook(saved: appState.avatarLook) }
        orbController = FloatingOrbController(state: appState, onTap: { [weak self] in self?.talkOrInterrupt(from: "the orb") },
                                              onRightClick: { [weak self] in self?.send("cancel_listening") },
                                              onSendText: { [weak self] in self?.sendTextReply($0) })
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        statusItem.autosaveName = "IppokoStatusItem"
        statusItem.behavior = []  // never let it be removed by a cmd-drag (that hides it with no way back)
        statusItem.isVisible = true
        statusItem.button?.action = #selector(togglePopover(_:))
        statusItem.button?.target = self
        updateStatusBarButton()
        observeSessionChangesForStatusItem()
        settingsWindow = SettingsWindowController(app: self)
        activityWindow = ActivityWindowController(app: self)
        whatsNewWindow = WhatsNewWindowController(app: self)
        popover = NSPopover()
        popover.behavior = .transient
        popover.animates = true
        popover.contentViewController = NSHostingController(rootView: MenuBarView(state: appState, hotkeys: hotkeySettings, app: self))
        NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
            guard event.window === self?.popover.contentViewController?.view.window, EditShortcut.perform(event, in: event.window) else { return event }
            return nil
        }

        // Redraw the menu bar item on anything it shows (toast = hotkey confirmations, shown there for ~2s; standby <->
        // always-on keeps daemonState "listening", so the live mode counts too). @Published emits before the property
        // updates, so read the new values on the next runloop turn.
        let s = appState
        Publishers.MergeMany(s.$daemonState.changed, s.$assistantName.changed, s.$toast.changed, s.$emoji.changed,
                             s.$showFloatingOrb.changed, s.$liveMode.changed, s.$micDenied.changed)
            .sink { [weak self] in
                DispatchQueue.main.async {
                    self?.appState.scheduleEmojiClearIfIdle()
                    self?.updateStatusBarButton()
                }
            }
            .store(in: &cancellables)
        s.$pomodoro.changed
            .sink { [weak self] in DispatchQueue.main.async { self?.pomodoroChanged() } }
            .store(in: &cancellables)

        audioEngine.onAudioFrame = { [weak self] frame in self?.bridge.sendAudioFrame(frame) }
        audioEngine.onAudioLevel = { [weak self] level in
            // Only drive the meter while something shows it (SwiftUI re-renders hidden popover content too),
            // quantized so it only re-renders on visible changes
            guard let self else { return }
            let visible = self.popover.isShown || self.settingsWindow.isVisible || self.appState.showFloatingOrb
            let q = visible ? (level * 20).rounded() / 20 : 0
            if q != self.appState.audioLevel { self.appState.audioLevel = q }
        }
        audioEngine.onPlaybackPaused = { [weak self] at in
            self?.send("playback_paused")
            DispatchQueue.main.async { self?.playbackPaused(at: at) }
        }
        audioEngine.onPlaybackResumed = { [weak self] at in
            DispatchQueue.main.async { self?.playbackResumed(at: at) }
        }
        audioEngine.onPlaybackDone = { [weak self] id in
            self?.send("playback_done", ["id": id])
            DispatchQueue.main.async { self?.clipFinished(id) }
        }
        audioEngine.onInputDead = { [weak self] in
            guard let self else { return }
            self.appState.flash("Mic not working", seconds: 6)
            self.send("mic_dead", ["mic": self.appState.micName])
        }
        audioEngine.onAECDisabledByFailure = { [weak self] in self?.appState.aecEnabled = false }
        audioEngine.onStatusChange = { [weak self] status in
            guard let self else { return }
            self.appState.aecActive = status.aecActive
            self.appState.micName = status.micName
            self.appState.outputName = status.outputName
            self.sendAudioStatus(status)
        }
        bridge.onBackendConnected = { [weak self] connected in
            guard let self else { return }
            self.appState.backendConnected = connected
            if connected {
                self.sendAudioStatus(self.audioEngine.status)
                self.send("set_listening", ["enabled": self.appState.listeningEnabled])
                if self.whatsNewWindow.isVisible { self.send("get_releases") }
                if self.activityWindow.isVisible { self.send("trace_history") }
            } else {
                self.appState.daemonState = "starting"
                self.appState.stateDetail = "Reconnecting to MLX brain..."
                self.appState.liveMode = ""
                self.appState.forgetBackendWork()
            }
        }
        macControl.start()
        // The first value is only the default; the next one is what the user chose.
        s.$computerUse.dropFirst().map(\.enabled).removeDuplicates().sink { [macControl] in macControl.setComputerUse($0) }.store(in: &cancellables)
        bridge.onControlMessage = { [weak self] data in self?.handleBackendMessage(data) }
        bridge.onBackendExited = { UpdateWatchdog.backendExited() }

        hotkeys = HotkeyManager { [weak self] action, pressed in
            if pressed { self?.hotkeyPressed(action) } else { self?.hotkeyReleased(action) }
        }
        hotkeySettings.$bindings.receive(on: DispatchQueue.main).sink { [weak self] bindings in
            if let self, let hotkeys = self.hotkeys { self.hotkeySettings.failed = hotkeys.apply(bindings) }
        }.store(in: &cancellables)
        observeScriptTriggers()

        orbController.setVisible(appState.showFloatingOrb)
        appState.micOptions = CoreAudioHelper.physicalInputs()
        // The audio worker watches the same changes and recovers by itself; this only refreshes the Settings list.
        CoreAudioHelper.observeSystemAudioChanges { [weak self] _ in self?.appState.micOptions = CoreAudioHelper.physicalInputs() }
        bridge.start()
        startAudioWhenAuthorized()
        AppRelauncher.app = self
        let firstLaunch = !UserDefaults.standard.bool(forKey: "onboardingShown.v1")
        UserDefaults.standard.set(true, forKey: "onboardingShown.v1")
        if AppRelauncher.handoff?.openSettings == true || firstLaunch {
            DispatchQueue.main.asyncAfter(deadline: .now() + (firstLaunch ? 1.0 : 0.5)) { [weak self] in self?.openSettings() }
        }
        if let from = AppRelauncher.handoff?.updatedFrom {
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { [weak self] in self?.openWhatsNew(updatedFrom: from) }
        }
        UpdateWatchdog.armIfOnTrial(relaunch: { [weak self] in self?.restartApp() })
    }

    private func observeScriptTriggers() {
        func observe(_ name: String, _ handler: @escaping (IppokoAppDelegate) -> Void) {
            DistributedNotificationCenter.default().addObserver(forName: Notification.Name(name), object: nil, queue: .main) { [weak self] _ in
                if let self { handler(self) }
            }
        }
        for action in HotkeyAction.allCases { observe("com.ippoko.\(action.rawValue)") { $0.hotkeyPressed(action) } }
        observe("com.ippoko.holdToTalk.release") { $0.hotkeyReleased(.holdToTalk) }
        observe("com.ippoko.openSettings") { $0.openSettings() }
        observe("com.ippoko.talkNow") { $0.talkOrInterrupt(from: "a talk request") }
        observe("com.ippoko.toggleMute") { $0.toggleMute() }
        observe("com.ippoko.restart") { $0.restartApp() }
        observe("com.ippoko.debug.levelReport") { $0.audioEngine.startLevelReport(seconds: 6) }
        observe("com.ippoko.debug.restartAudio") { $0.audioEngine.scheduleRestart(reason: "debug", preferredMicUID: $0.appState.preferredMicUID) }
        observe("com.ippoko.debug.toggleAEC") { $0.setAEC(!$0.appState.aecEnabled) }
        // macOS posts this when the user changes the permission, a moment before the app can see it.
        observe("com.apple.accessibility.api") { app in
            DispatchQueue.main.asyncAfter(deadline: .now() + 1) { app.appState.controlAllowed = MacPermission.isOn }
        }
        observe("com.apple.screenIsUnlocked") {
            $0.refreshStatusItem(reason: "screen unlocked")
            $0.recheckMicPermission()
            $0.audioEngine.restartIfInputStalled(reason: "screen unlocked")
        }
    }

    func applicationDidBecomeActive(_ notification: Notification) {
        recheckMicPermission()
        appState.controlAllowed = MacPermission.isOn
    }

    /// AVAudioEngine silently delivers zeros without mic permission, so ask explicitly first.
    private func startAudioWhenAuthorized() {
        let status = AVCaptureDevice.authorizationStatus(for: .audio)
        NSLog("[IppokoAudio] Microphone permission at launch: %@", ["notDetermined", "restricted", "denied", "authorized"][min(Int(status.rawValue), 3)])
        switch status {
        case .authorized: audioEngine.start(aecEnabled: appState.aecEnabled, preferredMicUID: appState.preferredMicUID)
        case .notDetermined:
            NSApp.activate(ignoringOtherApps: true)
            AVCaptureDevice.requestAccess(for: .audio) { [weak self] granted in
                DispatchQueue.main.async {
                    guard let self else { return }
                    guard granted else { return self.showMicDenied() }
                    self.audioEngine.start(aecEnabled: self.appState.aecEnabled, preferredMicUID: self.appState.preferredMicUID)
                }
            }
        default: showMicDenied()
        }
    }

    private func showMicDenied() {
        NSLog("[IppokoAudio] Microphone permission denied for Ippoko.app")
        appState.micDenied = true
        let key = "micSettingsOpenedAt", now = Date().timeIntervalSince1970
        guard now - UserDefaults.standard.double(forKey: key) > 86_400 else { return }
        UserDefaults.standard.set(now, forKey: key)
        NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone")!)
    }

    private func recheckMicPermission() {
        guard appState.micDenied, AVCaptureDevice.authorizationStatus(for: .audio) == .authorized else { return }
        NSLog("[IppokoAudio] Microphone permission granted; starting audio")
        appState.micDenied = false
        audioEngine.start(aecEnabled: appState.aecEnabled, preferredMicUID: appState.preferredMicUID)
    }

    func applicationWillTerminate(_ notification: Notification) { cleanupForExit() }

    /// Quit cleanup. A relaunch that is underway hands the mic straight over: flipping the system default input back and
    /// forth within a second upsets Core Audio. Quitting during the rebuild before it still restores the input.
    func cleanupForExit() {
        macControl.stop()
        hotkeys?.stop()
        audioEngine?.stopSync()
        bridge?.stop()
        if !AppRelauncher.handoffStarted { CoreAudioHelper.restoreDefaultInput() }
    }

    @objc private func togglePopover(_ sender: AnyObject?) {
        guard let button = statusItem.button else { return }
        if popover.isShown {
            popover.performClose(sender)
        } else {
            recheckMicPermission()
            popover.show(relativeTo: button.bounds, of: button, preferredEdge: .minY)
            popover.contentViewController?.view.window?.makeKey()
        }
    }

    /// The menu bar can drop our drawing across lock/unlock, fast user switching, display sleep and screen changes
    /// (and when we start while the screen is locked, before the session is active). Re-apply on each of them.
    private func observeSessionChangesForStatusItem() {
        for name in [NSWorkspace.sessionDidBecomeActiveNotification, NSWorkspace.screensDidWakeNotification, NSWorkspace.didWakeNotification] {
            NSWorkspace.shared.notificationCenter.addObserver(forName: name, object: nil, queue: .main) { [weak self] note in
                self?.refreshStatusItem(reason: note.name.rawValue)
            }
        }
        NotificationCenter.default.addObserver(forName: NSApplication.didChangeScreenParametersNotification, object: nil, queue: .main) { [weak self] _ in
            self?.refreshStatusItem(reason: "screen parameters changed")
        }
        if screenIsLocked() { NSLog("[IppokoApp] Launched while the screen is locked; the menu bar icon is re-applied on unlock") }
        DispatchQueue.main.asyncAfter(deadline: .now() + 2) { [weak self] in self?.refreshStatusItem(reason: nil) }
    }

    /// Force a full redraw of the status item: clear, then re-apply image + title (again after a short delay,
    /// because the menu bar host can lag the unlock/wake notification).
    private func refreshStatusItem(reason: String?) {
        if let reason { NSLog("[IppokoApp] Re-applying menu bar icon (%@)", reason) }
        let apply: () -> Void = { [weak self] in
            guard let self, let item = self.statusItem, let button = item.button else { return }
            item.isVisible = true
            button.image = nil
            button.title = ""
            self.updateStatusBarButton()
            button.needsDisplay = true
        }
        apply()
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.5, execute: apply)
    }

    /// A running or paused Pomodoro shows its countdown where the initial usually sits.
    private func updateStatusBarButton() {
        guard let button = statusItem?.button else { return }
        let s = appState, name = s.pomodoro.menuBarLabel(at: Date().timeIntervalSince1970) ?? s.initial
        if !s.showFloatingOrb && !s.emoji.isEmpty && s.toast.isEmpty {
            button.image = nil
            button.title = "\(s.emoji) \(name)"
            return
        }
        button.image = NSImage(systemSymbolName: s.stateSymbol, accessibilityDescription: "\(s.assistantName): \(s.liveModeLabel)")
        button.image?.isTemplate = true
        button.imagePosition = .imageLeading
        button.toolTip = "\(s.assistantName): \(s.micDenied ? s.shownDetail : (s.daemonState == "listening" ? s.liveModeLabel : s.stateDetail))"
        button.title = " " + (s.toast.isEmpty ? name : s.toast)
    }

    /// Restarts the ticker on each change, lined up with the countdown's second boundaries.
    private func pomodoroChanged() {
        pomodoroTicker?.invalidate()
        pomodoroTicker = nil
        updateStatusBarButton()
        let p = appState.pomodoro
        guard p.status == .running, let endsAt = p.endsAt else { return }
        let left = endsAt - Date().timeIntervalSince1970
        guard left > 0 else { return }
        let ticker = Timer(fire: Date().addingTimeInterval(left.truncatingRemainder(dividingBy: 1) + 0.02), interval: 1, repeats: true) { [weak self] _ in
            self?.updateStatusBarButton()
        }
        ticker.tolerance = 0.05
        RunLoop.main.add(ticker, forMode: .common)
        pomodoroTicker = ticker
    }

    /// Sends `command` and shows its effect at once; the backend's next `state` replaces the guess.
    private func runPomodoro(_ command: PomodoroCommand) {
        send(command.wireType, command.wireFields.mapValues(\.base))
        appState.pomodoro = appState.pomodoro.applying(command, now: Date().timeIntervalSince1970)
    }

    func startPomodoro(phase: PomodoroPhase, minutes: Int) { runPomodoro(.start(phase: phase, minutes: minutes)) }
    func pausePomodoro() { runPomodoro(.pause) }
    func resumePomodoro() { runPomodoro(.resume) }
    func stopPomodoro() { runPomodoro(.stop) }
    func skipPomodoro() { runPomodoro(.skip) }

    /// `active` turns the running timer to `minutes` left; otherwise it sets the length `phase` starts with.
    func setPomodoroMinutes(_ minutes: Int, phase: PomodoroPhase, active: Bool) {
        runPomodoro(active ? .setRemaining(minutes: minutes) : .setDefault(phase: phase, minutes: minutes))
    }

    func send(_ type: String, _ fields: [String: Any] = [:]) { bridge?.sendControl(fields.merging(["type": type]) { $1 }) }

    private func sendAudioStatus(_ s: AudioStatus) {
        var payload: [String: Any] = ["enabled": s.aecActive, "mic": s.micName, "output": s.outputName]
        if let hp = s.outputIsHeadphones { payload["output_is_headphones"] = hp }
        send("aec_status", payload)
    }

    func openFile(_ relativePath: String) { NSWorkspace.shared.open(URL(fileURLWithPath: IppokoPaths.dataHome + "/" + relativePath)) }

    func openSettings() {
        popover.performClose(nil)
        settingsWindow.show()
    }

    func openActivity() {
        popover.performClose(nil)
        activityWindow.show()
    }

    func openWhatsNew(updatedFrom: String? = nil) {
        popover.performClose(nil)
        whatsNewWindow.show(updatedFrom: updatedFrom)
    }

    func selectMic(_ uid: String) {
        guard uid != appState.preferredMicUID else { return }
        appState.preferredMicUID = uid
        audioEngine.scheduleRestart(reason: "mic selected in Settings", delay: 0.1, preferredMicUID: uid, restoreOriginalDefault: uid.isEmpty)
    }

    func selectModel(_ key: String) {
        guard let m = appState.models.first(where: { $0.id == key }), key != appState.modelKey else { return }
        send("set_model", ["provider": m.provider, "model": m.model])
        appState.flash("Model: \(m.label)")
    }

    func selectLocalModel(_ id: String) {
        guard let m = appState.localModels.first(where: { $0.id == id }), id != appState.localModelId else { return }
        appState.localModelId = id
        send("set_local_model", ["id": id])
        appState.flash("Local model: \(m.title)")
    }

    func downloadLocalModel(_ m: LocalModelOption) {
        send("download_local_model", ["id": m.id])
        appState.flash("Downloading \(m.label)…", seconds: 3)
    }

    func selectSpeechModel(_ id: String) {
        guard let m = appState.speechModels.first(where: { $0.id == id }), id != appState.speechModelId else { return }
        send("set_speech_model", ["id": id])
        appState.flash("Speech model: \(m.label)")
    }

    func downloadSpeechModel(_ m: SpeechModelOption) {
        appState.speechDownloadingIds.insert(m.id)
        send("download_speech_model", ["id": m.id])
        appState.flash("Downloading \(m.label)…", seconds: 3)
    }

    func trainWakeModel(tier: String) {
        send("train_wake_model", ["tier": tier])
        appState.flash("Training fast wake word…", seconds: 3)
    }

    func cancelWakeTraining() {
        send("cancel_wake_training")
        appState.flash("Cancelling wake word training…")
    }

    func deleteWakeModel() {
        send("delete_wake_model")
        appState.flash("Removing fast wake word…")
    }

    func deleteWakeTrainingData() {
        send("delete_wake_training_data")
        appState.flash("Deleted wake training data")
    }

    func switchToDownloadedModel(_ prompt: DownloadedModelPrompt) {
        appState.pendingModelSwitch = nil
        if prompt.kind == "local" {
            selectLocalModel(prompt.id)
        } else {
            selectSpeechModel(prompt.id)
        }
    }

    func deleteLocalModel(_ model: LocalModelOption) {
        appState.deletingLocalModelIds.insert(model.id)
        send("delete_local_model", ["id": model.id])
        appState.flash("Deleting \(model.label)…")
    }

    func selectPersonality(_ key: String) {
        guard let p = appState.personalityPresets.first(where: { $0.key == key }), key != appState.personality else { return }
        appState.personality = key
        send("set_personality", ["personality": key])
        appState.flash("Personality: \(p.label)")
    }

    func saveCustomPersona(_ text: String) {
        appState.customPersona = text
        send("set_custom_persona", ["text": text])
        appState.flash("Persona updated")
    }

    func setAEC(_ enabled: Bool) {
        guard enabled != appState.aecEnabled else { return }
        appState.aecEnabled = enabled
        audioEngine.respawn(aecEnabled: enabled, preferredMicUID: appState.preferredMicUID, reason: "AEC toggled in Settings")
    }

    func restartApp() {
        guard !AppRelauncher.isRelaunching else { return }
        appState.restarting = true
        AppRelauncher.relaunch()
    }

    func setOrb(_ show: Bool) {
        appState.showFloatingOrb = show
        orbController.setVisible(show)
    }

    /// The avatar needs the orb below it, so showing one shows both.
    func setAvatar(_ show: Bool) {
        appState.showAvatar = show
        if show && !appState.showFloatingOrb { setOrb(true) }
    }

    func resetThread() {
        send("reset_thread")
        appState.clearConversation()
    }

    func setListening(_ on: Bool) {
        send("set_listening", ["enabled": on])
        appState.flash(on ? "Listening on" : "Listening off")
    }

    /// Stops the voice, and the tooltip's text where the voice stopped.
    private func stopSpeaking() {
        audioEngine.stopPlayback()
        let now = AppState.uptime
        appState.updateTranscript(at: now) { $0.stopAll(at: now) }
    }

    func sendTextReply(_ text: String) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        if appState.daemonState == "speaking" { stopSpeaking() }
        appState.lastTranscript = trimmed
        send("send_text", ["text": trimmed])
    }

    func talkOrInterrupt(from source: String) {
        switch appState.daemonState {
        case "speaking":
            stopSpeaking()
            send("interrupt", ["from": source])
        case "hearing_you":
            // Show the click landed right away; the backend's own state follows within a frame or two
            appState.daemonState = "transcribing"
            appState.stateDetail = "Transcribing..."
            send("talk_now", ["from": source])
        case "transcribing", "thinking": return
        default: send("talk_now", ["from": source])
        }
    }

    @discardableResult
    func toggleMute() -> Bool {
        let next = !appState.muted
        if next { stopSpeaking() }
        send("set_muted", ["muted": next])
        return next
    }

    func beginShortcutRecording() { hotkeys?.suspend() }
    func endShortcutRecording() { if let hotkeys { hotkeySettings.failed = hotkeys.resume() } }

    private func hotkeyPressed(_ action: HotkeyAction) {
        switch action {
        case .talk: talkOrInterrupt(from: "the Talk hotkey")
        case .mute: appState.flash(toggleMute() ? "Muted" : "Unmuted")
        case .cycleMode: send("cycle_mode")
        case .toggleListening: setListening(!appState.listeningEnabled)
        case .holdToTalk:
            guard !appState.pttHeld, !appState.muted else { return }
            appState.pttHeld = true
            stopSpeaking()
            send("ptt_start")
        }
    }

    private func hotkeyReleased(_ action: HotkeyAction) {
        guard action == .holdToTalk, appState.pttHeld else { return }
        appState.pttHeld = false
        send("ptt_end")
    }

    private func observeNowPlaying() {
        for (name, app) in [("com.spotify.client.PlaybackStateChanged", "Spotify"), ("com.apple.Music.playerInfo", "Apple Music")] {
            DistributedNotificationCenter.default().addObserver(forName: Notification.Name(name), object: nil, queue: .main) { [weak self] note in
                let info = note.userInfo ?? [:], playerState = info["Player State"] as? String
                NSLog("[IppokoMusic] %@: %@", app, playerState ?? "?")
                self?.send("now_playing", ["app": app, "playing": playerState == "Playing",
                                           "artist": info["Artist"] as? String ?? "", "track": info["Name"] as? String ?? ""])
            }
        }
    }

    private func handleBackendMessage(_ data: Data) {
        guard let msg = try? BackendMessage.decoder.decode(BackendMessage.self, from: data) else { return }
        switch msg.type {
        case "play_pcm":
            let id = msg.id ?? UUID().uuidString
            guard let b64 = msg.b64F32, let raw = Data(base64Encoded: b64) else {
                send("playback_done", ["id": id])
                return
            }
            var samples = [Float](repeating: 0, count: raw.count / MemoryLayout<Float>.size)
            _ = samples.withUnsafeMutableBytes { raw.copyBytes(to: $0) }
            let rate = msg.sampleRate ?? 24000
            if rate.isFinite, rate > 0, !samples.isEmpty {
                let speech = msg.speech != false, caption = msg.text?.nonEmpty
                let frames = speech ? LipFrames(samples: samples, sampleRate: rate) : nil
                let spoken = caption.map { SpokenClip(text: $0, replyId: msg.replyId ?? "",
                                                      activeWindow: AudibleTranscript.activeSpeechWindow(samples: samples, sampleRate: rate)) }
                DispatchQueue.main.async { [weak self] in self?.clipQueued(id, frames, spoken, duration: Double(samples.count) / rate) }
            }
            audioEngine.playPCM(id: id, sampleRate: rate, samples: samples)
        case "stop_playback":
            audioEngine.stopPlayback()
            let now = AppState.uptime
            DispatchQueue.main.async { [weak self] in
                self?.speechTimeline.stopAll()
                self?.appState.avatarSpeech.send(.stopped)
                self?.appState.updateTranscript(at: now) { $0.stopAll(at: now) }
            }
        case "mac_request": macControl.handle(data) { [weak self] in self?.bridge.sendControl($0) }
        default:
            DispatchQueue.main.async { [weak self] in self?.apply(msg) }
        }
    }

    private struct SpokenClip {
        let text, replyId: String
        let activeWindow: (start: TimeInterval, end: TimeInterval)
    }

    /// `frames` is nil for a chime, which takes its turn in the queue without moving the mouth; `spoken` is nil for any
    /// clip without words to show.
    private func clipQueued(_ id: String, _ frames: LipFrames?, _ spoken: SpokenClip?, duration: TimeInterval) {
        let now = AppState.uptime, delay = speechTimeline.enqueue(id: id, duration: duration, now: now)
        if let frames { appState.avatarSpeech.send(.clip(frames, delay: delay)) }
        if let spoken {
            appState.updateTranscript(at: now) {
                $0.enqueueClip(id: id, replyId: spoken.replyId, text: spoken.text, startTime: now + delay, duration: duration,
                               activeWindow: spoken.activeWindow)
            }
        }
    }

    private func clipFinished(_ id: String) {
        let now = AppState.uptime, wasPaused = speechTimeline.isPaused
        if speechTimeline.finished(id: id, now: now) {
            appState.avatarSpeech.send(.stopped)
        } else if wasPaused && !speechTimeline.isPaused {
            appState.avatarSpeech.send(.resumed)
        }
        let clearTranscriptPause = !speechTimeline.isPaused
        appState.updateTranscript(at: now) {
            $0.clipFinished(id: id, now: now)
            if clearTranscriptPause { $0.resumePlayback(at: now) }
        }
    }

    private func playbackPaused(at now: TimeInterval) {
        speechTimeline.pause(at: now)
        guard speechTimeline.isPaused else { return }
        appState.avatarSpeech.send(.paused)
        appState.updateTranscript(at: now) { $0.pausePlayback(at: now) }
    }

    private func playbackResumed(at now: TimeInterval) {
        speechTimeline.resume(at: now)
        appState.avatarSpeech.send(.resumed)
        appState.updateTranscript(at: now) { $0.resumePlayback(at: now) }
    }

    private func apply(_ msg: BackendMessage) {
        let s = appState
        switch msg.type {
        case "model_catalog":
            s.models = msg.models ?? []
            s.localModels = msg.localModels ?? s.localModels
            s.deletingLocalModelIds = []
        case "local_model_download":
            s.localModelDownload = msg.id?.nonEmpty.map { LocalModelDownload(id: $0, sizeBytes: msg.sizeBytes ?? 0, totalBytes: msg.totalBytes ?? 0) }
        case "model_downloaded":
            if let kind = msg.kind, let id = msg.id, let label = msg.label {
                s.pendingModelSwitch = DownloadedModelPrompt(kind: kind, id: id, label: label)
                s.flash("\(label) downloaded", seconds: 3)
            }
        case "transcript": if let text = msg.text { s.lastTranscript = text }
        case "reply": if let text = msg.text { s.lastReply = text }
        case "trace": if let ev = msg.event { s.trace.append(ev) }
        case "trace_history": if let all = msg.events { s.trace.replace(all) }
        case "spoke":
            guard let text = msg.text, !text.isEmpty else { return }
            s.updateTranscript { $0.receiveFullText(replyId: msg.replyId ?? "", text: text) }
            s.showEmoji(msg.emoji ?? "")
        case "audible_chunk":
            if let text = msg.text { s.updateTranscript { $0.receiveAudibleChunk(replyId: msg.replyId ?? "", text: text) } }
        case "state":
            if let m = msg.mode {
                if m != s.mode && s.backendConnected && modeSeen { s.flash("Mode: \(AppState.modeLabel(m))", seconds: 2.2) }
                modeSeen = true
            }
            func assign<T>(_ updates: [(T?, ReferenceWritableKeyPath<AppState, T>)]) {
                for (value, field) in updates { if let value { s[keyPath: field] = value } }
            }
            let w = msg.wake, hours = msg.workHours
            assign([(msg.mode, \.mode), (msg.state, \.daemonState), (s.restarting ? nil : msg.detail, \.stateDetail), (msg.liveMode, \.liveMode),
                    (msg.liveLabel, \.liveLabel), (msg.voice, \.voicePreset), (msg.focus, \.focusLabel), (msg.music, \.nowPlaying),
                    (msg.personality, \.personality), (msg.customPersona, \.customPersona),
                    (msg.model, \.modelKey), (msg.localModel, \.localModelId), (msg.speechModel, \.speechModelId),
                    (w?.onceTime, \.wakeOnceTime), (w?.onceLabel, \.wakeOnceLabel),
                    (msg.assistantName?.nonEmpty, \.assistantName), (w?.time?.nonEmpty, \.wakeTime),
                    (w?.earliest?.nonEmpty, \.wakeEarliest), (w?.latest?.nonEmpty, \.wakeLatest),
                    (hours?.start?.nonEmpty, \.workStart), (hours?.end?.nonEmpty, \.workEnd)])
            assign([(msg.muted, \.muted), (msg.musicComments, \.musicComments), (msg.autoUpdate, \.autoUpdate), (w?.enabled, \.wakeEnabled),
                    (hours?.enabled, \.workHoursEnabled), (s.pttHeld ? nil : msg.listening, \.listeningEnabled)])
            if let usage = msg.usage { s.usage = usage }
            if let pomodoro = msg.pomodoro { s.pomodoro = pomodoro }
            if let speechModels = msg.speechModels { s.speechModels = speechModels }
            if let downloading = msg.speechDownloading { s.speechDownloadingIds = Set(downloading) }
            if let wakeModel = msg.wakeModel { s.wakeModel = wakeModel }
            if let computerUse = msg.computerUse { s.computerUse = computerUse }
            if let update = msg.update { s.update = update }
        case "releases":
            s.releases.items = msg.items ?? []
            s.releases.current = msg.current ?? ""
            s.releases.error = msg.error ?? ""
            s.releases.failed = msg.failed ?? []
        case "restart_for_update":
            AppRelauncher.updatedFrom = msg.from
            restartApp()
        default: break
        }
    }
}

enum SingleInstance {
    private static var lockFD: Int32 = -1

    static func claim() -> Bool {
        let path = IppokoRuntimeDir.file("app.lock")
        let fd = open(path, O_RDWR | O_CREAT | O_CLOEXEC, 0o600)
        guard fd >= 0 else {
            NSLog("[IppokoApp] Can't open %@ (errno %d); skipping the single-instance check", path, errno)
            return true
        }
        if flock(fd, LOCK_EX | LOCK_NB) != 0 {
            var buf = [UInt8](repeating: 0, count: 32)
            let n = max(0, pread(fd, &buf, buf.count - 1, 0))
            let holder = pid_t(String(decoding: buf[0..<n], as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)) ?? 0
            guard AppRelauncher.underLaunchd, holder > 0, holder != getpid() else {
                close(fd)
                return false
            }
            NSLog("[IppokoApp] A hand-opened Ippoko (pid=%d) is running; the LaunchAgent copy takes over", holder)
            kill(holder, SIGTERM)
            if !waitForLock(fd, seconds: 5) {
                NSLog("[IppokoApp] Ippoko pid=%d ignored SIGTERM; killing it", holder)
                kill(holder, SIGKILL)
                guard waitForLock(fd, seconds: 3) else {
                    close(fd)
                    return false
                }
            }
        }
        ftruncate(fd, 0)
        _ = "\(getpid())\n".withCString { write(fd, $0, strlen($0)) }
        lockFD = fd
        return true
    }

    private static func waitForLock(_ fd: Int32, seconds: Double) -> Bool {
        let deadline = Date().addingTimeInterval(seconds)
        while Date() < deadline {
            if flock(fd, LOCK_EX | LOCK_NB) == 0 { return true }
            usleep(100_000)
        }
        return flock(fd, LOCK_EX | LOCK_NB) == 0
    }
}

/// Never `execv` in place: on macOS 27 the menu bar extra is a scene hosted by MenuBarAgent and keyed by PID, and
/// after an in-place exec it cancels every scene connection from the new image, so the status item never draws again.
/// A relaunch is a real new process: under the LaunchAgent, `launchctl kickstart -k` (launchd SIGTERMs us and starts a
/// fresh copy); otherwise a detached helper starts us after we exit. It rebuilds the app bundle first if its sources
/// changed, and starts a fresh Python brain too.
enum AppRelauncher {
    static weak var app: IppokoAppDelegate?
    static let launchdLabel = "com.ippoko.assistant"
    static var handoffPath: String { IppokoRuntimeDir.file("handoff.json") }
    private(set) static var isRelaunching = false
    private(set) static var handoffStarted = false
    /// Set when the relaunch finishes an update, so the new copy opens What's New.
    static var updatedFrom: String?

    struct Handoff: Codable {
        var backendPid: pid_t = 0
        var openSettings: Bool
        var relaunchedAt: Double
        var updatedFrom: String?
    }

    static let handoff: Handoff? = {
        defer { unlink(handoffPath) }
        guard let data = FileManager.default.contents(atPath: handoffPath), let h = try? JSONDecoder().decode(Handoff.self, from: data),
              Date().timeIntervalSince1970 - h.relaunchedAt < 60 else { return nil }
        return h
    }()

    static var underLaunchd: Bool { ProcessInfo.processInfo.environment["XPC_SERVICE_NAME"] == launchdLabel }

    static func relaunch() {
        guard !isRelaunching else { return }
        isRelaunching = true
        guard let app else { return startFreshProcess() }
        let state = app.appState, root = IppokoPaths.codeRoot
        func restart() {
            state.stateDetail = "Restarting Ippoko..."
            startFreshProcess()
        }
        // An installed copy is built once, when it is staged; only a development checkout rebuilds itself.
        guard IppokoPaths.installedTag == nil, needsNativeRebuild(codeRoot: root) else { return restart() }
        NSLog("[IppokoApp] Native sources changed; rebuilding Ippoko.app before restarting")
        state.stateDetail = "Rebuilding Ippoko.app..."
        state.flash("Rebuilding…", seconds: 60)
        DispatchQueue.global(qos: .userInitiated).async {
            let failure = rebuildNative(codeRoot: root)
            DispatchQueue.main.async {
                guard let failure else { return restart() }
                NSLog("[IppokoApp] Rebuild failed, keeping the running version: %@", failure)
                isRelaunching = false
                state.restarting = false
                state.stateDetail = "Rebuild failed — check launchd.stderr.log"
                state.flash("Rebuild failed", seconds: 4)
            }
        }
    }

    /// Directories count too: deleting or renaming a source file only touches its folder's date.
    static func needsNativeRebuild(codeRoot: String) -> Bool {
        let fm = FileManager.default, native = codeRoot + "/native"
        func modified(_ path: String) -> Date? { (try? fm.attributesOfItem(atPath: path))?[.modificationDate] as? Date }
        guard let built = modified(native + "/Ippoko.app/Contents/MacOS/IppokoApp") else { return true }
        return ["Sources", "Package.swift", "Resources", "build_app.sh"].map { "\(native)/\($0)" }.contains { input in
            let contents = fm.enumerator(atPath: input)?.compactMap { ($0 as? String).map { "\(input)/\($0)" } } ?? []
            return ([input] + contents).contains { modified($0).map { $0 > built } ?? false }
        }
    }

    /// Blocks until `build_app.sh` ends. Returns nil on success, otherwise the reason with the tail of its output.
    private static func rebuildNative(codeRoot: String) -> String? {
        let task = Process(), output = Pipe()
        task.executableURL = URL(fileURLWithPath: "/bin/zsh")
        task.arguments = [codeRoot + "/native/build_app.sh"]
        var env = ProcessInfo.processInfo.environment
        env["PATH"] = [env["PATH"], "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"].compactMap { $0?.nonEmpty }.joined(separator: ":")
        env["HOME"] = env["HOME"] ?? NSHomeDirectory()
        task.environment = env
        task.standardOutput = output
        task.standardError = output
        do { try task.run() } catch { return "could not launch build_app.sh: \(error.localizedDescription)" }
        let log = String(decoding: output.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        task.waitUntilExit()
        return task.terminationStatus == 0 ? nil : "build_app.sh exited \(task.terminationStatus)\n\(log.suffix(4000))"
    }

    private static func startFreshProcess() {
        NSLog("[IppokoApp] Relaunching as a fresh process")
        UserDefaults.standard.synchronize()
        let handoff = Handoff(openSettings: app?.settingsWindow?.isVisible ?? false, relaunchedAt: Date().timeIntervalSince1970,
                              updatedFrom: updatedFrom)
        if let data = try? JSONEncoder().encode(handoff),
           FileManager.default.createFile(atPath: handoffPath + ".tmp", contents: data, attributes: [.posixPermissions: 0o600]) {
            rename(handoffPath + ".tmp", handoffPath)
        }
        handoffStarted = true
        guard underLaunchd else {
            spawnAfterExit()
            NSApp.terminate(nil)
            return
        }
        let task = Process()
        task.executableURL = URL(fileURLWithPath: "/bin/launchctl")
        task.arguments = ["kickstart", "-k", "gui/\(getuid())/\(launchdLabel)"]
        task.terminationHandler = { t in
            if t.terminationStatus != 0 { DispatchQueue.main.async { fallbackExit("launchctl kickstart exited \(t.terminationStatus)") } }
        }
        do {
            try task.run()
            // launchd should SIGTERM us within a moment; if it never does, exit non-zero so KeepAlive restarts us
            DispatchQueue.main.asyncAfter(deadline: .now() + 8) { fallbackExit("no SIGTERM from launchd") }
        } catch {
            fallbackExit("launchctl failed: \(error.localizedDescription)")
        }
    }

    /// KeepAlive (SuccessfulExit=false) restarts the job on a non-zero exit.
    private static func fallbackExit(_ why: String) {
        NSLog("[IppokoApp] Relaunch fallback (%@): exiting so launchd restarts us", why)
        app?.cleanupForExit()
        exit(75)
    }

    /// Not under launchd: a detached shell (POSIX_SPAWN_SETSID, which `Process` can't do) waits for this PID to exit
    /// (so our socket cleanup can't race the new instance), then starts a fresh copy.
    private static func spawnAfterExit() {
        guard let exe = Bundle.main.executablePath else { return }
        let script = "while /bin/kill -0 \"$1\" 2>/dev/null; do /bin/sleep 0.1; done; exec \"$2\""
        var attr: posix_spawnattr_t?
        posix_spawnattr_init(&attr)
        posix_spawnattr_setflags(&attr, Int16(POSIX_SPAWN_SETSID))
        defer { posix_spawnattr_destroy(&attr) }
        let args: [String] = ["/bin/sh", "-c", script, "ippoko-relaunch", String(getpid()), exe]
        var cargs: [UnsafeMutablePointer<CChar>?] = args.map { strdup($0) }
        cargs.append(nil)
        defer { cargs.forEach { free($0) } }
        var pid: pid_t = 0
        let rc = posix_spawn(&pid, "/bin/sh", nil, &attr, &cargs, environ)
        if rc != 0 { NSLog("[IppokoApp] Could not spawn relaunch helper (rc=%d)", rc) }
    }
}

func renderUISnapshots(to dir: String) {
    AppState.persistEnabled = false
    _ = NSApplication.shared
    let app = IppokoAppDelegate()
    func state(name: String = "Dopa", mode: String = "always_on", daemon: String, live: String = "", _ extra: (AppState) -> Void = { _ in }) -> AppState {
        let s = AppState()
        s.assistantName = name
        s.mode = mode
        s.daemonState = daemon
        s.liveMode = live
        s.showAvatar = false  // WebKit content can't be cached into a bitmap; --render-avatar covers it
        extra(s)
        return s
    }
    let main = state(daemon: "listening_off") {
        $0.stateDetail = "Listening off — hold your push-to-talk key"
        $0.micName = "MacBook Pro Microphone"
        $0.outputName = "MacBook Pro Speakers"
        $0.aecActive = true
        $0.backendConnected = true
        $0.listeningEnabled = false
        $0.personality = "cute_anime"
        $0.customPersona = "Playful, sharp, never robotic."
        $0.wakeTime = "06:30"
        $0.wakeOnceTime = "09:00"
        $0.wakeOnceLabel = "tomorrow"
        $0.audioLevel = 0.35
        $0.showFloatingOrb = true
        $0.showAvatar = true
        $0.avatarLook = "shino/stage"
        $0.models = [
            ModelOption(provider: "claudeAgent", model: "claude-sonnet-5-5", label: "Claude Sonnet 5.5", group: "Claude"),
            ModelOption(provider: "claudeAgent", model: "claude-opus-5-5", label: "Claude Opus 5.5", group: "Claude"),
            ModelOption(provider: "codex", model: "gpt-6.2-sol", label: "GPT-6.2 Sol", group: "OpenAI Codex"),
            ModelOption(provider: "codex", model: "gpt-6.1-terra", label: "GPT-6.1 Terra", group: "OpenAI Codex"),
            ModelOption(provider: "antigravity_gemini", model: "gemini-4-neon", label: "Gemini 4 Neon", group: "Gemini"),
        ]
        $0.modelKey = "claudeAgent/claude-sonnet-5-5"
        $0.localModels = [
            LocalModelOption(id: "mlx-community/Qwen3-VL-4B-Instruct-4bit", label: "Qwen3-VL 4B", note: "always loaded", quality: "bad", engine: "mlx", sizeBytes: 3_109_732_071, ramGb: 5, downloaded: true, isUtility: true),
            LocalModelOption(id: "mlx-community/Qwen3-VL-8B-Instruct-4bit", label: "Qwen3-VL 8B", note: "", quality: "less bad", engine: "mlx", sizeBytes: 5_775_002_175, ramGb: 8, minRamGb: 22, downloaded: true, isUtility: false),
            LocalModelOption(id: "mlx-community/Mistral-Small-3.2-24B-Instruct-2506-4bit", label: "Mistral Small 3.2 24B", note: "custom note", quality: "good", engine: "mlx", sizeBytes: 4_210_000_000, ramGb: 15, minRamGb: 29, downloaded: false, isUtility: false),
            LocalModelOption(id: "mlx-community/Qwen3-14B-4bit", label: "Qwen3 14B", note: "", quality: "decent", engine: "mlx", sizeBytes: 0, ramGb: 10, minRamGb: 24, downloaded: false, isUtility: false),
            LocalModelOption(id: "mlx-community/Qwen3-30B-A3B-4bit", label: "Qwen3 30B-A3B MoE", note: "", quality: "good", engine: "mlx", sizeBytes: 17_200_000_000, ramGb: 19, minRamGb: 33, downloaded: true, isUtility: false),
        ]
        $0.localModelDownload = LocalModelDownload(id: $0.localModels[2].id, sizeBytes: 4_210_000_000, totalBytes: 13_300_000_000)
        $0.localModelId = "mlx-community/Qwen3-VL-4B-Instruct-4bit"
        $0.totalRamBytes = 36 * 1_073_741_824
        $0.speechModels = [
            SpeechModelOption(id: "mlx-community/whisper-base.en-mlx", label: "Whisper Base", note: "lightest, default on 8 GB Macs", ramMb: 146, downloaded: false),
            SpeechModelOption(id: "mlx-community/whisper-small.en-mlx", label: "Whisper Small", note: "fast", ramMb: 484, downloaded: true),
            SpeechModelOption(id: "mlx-community/whisper-medium.en-mlx-4bit", label: "Whisper Medium", note: "accurate, half the mistakes in noise", ramMb: 515, downloaded: true),
            SpeechModelOption(id: "mlx-community/whisper-large-v3-turbo", label: "Whisper Large Turbo", note: "Whisper multilingual, accurate", ramMb: 1618, downloaded: false),
            SpeechModelOption(id: "nativ-community/cohere-transcribe-2.0-nano-4bit", label: "Transcribe 2 Nano 4-bit", note: "opt-in, very fast & low RAM", ramMb: 365, downloaded: false),
            SpeechModelOption(id: "nativ-community/cohere-transcribe-2.0-nano-8bit", label: "Transcribe 2 Nano", note: "opt-in, very fast & accurate in noise", ramMb: 565, downloaded: true),
            SpeechModelOption(id: "nativ-community/cohere-transcribe-2.0-4bit", label: "Transcribe 2 (2B)", note: "opt-in, highest accuracy in noise & accents", ramMb: 1624, downloaded: false),
        ]
        $0.speechModelId = "mlx-community/whisper-small.en-mlx"
        $0.wakeModel = WakeModelStatus(name: "Dopa", status: .none, tier: "", trainedAt: "", holdoutFpPerHr: nil, sizeKb: 0,
                                       tiers: WakeTrainTierOption.defaults,
                                       training: WakeTrainingProgress(tier: "basic", name: "Dopa", stage: "synthesizing",
                                                                      detail: "Synthesizing voices (212/480)", progress: 0.42))
        $0.micOptions = CoreAudioHelper.physicalInputs()
        $0.lastTranscript = "Make up a long reply, I want to see the tooltip scroll."
        $0.lastReply = "Oh! Testing out the UI elements? Cute. Let me give you something worth watching scroll by..."
        $0.update = UpdateInfo(phase: "ready", current: "v0.4.0", latest: "v0.5.0")
    }
    let heard = "Oh, hilarious, very clever — and absolutely not what counts as being awake."
    let reply = heard + " Swing both legs over the edge of the bed right now and go splash some cold water on your face."
    func speaking(showAll: Bool = false) -> AppState {
        state(name: "Dopa", daemon: "speaking") {
            $0.emoji = "😏"
            $0.backendConnected = true
            $0.updateTranscript(at: 0) {
                $0.receiveFullText(replyId: "sample", text: reply)
                $0.receiveAudibleChunk(replyId: "sample", text: heard)
                if showAll { $0.toggleMode() }
            }
        }
    }
    let standby = state(name: "Dopa", mode: "wake_word", daemon: "listening", live: "wake_word") {
        $0.stateDetail = "Standby — say 'Dopa' to talk"
        $0.backendConnected = true
        $0.update = UpdateInfo(phase: "unsupported", current: "v0.4.0", message: "Development checkout. Update with git.")
    }
    let updated = state(daemon: "listening") {
        $0.releases = ReleaseList(items: [
            ReleaseNote(version: "v0.5.0", date: "2026-12-04", notesMd: "### New\n- Restart to update from the menu\n- Show **What's New** after an update\n\n### Fixed\n- Keep the mic permission across updates"),
            ReleaseNote(version: "v0.4.1", date: "2026-12-01", notesMd: "### Faster\n- Speak a reply from its first finished sentence"),
            ReleaseNote(version: "v0.4.0", date: "2026-11-20", notesMd: "### New\n- Avatar, Smart Turn and configurable local models"),
        ], current: "v0.5.0", updatedFrom: "v0.4.0")
    }
    let alwaysOn = state(name: "Dopa", daemon: "listening", live: "always_on")
    func render(_ name: String, _ view: some View, size: NSSize? = nil) {
        let host = NSHostingView(rootView: view.background(Color(nsColor: .windowBackgroundColor)))
        host.frame = NSRect(origin: .zero, size: size ?? host.fittingSize)
        let window = NSWindow(contentRect: host.frame, styleMask: [.borderless], backing: .buffered, defer: false)
        window.contentView = host
        host.layoutSubtreeIfNeeded()
        RunLoop.main.run(until: Date().addingTimeInterval(0.3))
        guard let rep = host.bitmapImageRepForCachingDisplay(in: host.bounds) else { return }
        host.cacheDisplay(in: host.bounds, to: rep)
        if let png = rep.representation(using: .png, properties: [:]) {
            try? png.write(to: URL(fileURLWithPath: dir).appendingPathComponent("\(name).png"))
            print("wrote \(name).png \(Int(host.frame.width))x\(Int(host.frame.height))")
        }
    }
    let hk = app.hotkeySettings
    render("settings", SettingsView(state: main, hotkeys: hk, app: app), size: NSSize(width: 540, height: 3300))
    render("menu", MenuBarView(state: main, hotkeys: hk, app: app))
    render("wake_train_sheet", WakeTrainSheet(name: "Dopa", tiers: WakeTrainTierOption.defaults, initialTier: "basic", onStart: { _ in }))
    main.totalRamBytes = 24 * 1_073_741_824  // a smaller Mac: the 30B model can't be used, only deleted
    let cachedTiers = WakeTrainTierOption.defaults.map {
        WakeTrainTierOption(id: $0.id, label: $0.label, summary: $0.summary, downloadMb: $0.downloadMb, cached: true, estMinutes: $0.estMinutes)
    }
    main.wakeModel = WakeModelStatus(name: "Dopa", status: .custom, tier: "basic", trainedAt: "2026-12-07T13:45:00", holdoutFpPerHr: 0.93,
                                     sizeKb: 402, tiers: cachedTiers, training: nil, trainingDataBytes: 17_465_000_000)
    render("settings_24gb", SettingsView(state: main, hotkeys: hk, app: app), size: NSSize(width: 540, height: 3300))
    main.totalRamBytes = 8 * 1_073_741_824
    main.computerUse = ComputerUseState(enabled: true, unavailable: "Needs a Mac with at least 16 GB of RAM: the pointer model peaks near 1.9 GB on top of Dopa's own models, macOS and your apps. This Mac has 8 GB.")
    main.controlAllowed = false
    render("settings_8gb", SettingsView(state: main, hotkeys: hk, app: app), size: NSSize(width: 540, height: 3400))
    render("orb", FloatingOrbView(state: speaking(), onTap: {}))
    render("orb_tooltip", OrbTooltipView(state: speaking()))
    render("orb_tooltip_expanded", OrbTooltipView(state: speaking(showAll: true)))
    render("orb_tooltip_long", OrbTooltipView(state: state(name: "Dopa", daemon: "speaking") {
        let long = String(repeating: "A long reply keeps going past the bubble's height, so it scrolls instead of being cut off. ", count: 8) + "The end."
        $0.backendConnected = true
        $0.updateTranscript(at: 0) {
            $0.receiveFullText(replyId: "sample", text: long)
            $0.receiveAudibleChunk(replyId: "sample", text: long)
        }
    }))
    render("orb_standby", FloatingOrbView(state: standby, onTap: {}))
    render("orb_always_on", FloatingOrbView(state: alwaysOn, onTap: {}))
    render("menu_standby", MenuBarView(state: standby, hotkeys: hk, app: app))
    let trace = TraceStore()
    trace.replace([
        ("23:31:36", "system", "info", "daemon", "Dopa online | mode=wake_word (standby) | mic=MacBook Pro Microphone [native AEC] (16000Hz) | voice=playful"),
        ("23:31:40", "listen", "info", "wake", "Standby heard 'okay so anyway' / prompted '' (rms=0.0071; no wake)"),
        ("23:31:47", "listen", "info", "wake", "Wake detected via local Whisper ('A Dopa.'; unprompted 'A Dopa.'; exact)"),
        ("23:31:52", "turn", "info", "daemon", "Ignored (local_llm: background/music): 'and the crowd goes'"),
        ("23:32:00", "turn", "info", "daemon", "User said (local_llm: complete turn): why don't you make up a long reply? I want to see if the tooltip keeps scrolling as you talk."),
        ("23:32:00", "route", "info", "daemon", "Routed [LOW/hub_chat] -> No project (everyday talk/planning -> local voice hub)"),
        ("23:32:01", "model", "info", "local_hub", "Planner: no actions"),
        ("23:32:12", "model", "warning", "local_hub", "Local Voice Hub returned non-JSON; attempting one repair pass."),
        ("23:32:24", "model", "info", "local_hub", "Reply written: 412 chars, spoken as it was written"),
        ("23:32:24", "reply", "info", "daemon", "Dopa [LOW | next=conversation/150s] (local): Oh! Testing out the UI elements? Cute. Let me give you something worth watching scroll by..."),
        ("23:32:24", "listen", "info", "daemon", "Listening: reply window open for 10s without the wake word (conversation)"),
        ("23:32:34", "listen", "info", "daemon", "No reply in 10s — closing the follow-up window, back to standby."),
        ("23:36:02", "listen", "info", "daemon", "Listening: started by the orb"),
        ("23:36:02", "listen", "info", "daemon", "Sent from the orb after 0.6s."),
        ("23:36:02", "turn", "info", "daemon", "Turn ended with nothing to send (user_sent, clear voice heard: False)."),
        ("23:40:00", "checkin", "info", "scheduler", "Check-ins: next check-in due 00:10"),
        ("23:41:15", "system", "error", "native", "Mic delivers no audio after repeated relaunches (MacBook Pro Microphone)"),
    ].map { TraceEvent(ts: $0.0, kind: $0.1, level: $0.2, source: $0.3, text: $0.4) })
    render("activity", ActivityView(trace: trace, openLog: {}), size: NSSize(width: 720, height: 560))
    render("whats_new", WhatsNewView(state: updated).frame(width: 480))

    let now = Date().timeIntervalSince1970
    func pomodoro(_ phase: PomodoroPhase, _ status: PomodoroStatus, total: Int, left: Int, completed: Int) -> PomodoroSnapshot {
        PomodoroSnapshot(phase: phase, status: status, totalSec: total, remainingSec: left,
                         endsAt: status == .running ? now + Double(left) : nil, completed: completed)
    }
    func dial(_ name: String, _ snapshot: PomodoroSnapshot) {
        let s = state(daemon: "listening") { $0.pomodoro = snapshot }
        render(name, PomodoroDialView(state: s, app: app).padding(16).frame(width: 332))
    }
    dial("pomodoro_dial_idle", PomodoroSnapshot())
    dial("pomodoro_dial_running", pomodoro(.work, .running, total: 900, left: 684, completed: 2))
    dial("pomodoro_dial_break", pomodoro(.break, .running, total: 300, left: 225, completed: 1))
    dial("pomodoro_dial_paused", pomodoro(.work, .paused, total: 900, left: 412, completed: 6))
    render("menu_pomodoro", MenuBarView(state: state(daemon: "listening", live: "always_on") {
        $0.stateDetail = "Listening — just talk"
        $0.backendConnected = true
        $0.pomodoro = pomodoro(.work, .running, total: 900, left: 684, completed: 2)
        $0.pomodoroExpanded = true
    }, hotkeys: hk, app: app))
}

if CommandLine.arguments.contains("--audio-worker") {
    AudioWorkerMain.run(args: CommandLine.arguments)
    exit(0)
}
if let idx = CommandLine.arguments.firstIndex(of: "--render-ui"), idx + 1 < CommandLine.arguments.count {
    renderUISnapshots(to: CommandLine.arguments[idx + 1])
    exit(0)
}
if let idx = CommandLine.arguments.firstIndex(of: "--render-avatar"), idx + 1 < CommandLine.arguments.count {
    AvatarRenderCheck.run(to: CommandLine.arguments[idx + 1])
}
if let idx = CommandLine.arguments.firstIndex(of: "--mac-request"), idx + 2 < CommandLine.arguments.count {
    MacControl.run(requests: CommandLine.arguments[idx + 1], replies: CommandLine.arguments[idx + 2])
}
let delegate = IppokoAppDelegate()
NSApplication.shared.delegate = delegate
NSApplication.shared.run()

import AppKit
import Carbon.HIToolbox
import IppokoOrbCore
import SwiftUI

struct SettingsView: View, AppControls {
    @ObservedObject var state: AppState
    @ObservedObject var hotkeys: HotkeySettings
    let app: IppokoAppDelegate
    @State private var nameDraft = ""
    @State private var personaDraft = ""
    @State private var recording: HotkeyAction?
    @State private var modelToDelete: LocalModelOption?
    @State private var confirmingDelete = false
    @State private var lowRamPrompt: LowRamSwitchPrompt?
    @State private var showingWakeTrain = false
    @State private var confirmingWakeRemove = false
    @State private var confirmingWakeDataDelete = false

    private static let personaLimit = 600

    private var trimmedDraft: String { nameDraft.trimmingCharacters(in: .whitespacesAndNewlines) }
    private var trimmedPersona: String { personaDraft.trimmingCharacters(in: .whitespacesAndNewlines) }

    var body: some View {
        let name = state.assistantName, holdKey = hotkeys.label(.holdToTalk)
        Form {
            section("Microphone", footer: "Talk and watch the meter to check \(name) hears you. Apple's echo cancellation only records from the system default input, so \(name) makes this mic the default while running and puts yours back on quit.") {
                Picker("Input device", selection: Binding(state.preferredMicUID, set: app.selectMic)) {
                    Text("Automatic").tag("")
                    ForEach(state.micOptions) { Text($0.name).tag($0.uid) }
                    if !state.preferredMicUID.isEmpty && !state.micOptions.contains(where: { $0.uid == state.preferredMicUID }) {
                        Text("Saved mic (not connected)").tag(state.preferredMicUID)
                    }
                }
                HStack(spacing: 10) {
                    Text("Input level")
                    Spacer()
                    Text(state.micName).font(.caption).foregroundStyle(.secondary).lineLimit(1)
                    levelMeter(.green).frame(width: 140, height: 6)
                }
                if !state.outputName.isEmpty {
                    HStack {
                        Text("Output device")
                        Spacer()
                        Text(state.outputName).font(.caption).foregroundStyle(.secondary).lineLimit(1)
                    }
                }
            }
            section("AI Model", footer: "Local Voice Model runs conversation and personality on this Mac; switching reloads it and starts a fresh Voice Hub conversation. Qwen3-VL 4B always handles Mac tools, turn-gating and vision, so it is always loaded and the RAM of any other model you pick comes on top. Speech Model turns your voice into text: smaller is faster, bigger makes fewer mistakes. Uncached models download in the background while your current model stays active. Build Model runs T3 Code coding threads; builds already running keep their model. You can also just say “switch to Sonnet”.") {
                if !state.localModels.isEmpty { localModelStorage }
                if !state.speechModels.isEmpty { speechModelStorage }
                modelPicker("Build Model")
            }
            section("Assistant", footer: "Renaming changes the wake word to “Hey \(trimmedDraft.isEmpty ? name : trimmedDraft)” and starts a fresh Voice Hub thread.") {
                HStack {
                    TextField("Name", text: $nameDraft).textFieldStyle(.roundedBorder).onSubmit(applyName)
                    Button("Apply", action: applyName).disabled(trimmedDraft.isEmpty || trimmedDraft == name)
                }
                fastWakeWordRow
                HStack {
                    voicePicker("Voice")
                    Button { app.send("preview_voice") } label: { Label("Preview", systemImage: "play.fill") }.disabled(!state.backendConnected)
                }
                VStack(alignment: .leading, spacing: 4) {
                    personalityPicker("Personality")
                    Text(state.personalityDetail).font(.caption).foregroundStyle(.secondary)
                }
                personaEditor
            }
            if let catalog = AvatarAssets.catalog {
                section("Avatar", footer: "Stands on the floating status orb. Click to talk, right-click to cancel, drag to move. Drawn on this Mac, offline.") {
                    toggle("Show avatar", "\(name) blinks, nods while you talk, and lip-syncs replies. Also turns on the floating status orb.", avatar)
                    AvatarPicker(catalog: catalog, look: avatarLook).disabled(!state.avatarVisible)
                }
            }
            section("Listening") {
                modePicker("Mode")
                liveListenRow
                toggle("Listening", "When off, \(name) ignores the mic until you hold \(holdKey.isEmpty ? "the hold-to-talk key" : holdKey). Replies and reminders still play.", listening)
                toggle("Hardware echo cancellation", "Lets you interrupt \(name) out loud on speakers. Automatically skipped on headphones and Bluetooth; changing it restarts \(name).", aec)
                toggle("Comment on music sometimes", "Now and then \(name) remarks on what you're playing (read from Spotify / Music, not the mic).",
                       Binding(state.musicComments) { update(\.musicComments, $0, "set_music_comments", ["enabled": $0]) })
                Toggle("Floating status orb", isOn: orb)
            }
            section("Computer Use", footer: "Runs on this Mac. Needs \(MacPermission.name()) in System Settings → Privacy & Security, and Screen Recording for apps that don't label their buttons.") {
                computerUseRow
            }
            section("Morning Wake-Up", footer: "Between \(AppState.clockLabel(state.wakeEarliest)) and \(AppState.clockLabel(state.wakeLatest)). You can also just say “wake me up at 8 tomorrow” (that morning only) or “set my alarm for 6:30 every day”.") {
                toggle("Wake me up every morning", "\(name) keeps at it, a little louder each time, until you say you're up.",
                       Binding(state.wakeEnabled) { update(\.wakeEnabled, $0, "set_wake_enabled", ["enabled": $0]) })
                DatePicker("Wake-up time", selection: Binding(AppState.date(fromHHMM: state.wakeTime), set: setWakeTime),
                           in: state.wakeTimeRange, displayedComponents: .hourAndMinute)
                    .disabled(!state.wakeEnabled || !state.backendConnected)
                if !state.wakeOnceTime.isEmpty {
                    HStack {
                        Label("\(state.wakeOnceLabel.prefix(1).uppercased() + state.wakeOnceLabel.dropFirst()) only: \(AppState.clockLabel(state.wakeOnceTime))",
                              systemImage: "alarm")
                        Spacer()
                        Button("Clear") { update(\.wakeOnceTime, "", "clear_wake_once") }.controlSize(.small)
                    }
                }
            }
            section("Updates", footer: "Installing always waits for “Restart to Update” in the menu, and “Check for Updates” works either way.") {
                toggle("Download updates automatically", "Checks GitHub every 6 hours and downloads a new version in the background.",
                       Binding(state.autoUpdate) { update(\.autoUpdate, $0, "set_auto_update", ["enabled": $0]) })
                    .disabled(!state.backendConnected)
            }
            Section {
                ForEach(HotkeyAction.allCases) { action in
                    HStack(alignment: .center) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(action.text.title)
                            Text(action.text.detail).font(.caption).foregroundStyle(.secondary)
                            if hotkeys.failed.contains(action) {
                                Label("Taken by another app — pick a different shortcut", systemImage: "exclamationmark.triangle.fill")
                                    .font(.caption).foregroundStyle(.orange)
                            }
                        }
                        Spacer()
                        ShortcutRecorder(action: action, hotkeys: hotkeys, recording: $recording, app: app)
                    }
                }
            } header: {
                Text("Keyboard Shortcuts")
            } footer: {
                HStack {
                    Text("Shortcuts need ⌘, ⌥ or ⌃ (or an F-key). Esc cancels recording, ⌫ clears.").font(.caption).foregroundStyle(.secondary)
                    Spacer()
                    Button("Restore Defaults") { hotkeys.resetToDefaults() }.controlSize(.small)
                }
            }
        }
        .formStyle(.grouped)
        .frame(minWidth: 540, idealWidth: 540, maxWidth: 700, minHeight: 420, idealHeight: 760, maxHeight: .infinity)
        .onAppear {
            nameDraft = name
            personaDraft = state.customPersona
        }
        .onChange(of: state.customPersona) { old, new in if trimmedPersona == old { personaDraft = new } }  // keep unsaved edits
        .onChange(of: state.assistantName) { _, newValue in if recording == nil { nameDraft = newValue } }
        .alert(modelToDelete.map { "Delete \($0.label) (\(LocalModelOption.formatBytes($0.sizeBytes))) from disk?" } ?? "",
               isPresented: $confirmingDelete, presenting: modelToDelete) { m in
            Button("Delete", role: .destructive) { app.deleteLocalModel(m) }
            Button("Cancel", role: .cancel) {}
        } message: { _ in
            Text("You can re-download it anytime by selecting it.")
        }
        .alert(state.pendingModelSwitch.map { "\($0.label) finished downloading" } ?? "",
               isPresented: Binding(state.pendingModelSwitch != nil) { if !$0 { state.pendingModelSwitch = nil } },
               presenting: state.pendingModelSwitch) { ready in
            Button("Switch Now") {
                if ready.kind == "local", let m = state.localModels.first(where: { $0.id == ready.id }) {
                    state.pendingModelSwitch = nil
                    DispatchQueue.main.async { requestLocalModelSwitch(m) }  // a second alert shows only once this one is gone
                } else {
                    app.switchToDownloadedModel(ready)
                }
            }
            Button("Not Now", role: .cancel) { state.pendingModelSwitch = nil }
        } message: { ready in
            Text("Switch to \(ready.label) now?")
        }
        .alert(lowRamPrompt.map { "Low available RAM for \($0.model.label)" } ?? "",
               isPresented: Binding(lowRamPrompt != nil) { if !$0 { lowRamPrompt = nil } },
               presenting: lowRamPrompt) { prompt in
            Button("Switch Anyway") { app.selectLocalModel(prompt.model.id) }
            Button("Cancel", role: .cancel) {}
        } message: { prompt in
            Text("Switching to \(prompt.model.label) needs ~\(prompt.additionalGb) GB more RAM, and only ~\(String(format: "%.1f", prompt.availableGb)) GB is available right now. Close other apps first, or switch anyway (your Mac may slow down or fail to load the model).")
        }
        .alert("Remove the fast wake word for “Hey \(state.wakeModel?.name ?? name)”?", isPresented: $confirmingWakeRemove) {
            Button("Remove", role: .destructive) { app.deleteWakeModel() }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("\(name) goes back to the speech model for wake detection. Training again takes a few minutes.")
        }
        .alert("Delete wake word training data?", isPresented: $confirmingWakeDataDelete) {
            Button("Delete Training Data", role: .destructive) { app.deleteWakeTrainingData() }
            Button("Cancel", role: .cancel) {}
        } message: {
            let size = state.wakeModel?.trainingDataLabel ?? ""
            Text(state.wakeModel?.status == .custom
                 ? "Frees \(size) of cached training audio. Your trained fast wake word keeps working — you'll only re-download it if you train again."
                 : "Frees \(size) of cached training audio. Training a fast wake word later downloads it again.")
        }
        .sheet(isPresented: $showingWakeTrain) {
            WakeTrainSheet(name: state.wakeModel?.name ?? name, tiers: state.wakeModel?.tiers ?? WakeTrainTierOption.defaults,
                           initialTier: state.wakeModel?.tier.nonEmpty ?? "basic") { app.trainWakeModel(tier: $0) }
        }
    }

    private var fastWakeWordRow: some View {
        let wake = state.wakeModel, name = wake?.name ?? state.assistantName
        return VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 6) {
                Text("Fast Wake Word")
                if wake?.training == nil {
                    if wake?.status == .custom { badge("Active", .green) }
                    if wake?.status == .builtin { badge("Built-in", .blue) }
                }
                Spacer()
                if let training = wake?.training {
                    Button("Cancel") { app.cancelWakeTraining() }.controlSize(.small).disabled(!state.backendConnected)
                        .accessibilityLabel("Cancel \(training.stage) for “Hey \(training.name)”")
                } else if wake?.status == .custom {
                    Button("Retrain…") { showingWakeTrain = true }.controlSize(.small).disabled(!state.backendConnected)
                    Button("Remove") { confirmingWakeRemove = true }.controlSize(.small).disabled(!state.backendConnected)
                } else {
                    Button(wake?.status == .builtin ? "Train Custom…" : "Train Fast Wake Word…") { showingWakeTrain = true }
                        .controlSize(.small).disabled(!state.backendConnected)
                }
            }
            if let training = wake?.training {
                HStack(spacing: 6) {
                    Text("\(training.stageTitle) “Hey \(training.name)”").font(.caption.weight(.medium))
                    Text(training.detail).font(.caption).foregroundStyle(.secondary).lineLimit(1)
                }
                ProgressView(value: training.progress, total: 1.0).controlSize(.small)
            } else {
                Group {
                    switch wake?.status {
                    case .custom?: Text("Trained for “Hey \(name)” · \(wake?.customDetail ?? "")")
                    case .builtin?: Text("Pretrained trigger for “Hey \(name)”")
                    default: Text("Uses speech model for wake detection")
                    }
                }
                .font(.caption).foregroundStyle(.secondary)
                if let wake, wake.trainingDataBytes > 0 {
                    Button("Delete Training Data (\(wake.trainingDataLabel))") { confirmingWakeDataDelete = true }
                        .controlSize(.small).disabled(!state.backendConnected).padding(.top, 2)
                }
            }
        }
    }

    private var personaEditor: some View {
        let title = state.personality == "custom" ? "Custom persona" : "Extra personality notes"
        let count = trimmedPersona.unicodeScalars.count, tooLong = count > Self.personaLimit  // the backend cuts by code point
        return VStack(alignment: .leading, spacing: 6) {
            Text(title)
            TextEditor(text: $personaDraft)
                .font(.callout).scrollContentBackground(.hidden).accessibilityLabel(title)
                .padding(.horizontal, 3).padding(.vertical, 6).frame(height: 72)
                .overlay(alignment: .topLeading) {
                    if personaDraft.isEmpty {
                        Text("Optional vibe, tone, or roleplay instructions...").font(.callout).foregroundStyle(.tertiary)
                            .padding(.horizontal, 8).padding(.vertical, 6).allowsHitTesting(false).accessibilityHidden(true)
                    }
                }
                .background(Color.primary.opacity(0.04), in: RoundedRectangle(cornerRadius: 6))
                .overlay(RoundedRectangle(cornerRadius: 6).strokeBorder(Color.primary.opacity(0.12)))
            HStack {
                Text("\(count)/\(Self.personaLimit)").font(.caption).monospacedDigit().foregroundStyle(tooLong ? .red : .secondary)
                Spacer()
                Button("Apply") { app.saveCustomPersona(trimmedPersona) }
                    .disabled(trimmedPersona == state.customPersona || tooLong || !state.backendConnected)
            }
        }
    }

    private var localModelStorage: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Local Voice Model").font(.callout.weight(.medium))
                Spacer()
                TimelineView(.periodic(from: .now, by: 2)) { _ in
                    let free = AppMemory.availableRAMBytes().map { "\(LocalModelMemoryFit.formatMemoryGB($0)) free of " } ?? ""
                    Text("\(LocalModelOption.formatBytes(AppMemory.footprint())) app · \(free)\(LocalModelMemoryFit.formatMemoryGB(state.totalRamBytes))")
                }
                .font(.caption).foregroundStyle(.secondary)
                .help("App: this app plus its Python backend and audio worker, GPU memory included. Free: RAM on this Mac not used by apps, the system or compressed memory, out of its total.")
            }
            localModelColumns(ram: "RAM est.", disk: "On disk") { Text("Model") } action: { Text("") } trailing: { Text("") }
                .font(.caption).foregroundStyle(.secondary)
            ForEach(state.localModels) { localModelRow($0) }
            localModelColumns(ram: "", disk: LocalModelOption.formatBytes(state.localModels.reduce(0) { $0 + $1.sizeBytes })) {
                Text("Total on disk")
            } action: { Text("") } trailing: { Text("") }
                .font(.caption).foregroundStyle(.secondary)
        }
    }

    private func localModelColumns(
        ram: String, disk: String,
        @ViewBuilder name: () -> some View,
        @ViewBuilder action: () -> some View,
        @ViewBuilder trailing: () -> some View
    ) -> some View {
        HStack(spacing: 6) {
            name()
            Spacer(minLength: 4)
            Text(ram).frame(width: 52, alignment: .trailing)
            Text(disk).frame(width: 60, alignment: .trailing)
            action().frame(width: 82, alignment: .trailing)
            trailing().frame(width: 16)
        }
        .monospacedDigit()
    }

    /// `available` nil judges total RAM only, as rows do; a click checks free RAM live.
    private func memoryFit(_ m: LocalModelOption, available: Int64?) -> LocalModelMemoryFit {
        let current = state.localModels.first { $0.id == state.localModelId }
        return LocalModelMemoryFit.assess(candidateRamGb: m.ramGb, candidateIsUtility: m.isUtility, candidateMinRamGb: m.minRamGb,
                                          currentRamGb: current?.ramGb ?? 0, currentIsUtility: current?.isUtility ?? true,
                                          totalRamBytes: state.totalRamBytes, availableRamBytes: available)
    }

    private func requestLocalModelSwitch(_ m: LocalModelOption) {
        switch memoryFit(m, available: AppMemory.availableRAMBytes()) {
        case .fits:
            app.selectLocalModel(m.id)
        case let .warnLowAvailable(additionalGb, availableGb):
            lowRamPrompt = LowRamSwitchPrompt(model: m, additionalGb: additionalGb, availableGb: availableGb)
        case let .blockedTotalRAM(minTotalGb, _):
            state.flash("Needs at least \(minTotalGb) GB RAM")
        }
    }

    private func localModelRow(_ m: LocalModelOption) -> some View {
        let active = m.id == state.localModelId, deleting = state.deletingLocalModelIds.contains(m.id)
        var tooBig: (minTotalGb: Int, machineTotalGb: Int)?
        if case let .blockedTotalRAM(minTotalGb, machineTotalGb) = memoryFit(m, available: nil) { tooBig = (minTotalGb, machineTotalGb) }
        let utilityRam = state.localModels.first(where: \.isUtility)?.ramGb ?? 0
        let utilityPart = utilityRam > 0 ? "\(utilityRam) GB tools & vision" : "tools & vision"
        let tooBigHelp = tooBig.map {
            "Needs at least \($0.minTotalGb) GB total RAM (~\(m.ramGb) GB model + \(utilityPart) + speech, macOS & apps). This Mac has \($0.machineTotalGb) GB."
        }
        let download = state.localModelDownload.flatMap { $0.id == m.id ? $0 : nil }
        let disk = deleting ? "Deleting…" : m.downloaded ? LocalModelOption.formatBytes(m.sizeBytes) : m.sizeBytes > 0 || download != nil ? "Partial" : "—"
        return VStack(alignment: .leading, spacing: 2) {
            localModelColumns(ram: m.ramGb > 0 ? "~\(m.ramGb) GB" : "—", disk: disk) {
                Text(m.title).lineLimit(1).foregroundStyle((m.downloaded && tooBig == nil) || active ? .primary : .secondary).help(m.id)
                if active { badge("Active", .green) }
                if active, let tooBigHelp { badge("Exceeds RAM", .orange).help(tooBigHelp) }
                if m.isUtility { badge("Tools & Vision", .indigo) }
            } action: {
                if active {
                    Color.clear.frame(height: 1)
                } else if download != nil {
                    HStack(spacing: 4) {
                        ProgressView().controlSize(.mini)
                        Text("Loading").font(.caption).foregroundStyle(.secondary)
                    }
                } else if let tooBig, let tooBigHelp {
                    Text("Needs \(tooBig.minTotalGb)+ GB").font(.caption).foregroundStyle(.secondary).help(tooBigHelp)
                } else if m.downloaded {
                    Button("Use") { requestLocalModelSwitch(m) }.controlSize(.small).disabled(!state.backendConnected || deleting)
                } else {
                    Button("Download") { app.downloadLocalModel(m) }.controlSize(.small)
                        .disabled(!state.backendConnected || state.localModelDownload != nil || deleting)
                }
            } trailing: {
                Button {
                    modelToDelete = m
                    confirmingDelete = true
                } label: {
                    Image(systemName: "trash").frame(width: 16)
                }
                .buttonStyle(.borderless)
                .disabled(m.isUtility || active || deleting || download != nil || !state.backendConnected)
                .help(m.isUtility ? "Used for Mac tools, vision, and turn-gating" : active ? "Switch to another model before deleting" : "Delete \(m.label) from disk")
                .accessibilityLabel("Delete \(m.label)")
                .opacity(m.sizeBytes > 0 ? 1 : 0)  // keeps the columns aligned
                .accessibilityHidden(m.sizeBytes == 0)
                .allowsHitTesting(m.sizeBytes > 0)
            }
            if let download { Text(download.text).font(.caption).foregroundStyle(.secondary).monospacedDigit() }
        }
        .font(.callout)
    }

    private var speechModelStorage: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Speech Model").font(.callout.weight(.medium))
            HStack(spacing: 6) {
                Text("Model")
                Spacer(minLength: 4)
                Text("RAM est.").frame(width: 58, alignment: .trailing)
                Text("").frame(width: 82)
            }
            .font(.caption).foregroundStyle(.secondary)
            ForEach(state.speechModels) { speechModelRow($0) }
            Text("Whisper handles wake words best (including unusual names like Dopa). Transcribe 2 is much faster and cleaner in noise, but ignores wake hints — best for always-on mode, push-to-talk, common names, or with a trained fast wake word.")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
    }

    private func speechModelRow(_ m: SpeechModelOption) -> some View {
        let active = m.id == state.speechModelId
        let downloading = state.speechDownloadingIds.contains(m.id)
        return HStack(spacing: 6) {
            VStack(alignment: .leading, spacing: 1) {
                HStack(spacing: 6) {
                    Text(m.label).lineLimit(1).foregroundStyle(m.downloaded ? .primary : .secondary).help(m.id)
                    if active { badge("Active", .green) }
                }
                if !m.note.isEmpty { Text(m.note).font(.caption).foregroundStyle(.secondary).lineLimit(1) }
            }
            Spacer(minLength: 4)
            Text(m.ramLabel).monospacedDigit().foregroundStyle(.secondary).frame(width: 58, alignment: .trailing)
            Group {
                if active {
                    Color.clear.frame(height: 1)
                } else if downloading {
                    HStack(spacing: 4) {
                        ProgressView().controlSize(.mini)
                        Text("Loading").font(.caption).foregroundStyle(.secondary)
                    }
                } else if m.downloaded {
                    Button("Use") { app.selectSpeechModel(m.id) }.controlSize(.small).disabled(!state.backendConnected)
                } else {
                    Button("Download") { app.downloadSpeechModel(m) }.controlSize(.small).disabled(!state.backendConnected)
                }
            }
            .frame(width: 82, alignment: .trailing)
        }
        .font(.callout)
    }

    private func badge(_ text: String, _ tint: Color) -> some View {
        Text(text).font(.system(size: 9, weight: .bold)).padding(.horizontal, 5).padding(.vertical, 2)
            .background(tint.opacity(0.2)).foregroundStyle(tint).clipShape(Capsule())
    }

    private var computerUseRow: some View {
        let cu = state.computerUse
        return VStack(alignment: .leading, spacing: 6) {
            toggle("Control this Mac by voice",
                   "\(state.assistantName) clicks, types, scrolls and opens apps for you. Say “close Spotify” or “click the send button”.",
                   Binding(cu.enabled) { on in update(\.computerUse.enabled, on, "set_computer_use", ["enabled": on]) })
                .disabled(!state.backendConnected)
            if cu.enabled && !state.controlAllowed {
                HStack {
                    Label("\(MacPermission.name()) is off, so \(state.assistantName) can't click or type.", systemImage: "exclamationmark.triangle.fill")
                        .font(.caption).foregroundStyle(.orange)
                    Spacer()
                    Button("Open System Settings") { NSWorkspace.shared.open(MacPermission.settingsPane) }.controlSize(.small)
                }
            }
            if let note = cu.unlabelledAppsNote(availableBytes: AppMemory.availableRAMBytes()) {
                Text(note).font(.caption).foregroundStyle(.secondary)
            }
        }
    }

    private func section<Content: View>(_ title: String, footer: String? = nil, @ViewBuilder _ content: () -> Content) -> some View {
        Section {
            content()
        } header: {
            Text(title)
        } footer: {
            if let footer { Text(footer).font(.caption).foregroundStyle(.secondary) }
        }
    }

    private func toggle(_ title: String, _ detail: String, _ isOn: Binding<Bool>) -> some View {
        Toggle(isOn: isOn) {
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                Text(detail).font(.caption).foregroundStyle(.secondary)
            }
        }
    }

    private func update<T>(_ field: ReferenceWritableKeyPath<AppState, T>, _ value: T, _ type: String, _ fields: [String: Any] = [:]) {
        state[keyPath: field] = value
        app.send(type, fields)
    }

    private func setWakeTime(_ date: Date) {
        let time = AppState.hhmm(from: date)
        if time != state.wakeTime { update(\.wakeTime, time, "set_wake_time", ["time": time]) }
    }

    private func applyName() {
        let newName = trimmedDraft
        if !newName.isEmpty && newName != state.assistantName { update(\.assistantName, newName, "set_name", ["name": newName]) }
    }
}

/// Confirms a fast wake word training run and picks its depth.
struct WakeTrainSheet: View {
    let name: String
    let tiers: [WakeTrainTierOption]
    let onStart: (String) -> Void
    @State private var tier: String
    @Environment(\.dismiss) private var dismiss

    init(name: String, tiers: [WakeTrainTierOption], initialTier: String, onStart: @escaping (String) -> Void) {
        (self.name, self.tiers, self.onStart) = (name, tiers, onStart)
        _tier = State(initialValue: tiers.contains { $0.id == initialTier } ? initialTier : tiers.first?.id ?? "basic")
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("Fast Wake Word for “Hey \(name)”").font(.title3.weight(.semibold))
            VStack(alignment: .leading, spacing: 6) {
                Text("Benefits").font(.callout.weight(.medium))
                benefit("bolt.fill", "Instant <1 ms CPU wake trigger (0 GPU RAM, no silence pause)")
                benefit("waveform", "Lets you use **Cohere Transcribe 2** even with unusual names like Dopa")
                benefit("checkmark.shield", "Eliminates Whisper prompt-echo false wakes in standby")
            }
            VStack(alignment: .leading, spacing: 8) {
                Text("Training depth").font(.callout.weight(.medium))
                ForEach(tiers) { tierCard($0) }
            }
            Text("Trains locally on this Mac using your voice models. Renaming later requires training again for the new name.")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            HStack {
                Spacer()
                Button("Cancel", role: .cancel) { dismiss() }.keyboardShortcut(.cancelAction)
                Button("Start Training") {
                    onStart(tier)
                    dismiss()
                }
                .keyboardShortcut(.defaultAction)
            }
        }
        .padding(20)
        .frame(width: 440)
    }

    private func benefit(_ icon: String, _ text: LocalizedStringKey) -> some View {
        Label { Text(text).fixedSize(horizontal: false, vertical: true) } icon: { Image(systemName: icon).foregroundStyle(.tint).frame(width: 16) }
            .font(.callout)
    }

    private func tierCard(_ t: WakeTrainTierOption) -> some View {
        let selected = t.id == tier
        return Button { tier = t.id } label: {
            HStack(alignment: .top, spacing: 10) {
                Image(systemName: selected ? "largecircle.fill.circle" : "circle")
                    .foregroundStyle(selected ? Color.accentColor : .secondary)
                VStack(alignment: .leading, spacing: 3) {
                    Text(t.label).font(.callout.weight(.medium))
                    Text(t.summary).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    HStack(spacing: 12) {
                        Label(t.downloadLabel, systemImage: t.cached ? "checkmark.circle" : "arrow.down.circle")
                        Label(t.estMinutes, systemImage: "clock")
                    }
                    .font(.caption).foregroundStyle(.secondary)
                }
                Spacer(minLength: 0)
            }
            .padding(10)
            .contentShape(Rectangle())
            .background(selected ? Color.accentColor.opacity(0.08) : Color.primary.opacity(0.03), in: RoundedRectangle(cornerRadius: 8))
            .overlay(RoundedRectangle(cornerRadius: 8).strokeBorder(selected ? Color.accentColor.opacity(0.6) : Color.primary.opacity(0.12)))
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(selected ? .isSelected : [])
    }
}

struct ShortcutRecorder: View {
    let action: HotkeyAction
    @ObservedObject var hotkeys: HotkeySettings
    @Binding var recording: HotkeyAction?
    let app: IppokoAppDelegate
    @State private var monitor: Any?
    @State private var rejected = false

    private var isRecording: Bool { recording == action }

    var body: some View {
        let label = hotkeys.label(action)
        HStack(spacing: 4) {
            Button { isRecording ? stopRecording() : startRecording() } label: {
                Text(isRecording ? (rejected ? "Add ⌘ ⌥ or ⌃" : "Press keys…") : (label.isEmpty ? "Record" : label))
                    .font(.system(.body, design: .rounded).weight(.medium))
                    .frame(minWidth: 96)
                    .foregroundStyle(isRecording ? Color.accentColor : (label.isEmpty ? .secondary : .primary))
            }
            .buttonStyle(.bordered)
            .tint(isRecording ? .accentColor : nil)
            if !label.isEmpty && !isRecording {
                Button { hotkeys.set(action, nil) } label: { Image(systemName: "xmark.circle.fill").foregroundStyle(.secondary) }
                    .buttonStyle(.plain).help("Clear shortcut")
            }
        }
        .onDisappear(perform: stopRecording)
        .onChange(of: recording) { _, newValue in if newValue != action { removeMonitor() } }
    }

    private func startRecording() {
        if recording != nil { app.endShortcutRecording() }
        recording = action
        rejected = false
        app.beginShortcutRecording()
        removeMonitor()
        monitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { event in
            guard recording == action else { return event }
            if event.keyCode == UInt16(kVK_Escape) {
                stopRecording()
            } else if event.keyCode == UInt16(kVK_Delete) && KeyCombo.carbonModifiers(from: event.modifierFlags) == 0 {
                hotkeys.set(action, nil)
                stopRecording()
            } else if let combo = KeyCombo.from(event: event) {
                hotkeys.set(action, combo)
                stopRecording()
            } else {
                rejected = true
            }
            return nil
        }
    }

    private func stopRecording() {
        removeMonitor()
        guard recording == action else { return }
        recording = nil
        app.endShortcutRecording()
    }

    private func removeMonitor() {
        if let monitor { NSEvent.removeMonitor(monitor) }
        monitor = nil
    }
}

final class SettingsWindowController {
    private var window: NSWindow?
    private unowned let app: IppokoAppDelegate

    init(app: IppokoAppDelegate) { self.app = app }

    var isVisible: Bool { window?.isVisible ?? false }

    func show() {
        if window == nil {
            window = NSWindow(contentViewController: NSHostingController(rootView: SettingsView(state: app.appState, hotkeys: app.hotkeySettings, app: app)))
            window?.styleMask = [.titled, .closable, .miniaturizable, .resizable]
            window?.isReleasedWhenClosed = false
            window?.setContentSize(NSSize(width: 540, height: min(760, (NSScreen.main?.visibleFrame.height ?? 900) - 80)))
            window?.center()
        }
        app.send("refresh_local_models")  // not in onAppear: that doesn't fire again when a closed window reopens
        app.appState.controlAllowed = MacPermission.isOn
        window?.title = "\(app.appState.assistantName) Settings"
        NSApp.activate(ignoringOtherApps: true)
        window?.makeKeyAndOrderFront(nil)
    }
}

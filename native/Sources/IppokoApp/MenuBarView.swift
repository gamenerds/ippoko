import AppKit
import IppokoAvatarCore
import SwiftUI

extension Binding {
    init(_ value: @autoclosure @escaping () -> Value, set: @escaping (Value) -> Void) { self.init(get: value, set: set) }
}

struct MenuBarView: View, AppControls {
    @ObservedObject var state: AppState
    @ObservedObject var hotkeys: HotkeySettings
    let app: IppokoAppDelegate

    var body: some View {
        let speaking = state.daemonState == "speaking", holdKey = hotkeys.label(.holdToTalk)
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 10) {
                ZStack {
                    Circle().fill(state.accentColor.opacity(0.18)).frame(width: 34, height: 34)
                    Image(systemName: state.stateSymbol).font(.system(size: 16, weight: .semibold)).foregroundStyle(state.accentColor)
                }
                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 6) {
                        Text(state.assistantName).font(.headline)
                        if state.aecActive {
                            Text("AEC").font(.system(size: 9, weight: .bold)).padding(.horizontal, 5).padding(.vertical, 2)
                                .background(Color.green.opacity(0.2)).foregroundStyle(.green).clipShape(Capsule())
                        }
                    }
                    Text(state.stateDetail).font(.caption).foregroundStyle(.secondary).lineLimit(1)
                }
                Spacer()
            }
            levelMeter(state.accentColor).frame(height: 5)
            HStack(spacing: 8) {
                Button { app.talkOrInterrupt(from: "the Talk button") } label: {
                    HStack(spacing: 6) {
                        Image(systemName: speaking ? "stop.fill" : "mic.fill")
                        Text((speaking ? "Interrupt" : "Talk Now") + shortcutSuffix(.talk)).fontWeight(.medium)
                    }
                    .frame(maxWidth: .infinity).padding(.vertical, 6)
                }
                .buttonStyle(.borderedProminent).tint(speaking ? .orange : .accentColor)
                Button { app.toggleMute() } label: { Image(systemName: state.muted ? "mic.slash.fill" : "mic.fill").frame(width: 28, height: 22) }
                    .buttonStyle(.bordered).tint(state.muted ? .red : .secondary).help("Mute / Unmute" + shortcutSuffix(.mute))
                Button(action: app.openSettings) { Image(systemName: "gearshape.fill").frame(width: 22, height: 22) }
                    .buttonStyle(.bordered).help("Settings")
            }
            switchRow("Listening" + shortcutSuffix(.toggleListening), holdKey.isEmpty ? "" : "Hold \(holdKey) to talk anytime", isOn: listening)
            VStack(alignment: .leading, spacing: 4) {
                Text("Listening Mode" + shortcutSuffix(.cycleMode)).font(.caption).foregroundStyle(.secondary)
                modePicker().labelsHidden()
                liveListenRow
            }
            pickerRow("Model", modelPicker())
            pickerRow("Voice", voicePicker())
            pickerRow("Personality", personalityPicker())
            Divider()
            VStack(alignment: .leading, spacing: 5) {
                infoRow("cpu", .secondary, state.focusLabel) {
                    if !state.focusLabel.hasPrefix("Voice Hub") { Button("Hub") { app.send("focus_hub") }.font(.caption2).buttonStyle(.link) }
                }
                if !state.nowPlaying.isEmpty { infoRow("music.note", .pink, state.nowPlaying) }
                infoRow("sparkles", .secondary, "Today: \(state.usage.local) local · \(state.usage.low) low · \(state.usage.high) high", text: .secondary)
            }
            .contentShape(Rectangle())
            .onTapGesture { app.openActivity() }
            .help("Open activity history")
            if !state.lastTranscript.isEmpty || !state.lastReply.isEmpty {
                HStack(alignment: .top, spacing: 6) {
                    VStack(alignment: .leading, spacing: 4) {
                        if !state.lastTranscript.isEmpty { Text("You: \(state.lastTranscript)").font(.caption2).foregroundStyle(.secondary).lineLimit(2) }
                        if !state.lastReply.isEmpty { Text("\(state.assistantName): \(state.lastReply)").font(.caption).lineLimit(3) }
                    }
                    Spacer(minLength: 0)
                    Image(systemName: "clock.arrow.circlepath").font(.caption).foregroundStyle(.tertiary)
                }
                .padding(8).frame(maxWidth: .infinity, alignment: .leading)
                .background(Color.primary.opacity(0.05)).clipShape(RoundedRectangle(cornerRadius: 8))
                .contentShape(RoundedRectangle(cornerRadius: 8))
                .onTapGesture { app.openActivity() }
                .help("Open activity history")
            }
            Divider()
            switchRow("Hardware Echo Cancel (AEC)", "Mic: \(state.micName)" + (state.outputName.isEmpty ? "" : " · Out: \(state.outputName)"), isOn: aec)
            switchRow("Floating Status Orb", isOn: orb)
            if let catalog = AvatarAssets.catalog {
                switchRow("Avatar", "Stands on the status orb", isOn: avatar)
                if state.avatarVisible {
                    pickerRow("Character", characterPicker(catalog))
                    if catalog.look(state.avatarLook).character.outfits.count > 1 { pickerRow("Outfit", outfitPicker(catalog)) }
                }
            }
            Divider()
            VStack(spacing: 8) {
                UpdateFooter(state: state, app: app)
                HStack(spacing: 8) {
                    Button("I'm Awake") { app.send("confirm_awake") }
                    Button("Goals") { app.openFile("data/goals.md") }
                    Button("Config") { app.openFile("config.toml") }
                    Button("Reset Chat") { app.send("reset_thread") }
                    Spacer()
                }
                HStack(spacing: 8) {
                    Spacer()
                    Button(action: app.restartApp) { Label(state.restarting ? "Restarting…" : "Restart", systemImage: "arrow.clockwise") }
                        .disabled(state.restarting).help("Rebuild if needed and reload the latest version of Ippoko")
                    Button("Quit") { NSApp.terminate(nil) }.foregroundStyle(.red)
                }
                // The next start settles an install cut short, but holding these off spares the user that wait.
                .disabled(state.update.phase == "installing")
            }
            .controlSize(.small)
        }
        .padding(14)
        .frame(width: 360)
    }

    private func infoRow<Trailing: View>(_ symbol: String, _ tint: Color, _ label: String, text: Color = .primary,
                                         @ViewBuilder trailing: () -> Trailing = { EmptyView() }) -> some View {
        HStack {
            Image(systemName: symbol).foregroundStyle(tint).frame(width: 16)
            Text(label).font(.caption).foregroundStyle(text).lineLimit(1)
            Spacer()
            trailing()
        }
    }

    private func pickerRow(_ label: String, _ picker: some View) -> some View {
        HStack {
            Text(label).font(.caption).foregroundStyle(.secondary)
            Spacer()
            picker.labelsHidden().frame(width: 195)
        }
    }

    private func switchRow(_ title: String, _ detail: String = "", isOn: Binding<Bool>) -> some View {
        HStack(alignment: .center) {
            VStack(alignment: .leading, spacing: 1) {
                Text(title).font(.caption)
                if !detail.isEmpty { Text(detail).font(.caption2).foregroundStyle(.secondary).lineLimit(1) }
            }
            Spacer(minLength: 8)
            Toggle("", isOn: isOn).labelsHidden().toggleStyle(.switch).controlSize(.small)
        }
    }

    private func shortcutSuffix(_ action: HotkeyAction) -> String {
        hotkeys.label(action).isEmpty ? "" : " (\(hotkeys.label(action)))"
    }
}

protocol AppControls {
    var state: AppState { get }
    var app: IppokoAppDelegate { get }
}

extension AppControls {
    var listening: Binding<Bool> { Binding(state.listeningEnabled, set: app.setListening) }
    var aec: Binding<Bool> { Binding(state.aecEnabled, set: app.setAEC) }
    var orb: Binding<Bool> { Binding(state.showFloatingOrb, set: app.setOrb) }
    var avatar: Binding<Bool> { Binding(state.avatarVisible, set: app.setAvatar) }
    var avatarLook: Binding<String> { Binding(AvatarAssets.catalog?.look(state.avatarLook).key ?? "") { state.avatarLook = $0 } }

    func characterPicker(_ catalog: AvatarCatalog) -> some View {
        let current = catalog.look(state.avatarLook).character.id
        return Picker("", selection: Binding(current) { if $0 != current { state.avatarLook = catalog.look($0).key } }) {
            ForEach(catalog.characters) { Text($0.name).tag($0.id) }
        }
    }

    func outfitPicker(_ catalog: AvatarCatalog) -> some View {
        Picker("", selection: avatarLook) {
            ForEach(catalog.look(state.avatarLook).character.looks) { Text($0.outfit.name).tag($0.key) }
        }
    }

    func modePicker(_ title: String = "") -> some View {
        Picker(title, selection: Binding(state.mode) { app.send("set_mode", ["mode": $0]) }) {
            ForEach(["always_on", "session", "wake_word"], id: \.self) { Text(AppState.modeLabel($0)).tag($0) }
        }
        .pickerStyle(.segmented)
    }

    func voicePicker(_ title: String = "") -> some View {
        Picker(title, selection: Binding(state.voicePreset) { app.send("set_voice", ["preset": $0]) }) {
            ForEach(state.voicePresets, id: \.key) { Text($0.label).tag($0.key) }
        }
    }

    func personalityPicker(_ title: String = "") -> some View {
        Picker(title, selection: Binding(state.personality, set: app.selectPersonality)) {
            ForEach(state.personalityPresets, id: \.key) { Text($0.label).tag($0.key) }
        }
        .disabled(!state.backendConnected)
    }

    func modelPicker(_ title: String = "") -> some View {
        Picker(title, selection: Binding(state.modelKey, set: app.selectModel)) {
            if state.models.isEmpty { Text(state.modelKey.isEmpty ? "Loading…" : state.modelKey).tag(state.modelKey) }
            ForEach(state.modelGroups, id: \.name) { group in
                Section(group.name) { ForEach(group.models) { Text($0.label).tag($0.id) } }
            }
        }
        .disabled(!state.backendConnected && state.models.isEmpty)
    }

    func localModelPicker(_ title: String = "") -> some View {
        Picker(title, selection: Binding(state.localModelId, set: app.selectLocalModel)) {
            if state.localModels.isEmpty { Text(state.localModelId.isEmpty ? "Loading…" : state.localModelId).tag(state.localModelId) }
            ForEach(state.localModels) { Text($0.menuTitle).tag($0.id) }
        }
        .disabled(!state.backendConnected && state.localModels.isEmpty)
    }

    func speechModelPicker(_ title: String = "") -> some View {
        Picker(title, selection: Binding(state.speechModelId, set: app.selectSpeechModel)) {
            if state.speechModels.isEmpty { Text(state.speechModelId.isEmpty ? "Loading…" : state.speechModelId).tag(state.speechModelId) }
            ForEach(state.speechModels) { Text($0.menuTitle).tag($0.id) }
        }
        .disabled(!state.backendConnected && state.speechModels.isEmpty)
    }

    var liveListenRow: some View {
        VStack(alignment: .leading, spacing: 1) {
            HStack(spacing: 5) {
                Image(systemName: state.liveSymbol).frame(width: 14)
                Text("Now: \(state.liveModeLabel)").fontWeight(state.liveOverridesMode ? .semibold : .regular)
            }
            .font(.caption)
            .foregroundStyle(state.liveOverridesMode ? Color.indigo : Color.secondary)
            if !state.liveModeHint.isEmpty { Text(state.liveModeHint).font(.caption2).foregroundStyle(.secondary).padding(.leading, 19) }
        }
        .accessibilityElement(children: .combine)
    }

    func levelMeter(_ color: Color) -> some View {
        GeometryReader { geo in
            ZStack(alignment: .leading) {
                Capsule().fill(Color.primary.opacity(0.08))
                Capsule()
                    .fill(state.muted ? Color.red.opacity(0.4) : color)
                    .frame(width: max(4, geo.size.width * CGFloat(state.muted ? 0 : state.audioLevel)))
                    .animation(.linear(duration: 0.08), value: state.audioLevel)
            }
        }
    }
}

import AppKit
import Carbon
import Combine

enum HotkeyAction: String, CaseIterable, Codable, Identifiable {
    case talk, mute, cycleMode, toggleListening, holdToTalk

    var id: String { rawValue }
    var carbonID: UInt32 { UInt32(HotkeyAction.allCases.firstIndex(of: self)! + 1) }

    var text: (title: String, detail: String) {
        switch self {
        case .talk: return ("Talk Now / Interrupt", "Start a turn now, or cut off a reply.")
        case .mute: return ("Mute / Unmute", "Mic off and stop speaking.")
        case .cycleMode: return ("Switch Listening Mode", "Always-On → Session → Standby.")
        case .toggleListening: return ("Toggle Listening On / Off", "Press once to turn listening on, again to turn it off.")
        case .holdToTalk: return ("Hold to Talk", "Listens only while held; sends as soon as you let go.")
        }
    }
}

struct KeyCombo: Codable, Equatable {
    var keyCode: UInt32
    var modifiers: UInt32
    var display: String

    private static let modifierTable: [(flag: NSEvent.ModifierFlags, carbon: Int, symbol: String)] = [
        (.control, controlKey, "⌃"), (.option, optionKey, "⌥"), (.shift, shiftKey, "⇧"), (.command, cmdKey, "⌘"),
    ]
    static let specialKeyNames: [Int: String] = [
        kVK_Space: "Space", kVK_Return: "↩", kVK_Tab: "⇥", kVK_Escape: "⎋", kVK_Delete: "⌫",
        kVK_ForwardDelete: "⌦", kVK_LeftArrow: "←", kVK_RightArrow: "→", kVK_UpArrow: "↑", kVK_DownArrow: "↓",
        kVK_Home: "↖", kVK_End: "↘", kVK_PageUp: "⇞", kVK_PageDown: "⇟", kVK_ANSI_Grave: "`",
        kVK_F1: "F1", kVK_F2: "F2", kVK_F3: "F3", kVK_F4: "F4", kVK_F5: "F5", kVK_F6: "F6",
        kVK_F7: "F7", kVK_F8: "F8", kVK_F9: "F9", kVK_F10: "F10", kVK_F11: "F11", kVK_F12: "F12",
        kVK_F13: "F13", kVK_F14: "F14", kVK_F15: "F15", kVK_F16: "F16", kVK_F17: "F17", kVK_F18: "F18", kVK_F19: "F19",
    ]

    static func carbonModifiers(from flags: NSEvent.ModifierFlags) -> UInt32 {
        modifierTable.reduce(0) { flags.contains($1.flag) ? $0 | UInt32($1.carbon) : $0 }
    }

    static func from(event: NSEvent) -> KeyCombo? {
        let mods = carbonModifiers(from: event.modifierFlags), code = Int(event.keyCode)
        let isFunctionKey = specialKeyNames[code]?.hasPrefix("F") == true // F-key codes aren't contiguous
        guard mods & UInt32(cmdKey | optionKey | controlKey) != 0 || isFunctionKey else { return nil }
        let typed = event.charactersIgnoringModifiers?.uppercased() ?? ""
        let symbols = modifierTable.filter { mods & UInt32($0.carbon) != 0 }.map(\.symbol).joined()
        return KeyCombo(keyCode: UInt32(code), modifiers: mods,
                        display: symbols + (specialKeyNames[code] ?? (typed.isEmpty ? "Key\(code)" : typed)))
    }
}

final class HotkeySettings: ObservableObject {
    static let defaults: [HotkeyAction: KeyCombo] = [
        .talk: KeyCombo(keyCode: UInt32(kVK_Space), modifiers: UInt32(optionKey), display: "⌥Space"),
        .mute: KeyCombo(keyCode: UInt32(kVK_ANSI_M), modifiers: UInt32(optionKey | shiftKey), display: "⌥⇧M"),
        .cycleMode: KeyCombo(keyCode: UInt32(kVK_ANSI_N), modifiers: UInt32(optionKey | shiftKey), display: "⌥⇧N"),
        .toggleListening: KeyCombo(keyCode: UInt32(kVK_ANSI_L), modifiers: UInt32(optionKey | shiftKey), display: "⌥⇧L"),
        .holdToTalk: KeyCombo(keyCode: UInt32(kVK_ANSI_Grave), modifiers: UInt32(optionKey), display: "⌥`"),
    ]
    private static let storageKey = "hotkeyBindings.v1"

    @Published var bindings: [HotkeyAction: KeyCombo] {
        didSet {
            let out = Dictionary(uniqueKeysWithValues: HotkeyAction.allCases.map { ($0.rawValue, bindings[$0]) })
            if let data = try? JSONEncoder().encode(out) { UserDefaults.standard.set(data, forKey: Self.storageKey) }
        }
    }
    @Published var failed: Set<HotkeyAction> = []

    init() {
        let stored = UserDefaults.standard.data(forKey: Self.storageKey)
            .flatMap { try? JSONDecoder().decode([String: KeyCombo?].self, from: $0) }
        bindings = stored.map { stored in
            HotkeyAction.allCases.reduce(into: [:]) { $0[$1] = stored[$1.rawValue] ?? Self.defaults[$1] }
        } ?? Self.defaults
    }

    func label(_ action: HotkeyAction) -> String { bindings[action]?.display ?? "" }

    func set(_ action: HotkeyAction, _ combo: KeyCombo?) {
        var b = bindings
        if let combo {
            for (other, c) in b where c.keyCode == combo.keyCode && c.modifiers == combo.modifiers { b[other] = nil }
        }
        b[action] = combo
        bindings = b
    }

    func resetToDefaults() { bindings = Self.defaults }
}

/// Global hotkeys via Carbon RegisterEventHotKey (no Accessibility permission needed).
/// Delivers both press and release, which is what makes hold-to-talk possible.
final class HotkeyManager {
    private var hotKeyRefs: [EventHotKeyRef] = []
    private var eventHandlerRef: EventHandlerRef?
    private var currentBindings: [HotkeyAction: KeyCombo] = [:]
    private var suspended = false
    private let onEvent: (HotkeyAction, _ pressed: Bool) -> Void
    private static weak var shared: HotkeyManager?

    init(onEvent: @escaping (HotkeyAction, _ pressed: Bool) -> Void) {
        self.onEvent = onEvent
        HotkeyManager.shared = self
        var eventTypes = [kEventHotKeyPressed, kEventHotKeyReleased].map {
            EventTypeSpec(eventClass: OSType(kEventClassKeyboard), eventKind: UInt32($0))
        }
        let callback: EventHandlerUPP = { _, event, _ in
            var hotKeyID = EventHotKeyID()
            guard let event, GetEventParameter(event, EventParamName(kEventParamDirectObject), EventParamType(typeEventHotKeyID),
                                               nil, MemoryLayout<EventHotKeyID>.size, nil, &hotKeyID) == noErr,
                  let action = HotkeyAction.allCases.first(where: { $0.carbonID == hotKeyID.id }) else { return noErr }
            let pressed = GetEventKind(event) == UInt32(kEventHotKeyPressed)
            DispatchQueue.main.async { HotkeyManager.shared?.onEvent(action, pressed) }
            return noErr
        }
        InstallEventHandler(GetApplicationEventTarget(), callback, eventTypes.count, &eventTypes, nil, &eventHandlerRef)
    }

    func apply(_ bindings: [HotkeyAction: KeyCombo]) -> Set<HotkeyAction> {
        currentBindings = bindings
        guard !suspended else { return [] }
        unregisterAll()
        var failed: Set<HotkeyAction> = []
        for action in HotkeyAction.allCases {
            guard let combo = bindings[action] else { continue }
            var ref: EventHotKeyRef?
            let hkID = EventHotKeyID(signature: OSType(0x4A525653), id: action.carbonID) // 'JRVS'
            let status = RegisterEventHotKey(combo.keyCode, combo.modifiers, hkID, GetApplicationEventTarget(), 0, &ref)
            if status == noErr, let ref {
                hotKeyRefs.append(ref)
            } else {
                failed.insert(action)
                NSLog("[IppokoHotkeys] Could not register %@ for %@ (status=%d)", combo.display, action.rawValue, status)
            }
        }
        return failed
    }

    func suspend() {
        suspended = true
        unregisterAll()
    }

    func resume() -> Set<HotkeyAction> {
        suspended = false
        return apply(currentBindings)
    }

    private func unregisterAll() {
        hotKeyRefs.forEach { UnregisterEventHotKey($0) }
        hotKeyRefs.removeAll()
    }

    func stop() {
        unregisterAll()
        if let eventHandlerRef { RemoveEventHandler(eventHandlerRef) }
        eventHandlerRef = nil
    }

    deinit { stop() }
}

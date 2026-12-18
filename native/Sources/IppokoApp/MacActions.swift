import AppKit
import ApplicationServices
import Carbon.HIToolbox

struct KeyPress: Equatable {
    let code: Int, flags: CGEventFlags

    private static let modifiers: [String: CGEventFlags] = [
        "cmd": .maskCommand, "command": .maskCommand, "shift": .maskShift, "ctrl": .maskControl, "control": .maskControl,
        "opt": .maskAlternate, "option": .maskAlternate, "alt": .maskAlternate, "fn": .maskSecondaryFn,
    ]
    /// By position on a US keyboard, so a shortcut works whatever layout is active.
    private static let characters: [Character: Int] = [
        "a": kVK_ANSI_A, "b": kVK_ANSI_B, "c": kVK_ANSI_C, "d": kVK_ANSI_D, "e": kVK_ANSI_E, "f": kVK_ANSI_F, "g": kVK_ANSI_G,
        "h": kVK_ANSI_H, "i": kVK_ANSI_I, "j": kVK_ANSI_J, "k": kVK_ANSI_K, "l": kVK_ANSI_L, "m": kVK_ANSI_M, "n": kVK_ANSI_N,
        "o": kVK_ANSI_O, "p": kVK_ANSI_P, "q": kVK_ANSI_Q, "r": kVK_ANSI_R, "s": kVK_ANSI_S, "t": kVK_ANSI_T, "u": kVK_ANSI_U,
        "v": kVK_ANSI_V, "w": kVK_ANSI_W, "x": kVK_ANSI_X, "y": kVK_ANSI_Y, "z": kVK_ANSI_Z,
        "0": kVK_ANSI_0, "1": kVK_ANSI_1, "2": kVK_ANSI_2, "3": kVK_ANSI_3, "4": kVK_ANSI_4,
        "5": kVK_ANSI_5, "6": kVK_ANSI_6, "7": kVK_ANSI_7, "8": kVK_ANSI_8, "9": kVK_ANSI_9,
        "-": kVK_ANSI_Minus, "=": kVK_ANSI_Equal, "[": kVK_ANSI_LeftBracket, "]": kVK_ANSI_RightBracket, "\\": kVK_ANSI_Backslash,
        ";": kVK_ANSI_Semicolon, "'": kVK_ANSI_Quote, ",": kVK_ANSI_Comma, ".": kVK_ANSI_Period, "/": kVK_ANSI_Slash, "`": kVK_ANSI_Grave,
    ]
    private static let shifted = Dictionary(uniqueKeysWithValues: zip(##"!@#$%^&*()_+{}|:"<>?~"##, ##"1234567890-=[]\;',./`"##))
    private static let named: [String: Int] = [
        "return": kVK_Return, "enter": kVK_Return, "tab": kVK_Tab, "space": kVK_Space, "escape": kVK_Escape, "esc": kVK_Escape,
        "delete": kVK_Delete, "backspace": kVK_Delete,
    ]
    /// A keyboard sends these with the fn flag set, and some shortcuts, such as switching spaces, need it.
    private static let function: [String: Int] = [
        "forwarddelete": kVK_ForwardDelete, "home": kVK_Home, "end": kVK_End, "pageup": kVK_PageUp, "pagedown": kVK_PageDown,
        "f1": kVK_F1, "f2": kVK_F2, "f3": kVK_F3, "f4": kVK_F4, "f5": kVK_F5, "f6": kVK_F6,
        "f7": kVK_F7, "f8": kVK_F8, "f9": kVK_F9, "f10": kVK_F10, "f11": kVK_F11, "f12": kVK_F12,
    ]
    private static let arrows = ["left": kVK_LeftArrow, "right": kVK_RightArrow, "up": kVK_UpArrow, "down": kVK_DownArrow]

    /// Reads `cmd+shift+t`. The plus key itself comes last: `cmd++`.
    init?(_ combo: String) {
        var parts = combo.lowercased().components(separatedBy: "+").map { $0.trimmingCharacters(in: .whitespaces) }
        if parts.count > 1, parts.suffix(2) == ["", ""] { parts.replaceSubrange((parts.count - 2)..., with: ["+"]) }
        let key = parts.removeLast(), held = parts.compactMap { Self.modifiers[$0] }
        guard held.count == parts.count, let (code, own) = Self.key(key) else { return nil }
        (self.code, flags) = (code, held.reduce(own) { $0.union($1) })
    }

    private static func key(_ name: String) -> (Int, CGEventFlags)? {
        if let code = named[name] { return (code, []) }
        if let code = function[name] { return (code, .maskSecondaryFn) }
        if let code = arrows[name] { return (code, [.maskSecondaryFn, .maskNumericPad]) }
        guard name.count == 1, let character = name.first else { return nil }
        if let plain = shifted[character], let code = characters[plain] { return (code, .maskShift) }
        return characters[character].map { ($0, []) }
    }
}

enum ScrollDirection: String {
    case up, down, top, bottom

    /// Wheel movements in pixels for an area `height` tall; positive is up. The ends are further than any page is long.
    func steps(height: CGFloat) -> [Int32] {
        switch self {
        case .up, .down: return Array(repeating: Int32(height * 0.8 / 8) * (self == .up ? 1 : -1), count: 8)
        case .top, .bottom: return Array(repeating: self == .top ? 5000 : -5000, count: 40)
        }
    }
}

enum MediaKey: String {
    case play, next, previous

    var code: Int { [.play: 16, .next: 17, .previous: 18][self]! }  // NX_KEYTYPE_* in IOKit/hidsystem/ev_keymap.h
}

enum ClickPoint {
    /// Its middle, then to the left and right of it: the first point where a click lands on the control and not on
    /// something over it or on another control inside it.
    static func choose<Element: Hashable>(_ box: CGRect, target: Element, at hit: (CGPoint) -> Element?, parent: @escaping (Element) -> Element?,
                                          isControl: (Element) -> Bool) -> CGPoint? {
        func upward(from element: Element) -> UnfoldFirstSequence<Element> { sequence(first: element, next: parent) }
        return [0.5, 0.25, 0.75].lazy.map { CGPoint(x: box.minX + box.width * $0, y: box.midY) }.first { point in
            guard let top = hit(point) else { return false }
            for element in upward(from: top).prefix(12) {
                if element == target { return true }
                if isControl(element) { break }
            }
            return upward(from: target).prefix(5).contains(top)  // some apps answer with what the control sits in
        }
    }
}

/// Real input events. Flags are always set, so a key the user is holding doesn't change a click or a letter.
enum Input {
    static func click(_ point: CGPoint, _ kind: ClickKind) {
        move(to: point)
        let (button, down, up): (CGMouseButton, CGEventType, CGEventType) =
            kind == .right ? (.right, .rightMouseDown, .rightMouseUp) : (.left, .leftMouseDown, .leftMouseUp)
        for count in 1...(kind == .double ? 2 : 1) {
            for type in [down, up] {
                let event = CGEvent(mouseEventSource: nil, mouseType: type, mouseCursorPosition: point, mouseButton: button)
                event?.setIntegerValueField(.mouseEventClickState, value: Int64(count))
                post(event, pause: 0.03)
            }
        }
    }

    static func scroll(over point: CGPoint, _ steps: [Int32]) {
        move(to: point)
        for step in steps {
            post(CGEvent(scrollWheelEvent2Source: nil, units: .pixel, wheelCount: 1, wheel1: step, wheel2: 0, wheel3: 0), pause: 0.01)
        }
    }

    static func press(_ key: KeyPress) {
        for down in [true, false] {
            post(CGEvent(keyboardEventSource: nil, virtualKey: CGKeyCode(key.code), keyDown: down), flags: key.flags, pause: 0.02)
        }
    }

    static let inlineTypingMaxUTF16 = 120
    /// Return sends the message in these.
    static let chatAppsRequiringShiftReturn: Set<String> = ["slack", "discord", "whatsapp", "messages", "telegram", "chatgpt", "microsoft teams"]

    static func isChatApp(_ appName: String?) -> Bool {
        // WhatsApp's name starts with an invisible direction mark, which counts as a control character.
        let name = (appName ?? "").lowercased().trimmingCharacters(in: .whitespacesAndNewlines.union(.controlCharacters))
        return chatAppsRequiringShiftReturn.contains { name == $0 || name.hasPrefix($0 + " ") }
    }

    /// Long text is pasted in one go, when the clipboard can be put back after it.
    static func type(_ text: String, appName: String = "") {
        let lines = lines(text, appName: appName)
        if text.utf16.count > inlineTypingMaxUTF16, Clipboard.lend(pastable(lines), while: {
            press(KeyPress("cmd+v")!)
            Thread.sleep(forTimeInterval: 0.18)  // the app reads the clipboard after it gets the keys
        }) { return }
        for (i, line) in lines.enumerated() {
            if i > 0 { press(KeyPress("shift+return")!) }
            for chunk in typed(line) {
                for down in [true, false] {
                    let event = CGEvent(keyboardEventSource: nil, virtualKey: 0, keyDown: down)
                    event?.keyboardSetUnicodeString(stringLength: chunk.count, unicodeString: chunk)
                    post(event, pause: 0.005)
                }
            }
        }
    }

    /// Only a chat app gets line breaks: elsewhere one can submit a form or run a command, so `typed` makes it a space.
    static func lines(_ text: String, appName: String) -> [String] {
        isChatApp(appName) ? text.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline).map(String.init) : [text]
    }

    static func pastable(_ lines: [String]) -> String {
        lines.map { String(decoding: typed($0).joined(), as: UTF16.self) }.joined(separator: "\n")
    }

    /// One event carries at most 20 UTF-16 units. A character that moves the cursor or sends the message becomes a space.
    static func typed(_ text: String) -> [[UInt16]] {
        text.reduce(into: [[UInt16]]()) { chunks, character in
            let breaks = character.isNewline || character.unicodeScalars.contains { $0.properties.generalCategory == .control }
            let units = breaks ? Array(" ".utf16) : Array(String(character).utf16)
            if let last = chunks.last, last.count + units.count <= 20 { chunks[chunks.count - 1] += units } else { chunks.append(units) }
        }
    }

    static func press(_ key: MediaKey) {
        for state in [0xA, 0xB] {  // down, up
            let event = NSEvent.otherEvent(with: .systemDefined, location: .zero, modifierFlags: .init(rawValue: UInt(state << 8)), timestamp: 0,
                                           windowNumber: 0, context: nil, subtype: 8, data1: key.code << 16 | state << 8, data2: -1)
            event?.cgEvent?.post(tap: .cghidEventTap)
        }
    }

    private static func move(to point: CGPoint) {
        post(CGEvent(mouseEventSource: nil, mouseType: .mouseMoved, mouseCursorPosition: point, mouseButton: .left), pause: 0.03)
    }

    private static func post(_ event: CGEvent?, flags: CGEventFlags = [], pause: TimeInterval) {
        event?.flags = flags
        event?.post(tap: .cghidEventTap)
        Thread.sleep(forTimeInterval: pause)
    }
}

/// Adapted from Benson (MIT, Kenvero): Sources/Jarvis/Hands/InputInjector.swift
enum Clipboard {
    private static let maxBytes = 5 * 1024 * 1024
    private static let media: Set<String> = ["public.movie", "public.audio", "public.mpeg-4", "com.apple.quicktime-movie"]
    /// Password managers mark what they copy with the first; clipboard managers don't record the second.
    private static let concealed = "org.nspasteboard.ConcealedType", transient = "org.nspasteboard.TransientType"

    /// Puts `text` on the clipboard during `paste`, then puts back what was there unless something else was copied since.
    /// False, with nothing changed, when what is there can't be kept.
    static func lend(_ text: String, on pasteboard: NSPasteboard = .general, while paste: () -> Void) -> Bool {
        guard let before = saved(pasteboard) else { return false }
        let item = NSPasteboardItem()
        item.setString(text, forType: .string)
        item.setData(Data(), forType: .init(transient))
        pasteboard.clearContents()
        let isSet = pasteboard.writeObjects([item]), ours = pasteboard.changeCount
        if isSet { paste() }
        if pasteboard.changeCount == ours {
            pasteboard.clearContents()
            pasteboard.writeObjects(before)
        }
        return isSet
    }

    /// Copies of the items, or nil when one is a password, too big, or only a promise of data its app has yet to make.
    static func saved(_ pasteboard: NSPasteboard) -> [NSPasteboardItem]? {
        var copies: [NSPasteboardItem] = [], bytes = 0
        for item in pasteboard.pasteboardItems ?? [] {
            let copy = NSPasteboardItem(), names = item.types.map(\.rawValue)
            if names.contains(concealed) { return nil }
            for (type, name) in zip(item.types, names) {
                let isSpare = name == "public.tiff" && names.contains("public.png")
                if isSpare { continue }
                if media.contains(name) || name.lowercased().contains("promise") { return nil }
                guard let data = item.data(forType: type) else { return nil }
                bytes += data.count
                if bytes > maxBytes { return nil }
                copy.setData(data, forType: type)
            }
            if copy.types.isEmpty { return nil }
            copies.append(copy)
        }
        return copies
    }
}

struct MacApp: Equatable {
    let name, bundle: String

    var fields: [String: Any] { ["name": name, "bundle": bundle] }
}

/// The apps in the Applications folders, read again only when one of the folders changes.
final class InstalledApps {
    static let folders = ["/Applications", "/System/Applications", NSHomeDirectory() + "/Applications"]

    private let folders: [String]
    private var stamps: [String: Date] = [:]
    private var apps: [MacApp] = []

    init(folders: [String] = folders) { self.folders = folders }

    func list() -> [MacApp] {
        guard stamps.isEmpty || stamps.contains(where: { Self.modified($0.key) != $0.value }) else { return apps }
        stamps = [:]
        apps = folders.flatMap { scan($0, deeper: true) }
        return apps
    }

    /// One folder deep as well: Utilities, and the folder some apps come in.
    private func scan(_ folder: String, deeper: Bool) -> [MacApp] {
        stamps[folder] = Self.modified(folder)
        let names = ((try? FileManager.default.contentsOfDirectory(atPath: folder)) ?? []).filter { !$0.hasPrefix(".") }.sorted()
        return names.flatMap { name -> [MacApp] in
            let path = "\(folder)/\(name)"
            guard name.hasSuffix(".app") else {
                var isFolder: ObjCBool = false
                return deeper && FileManager.default.fileExists(atPath: path, isDirectory: &isFolder) && isFolder.boolValue ? scan(path, deeper: false) : []
            }
            guard let bundle = Bundle(path: path)?.bundleIdentifier else { return [] }
            let shown = FileManager.default.displayName(atPath: path)
            return [MacApp(name: shown.hasSuffix(".app") ? String(shown.dropLast(4)) : shown, bundle: bundle)]
        }
    }

    /// A folder that isn't there yet counts as old, so making it later is a change.
    private static func modified(_ path: String) -> Date {
        (try? FileManager.default.attributesOfItem(atPath: path))?[.modificationDate] as? Date ?? .distantPast
    }
}

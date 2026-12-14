import AppKit
import ApplicationServices

/// What a control is, as `read_screen` names it (`Control.kind` in src/ippoko/mac/link.py).
enum ControlKind: String {
    case link, button, field, option, tab, menu, checkbox, slider, row
    case menuItem = "menu item", toggle = "switch"

    init?(role: String, subrole: String, web: Bool) {
        switch (role, subrole) {
        case (_, "AXSwitch"), (_, "AXToggle"), ("AXSwitch", _): self = .toggle
        case (_, "AXTabButton"), ("AXTab", _): self = .tab
        case ("AXButton", _), ("AXDisclosureTriangle", _): self = .button
        case ("AXLink", _): self = .link
        case ("AXTextField", _), ("AXTextArea", _), ("AXSearchField", _), ("AXComboBox", _): self = .field
        case ("AXRadioButton", _): self = .option
        case ("AXCheckBox", _): self = .checkbox
        case ("AXPopUpButton", _), ("AXMenuButton", _): self = .menu
        case ("AXMenuItem", _), ("AXMenuBarItem", _): self = .menuItem
        case ("AXSlider", _): self = .slider
        case ("AXRow", _) where !web: self = .row
        default: return nil
        }
    }
}

/// Global points, top left origin.
struct Box: Hashable {
    let x, y, w, h: Double

    init(_ rect: CGRect) {
        func tenth(_ value: CGFloat) -> Double { (value * 10).rounded() / 10 }
        (x, y, w, h) = (tenth(rect.minX), tenth(rect.minY), tenth(rect.width), tenth(rect.height))
    }

    var list: [Double] { [x, y, w, h] }
}

struct ScreenText: Hashable {
    let text: String, box: Box
}

/// What one Accessibility call says about an element. Generic so tests can walk a made-up window.
struct ElementInfo<Element: Hashable> {
    static var windowButtons: [String: String] {
        ["AXCloseButton": "Close window", "AXMinimizeButton": "Minimize window", "AXZoomButton": "Full screen window",
         "AXFullScreenButton": "Full screen window"]
    }

    var role = "", subrole = "", title = "", description = "", value = "", help = "", placeholder = ""
    var box = CGRect.zero
    var children: [Element] = []

    var isSecure: Bool { role == "AXSecureTextField" || subrole == "AXSecureTextField" }

    /// A name in a native list is often a text field: Finder's file names are. The one being edited is not read.
    func isText(row: Bool, focused: Bool) -> Bool {
        role == "AXStaticText" || (row && !focused && role == "AXTextField" && !isSecure && subrole != "AXSearchField")
    }

    /// `words` is the visible text inside it. Never the value of a field: that is what the user typed.
    func name(_ kind: ControlKind, words: [String]) -> String {
        if isSecure { return "" }
        if let button = Self.windowButtons[subrole] { return button }
        let shown = words.joined(separator: " ")
        let choices = kind == .row ? [shown, title, description, help] : [title, description, shown, help, placeholder]
        return choices.lazy.map { $0.oneLine(120) }.first { !$0.isEmpty } ?? ""
    }
}

extension String {
    func oneLine(_ limit: Int) -> String {
        String(split(whereSeparator: \.isWhitespace).joined(separator: " ").prefix(limit))
    }
}

/// Reads what is visible: anything scrolled out of view is skipped with all it holds.
struct ScreenWalk<Element: Hashable> {
    /// Where in the window an element stands.
    struct Place {
        var clip: CGRect
        var web = false, row = false, field = false
        var depth = 0
    }

    struct Control {
        let element: Element, place: Place, kind: ControlKind, box: CGRect, isWindowButton: Bool
        var name = ""
    }

    let info: (Element) -> ElementInfo<Element>
    /// The rows on screen of a long list, when it can say.
    let visibleChildren: (Element) -> [Element]
    let focused: Element?
    let deadline = Date().addingTimeInterval(1.5)

    private(set) var controls: [Control] = []
    private(set) var texts: [ScreenText] = []
    private(set) var scrollAreas: [CGRect] = []
    /// Elements read, those among them that are web content, and whether the limits stopped it early.
    private(set) var read = 0, web = 0, cut = false
    private var seen: Set<ScreenText> = []

    init(info: @escaping (Element) -> ElementInfo<Element>, visibleChildren: @escaping (Element) -> [Element], focused: Element?) {
        (self.info, self.visibleChildren, self.focused) = (info, visibleChildren, focused)
    }

    var labelled: Bool { controls.contains { !$0.isWindowButton && !$0.name.isEmpty } }

    /// Returns the visible text inside `element`.
    @discardableResult
    mutating func visit(_ element: Element, in place: Place) -> [String] {
        guard read < 8000, place.depth <= 80, Date() < deadline else {
            cut = true
            return []
        }
        let item = info(element), box = item.box
        read += 1
        if place.web { web += 1 }
        var inner = place
        inner.depth += 1
        if ["AXMenu", "AXPopover", "AXSheet"].contains(item.role) {  // these can reach outside their window
            if box.isEmpty { return [] }  // a closed menu
            inner.clip = box
        } else if place.depth > 0, !box.isEmpty, !box.intersects(place.clip) {
            return []
        }
        if item.isText(row: place.row, focused: element == focused) {
            let text = item.value.oneLine(160)
            if text.isEmpty || place.field { return [] }
            let shown = ScreenText(text: text, box: Box(box))
            // A browser gives text scrolled out of view a height of 1 at the page's edge.
            if box.width > 1, box.height > 1, seen.insert(shown).inserted { texts.append(shown) }
            return [text]
        }

        let kind = ControlKind(role: item.role, subrole: item.subrole, web: place.web)
        var slot: Int?
        if let kind, box.width > 1, box.height > 1 {
            slot = controls.count
            controls.append(Control(element: element, place: place, kind: kind, box: box,
                                    isWindowButton: ElementInfo<Element>.windowButtons[item.subrole] != nil))
        }
        inner.field = place.field || kind == .field
        inner.row = place.row || kind == .row
        inner.web = place.web || item.role == "AXWebArea"
        if item.role == "AXScrollArea", !place.clip.intersection(box).isEmpty {
            inner.clip = place.clip.intersection(box)
            scrollAreas.append(inner.clip)
        }
        var words: [String] = []
        // Links and names the user typed into a message sit inside its field; a native one-line field only holds its own buttons.
        if kind != .field || (!place.web && item.role != "AXTextArea") {
            for child in shownChildren(element, item) { words += visit(child, in: inner) }
        }
        if words.isEmpty, kind == .menu, !item.value.isEmpty { words = [item.value] }  // the choice a pop-up button shows
        if let slot, let kind { controls[slot].name = item.name(kind, words: words) }
        return words
    }

    private func shownChildren(_ element: Element, _ item: ElementInfo<Element>) -> [Element] {
        guard item.children.count > 20, ["AXTable", "AXOutline", "AXList", "AXGrid", "AXBrowser"].contains(item.role) else { return item.children }
        let visible = visibleChildren(element)
        return visible.isEmpty ? item.children : visible
    }

    /// The same control as it is now, or nil when it is gone or became something else. The part of it that was in view is
    /// measured from its own corner, so moving the window or scrolling doesn't change which of its words count.
    mutating func again(_ was: Control) -> Control? {
        let box = info(was.element).box
        var place = was.place
        place.depth = 0
        place.clip = place.clip.offsetBy(dx: box.minX - was.box.minX, dy: box.minY - was.box.minY)
        controls = []
        visit(was.element, in: place)
        guard let now = controls.first, now.element == was.element, now.kind == was.kind, now.name == was.name else { return nil }
        return now
    }
}

/// The Accessibility calls. Each can block for the messaging timeout, so never on the main thread.
enum AX {
    static func attribute(_ element: AXUIElement, _ name: String) -> CFTypeRef? {
        var value: CFTypeRef?
        return AXUIElementCopyAttributeValue(element, name as CFString, &value) == .success ? value : nil
    }

    static func element(_ element: AXUIElement, _ name: String) -> AXUIElement? {
        attribute(element, name).flatMap { CFGetTypeID($0) == AXUIElementGetTypeID() ? ($0 as! AXUIElement) : nil }
    }

    static func elements(_ element: AXUIElement, _ name: String) -> [AXUIElement] { attribute(element, name) as? [AXUIElement] ?? [] }

    private static let names = [kAXRoleAttribute, kAXSubroleAttribute, kAXTitleAttribute, kAXDescriptionAttribute, kAXValueAttribute, kAXHelpAttribute,
                                kAXPlaceholderValueAttribute, kAXPositionAttribute, kAXSizeAttribute, kAXChildrenAttribute] as CFArray

    static func info(_ element: AXUIElement) -> ElementInfo<AXUIElement> {
        var out: CFArray?
        guard AXUIElementCopyMultipleAttributeValues(element, names, AXCopyMultipleAttributeOptions(rawValue: 0), &out) == .success,
              let v = out as? [CFTypeRef], v.count == 10 else { return ElementInfo() }
        func text(_ i: Int) -> String { v[i] as? String ?? "" }
        var origin = CGPoint.zero, size = CGSize.zero
        func unpack(_ i: Int, _ type: AXValueType, _ into: UnsafeMutableRawPointer) {
            if CFGetTypeID(v[i]) == AXValueGetTypeID() { AXValueGetValue(v[i] as! AXValue, type, into) }
        }
        unpack(7, .cgPoint, &origin)
        unpack(8, .cgSize, &size)
        let box = CGRect(origin: origin, size: size)
        let finite = [box.minX, box.minY, box.width, box.height].allSatisfy(\.isFinite)  // JSON has no infinity
        return ElementInfo(role: text(0), subrole: text(1), title: text(2), description: text(3), value: text(4), help: text(5), placeholder: text(6),
                           box: finite ? box : .zero, children: v[9] as? [AXUIElement] ?? [])
    }

    static func walk(focused: AXUIElement? = nil) -> ScreenWalk<AXUIElement> {
        ScreenWalk(info: info, visibleChildren: { element in
            let rows = elements(element, kAXVisibleRowsAttribute)
            return rows.isEmpty ? elements(element, kAXVisibleChildrenAttribute) : rows
        }, focused: focused)
    }

    static func frontWindow(_ app: AXUIElement) -> AXUIElement? {
        element(app, kAXFocusedWindowAttribute) ?? element(app, kAXMainWindowAttribute)
            ?? elements(app, kAXWindowsAttribute).first { attribute($0, kAXMinimizedAttribute) as? Bool != true }
    }

    /// Menus, dialogs and panels of the app that are open in front of `window`.
    static func inFront(of window: AXUIElement, _ app: AXUIElement) -> [AXUIElement] {
        let windows = elements(app, kAXWindowsAttribute)
        let children = elements(app, kAXChildrenAttribute).map { ($0, attribute($0, kAXRoleAttribute) as? String) }
        let menus = children.filter { $0.1 == kAXMenuRole }.map(\.0)
        let openBarMenus = children.filter { $0.1 == kAXMenuBarRole }.flatMap { elements($0.0, kAXSelectedChildrenAttribute) }
        return menus + openBarMenus + (windows.contains(window) ? windows.prefix { $0 != window } : [])
    }

    static func isEditableField(_ element: AXUIElement) -> Bool {
        let item = info(element)
        return ControlKind(role: item.role, subrole: item.subrole, web: false) == .field && [kAXValueAttribute, kAXSelectedTextAttribute].contains {
            var settable: DarwinBoolean = false
            return AXUIElementIsAttributeSettable(element, $0 as CFString, &settable) == .success && settable.boolValue
        }
    }

    static func look(_ app: AXUIElement) -> (window: ElementInfo<AXUIElement>, walk: ScreenWalk<AXUIElement>)? {
        guard let window = frontWindow(app) else { return nil }
        var walk = walk(focused: element(app, kAXFocusedUIElementAttribute))
        for root in inFront(of: window, app) { walk.visit(root, in: .init(clip: info(root).box)) }
        let front = info(window)
        walk.visit(window, in: .init(clip: front.box))
        return (front, walk)
    }
}

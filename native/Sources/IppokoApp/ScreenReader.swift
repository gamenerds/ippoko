import AppKit
import ApplicationServices

/// What a control is, as `read_screen` names it (`Control.kind` in src/ippoko/mac/link.py).
enum ControlKind: String {
    case link, button, field, label, option, tab, menu, checkbox, slider, row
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
    /// The text beside it that names it.
    var titleUIElement: Element?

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
/// The order of reading, the toolbar cap and the press checks are adapted from Benson (MIT, Kenvero):
/// Sources/Jarvis/Hands/AccessibilityEngine.swift
struct ScreenWalk<Element: Hashable> {
    /// Where in the window an element stands.
    struct Place {
        var clip: CGRect
        var web = false, row = false, field = false
        /// In a toolbar of the app itself, and in a control already listed, other than a row.
        var inToolbar = false, inControl = false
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
    /// Whether it can be pressed, for one whose role doesn't say.
    let supportsPress: (Element) -> Bool
    /// The most controls listed from toolbars next to a page. A browser's are many and seldom meant; a native app's are its buttons.
    let chromeCap: Int
    let deadline = Date().addingTimeInterval(1.5)

    private(set) var controls: [Control] = []
    private(set) var texts: [ScreenText] = []
    private(set) var scrollAreas: [CGRect] = []
    /// Elements read, those among them that are web content, and whether the limits stopped it early.
    private(set) var read = 0, web = 0, cut = false
    private(set) var chromeControls = 0, pressChecks = 0
    private var seen: Set<ScreenText> = []
    /// A sheet is both a child of its window and in a list of its own.
    private var overlaysRead: Set<Element> = []

    private static var maxRead: Int { 8000 }
    private static var maxPressChecks: Int { 90 }
    /// These can reach outside their window.
    private static var overlays: Set<String> { ["AXSheet", "AXDialog", "AXPopover", "AXMenu"] }

    init(info: @escaping (Element) -> ElementInfo<Element>, visibleChildren: @escaping (Element) -> [Element], focused: Element?,
         supportsPress: @escaping (Element) -> Bool = { _ in false }, chromeCap: Int = 6) {
        (self.info, self.visibleChildren, self.focused, self.supportsPress, self.chromeCap) = (info, visibleChildren, focused, supportsPress, chromeCap)
    }

    var labelled: Bool { controls.contains { !$0.isWindowButton && !$0.name.isEmpty } }

    /// Returns the visible text inside `element`.
    @discardableResult
    mutating func visit(_ element: Element, in place: Place) -> [String] { visit(element, info(element), in: place) }

    private mutating func visit(_ element: Element, _ item: ElementInfo<Element>, in place: Place) -> [String] {
        guard read < Self.maxRead, place.depth <= 80, Date() < deadline else {
            cut = true
            return []
        }
        let isOverlay = Self.overlays.contains(item.role), box = item.box
        let inToolbar = !place.web && !isOverlay && (place.inToolbar || item.role == "AXToolbar")
        let isCapped = inToolbar && web > 0 && chromeControls >= chromeCap
        if isCapped, !place.inControl { return [] }
        read += 1
        if place.web { web += 1 }
        var inner = place
        inner.depth += 1
        inner.inToolbar = inToolbar
        if isOverlay {
            if box.isEmpty || !overlaysRead.insert(element).inserted { return [] }  // a closed menu has no size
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
            if !isCapped, item.role == "AXStaticText", isPressable(element, item, in: place) {
                controls.append(Control(element: element, place: place, kind: .button, box: box, isWindowButton: false, name: text.oneLine(120)))
                if inToolbar { chromeControls += 1 }
            }
            return [text]
        }

        var kind = ControlKind(role: item.role, subrole: item.subrole, web: place.web)
        if kind == nil, !isCapped, ["AXGroup", "AXImage"].contains(item.role), !item.name(.button, words: []).isEmpty,
           isPressable(element, item, in: place) {
            kind = .button
        }
        var slot: Int?
        if let kind, !isCapped, box.width > 1, box.height > 1 {
            slot = controls.count
            controls.append(Control(element: element, place: place, kind: kind, box: box,
                                    isWindowButton: ElementInfo<Element>.windowButtons[item.subrole] != nil))
            if inToolbar { chromeControls += 1 }
        }
        inner.inControl = place.inControl || (slot != nil && kind != .row)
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
            for (child, childInfo) in childrenInOrder(element, item) { words += visit(child, childInfo, in: inner) }
        }
        if words.isEmpty, kind == .menu, !item.value.isEmpty { words = [item.value] }  // the choice a pop-up button shows
        if let slot, let kind { controls[slot].name = label(item, kind) ?? item.name(kind, words: words) }
        return words
    }

    /// What the text beside a control calls it, when the control has no name of its own. Never the value of a field.
    private func label(_ item: ElementInfo<Element>, _ kind: ControlKind) -> String? {
        guard kind != .row, !item.isSecure, item.title.isEmpty, item.description.isEmpty, let beside = item.titleUIElement.map(info) else { return nil }
        return (beside.role == "AXStaticText" ? beside.value : beside.title).oneLine(120).nonEmpty
    }

    /// Web apps make buttons out of plain groups, texts and pictures. Asking costs a call each, so big ones aren't asked,
    /// nor are the parts of a control that is listed already.
    private mutating func isPressable(_ element: Element, _ item: ElementInfo<Element>, in place: Place) -> Bool {
        let box = item.box
        guard !place.inControl, !item.isSecure, box.width >= 4, box.height >= 4, box.width <= 900, box.height <= 240,
              pressChecks < Self.maxPressChecks else { return false }
        pressChecks += 1
        return supportsPress(element)
    }

    /// What lies on top first and toolbars last, so the window's own content is read before time runs out. The rest keeps its order.
    private mutating func childrenInOrder(_ element: Element, _ item: ElementInfo<Element>) -> [(Element, ElementInfo<Element>)] {
        var onTop: [(Element, ElementInfo<Element>)] = [], rest = onTop, toolbars = onTop
        for (i, child) in shownChildren(element, item).enumerated() {
            guard read + i < Self.maxRead, Date() < deadline else {
                cut = true
                break
            }
            let childInfo = info(child)
            if Self.overlays.contains(childInfo.role) {
                onTop.append((child, childInfo))
            } else if childInfo.role == "AXToolbar" {
                toolbars.append((child, childInfo))
            } else {
                rest.append((child, childInfo))
            }
        }
        return onTop + rest + toolbars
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
    /// One stalled app holds up each call this long. The whole process gets it, set on the system-wide element.
    static let timeout: Float = 0.25

    static func attribute(_ element: AXUIElement, _ name: String) -> CFTypeRef? {
        var value: CFTypeRef?
        return AXUIElementCopyAttributeValue(element, name as CFString, &value) == .success ? value : nil
    }

    static func element(_ element: AXUIElement, _ name: String) -> AXUIElement? {
        attribute(element, name).flatMap { CFGetTypeID($0) == AXUIElementGetTypeID() ? ($0 as! AXUIElement) : nil }
    }

    static func elements(_ element: AXUIElement, _ name: String) -> [AXUIElement] { attribute(element, name) as? [AXUIElement] ?? [] }

    private static let names = [kAXRoleAttribute, kAXSubroleAttribute, kAXTitleAttribute, kAXDescriptionAttribute, kAXValueAttribute, kAXHelpAttribute,
                                kAXPlaceholderValueAttribute, kAXPositionAttribute, kAXSizeAttribute, kAXChildrenAttribute,
                                kAXTitleUIElementAttribute] as CFArray

    static func info(_ element: AXUIElement) -> ElementInfo<AXUIElement> {
        var out: CFArray?
        guard AXUIElementCopyMultipleAttributeValues(element, names, AXCopyMultipleAttributeOptions(rawValue: 0), &out) == .success,
              let v = out as? [CFTypeRef], v.count == 11 else { return ElementInfo() }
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
                           box: finite ? box : .zero, children: v[9] as? [AXUIElement] ?? [],
                           titleUIElement: CFGetTypeID(v[10]) == AXUIElementGetTypeID() ? (v[10] as! AXUIElement) : nil)
    }

    static func element(at point: CGPoint) -> AXUIElement? {
        var hit: AXUIElement?
        AXUIElementCopyElementAtPosition(AXUIElementCreateSystemWide(), Float(point.x), Float(point.y), &hit)
        return hit
    }

    static func app(_ element: AXUIElement) -> NSRunningApplication? {
        var pid: pid_t = 0
        return AXUIElementGetPid(element, &pid) == .success ? NSRunningApplication(processIdentifier: pid) : nil
    }

    static func walk(focused: AXUIElement? = nil) -> ScreenWalk<AXUIElement> {
        ScreenWalk(info: info, visibleChildren: { element in
            let rows = elements(element, kAXVisibleRowsAttribute)
            return rows.isEmpty ? elements(element, kAXVisibleChildrenAttribute) : rows
        }, focused: focused, supportsPress: supportsPress)
    }

    static func supportsPress(_ element: AXUIElement) -> Bool {
        var actions: CFArray?
        AXUIElementCopyActionNames(element, &actions)
        return (actions as? [String])?.contains(kAXPressAction) == true
    }

    static func frontWindow(_ app: AXUIElement) -> AXUIElement? {
        element(app, kAXFocusedWindowAttribute) ?? element(app, kAXMainWindowAttribute)
            ?? elements(app, kAXWindowsAttribute).first { attribute($0, kAXMinimizedAttribute) as? Bool != true }
    }

    private static let floating: Set<String> = ["AXSheet", "AXDialog", "AXPopover", "AXFloatingWindow"]

    /// Menus, dialogs, sheets and panels of the app that are open in front of `window`.
    static func inFront(of window: AXUIElement, _ app: AXUIElement) -> [AXUIElement] {
        let windows = elements(app, kAXWindowsAttribute)
        let children = elements(app, kAXChildrenAttribute).map { ($0, attribute($0, kAXRoleAttribute) as? String) }
        let menus = children.filter { $0.1 == kAXMenuRole }.map(\.0)
        let openBarMenus = children.filter { $0.1 == kAXMenuBarRole }.flatMap { elements($0.0, kAXSelectedChildrenAttribute) }
        let ahead = windows.contains(window) ? Array(windows.prefix { $0 != window }) : []
        let panels = windows.filter { other in
            other != window && !ahead.contains(other) && attribute(other, kAXMinimizedAttribute) as? Bool != true
                && [kAXRoleAttribute, kAXSubroleAttribute].contains { (attribute(other, $0) as? String).map(floating.contains) == true }
        }
        return [filePanel()].compactMap { $0 } + elements(window, "AXSheets") + menus + openBarMenus + ahead + panels
    }

    /// The Save or Open panel of a sandboxed app belongs to a process of its own, which has the keyboard while it is open.
    private static func filePanel() -> AXUIElement? {
        var pid: pid_t = 0
        guard let app = element(AXUIElementCreateSystemWide(), kAXFocusedApplicationAttribute), AXUIElementGetPid(app, &pid) == .success,
              NSRunningApplication(processIdentifier: pid)?.bundleIdentifier?.lowercased() == "com.apple.appkit.xpc.openandsavepanelservice"
        else { return nil }
        return frontWindow(app)
    }

    static func isEditableField(_ element: AXUIElement) -> Bool {
        let item = info(element)
        return !item.isSecure && ControlKind(role: item.role, subrole: item.subrole, web: false) == .field && [kAXValueAttribute, kAXSelectedTextAttribute].contains {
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

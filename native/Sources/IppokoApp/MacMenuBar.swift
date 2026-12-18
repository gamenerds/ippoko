// Adapted from Benson (MIT, Kenvero): Sources/Jarvis/Hands/AccessibilityEngine.swift
import AppKit
import ApplicationServices

/// `fullPath` is how to get there, such as `File > Export as PDF…`.
struct MenuBarItem: Equatable {
    let title: String, fullPath: String
}

enum MenuBarMatcher {
    /// The item that fits `query` best: its whole path or title first, then a part of them.
    static func match(_ query: String, in items: [MenuBarItem]) -> Int? {
        let q = normalized(query)
        guard !q.isEmpty else { return nil }
        let names = items.map { (title: normalized($0.title), path: normalized($0.fullPath)) }
        return names.firstIndex { $0.path == q } ?? names.firstIndex { $0.title == q } ?? names.firstIndex { $0.title.hasPrefix(q) }
            ?? names.firstIndex { $0.path.hasSuffix("> \(q)") } ?? names.firstIndex { $0.title.contains(q) || $0.path.contains(q) }
    }

    private static func normalized(_ name: String) -> String {
        name.lowercased().replacingOccurrences(of: "…", with: "").replacingOccurrences(of: "...", with: "").trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

/// Runs a command from the menu bar of an app without opening the menu.
final class MacMenuBar {
    typealias Entry<Element> = (item: MenuBarItem, element: Element)

    /// What one Accessibility call says about a part of the menu bar. Generic so tests can walk a made-up one.
    struct Node<Element> {
        var role = "", title = "", isEnabled = true
        var children: [Element] = []
    }

    private static let maxItems = 260, maxDepth = 4
    private var cache: (pid: pid_t, until: Date, entries: [Entry<AXUIElement>])?

    /// Returns the path of the item it pressed.
    func invoke(_ query: String, in app: NSRunningApplication) throws -> String {
        guard !PrivacyShield.isProtected(appName: app.localizedName ?? "", bundleID: app.bundleIdentifier ?? "") else {
            throw MacFailure(error: .failed, detail: "protected app")
        }
        guard let (item, element) = cached(query, app.processIdentifier) ?? Self.find(query, in: read(app.processIdentifier)) else {
            throw MacFailure(error: .notFound, detail: "no such menu item")
        }
        let error = AXUIElementPerformAction(element, kAXPressAction as CFString)
        // One that opens a dialog answers only after the dialog closes, so no answer in time is not a failure.
        guard error == .success || error == .cannotComplete else { throw MacFailure(error: .failed, detail: "menu error \(error.rawValue)") }
        return item.fullPath
    }

    private static func find(_ query: String, in entries: [Entry<AXUIElement>]) -> Entry<AXUIElement>? {
        MenuBarMatcher.match(query, in: entries.map(\.item)).map { entries[$0] }
    }

    /// Only while it still has that title and can be used: "Show Sidebar" becomes "Hide Sidebar".
    private func cached(_ query: String, _ pid: pid_t) -> Entry<AXUIElement>? {
        guard let cache, cache.pid == pid, Date() < cache.until, let found = Self.find(query, in: cache.entries) else { return nil }
        let now = Self.node(found.element)
        return now.isEnabled && now.title == found.item.title ? found : nil
    }

    private func read(_ pid: pid_t) -> [Entry<AXUIElement>] {
        guard let bar = AX.element(AXUIElementCreateApplication(pid), kAXMenuBarAttribute) else { return [] }
        let entries = Self.walk(bar, node: Self.node, until: Date().addingTimeInterval(0.22))
        cache = (pid, Date().addingTimeInterval(10), entries)
        return entries
    }

    /// The items that can be used now, without the Apple menu and those that only open a submenu.
    static func walk<Element>(_ bar: Element, node: (Element) -> Node<Element>, until deadline: Date) -> [Entry<Element>] {
        var found: [Entry<Element>] = []
        func visit(_ children: [Element], path: String, depth: Int) {
            guard depth <= maxDepth else { return }
            for child in children {
                guard found.count < maxItems, Date() < deadline else { return }
                let now = node(child)
                switch now.role {
                case kAXMenuRole: visit(now.children, path: path, depth: depth + 1)
                case kAXMenuBarItemRole where !now.title.isEmpty && now.title != "Apple": visit(now.children, path: now.title, depth: depth + 1)
                case kAXMenuItemRole where !now.title.isEmpty && now.isEnabled:
                    let item = MenuBarItem(title: now.title, fullPath: "\(path) > \(now.title)")
                    if now.children.isEmpty { found.append((item, child)) } else { visit(now.children, path: item.fullPath, depth: depth + 1) }
                default: break
                }
            }
        }
        visit(node(bar).children, path: "", depth: 0)
        return found
    }

    private static let names = [kAXRoleAttribute, kAXTitleAttribute, kAXEnabledAttribute, kAXChildrenAttribute] as CFArray

    private static func node(_ element: AXUIElement) -> Node<AXUIElement> {
        var out: CFArray?
        guard AXUIElementCopyMultipleAttributeValues(element, names, AXCopyMultipleAttributeOptions(rawValue: 0), &out) == .success,
              let v = out as? [CFTypeRef], v.count == 4 else { return Node(isEnabled: false) }
        return Node(role: v[0] as? String ?? "", title: (v[1] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines),
                    isEnabled: v[2] as? Bool ?? true, children: v[3] as? [AXUIElement] ?? [])
    }
}

@testable import IppokoApp
import AppKit
import XCTest

final class MacMenuBarTests: XCTestCase {
    private func match(_ query: String, _ paths: String...) -> String? {
        let items = paths.map { MenuBarItem(title: $0.components(separatedBy: " > ").last!, fullPath: $0) }
        return MenuBarMatcher.match(query, in: items).map { items[$0].fullPath }
    }

    func testTheClosestNameWins() {
        XCTAssertEqual(match("file > save", "Save > File > Save", "File > Save"), "File > Save", "the whole path")
        XCTAssertEqual(match("Save", "File > Save As…", "File > Autosave", "File > Save"), "File > Save", "the whole title")
        XCTAssertEqual(match("sort by > name", "View > Sort By > Name Tag", "View > Sort By > Name"), "View > Sort By > Name", "how a path ends")
    }

    func testPartialWordsDoNotMatchAnotherCommand() {
        XCTAssertNil(match("Cancel", "Account > Cancel Subscription"))
        XCTAssertNil(match("export", "File > Reexport", "File > Export as PDF…"))
        XCTAssertNil(match("incognito", "File > New Tab", "File > New Incognito Window"))
    }

    func testCaseSpacesAndDotsDoNotMatter() {
        for query in ["export as pdf", "  Export as PDF… ", "EXPORT AS PDF..."] {
            XCTAssertEqual(match(query, "File > Export", "File > Export as PDF…"), "File > Export as PDF…", query)
        }
    }

    func testNothingFitsAnEmptyOrUnknownName() {
        for query in ["", "  ", "…", "Print"] { XCTAssertNil(match(query, "File > Save"), query) }
    }

    // MARK: Walking

    private final class Part {
        let node: MacMenuBar.Node<Part>

        init(_ role: String, _ title: String = "", isEnabled: Bool = true, children: [Part] = []) {
            node = .init(role: role, title: title, isEnabled: isEnabled, children: children)
        }
    }

    private func menu(_ title: String, _ items: [Part]) -> Part { Part("AXMenuBarItem", title, children: [Part("AXMenu", children: items)]) }
    private func item(_ title: String, isEnabled: Bool = true, _ items: [Part] = []) -> Part {
        Part("AXMenuItem", title, isEnabled: isEnabled, children: items.isEmpty ? [] : [Part("AXMenu", children: items)])
    }
    private func paths(_ menus: [Part], until deadline: Date = .distantFuture) -> [String] {
        MacMenuBar.walk(Part("AXMenuBar", children: menus), node: \.node, until: deadline).map(\.item.fullPath)
    }

    func testListsTheItemsThatCanBeUsed() {
        XCTAssertEqual(paths([
            menu("Apple", [item("Shut Down…")]),
            menu("File", [item("New"), item(""), item("Save", isEnabled: false), item("Share", [item("Mail"), item("Messages", isEnabled: false)])]),
            menu("", [item("Hidden")]),
            menu("View", [item("Show Sidebar")]),
        ]), ["File > New", "File > Share > Mail", "View > Show Sidebar"])
    }

    func testStopsAtTheLimits() {
        XCTAssertEqual(paths([menu("History", (0..<900).map { item("Page \($0)") })]).count, 260)
        XCTAssertEqual(paths([menu("A", [item("B", [item("C", [item("D")])]), item("E")])]), ["A > E"], "a submenu of a submenu")
        XCTAssertEqual(paths([menu("File", [item("New")])], until: .distantPast), [])
    }

    func testRefusesIppokoItself() {
        final class Itself: NSRunningApplication, @unchecked Sendable {
            override var bundleIdentifier: String? { PrivacyShield.ownBundle }
            override var localizedName: String? { "Ippoko" }
        }
        XCTAssertThrowsError(try MacMenuBar().invoke("Quit", in: Itself())) { XCTAssertEqual(($0 as? MacFailure)?.error, .failed) }
    }
}

@testable import IppokoApp
import XCTest

/// A made-up window. Every element fills the window unless it is given a box.
private final class Element: Hashable {
    var info: ElementInfo<Element>
    private(set) weak var parent: Element?
    var visible: [Element] = []

    init(_ role: String, subrole: String = "", title: String = "", description: String = "", value: String = "", help: String = "",
         placeholder: String = "", box: CGRect = CGRect(x: 0, y: 0, width: 400, height: 300), _ children: [Element] = []) {
        info = ElementInfo(role: role, subrole: subrole, title: title, description: description, value: value, help: help,
                           placeholder: placeholder, box: box, children: children)
        children.forEach { $0.parent = self }
    }

    static func text(_ value: String, box: CGRect = CGRect(x: 10, y: 10, width: 50, height: 20)) -> Element {
        Element("AXStaticText", value: value, box: box)
    }

    static func == (a: Element, b: Element) -> Bool { a === b }
    func hash(into hasher: inout Hasher) { hasher.combine(ObjectIdentifier(self)) }
}

private func newWalk(focused: Element? = nil) -> ScreenWalk<Element> {
    ScreenWalk(info: \.info, visibleChildren: \.visible, focused: focused)
}

private func read(_ children: [Element], focused: Element? = nil) -> ScreenWalk<Element> {
    let window = Element("AXWindow", children)
    var walk = newWalk(focused: focused)
    walk.visit(window, in: .init(clip: window.info.box))
    return walk
}

private extension ScreenWalk {
    var names: [String] { controls.map(\.name) }
    var kinds: [String] { controls.map(\.kind.rawValue) }
}

final class ScreenReaderTests: XCTestCase {
    func testKindsAreTheOnesTheBrainKnows() {
        let cases: [(role: String, subrole: String, kind: String)] = [
            ("AXButton", "", "button"), ("AXButton", "AXToggle", "switch"), ("AXCheckBox", "AXSwitch", "switch"), ("AXCheckBox", "", "checkbox"),
            ("AXRadioButton", "", "option"), ("AXRadioButton", "AXTabButton", "tab"), ("AXPopUpButton", "", "menu"), ("AXMenuButton", "", "menu"),
            ("AXMenuItem", "", "menu item"), ("AXLink", "", "link"), ("AXSlider", "", "slider"), ("AXTextField", "", "field"),
            ("AXTextField", "AXSearchField", "field"), ("AXTextArea", "", "field"), ("AXComboBox", "", "field"), ("AXRow", "", "row"),
        ]
        for (role, subrole, kind) in cases { XCTAssertEqual(read([Element(role, subrole: subrole)]).kinds, [kind], "\(role) \(subrole)") }
        XCTAssertEqual(read([Element("AXGroup"), Element("AXImage")]).kinds, [])
        XCTAssertEqual(read([Element("AXWebArea", [Element("AXRow", [Element("AXButton")])])]).kinds, ["button"], "a table row in a page is layout")
    }

    func testNameIsTheFirstLabelItHas() {
        let text = [Element.text("Shown"), Element.text("words")]
        XCTAssertEqual(read([
            Element("AXButton", title: "Title", description: "Description", help: "Help", text),
            Element("AXButton", description: "Description", help: "Help", text),
            Element("AXButton", help: "Help", text),
            Element("AXButton", title: "  ", help: "Help"),
            Element("AXTextField", placeholder: "Search"),
            Element("AXButton"),
        ]).names, ["Title", "Description", "Shown words", "Help", "Search", ""])
        XCTAssertEqual(read([Element("AXButton", title: " Send\n  now ")]).names, ["Send now"])
        XCTAssertEqual(read([Element("AXButton", title: String(repeating: "a", count: 500))]).names[0].count, 120)
        XCTAssertEqual(read([Element("AXPopUpButton", value: "Weekly")]).names, ["Weekly"], "a pop-up button shows its choice")
    }

    func testWhatTheUserTypedIsNeverRead() {
        let secret = "hunter2"
        let page = Element("AXWebArea", [
            Element("AXGroup", [Element("AXTextArea", description: "Message", value: secret, [.text(secret), Element("AXLink", title: secret, [.text(secret)])])]),
            Element("AXTextField", value: secret, [.text(secret)]),
        ])
        let editing = Element("AXTextField", value: secret)
        let walk = read([
            Element("AXTextField", value: secret),
            Element("AXComboBox", value: secret, [Element("AXButton", [.text(secret)])]),
            Element("AXTextField", subrole: "AXSecureTextField", title: secret, description: secret, value: secret, help: secret, placeholder: secret),
            Element("AXRow", [Element("AXTextField", subrole: "AXSecureTextField", value: secret), Element("AXTextArea", value: secret), editing]),
            page,
            .text("Password"),
        ], focused: editing)
        XCTAssertEqual(walk.kinds, ["field", "field", "button", "field", "row", "field", "field", "field", "field", "field"])
        XCTAssertEqual(walk.names, ["", "", "", "", "", "", "", "", "Message", ""])
        XCTAssertEqual(walk.texts.map(\.text), ["Password"])
    }

    func testAFileNameInAListNamesItsRow() {
        let walk = read([Element("AXOutline", [
            Element("AXRow", [Element("AXCell", [Element("AXTextField", value: "Invoice.pdf")]), Element("AXCell", [.text("12 KB")])]),
        ])])
        XCTAssertEqual(walk.kinds, ["row"])
        XCTAssertEqual(walk.names, ["Invoice.pdf 12 KB"])
        XCTAssertEqual(walk.texts.map(\.text), ["Invoice.pdf", "12 KB"])
    }

    func testOnlyWhatIsInViewIsRead() {
        let below = CGRect(x: 0, y: 900, width: 400, height: 20)
        let list = Element("AXScrollArea", box: CGRect(x: 0, y: 0, width: 400, height: 100), [
            Element("AXButton", title: "In view", box: CGRect(x: 0, y: 80, width: 50, height: 40)),
            Element("AXButton", title: "Scrolled away", box: CGRect(x: 0, y: 150, width: 50, height: 20)),
        ])
        let walk = read([list, Element("AXGroup", box: below, [Element("AXButton", title: "Below")]), .text("Below", box: below)])
        XCTAssertEqual(walk.names, ["In view"])
        XCTAssertEqual(walk.texts, [])
        XCTAssertEqual(walk.scrollAreas, [CGRect(x: 0, y: 0, width: 400, height: 100)])
    }

    func testTextABrowserSquashedAtTheEdgeIsNotInView() {
        let edge = CGRect(x: 0, y: 0, width: 300, height: 1), hidden = CGRect(x: 10, y: 50, width: 1, height: 1)
        let walk = read([Element("AXWebArea", [.text("Scrolled away", box: edge), .text("Here"), Element("AXButton", [.text("Mute", box: hidden)])])])
        XCTAssertEqual(walk.texts.map(\.text), ["Here"])
        XCTAssertEqual(walk.names, ["Mute"], "a label meant only for screen readers still names its button")
    }

    func testALongListIsReadByItsVisibleRows() {
        let rows = (0..<500).map { Element("AXRow", [.text("Row \($0)")]) }
        let list = Element("AXTable", rows)
        list.visible = Array(rows[40..<43])
        XCTAssertEqual(read([list]).names, ["Row 40", "Row 41", "Row 42"])
    }

    func testAnOpenMenuCountsWhereverItReaches() {
        let outside = CGRect(x: 390, y: 290, width: 200, height: 200)
        let item = Element("AXMenuItem", title: "Rename", box: CGRect(x: 420, y: 400, width: 150, height: 20))
        XCTAssertEqual(read([Element("AXMenu", box: outside, [item])]).names, ["Rename"])
        XCTAssertEqual(read([Element("AXMenu", box: .zero, [item])]).names, [], "a closed menu")
        let closed = Element("AXMenu", box: .zero, [.text("Daily", box: .zero)])
        XCTAssertEqual(read([Element("AXPopUpButton", value: "Weekly", [closed])]).names, ["Weekly"])
    }

    func testControlsCountUpInReadingOrderWithTheOuterOneFirst() {
        let row = Element("AXRow", [.text("Wi-Fi"), Element("AXButton", title: "Details")])
        XCTAssertEqual(read([Element("AXButton", title: "Back"), row, Element("AXButton", title: "Help")]).names, ["Back", "Wi-Fi", "Details", "Help"])
    }

    func testWindowButtonsHaveNamesButDoNotMakeAWindowLabelled() {
        let buttons = [Element("AXButton", subrole: "AXCloseButton"), Element("AXButton", subrole: "AXMinimizeButton"), Element("AXButton", subrole: "AXFullScreenButton", title: "x")]
        let bare = read(buttons + [Element("AXButton")])
        XCTAssertEqual(bare.names, ["Close window", "Minimize window", "Full screen window", ""])
        XCTAssertFalse(bare.labelled)
        XCTAssertTrue(read(buttons + [Element("AXButton", title: "Mute")]).labelled)
    }

    func testEachTextIsListedOnce() {
        let there = CGRect(x: 10, y: 200, width: 50, height: 20)
        let walk = read([.text("Reply"), Element("AXGroup", [.text("Reply")]), .text("Reply", box: there), .text(String(repeating: "b", count: 900))])
        XCTAssertEqual(walk.texts.map(\.text), ["Reply", "Reply", String(repeating: "b", count: 160)])
        XCTAssertEqual(walk.texts[1].box.list, [10, 200, 50, 20])
    }

    func testWebContentIsCountedOnlyInsideAPage() {
        XCTAssertEqual(read([Element("AXGroup", [Element("AXWebArea")])]).web, 0, "a page that hides its content")
        XCTAssertEqual(read([Element("AXWebArea", [Element("AXGroup", [.text("Hi")])])]).web, 2)
    }

    // MARK: Finding a control again before clicking it

    private func again(_ change: (Element) -> Void) -> ScreenWalk<Element>.Control? {
        // The size column is out of view, so the row is called by its name alone.
        let row = Element("AXRow", box: CGRect(x: 0, y: 100, width: 900, height: 20), [
            .text("Invoice.pdf", box: CGRect(x: 10, y: 100, width: 100, height: 20)), .text("12 KB", box: CGRect(x: 800, y: 100, width: 60, height: 20)),
        ])
        let was = read([row]).controls[0]
        XCTAssertEqual(was.name, "Invoice.pdf")
        change(row)
        var walk = newWalk()
        return walk.again(was)
    }

    func testAMovedControlIsFoundAtItsNewPlace() {
        let now = again { row in
            for element in [row] + row.info.children { element.info.box = element.info.box.offsetBy(dx: -450, dy: -60) }
        }
        XCTAssertEqual(now?.box, CGRect(x: -450, y: 40, width: 900, height: 20))
    }

    func testAControlThatIsSomethingElseNowIsNotFound() {
        XCTAssertNotNil(again { _ in })
        XCTAssertNil(again { $0.info.children[0].info.value = "Contract.pdf" }, "another name")
        XCTAssertNil(again { $0.info.role = "AXButton" }, "another kind")
        XCTAssertNil(again { $0.info = ElementInfo() }, "gone")
    }

    // MARK: Where to click

    private let box = CGRect(x: 100, y: 50, width: 80, height: 20)

    private func point(on target: Element, at hit: @escaping (CGPoint) -> Element?) -> CGPoint? {
        ClickPoint.choose(box, target: target, at: hit, parent: \.parent,
                          isControl: { ControlKind(role: $0.info.role, subrole: $0.info.subrole, web: false) != nil })
    }

    func testClicksTheMiddleWhenItIsTheControlOrPartOfIt() {
        let label = Element.text("Send"), button = Element("AXButton", [Element("AXGroup", [label])])
        XCTAssertEqual(point(on: button) { _ in button }, CGPoint(x: 140, y: 60))
        XCTAssertEqual(point(on: button) { _ in label }, CGPoint(x: 140, y: 60))
    }

    func testClicksBesideAnotherControlInsideIt() {
        let inner = Element("AXButton", [.text("Play")]), row = Element("AXRow", [Element("AXCell", [inner])])
        XCTAssertEqual(point(on: row) { $0.x == 140 ? inner.info.children[0] : row }, CGPoint(x: 120, y: 60))
        XCTAssertEqual(point(on: row) { $0.x < 150 ? inner : row }, CGPoint(x: 160, y: 60))
        XCTAssertNil(point(on: row) { _ in inner })
    }

    func testAcceptsWhatTheControlSitsInButNothingElse() {
        let button = Element("AXButton"), group = Element("AXGroup", [button])
        var far = group
        for _ in 0..<6 { far = Element("AXGroup", [far]) }
        XCTAssertEqual(point(on: button) { _ in group }, CGPoint(x: 140, y: 60))
        XCTAssertNil(point(on: button) { _ in far }, "too far out to mean this control")
        XCTAssertNil(point(on: button) { _ in Element("AXWindow") }, "another window is on top")
        XCTAssertNil(point(on: button) { _ in nil })
    }
}

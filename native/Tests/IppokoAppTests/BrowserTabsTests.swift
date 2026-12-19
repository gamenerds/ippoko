@testable import IppokoApp
import XCTest

final class BrowserTabsTests: XCTestCase {
    private func action(_ target: String, _ windows: [[String]], active: String = "https://example.com/", reuseOnly: Bool = false) throws -> BrowserTabAction {
        BrowserTabMatcher.chooseAction(windows: windows, activeURL: active, targetURL: try XCTUnwrap(URL(string: target)), reuseOnly: reuseOnly)
    }

    func testAskingForASiteKeepsThePageItsTabIsOn() throws {
        let windows = [["https://example.com/", "https://www.youtube.com/watch?v=1"]]
        for target in ["https://youtube.com", "https://www.youtube.com/", "http://YouTube.com"] {
            XCTAssertEqual(try action(target, windows), .focus(window: 1, tab: 2, expectedURL: "https://www.youtube.com/watch?v=1", navigateTo: nil), target)
        }
    }

    func testAskingForAPageLeavesAnotherPageOfTheSiteAlone() throws {
        let windows = [["https://github.com/a", ""]]
        for target in ["https://www.github.com/b", "https://github.com/?tab=repos", "https://github.com/#top"] {
            XCTAssertEqual(try action(target, windows, active: "https://github.com/a"), .openNew, target)
            XCTAssertEqual(try action(target, windows, active: ""), .replaceActive(expectedURL: "", url: target), target)
        }
    }

    func testPrefersTheTabThatAlreadyShowsThePage() throws {
        let target = "https://github.com/b"
        XCTAssertEqual(try action(target, [["https://github.com/a"], ["https://x.com/", target]]),
                       .focus(window: 2, tab: 2, expectedURL: target, navigateTo: target))
    }

    func testCountsWindowsAndTabsFromOneFrontFirst() throws {
        let windows = [[], ["https://a.com/", "https://b.com/"], ["https://b.com/", "https://c.com/"]]
        XCTAssertEqual(try action("https://b.com", windows), .focus(window: 2, tab: 2, expectedURL: "https://b.com/", navigateTo: nil))
        XCTAssertEqual(try action("https://c.com", windows), .focus(window: 3, tab: 2, expectedURL: "https://c.com/", navigateTo: nil))
    }

    func testABlankTabInFrontIsUsed() throws {
        for blank in ["", "about:blank", "chrome://newtab/", "brave://newtab/", "arc://newtab", "favorites://"] {
            XCTAssertEqual(try action("https://x.com/home", [[blank]], active: blank),
                           .replaceActive(expectedURL: blank, url: "https://x.com/home"), blank)
        }
        XCTAssertEqual(try action("https://b.com", [["", "https://b.com/"]], active: ""),
                       .replaceActive(expectedURL: "", url: "https://b.com"), "a newly opened blank active tab is used")
        XCTAssertEqual(try action("https://b.com/watch", [["", "https://b.com/v=1"]], active: "", reuseOnly: true),
                       .focus(window: 1, tab: 2, expectedURL: "https://b.com/v=1", navigateTo: nil), "reuseOnly ignores blank tabs and matches by site")
        XCTAssertEqual(try action("https://c.com", [[""]], active: "", reuseOnly: true), .openNew, "reuseOnly never replaces a blank tab")
    }

    func testOpensATabForAnythingElse() throws {
        for other in ["https://notgithub.com/", "https://gist.github.com/", "https://example.com/?u=github.com", "http://github.com:8080/", "file:///github.com", "not an address"] {
            XCTAssertEqual(try action("https://github.com", [[other]]), .openNew, other)
        }
        XCTAssertEqual(try action("https://github.com", [], active: ""), .openNew, "no window to use")
    }

    func testAddressesReachAHandlerAsTheyAre() throws {
        let script = try XCTUnwrap(NSAppleScript(source: "on echo(a, b)\nreturn {b, a}\nend echo"))
        let address = "https://x.com/\"} & (do shell script \"id\") & {\""
        let reply = BrowserTabs.call("echo", [.init(int32: 7), .init(string: address)], in: script)
        XCTAssertEqual(reply?.atIndex(1)?.stringValue, address)
        XCTAssertEqual(reply?.atIndex(2)?.int32Value, 7)
        XCTAssertNil(BrowserTabs.call("missing", [], in: script))
    }

    func testSummarizesOpenTabsAndSkipsBlankAndDuplicateEntries() {
        let urls = [["chrome://newtab/", "https://www.youtube.com/watch?v=1", "https://www.youtube.com/watch?v=2", "https://github.com/a"]]
        let titles = [["New Tab", "Did OpenAI solve computer use?", "Did OpenAI solve computer use?", "Pull Requests"]]
        XCTAssertEqual(BrowserTabMatcher.summarizeTabs(urls: urls, titles: titles), [
            OpenBrowserTab(title: "Did OpenAI solve computer use?", host: "youtube.com"),
            OpenBrowserTab(title: "Pull Requests", host: "github.com"),
        ])
    }
}

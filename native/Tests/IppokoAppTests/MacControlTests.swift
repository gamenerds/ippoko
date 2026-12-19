import Carbon.HIToolbox
@testable import IppokoApp
import XCTest

final class MacControlTests: XCTestCase {
    /// The examples the Python side reads too.
    private func examples(_ key: String) throws -> [[String: Any]] {
        var root = URL(fileURLWithPath: #filePath)
        for _ in 0..<4 { root.deleteLastPathComponent() }
        let json = try JSONSerialization.jsonObject(with: Data(contentsOf: root.appendingPathComponent("tests/fixtures/mac_link.json")))
        return try XCTUnwrap((json as? [String: Any])?[key] as? [[String: Any]])
    }

    func testDecodesEveryExampleRequest() throws {
        let requests = try examples("requests"), decoded = try requests.map { try MacRequest($0) }
        XCTAssertTrue(requests.allSatisfy { $0["within"] is Double })
        XCTAssertEqual(decoded, [
            .readScreen, .click(snapshot: 7, control: 1, .double), .scroll(.down),
            .pressKeys(try XCTUnwrap(KeyPress("shift+cmd+t"))), .typeText("see you tomorrow"), .apps,
            .openApp(bundle: "com.apple.Notes"), .quitApp(bundle: "com.spotify.client"),
            .openURL(try XCTUnwrap(URL(string: "https://www.youtube.com"))), .media(.next),
            .menu(item: "Export as PDF"), .readOCR, .waitSettle(maxMs: 800),
        ])
    }

    func testWritesEveryExampleReply() throws {
        func box(_ x: Double, _ y: Double, _ w: Double, _ h: Double) -> Box { Box(CGRect(x: x, y: y, width: w, height: h)) }
        let discord = MacApp(name: "Discord", bundle: "com.hnc.Discord")
        let replies: [String: MacReply] = [
            "a1": .screen(MacScreen(snapshot: 7, app: "Discord", bundle: "com.hnc.Discord", window: "general | Discord", labelled: true,
                                    controls: [(.button, "Mute", box(2100.5, 690, 32, 32)), (.button, "", box(2140, 690, 32, 32))],
                                    texts: [ScreenText(text: "Voice connected", box: box(2060, 660, 110, 16))])),
            "a2": .failure(MacFailure(error: .changed, detail: "the control is gone")),
            "a3": .done,
            "a6": .apps(front: "Discord", running: [discord], installed: [MacApp(name: "Notes", bundle: "com.apple.Notes"), discord]),
            "a8": .failure(MacFailure(error: .stillOpen)),
            "b2": .matched("File > Export as PDF…"),
            "b3": .screen(MacScreen(snapshot: 8, app: "Surfshark", bundle: "com.surfshark.vpnclient.macos", window: "Surfshark", labelled: true,
                                    controls: [(.label, "Disconnect", box(120, 420, 96, 22))],
                                    texts: [ScreenText(text: "Disconnect", box: box(120, 420, 96, 22))])),
        ]
        for example in try examples("replies") {
            let id = try XCTUnwrap(example["id"] as? String)
            let reply = try XCTUnwrap(replies[id], "no reply is built for example \(id)")
            let sent = try JSONSerialization.jsonObject(with: JSONSerialization.data(withJSONObject: reply.message(id: id)))
            XCTAssertEqual(sent as? NSDictionary, example as NSDictionary)
        }
    }

    func testRefusesWhatItCannotDo() {
        func error(_ fields: [String: Any]) -> MacError? {
            do { _ = try MacRequest(fields) } catch { return (error as? MacFailure)?.error }
            return nil
        }
        XCTAssertEqual(error(["op": "scroll", "direction": "sideways"]), .notFound)
        XCTAssertEqual(error(["op": "press_keys", "combo": "cmd+banana"]), .notFound)
        XCTAssertEqual(error(["op": "media", "action": "louder"]), .notFound)
        XCTAssertEqual(error(["op": "open_url", "url": "file:///etc/passwd"]), .failed)
        XCTAssertEqual(error(["op": "open_url", "url": "vscode://file/tmp/a"]), .failed)
        XCTAssertEqual(error(["op": "open_url", "url": "youtube.com"]), .failed)
        XCTAssertNil(error(["op": "open_url", "url": "HTTP://example.com/a?b=c"]))
        XCTAssertEqual(try? MacRequest(["op": "open_url", "url": "https://youtube.com", "reuse_only": true]),
                       .openURL(URL(string: "https://youtube.com")!, reuseOnly: true))
        XCTAssertEqual(error(["op": "click", "snapshot": 1]), .failed)
        XCTAssertEqual(error(["op": "menu", "item": " "]), .failed)
        for ms in [99, 4001] { XCTAssertEqual(error(["op": "wait_settle", "max_ms": ms]), .failed) }
        for ms in [100, 4000] { XCTAssertNil(error(["op": "wait_settle", "max_ms": ms])) }
        XCTAssertEqual(error(["op": "reboot"]), .failed)
        XCTAssertEqual(error([:]), .failed)
    }

    func testNothingIsDoneAfterTheBrainStoppedWaiting() {
        func detail(_ fields: [String: Any], age: TimeInterval) -> String? {
            let request = ["id": "1", "op": "quit_app", "bundle": "no.such.app"].merging(fields) { $1 }
            return MacControl().answer(request, received: Date(timeIntervalSinceNow: -age))["detail"] as? String
        }
        XCTAssertEqual(detail(["within": 4.0], age: 5), "too late")
        XCTAssertEqual(detail(["within": 4.0], age: 1), "no such app to quit")
        XCTAssertEqual(detail([:], age: 0), "the request has no usable within")
    }

    func testOnlyAppsAndAddressesWorkWithoutPermission() throws {
        let free = try examples("requests").filter { try !MacRequest($0).needsPermission }.compactMap { $0["op"] as? String }
        XCTAssertEqual(free, ["apps", "open_app", "quit_app", "open_url"])
    }

    func testOnlyWhatLooksAtThePictureNeedsScreenRecording() throws {
        let needs = try examples("requests").reduce(into: [String: MacPermissions]()) { $0[try XCTUnwrap($1["op"] as? String)] = try MacRequest($1).requiredPermissions }
        XCTAssertEqual(needs["read_ocr"], [.accessibility, .screenRecording])
        XCTAssertEqual(needs["wait_settle"], .screenRecording)
        XCTAssertEqual(needs.filter { $0.value.contains(.screenRecording) }.count, 2)
        XCTAssertEqual(needs["menu"], .accessibility)
    }

    func testSaysThatScreenRecordingIsMissing() throws {
        try XCTSkipIf(CGPreflightScreenCaptureAccess(), "it is on here")
        let reply = MacControl().answer(["id": "1", "op": "wait_settle", "within": 4.0, "max_ms": 100], received: Date())
        XCTAssertEqual(reply["error"] as? String, "no_permission")
        XCTAssertEqual(reply["detail"] as? String, "screen_recording")
    }

    func testThePermissionIsCalledWhatThisMacOSCallsIt() {
        XCTAssertEqual(MacPermission.name(macOS: 26), "Accessibility")
        XCTAssertEqual(MacPermission.name(macOS: 27), "Device Control and Data Access")
        XCTAssertEqual(MacPermission.name(macOS: 28), "Device Control and Data Access")
    }

    // MARK: Keys

    private func press(_ combo: String) -> [Int]? { KeyPress(combo).map { [$0.code, Int($0.flags.rawValue)] } }
    private func key(_ code: Int, _ flags: CGEventFlags = []) -> [Int] { [code, Int(flags.rawValue)] }

    func testReadsKeyCombos() {
        XCTAssertEqual(press("cmd+shift+t"), key(kVK_ANSI_T, [.maskCommand, .maskShift]))
        XCTAssertEqual(press("Command + Option + Esc"), key(kVK_Escape, [.maskCommand, .maskAlternate]))
        XCTAssertEqual(press("ctrl+alt+5"), key(kVK_ANSI_5, [.maskControl, .maskAlternate]))
        XCTAssertEqual(press("return"), key(kVK_Return))
        XCTAssertEqual(press("backspace"), key(kVK_Delete))
        XCTAssertEqual(press("cmd+,"), key(kVK_ANSI_Comma, .maskCommand))
        XCTAssertEqual(press("#"), key(kVK_ANSI_3, .maskShift))
        XCTAssertEqual(press("cmd+?"), key(kVK_ANSI_Slash, [.maskCommand, .maskShift]))
        XCTAssertEqual(press("cmd++"), key(kVK_ANSI_Equal, [.maskCommand, .maskShift]))
        XCTAssertEqual(press("+"), key(kVK_ANSI_Equal, .maskShift))
    }

    func testKeysFromTheFunctionSectionCarryFn() {
        XCTAssertEqual(press("ctrl+left"), key(kVK_LeftArrow, [.maskControl, .maskSecondaryFn, .maskNumericPad]))
        XCTAssertEqual(press("pagedown"), key(kVK_PageDown, .maskSecondaryFn))
        XCTAssertEqual(press("f12"), key(kVK_F12, .maskSecondaryFn))
    }

    func testAnythingElseIsNoKey() {
        for combo in ["", "cmd", "cmd+", "cmd+a+b", "a+cmd", "hyper+a", "f13", "ab", "é"] { XCTAssertNil(press(combo), combo) }
    }

    // MARK: Typing and scrolling

    func testTypesInChunksThatKeepCharactersWhole() {
        let text = String(repeating: "a", count: 19) + "👩‍👩‍👧‍👦 привіт"
        let chunks = Input.typed(text)
        XCTAssertEqual(chunks.map { String(decoding: $0, as: UTF16.self) }, [String(repeating: "a", count: 19), "👩‍👩‍👧‍👦 привіт"])
        XCTAssertTrue(chunks.allSatisfy { $0.count <= 20 })
        XCTAssertEqual(Input.typed(""), [])
    }

    func testNeverPressesReturnOrTab() {
        let typed = Input.typed("one\ntwo\r\nthree\tfour\u{2028}five").flatMap { $0 }
        XCTAssertEqual(String(decoding: typed, as: UTF16.self), "one two three four five")
    }

    func testKnowsWhichAppsSendOnReturn() {
        for name in ["Slack", "Discord", "\u{200E}WhatsApp", "Messages", " telegram ", "Telegram Lite", "ChatGPT", "Microsoft Teams"] {
            XCTAssertTrue(Input.isChatApp(name), name)
        }
        for name in ["Notes", "Terminal", "Slacker", "Microsoft Word", ""] { XCTAssertFalse(Input.isChatApp(name), name) }
        XCTAssertFalse(Input.isChatApp(nil))
    }

    func testOnlyAChatAppGetsLineBreaks() {
        let text = "one\r\ntwo\n\nthree\tfour"
        XCTAssertEqual(Input.lines(text, appName: "Slack"), ["one", "two", "", "three\tfour"])
        XCTAssertEqual(Input.pastable(Input.lines(text, appName: "Slack")), "one\ntwo\n\nthree four")
        XCTAssertEqual(Input.pastable(Input.lines(text, appName: "Terminal")), "one two  three four")
    }

    // MARK: The clipboard

    private func withClipboard(_ items: [[String: Data]], _ body: (NSPasteboard) -> Void) {
        let pasteboard = NSPasteboard.withUniqueName()
        defer { pasteboard.releaseGlobally() }
        pasteboard.clearContents()
        pasteboard.writeObjects(items.map { types in
            let item = NSPasteboardItem()
            for (type, data) in types { item.setData(data, forType: .init(type)) }
            return item
        })
        body(pasteboard)
    }

    private let text = NSPasteboard.PasteboardType.string

    func testPastingPutsTheClipboardBack() {
        let html = Data("<b>mine</b>".utf8)
        withClipboard([["public.utf8-plain-text": Data("mine".utf8), "public.html": html], ["public.utf8-plain-text": Data("second".utf8)]]) { pasteboard in
            var pasted: String?
            XCTAssertTrue(Clipboard.lend("dictated", on: pasteboard) { pasted = pasteboard.string(forType: text) })
            XCTAssertEqual(pasted, "dictated")
            XCTAssertEqual(pasteboard.pasteboardItems?.map { $0.string(forType: text) }, ["mine", "second"])
            XCTAssertEqual(pasteboard.pasteboardItems?.first?.data(forType: .html), html)
        }
        withClipboard([]) { pasteboard in
            XCTAssertTrue(Clipboard.lend("dictated", on: pasteboard) {})
            XCTAssertNil(pasteboard.string(forType: text))
        }
    }

    func testSomethingCopiedWhilePastingIsKept() {
        withClipboard([["public.utf8-plain-text": Data("mine".utf8)]]) { pasteboard in
            XCTAssertTrue(Clipboard.lend("dictated", on: pasteboard) {
                pasteboard.clearContents()
                pasteboard.setString("newer", forType: text)
            })
            XCTAssertEqual(pasteboard.string(forType: text), "newer")
        }
    }

    func testAClipboardThatCannotBeKeptIsLeftAlone() {
        let plain = Data("mine".utf8)
        for item in [["public.utf8-plain-text": plain, "org.nspasteboard.ConcealedType": Data()], ["public.movie": plain],
                     ["public.movie": plain, "public.utf8-plain-text": plain],
                     ["com.apple.pasteboard.promised-file-url": plain],
                     ["com.apple.pasteboard.promised-file-url": plain, "public.utf8-plain-text": plain],
                     ["public.png": Data(count: 5 * 1024 * 1024 + 1)]] {
            withClipboard([item]) { pasteboard in
                let before = pasteboard.changeCount
                XCTAssertFalse(Clipboard.lend("dictated", on: pasteboard) { XCTFail("pasted over \(item.keys)") })
                XCTAssertEqual(pasteboard.changeCount, before)
            }
        }
    }

    func testScrollsMostOfAPageOrToTheEnd() {
        func total(_ direction: ScrollDirection) -> Int { direction.steps(height: 1000).map(Int.init).reduce(0, +) }
        XCTAssertEqual(total(.up), 800)
        XCTAssertEqual(total(.down), -800)
        XCTAssertGreaterThan(total(.top), 100_000)
        XCTAssertLessThan(total(.bottom), -100_000)
    }

    // MARK: Apps

    func testListsAppsAndNoticesNewOnes() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        func install(_ path: String, bundle: String?) throws {
            let contents = root.appendingPathComponent("\(path)/Contents")
            try FileManager.default.createDirectory(at: contents, withIntermediateDirectories: true)
            let plist = bundle.map { ["CFBundleIdentifier": $0] } ?? [:]
            try PropertyListSerialization.data(fromPropertyList: plist, format: .xml, options: 0).write(to: contents.appendingPathComponent("Info.plist"))
        }
        let first = root.path + "/Applications", second = root.path + "/Home"
        let installed = InstalledApps(folders: [first, second])
        XCTAssertEqual(installed.list(), [])

        try install("Applications/Spotify.app", bundle: "com.spotify.client")
        try install("Applications/Broken.app", bundle: nil)
        try install("Applications/Utilities/Terminal.app", bundle: "com.apple.Terminal")
        try install("Applications/Vendor/Deep/Hidden.app", bundle: "com.vendor.hidden")
        let found = [MacApp(name: "Spotify", bundle: "com.spotify.client"), MacApp(name: "Terminal", bundle: "com.apple.Terminal")]
        XCTAssertEqual(installed.list(), found)

        try install("Applications/Utilities/Console.app", bundle: "com.apple.Console")
        try install("Home/Game.app", bundle: "com.example.game")
        XCTAssertEqual(Set(installed.list().map(\.name)), ["Spotify", "Console", "Terminal", "Game"])
    }

    func testNeverQuitsIppokoOrFinder() {
        XCTAssertFalse(MacControl.canQuit("com.ippoko.assistant.app"))
        XCTAssertFalse(MacControl.canQuit("com.apple.finder"))
        XCTAssertTrue(MacControl.canQuit("com.spotify.client"))
    }
}

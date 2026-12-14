import ApplicationServices
@testable import IppokoApp
import XCTest

/// Answers as each app did when it was measured.
private final class Apps {
    static let manual = "AXManualAccessibility", enhanced = "AXEnhancedUserInterface"
    var reads: [pid_t: [String: Int]] = [:]
    var sets: [String] = []
    var answer = AXError.success

    lazy var labels = LabelSwitch(flag: { [unowned self] in self.reads[$0]?[$1] }, set: { [unowned self] pid, name, on in
        self.sets.append("\(pid) \(name) \(on ? 1 : 0)")
        if name == Self.enhanced { self.reads[pid]?[name] = on ? 1 : 0 }  // Electron's own switch keeps reading 0
        return self.answer
    })

    func electron(_ pid: pid_t) { reads[pid] = [Self.manual: 0, Self.enhanced: 0] }
    func chrome(_ pid: pid_t, stood: Int = 0) { reads[pid] = [Self.enhanced: stood] }
}

final class LabelSwitchTests: XCTestCase {
    private let apps = Apps()

    override func setUp() { apps.labels.start() }

    func testPutsBackTheOneSwitchEachAppTook() {
        apps.electron(1)
        apps.chrome(2)
        XCTAssertTrue(apps.labels.ask(1))
        XCTAssertTrue(apps.labels.ask(1), "asking again is harmless")
        XCTAssertTrue(apps.labels.ask(2))
        XCTAssertEqual(apps.sets, ["1 AXManualAccessibility 1", "1 AXManualAccessibility 1", "2 AXEnhancedUserInterface 1"])
        apps.sets = []
        apps.labels.stop()
        XCTAssertEqual(apps.sets.sorted(), ["1 AXManualAccessibility 0", "2 AXEnhancedUserInterface 0"])
        apps.sets = []
        apps.labels.stop()
        XCTAssertEqual(apps.sets, [], "put back once")
    }

    func testASwitchThatWasAlreadyOnIsLeftAlone() {
        apps.chrome(1, stood: 1)
        XCTAssertTrue(apps.labels.ask(1))
        apps.labels.stop()
        XCTAssertEqual(apps.sets, [])
    }

    func testAnAppThatDoesNotAnswerIsToBeAskedAgain() {
        XCTAssertFalse(apps.labels.ask(1), "still starting")
        XCTAssertEqual(apps.sets, [])
        apps.electron(1)
        apps.answer = .cannotComplete
        XCTAssertFalse(apps.labels.ask(1))
        apps.labels.stop()
        XCTAssertEqual(apps.sets.last, "1 AXManualAccessibility 0", "it may have taken it all the same")
    }

    func testAnAppThatQuitIsForgotten() {
        apps.electron(1)
        _ = apps.labels.ask(1)
        apps.labels.forget(1)
        apps.sets = []
        apps.labels.stop()
        XCTAssertEqual(apps.sets, [])
    }

    func testNothingIsSwitchedOnWhileComputerUseIsOff() {
        apps.electron(1)
        apps.labels.stop()
        XCTAssertFalse(apps.labels.ask(1))
        XCTAssertEqual(apps.sets, [])
        apps.labels.start()
        XCTAssertTrue(apps.labels.ask(1))
    }

    func testKnowsChromeBasedAppsByTheirPageProcessOrElectronsSwitch() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: folder) }
        func app(_ inside: String) throws -> URL {
            let app = folder.appendingPathComponent(UUID().uuidString)
            try FileManager.default.createDirectory(at: app.appendingPathComponent("Contents/Frameworks/\(inside)"), withIntermediateDirectories: true)
            return app
        }
        let spotify = try app("Spotify Helper (Renderer).app"), chatGPT = try app("Codex Framework.framework/Helpers/Codex (Renderer).app")
        let native = try app("Sparkle.framework")
        XCTAssertTrue(apps.labels.isChromeBased(1, bundle: spotify))
        XCTAssertTrue(apps.labels.isChromeBased(1, bundle: chatGPT))
        apps.chrome(1)  // every app has this one
        XCTAssertFalse(apps.labels.isChromeBased(1, bundle: native))
        apps.electron(1)
        XCTAssertTrue(apps.labels.isChromeBased(1, bundle: native), "Discord keeps Electron outside its bundle")
    }
}

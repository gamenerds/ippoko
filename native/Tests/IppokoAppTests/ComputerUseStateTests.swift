@testable import IppokoApp
import XCTest

final class ComputerUseStateTests: XCTestCase {
    private let gib: Int64 = 1_073_741_824

    private func decode(_ json: String) throws -> ComputerUseState {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return try decoder.decode(ComputerUseState.self, from: Data(json.utf8))
    }

    func testAMacTooSmallForThePointerModelStaysOnAndSaysWhatItMisses() throws {
        let cu = try decode(#"{"enabled": true, "unavailable": "This Mac has 8 GB.", "min_free_gb": 3.9}"#)
        XCTAssertTrue(cu.enabled)
        XCTAssertEqual(cu.minFreeGb, 3.9)
        XCTAssertEqual(cu.unlabelledAppsNote(availableBytes: 2 * gib),
                       "Apps that don't label their buttons can't be clicked on this Mac. This Mac has 8 GB.")
    }

    func testSaysSoWhenTooLittleIsFreeRightNow() {
        let on = ComputerUseState(enabled: true, unavailable: "", minFreeGb: 3.9)
        XCTAssertEqual(on.unlabelledAppsNote(availableBytes: 2 * gib),
                       "Clicking in apps that don't label their buttons needs about 4 GB free, and only 2.0 GB is free right now.")
        XCTAssertNil(on.unlabelledAppsNote(availableBytes: 6 * gib))
        XCTAssertNil(on.unlabelledAppsNote(availableBytes: nil))
    }

    func testSaysNothingWhileOff() {
        XCTAssertNil(ComputerUseState(enabled: false, unavailable: "", minFreeGb: 3.9).unlabelledAppsNote(availableBytes: 2 * gib))
        XCTAssertNil(ComputerUseState(enabled: false, unavailable: "This Mac has 8 GB.", minFreeGb: 3.9).unlabelledAppsNote(availableBytes: nil))
    }
}

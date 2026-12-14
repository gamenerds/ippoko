@testable import IppokoApp
import XCTest

final class ComputerUseStateTests: XCTestCase {
    private let gib: Int64 = 1_073_741_824

    private func decode(_ json: String) throws -> ComputerUseState {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return try decoder.decode(ComputerUseState.self, from: Data(json.utf8))
    }

    func testDecodesWhatTheBrainSends() throws {
        let cu = try decode(#"{"enabled": true, "unavailable": "Needs a Mac with at least 16 GB of RAM.", "min_free_gb": 3.9}"#)
        XCTAssertTrue(cu.enabled)
        XCTAssertFalse(cu.usable)
        XCTAssertEqual(cu.minFreeGb, 3.9)
    }

    func testWarnsOnlyWhenOnAndTooLittleIsFreeRightNow() {
        let on = ComputerUseState(enabled: true, unavailable: "", minFreeGb: 3.9)
        XCTAssertEqual(on.lowFreeNote(availableBytes: 2 * gib),
                       "Only 2.0 GB free right now; it needs about 4 GB to start. Closing some apps frees it up.")
        XCTAssertNil(on.lowFreeNote(availableBytes: 6 * gib))
        XCTAssertNil(on.lowFreeNote(availableBytes: nil))
        XCTAssertNil(ComputerUseState(enabled: false, unavailable: "", minFreeGb: 3.9).lowFreeNote(availableBytes: 2 * gib))
        XCTAssertNil(ComputerUseState(enabled: true, unavailable: "too small", minFreeGb: 3.9).lowFreeNote(availableBytes: 2 * gib),
                     "a Mac that can't run it at all says that instead")
    }
}

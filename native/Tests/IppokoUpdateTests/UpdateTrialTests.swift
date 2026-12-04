import IppokoUpdateCore
import XCTest

final class UpdateTrialTests: XCTestCase {
    private func target(running: VersionMarkers = [.ready], current: String? = "v0.5.0", previous: String? = "v0.4.0",
                        previousMarkers: VersionMarkers = [.ready, .good], failed: Set<String> = []) -> String? {
        UpdateTrial.rollbackTarget(running: "v0.5.0", markers: running, current: current, previous: previous,
                                   previousMarkers: previousMarkers, failed: failed)
    }

    func testAVersionWithoutGoodRollsBackToACompletePrevious() {
        XCTAssertEqual(target(), "v0.4.0")
    }

    func testAVersionThatCameOnlineStays() {
        XCTAssertNil(target(running: [.ready, .good]))
    }

    func testNothingHappensOnceCurrentMovedOn() {
        XCTAssertNil(target(current: "v0.6.0"), "an install or rollback since launch wins")
        XCTAssertNil(target(current: nil))
    }

    func testThereMustBeAGoodPlaceToGoBackTo() {
        XCTAssertNil(target(previous: nil))
        XCTAssertNil(target(previous: "v0.5.0"))
        XCTAssertNil(target(previousMarkers: []), "previous isn't complete")
        XCTAssertNil(target(failed: ["v0.4.0"]), "previous never started either")
    }

    func testAFailedVersionStillCurrentAfterACrashRollsBackAgain() {
        XCTAssertEqual(target(failed: ["v0.5.0"]), "v0.4.0")
    }

    func testTheTrialEndsAfterThreeCrashesOrTenMinutes() {
        XCTAssertFalse(UpdateTrial.isOver(crashes: 0, elapsed: 0))
        XCTAssertFalse(UpdateTrial.isOver(crashes: 2, elapsed: 9 * 60 + 59), "a slow, healthy start keeps its trial")
        XCTAssertTrue(UpdateTrial.isOver(crashes: 3, elapsed: 5), "a crash loop ends it in seconds")
        XCTAssertTrue(UpdateTrial.isOver(crashes: 0, elapsed: 10 * 60), "so does a long silence")
    }
}

final class VersionMarkersTests: XCTestCase {
    func testAVersionStillStagingIsNeverReady() {
        XCTAssertEqual(VersionMarkers(files: [".ready", ".good", "VERSION"]), [.ready, .good])
        XCTAssertEqual(VersionMarkers(files: [".staging", ".ready"]), [], "a .ready that came with the source")
        XCTAssertEqual(VersionMarkers(files: [".failed"]), [], "the failed list lives in the app home")
    }
}

final class FailedVersionsTests: XCTestCase {
    func testAddingKeepsEveryTagOnItsOwnLineOnce() {
        XCTAssertEqual(FailedVersions.adding("v0.5.0", to: ""), "v0.5.0\n")
        XCTAssertEqual(FailedVersions.adding("v0.6.0", to: "v0.5.0"), "v0.5.0\nv0.6.0\n")
        XCTAssertEqual(FailedVersions.adding("v0.5.0", to: "v0.4.0\nv0.5.0\n"), "v0.4.0\nv0.5.0\n")
        XCTAssertEqual(FailedVersions.parse("v0.4.0\n\nv0.5.0\n"), ["v0.4.0", "v0.5.0"])
    }
}

final class ReleaseBadgeTests: XCTestCase {
    private func badge(_ version: String, offered: String? = nil, failed: [String] = [], updatedFrom: String? = nil) -> ReleaseBadge? {
        ReleaseBadge.of(version, current: "v0.5.0", offered: offered, failed: failed, updatedFrom: updatedFrom)
    }

    func testAvailableOnlyForTheVersionTheUpdateRowOffers() {
        XCTAssertEqual(badge("v0.7.0", offered: "v0.7.0"), .available)
        XCTAssertNil(badge("v0.6.0", offered: "v0.7.0"), "newer, but not what the row offers")
        XCTAssertNil(badge("v0.7.0"), "nothing offered")
    }

    func testAVersionTheAppRolledBackFromDidntStart() {
        XCTAssertEqual(badge("v0.6.0", failed: ["v0.6.0"]), .didntStart)
        XCTAssertEqual(badge("v0.5.0", failed: ["v0.5.0"]), .installed)
    }

    func testNewMarksWhatAnUpdateBroughtIn() {
        XCTAssertEqual(badge("v0.5.0", updatedFrom: "v0.4.0"), .installed)
        XCTAssertEqual(badge("v0.4.1", updatedFrom: "v0.4.0"), .new)
        XCTAssertNil(badge("v0.4.0", updatedFrom: "v0.4.0"))
        XCTAssertNil(badge("v0.6.0", updatedFrom: "v0.4.0"), "newer than installed isn't new")
        XCTAssertEqual(badge("v0.10.0", offered: "v0.10.0", updatedFrom: "v0.4.0"), .available, "versions compare numerically")
    }
}

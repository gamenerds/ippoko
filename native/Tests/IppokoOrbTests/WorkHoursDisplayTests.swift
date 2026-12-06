import IppokoOrbCore
import XCTest

final class WorkHoursDisplayTests: XCTestCase {
    func testClocksAreCompactTwelveHour() {
        let cases = ["09:00": "9:00", "20:00": "8:00", "00:00": "12:00", "12:00": "12:00", "13:05": "1:05", "23:59": "11:59"]
        for (input, expected) in cases { XCTAssertEqual(WorkHoursDisplay.compactClock(input), expected, input) }
    }

    func testAnythingButStrictHHMMIsRejected() {
        for input in ["", "9:00", "24:00", "12:60", "12:5", "1200", "12:00:00", "ab:cd", " 9:00", "-1:00", "+9:00"] {
            XCTAssertNil(WorkHoursDisplay.compactClock(input), input)
        }
    }

    func testLabelsShowOnlyWhenEnabledAndValid() {
        let labels = WorkHoursDisplay.labels(enabled: true, start: "09:00", end: "20:00")
        XCTAssertEqual(labels?.start, "9:00")
        XCTAssertEqual(labels?.end, "8:00")
        XCTAssertNil(WorkHoursDisplay.labels(enabled: false, start: "09:00", end: "20:00"))
        XCTAssertNil(WorkHoursDisplay.labels(enabled: true, start: "09:00", end: "late"))
    }
}

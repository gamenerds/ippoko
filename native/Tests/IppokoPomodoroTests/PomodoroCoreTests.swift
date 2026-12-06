import IppokoPomodoroCore
import XCTest

final class PomodoroSnapshotTests: XCTestCase {
    private func decode(_ json: String) throws -> PomodoroSnapshot {
        let d = JSONDecoder()
        d.keyDecodingStrategy = .convertFromSnakeCase
        return try d.decode(PomodoroSnapshot.self, from: Data(json.utf8))
    }

    private let now: TimeInterval = 1_733_466_000

    func testDecodesTheBackendWireShape() throws {
        let s = try decode("""
        {"phase": "work", "status": "running", "work_minutes": 25, "break_minutes": 10,
         "total_sec": 1500, "remaining_sec": 742, "ends_at": 1733466742.0, "completed": 2}
        """)
        XCTAssertEqual(s, PomodoroSnapshot(phase: .work, status: .running, workMinutes: 25, breakMinutes: 10,
                                           totalSec: 1500, remainingSec: 742, endsAt: 1_733_466_742, completed: 2))
    }

    func testDefaultsAreFifteenMinutesOfFocusAndFiveOfBreak() throws {
        let s = PomodoroSnapshot()
        XCTAssertEqual(s.phase, .idle)
        XCTAssertEqual(s.status, .idle)
        XCTAssertEqual(s.workMinutes, 15)
        XCTAssertEqual(s.breakMinutes, 5)
        XCTAssertEqual(try decode("{}"), s, "missing keys fall back to the defaults")
    }

    func testABadFieldFallsBackInsteadOfFailingTheMessage() throws {
        let s = try decode(#"{"phase": "nap", "status": 3, "work_minutes": "lots", "break_minutes": 7, "ends_at": null}"#)
        XCTAssertEqual(s, PomodoroSnapshot(breakMinutes: 7))
        XCTAssertEqual(try decode("[1, 2]"), PomodoroSnapshot(), "not even an object")
    }

    func testRunningCountsDownFromEndsAt() {
        let s = PomodoroSnapshot(phase: .work, status: .running, totalSec: 900, remainingSec: 900, endsAt: now + 742)
        XCTAssertEqual(s.remainingSeconds(at: now), 742)
        XCTAssertEqual(s.remainingSeconds(at: now + 0.4), 742, "a partial second still shows as left")
        XCTAssertEqual(s.remainingSeconds(at: now + 742), 0)
        XCTAssertEqual(s.remainingSeconds(at: now + 1000), 0, "never negative")
    }

    func testRunningWithoutEndsAtUsesRemainingSec() {
        let s = PomodoroSnapshot(phase: .work, status: .running, totalSec: 900, remainingSec: 600)
        XCTAssertEqual(s.remainingSeconds(at: now), 600)
    }

    func testPausedHoldsAndIdleIsZero() {
        let paused = PomodoroSnapshot(phase: .work, status: .paused, totalSec: 900, remainingSec: 300, endsAt: now)
        XCTAssertEqual(paused.remainingSeconds(at: now + 500), 300)
        XCTAssertEqual(PomodoroSnapshot(remainingSec: 300).remainingSeconds(at: now), 0)
    }

    func testProgressIsTheFractionLeft() {
        let s = PomodoroSnapshot(phase: .break, status: .running, totalSec: 300, remainingSec: 300, endsAt: now + 225)
        XCTAssertEqual(s.progress(at: now), 0.75, accuracy: 1e-9)
        XCTAssertEqual(s.progress(at: now + 400), 0)
        XCTAssertEqual(PomodoroSnapshot().progress(at: now), 0, "idle")
        XCTAssertEqual(PomodoroSnapshot(phase: .work, status: .paused, totalSec: 0, remainingSec: 30).progress(at: now), 0, "no total")
        XCTAssertEqual(PomodoroSnapshot(phase: .work, status: .paused, totalSec: 60, remainingSec: 90).progress(at: now), 1, "capped")
    }

    func testFormatCountdown() {
        XCTAssertEqual(PomodoroSnapshot.formatCountdown(900), "15:00")
        XCTAssertEqual(PomodoroSnapshot.formatCountdown(59), "00:59")
        XCTAssertEqual(PomodoroSnapshot.formatCountdown(3600), "60:00")
        XCTAssertEqual(PomodoroSnapshot.formatCountdown(0), "00:00")
        XCTAssertEqual(PomodoroSnapshot.formatCountdown(-5), "00:00")
    }

    func testMenuBarLabel() {
        XCTAssertNil(PomodoroSnapshot().menuBarLabel(at: now))
        let work = PomodoroSnapshot(phase: .work, status: .running, totalSec: 900, remainingSec: 900, endsAt: now + 872)
        XCTAssertEqual(work.menuBarLabel(at: now), "14:32")
        let rest = PomodoroSnapshot(phase: .break, status: .running, totalSec: 300, remainingSec: 300, endsAt: now + 298)
        XCTAssertEqual(rest.menuBarLabel(at: now), "☕ 04:58")
        let paused = PomodoroSnapshot(phase: .work, status: .paused, totalSec: 900, remainingSec: 872)
        XCTAssertEqual(paused.menuBarLabel(at: now), "⏸ 14:32")
    }
}

final class PomodoroCommandTests: XCTestCase {
    private let now: TimeInterval = 1_000_000
    private let running = PomodoroSnapshot(phase: .work, status: .running, totalSec: 900, remainingSec: 900, endsAt: 1_000_900, completed: 2)

    func testTheWireMessages() {
        let cases: [(PomodoroCommand, String, [String: AnyHashable])] = [
            (.start(phase: .work, minutes: 15), "pomodoro_start", ["phase": "work", "minutes": 15]),
            (.start(phase: .break, minutes: 5), "pomodoro_start", ["phase": "break", "minutes": 5]),
            (.pause, "pomodoro_pause", [:]),
            (.resume, "pomodoro_resume", [:]),
            (.stop, "pomodoro_stop", [:]),
            (.skip, "pomodoro_skip", [:]),
            (.setRemaining(minutes: 22), "pomodoro_set", ["minutes": 22]),
            (.setDefault(phase: .work, minutes: 25), "pomodoro_set", ["work_minutes": 25]),
            (.setDefault(phase: .break, minutes: 7), "pomodoro_set", ["break_minutes": 7]),
            (.setRemaining(minutes: 90), "pomodoro_set", ["minutes": 60]),
            (.start(phase: .work, minutes: 0), "pomodoro_start", ["phase": "work", "minutes": 1]),
        ]
        for (command, type, fields) in cases {
            XCTAssertEqual(command.wireType, type, "\(command)")
            XCTAssertEqual(command.wireFields, fields, "\(command)")
        }
    }

    func testStartRunsTheFullLength() {
        let s = PomodoroSnapshot(completed: 1).applying(.start(phase: .break, minutes: 5), now: now)
        XCTAssertEqual(s.phase, .break)
        XCTAssertEqual(s.status, .running)
        XCTAssertEqual(s.remainingSeconds(at: now), 300)
        XCTAssertEqual(s.progress(at: now), 1)
        XCTAssertEqual(s.completed, 1)
    }

    func testPauseFreezesAndResumeContinues() {
        let paused = running.applying(.pause, now: now + 100)
        XCTAssertEqual(paused.status, .paused)
        XCTAssertEqual(paused.remainingSeconds(at: now + 5000), 800)
        let resumed = paused.applying(.resume, now: now + 5000)
        XCTAssertEqual(resumed.status, .running)
        XCTAssertEqual(resumed.remainingSeconds(at: now + 5010), 790)
    }

    func testPauseAndResumeOnlyApplyInTheirState() {
        XCTAssertEqual(PomodoroSnapshot().applying(.pause, now: now), PomodoroSnapshot())
        XCTAssertEqual(running.applying(.resume, now: now), running)
    }

    func testStopKeepsTheLengthsAndTheCount() {
        let s = PomodoroSnapshot(phase: .work, status: .paused, workMinutes: 25, breakMinutes: 10, totalSec: 1500, remainingSec: 99, completed: 3)
            .applying(.stop, now: now)
        XCTAssertEqual(s, PomodoroSnapshot(workMinutes: 25, breakMinutes: 10, completed: 3))
        XCTAssertNil(s.menuBarLabel(at: now))
    }

    func testSkipGoesFromFocusToBreakAndFromBreakToIdle() {
        let rest = running.applying(.skip, now: now)
        XCTAssertEqual(rest.phase, .break)
        XCTAssertEqual(rest.status, .running)
        XCTAssertEqual(rest.remainingSeconds(at: now), 5 * 60)
        let done = rest.applying(.skip, now: now)
        XCTAssertEqual(done.status, .idle)
        XCTAssertEqual(done.phase, .idle)
        XCTAssertEqual(PomodoroSnapshot().applying(.skip, now: now), PomodoroSnapshot())
    }

    func testTurningTheDialMidSessionSetsTheTimeLeft() {
        let s = running.applying(.setRemaining(minutes: 20), now: now + 300)
        XCTAssertEqual(s.remainingSeconds(at: now + 300), 1200)
        XCTAssertEqual(s.status, .running)
        XCTAssertEqual(s.totalSec, 1200, "matches the backend's adjust(), which resets the phase length to the new minutes")
        XCTAssertEqual(s.progress(at: now + 300), 1, accuracy: 1e-9)

        let paused = running.applying(.pause, now: now).applying(.setRemaining(minutes: 3), now: now + 50)
        XCTAssertEqual(paused.status, .paused)
        XCTAssertEqual(paused.remainingSeconds(at: now + 999), 180)
        XCTAssertEqual(PomodoroSnapshot().applying(.setRemaining(minutes: 3), now: now), PomodoroSnapshot(), "nothing to turn while idle")
    }

    func testSetDefaultChangesOnlyThatPhase() {
        let s = PomodoroSnapshot().applying(.setDefault(phase: .work, minutes: 25), now: now).applying(.setDefault(phase: .break, minutes: 99), now: now)
        XCTAssertEqual(s.minutes(for: .work), 25)
        XCTAssertEqual(s.minutes(for: .break), 60)
        XCTAssertEqual(s.status, .idle)
    }
}

final class PomodoroDialMathTests: XCTestCase {
    private func point(atDegrees degrees: Double, radius: Double = 80) -> (Double, Double) {
        let r = degrees * .pi / 180
        return (radius * sin(r), -radius * cos(r))
    }

    private func minutes(at degrees: Double, previous: Int) -> Int {
        let (dx, dy) = point(atDegrees: degrees)
        return PomodoroDialMath.minutes(forPoint: dx, dy: dy, previousMinutes: previous)
    }

    func testAngles() {
        XCTAssertEqual(PomodoroDialMath.angleDegrees(forMinutes: 15), 90)
        XCTAssertEqual(PomodoroDialMath.angleDegrees(forMinutes: 60), 360)
        XCTAssertEqual(PomodoroDialMath.angleDegrees(forMinutes: 0), 6, "clamped to 1")
        XCTAssertEqual(PomodoroDialMath.angleDegrees(forMinutes: 75), 360)
        XCTAssertEqual(PomodoroDialMath.angleDegrees(forSeconds: 684), 68.4, accuracy: 1e-9)
        XCTAssertEqual(PomodoroDialMath.angleDegrees(forSeconds: -1), 0)
        XCTAssertEqual(PomodoroDialMath.angleDegrees(forSeconds: 9999), 360)
    }

    func testRawAngleIsClockwiseFromTwelveWithYDown() {
        XCTAssertEqual(PomodoroDialMath.rawAngleDegrees(dx: 0, dy: -10), 0, accuracy: 1e-9)
        XCTAssertEqual(PomodoroDialMath.rawAngleDegrees(dx: 10, dy: 0), 90, accuracy: 1e-9)
        XCTAssertEqual(PomodoroDialMath.rawAngleDegrees(dx: 0, dy: 10), 180, accuracy: 1e-9)
        XCTAssertEqual(PomodoroDialMath.rawAngleDegrees(dx: -10, dy: 0), 270, accuracy: 1e-9)
        XCTAssertEqual(PomodoroDialMath.rawAngleDegrees(dx: -10, dy: -10), 315, accuracy: 1e-9)
    }

    func testThePointerPicksTheNearestMinute() {
        XCTAssertEqual(minutes(at: 90, previous: 15), 15)
        XCTAssertEqual(minutes(at: 92.9, previous: 15), 15)
        XCTAssertEqual(minutes(at: 93.1, previous: 15), 16)
        XCTAssertEqual(minutes(at: 180, previous: 15), 30)
        XCTAssertEqual(minutes(at: 1, previous: 30), 1, "a minute never reads 0")
        XCTAssertEqual(minutes(at: 359, previous: 30), 60)
    }

    func testTheKnobStopsAtSixtyWhenTurnedPastTwelve() {
        XCTAssertEqual(minutes(at: 10, previous: 58), 60)
        XCTAssertEqual(minutes(at: 29, previous: 60), 60)
        XCTAssertEqual(minutes(at: 10, previous: 40), 2, "no stop from the middle of the dial")
    }

    func testTheKnobStopsAtOneWhenTurnedBackPastTwelve() {
        XCTAssertEqual(minutes(at: 350, previous: 2), 1)
        XCTAssertEqual(minutes(at: 331, previous: 1), 1)
        XCTAssertEqual(minutes(at: 350, previous: 40), 58, "no stop from the middle of the dial")
    }

    func testTickDeltaCountsDetents() {
        XCTAssertEqual(PomodoroDialMath.dialTickDelta(from: 15, to: 18), 3)
        XCTAssertEqual(PomodoroDialMath.dialTickDelta(from: 18, to: 15), 3)
        XCTAssertEqual(PomodoroDialMath.dialTickDelta(from: 7, to: 7), 0)
    }
}

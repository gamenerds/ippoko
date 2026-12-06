import IppokoAvatarCore
import XCTest

final class LipSyncTests: XCTestCase {
    private func tone(_ hz: Double, amplitude: Float, seconds: Double, rate: Double = 24_000) -> [Float] {
        (0..<Int(seconds * rate)).map { amplitude * Float(sin(2 * .pi * hz * Double($0) / rate)) }
    }

    private func open(_ frames: LipFrames) -> [Float] { stride(from: 0, to: frames.values.count, by: 2).map { frames.values[$0] } }
    private func bright(_ frames: LipFrames) -> [Float] { stride(from: 1, to: frames.values.count, by: 2).map { frames.values[$0] } }

    func testMouthFollowsTheClip() {
        let frames = LipFrames(samples: [Float](repeating: 0, count: 12_000) + tone(200, amplitude: 0.3, seconds: 0.5), sampleRate: 24_000)
        let mouth = open(frames)
        XCTAssertEqual(mouth.count, 30)  // one second
        XCTAssertEqual(mouth[..<14].max(), 0)
        XCTAssertGreaterThan(mouth[16...].min()!, 0.8)
        XCTAssertTrue(frames.values.allSatisfy { (0...1).contains($0) })
    }

    func testBrightSoundsAreToldFromDullOnesAtAnyRate() {
        for rate in [24_000.0, 48_000] {
            XCTAssertLessThan(bright(LipFrames(samples: tone(250, amplitude: 0.3, seconds: 0.3, rate: rate), sampleRate: rate)).max()!, 0.2)
            XCTAssertGreaterThan(bright(LipFrames(samples: tone(2200, amplitude: 0.3, seconds: 0.3, rate: rate), sampleRate: rate)).min()!, 0.8)
        }
        XCTAssertEqual(LipFrames(samples: [], sampleRate: 24_000).values, [])
    }

    func testQueuedClipsPlayBackToBack() {
        var timeline = SpeechTimeline()
        let first = timeline.enqueue(id: "1", duration: 2, now: 100)
        XCTAssertEqual(first, SpeechTimeline.outputLatency, accuracy: 1e-6)
        XCTAssertEqual(timeline.enqueue(id: "2", duration: 1, now: 100.5), 1.5 + first, accuracy: 1e-6)
        XCTAssertFalse(timeline.finished(id: "1", now: 102.1))
        XCTAssertFalse(timeline.finished(id: "2", now: 103.1))
        XCTAssertEqual(timeline.enqueue(id: "3", duration: 1, now: 110), first, accuracy: 1e-6)
    }

    func testInterruptionDropsTheQueue() {
        var timeline = SpeechTimeline()
        _ = timeline.enqueue(id: "1", duration: 5, now: 100)
        _ = timeline.enqueue(id: "2", duration: 5, now: 100)
        XCTAssertTrue(timeline.finished(id: "1", now: 101))
        let next = timeline.enqueue(id: "3", duration: 1, now: 101)
        XCTAssertEqual(next, SpeechTimeline.outputLatency, accuracy: 1e-6)
        XCTAssertFalse(timeline.finished(id: "2", now: 101.01), "a late report must not silence the new reply")
    }

    func testPauseAndResumeShiftsScheduledEndTimes() {
        var timeline = SpeechTimeline()
        _ = timeline.enqueue(id: "1", duration: 2, now: 100)
        timeline.pause(at: 101)
        timeline.resume(at: 104)
        XCTAssertTrue(timeline.finished(id: "1", now: 104.5))
        var timeline2 = SpeechTimeline()
        _ = timeline2.enqueue(id: "1", duration: 2, now: 100)
        timeline2.pause(at: 101)
        timeline2.resume(at: 104)
        XCTAssertFalse(timeline2.finished(id: "1", now: 105.08))

        var timeline3 = SpeechTimeline()
        timeline3.pause(at: 100)
        XCTAssertFalse(timeline3.isPaused, "stale pause on an empty queue must be ignored")
        _ = timeline3.enqueue(id: "chime", duration: 0.5, now: 100)
        timeline3.pause(at: 100)
        XCTAssertTrue(timeline3.isPaused)
        let delay = timeline3.enqueue(id: "1", duration: 2, now: 101)
        XCTAssertEqual(101 + delay, 100.58, accuracy: 1e-6)
        timeline3.resume(at: 103)
        XCTAssertFalse(timeline3.isPaused)
        XCTAssertFalse(timeline3.finished(id: "1", now: 105.58))

        _ = timeline3.enqueue(id: "2", duration: 2, now: 106)
        timeline3.pause(at: 106)
        timeline3.stopAll()
        XCTAssertFalse(timeline3.isPaused)
    }

    func testActivityFollowsTheAssistant() {
        XCTAssertEqual(AvatarActivity(daemonState: "hearing_you", pttHeld: false), .hearing)
        XCTAssertEqual(AvatarActivity(daemonState: "listening", pttHeld: true), .hearing)
        XCTAssertEqual(AvatarActivity(daemonState: "in_conversation", pttHeld: false), .attentive)
        XCTAssertEqual(AvatarActivity(daemonState: "speaking", pttHeld: false), .speaking)
        XCTAssertEqual(AvatarActivity(daemonState: "muted", pttHeld: false), .resting)
        XCTAssertEqual(AvatarActivity(daemonState: "listening", pttHeld: false), .idle)
    }
}

import IppokoAudioCore
import XCTest

final class PlaybackQueueTests: XCTestCase {
    private func clip(_ id: String, count: Int = 1000) -> PlaybackClip {
        PlaybackClip(id: id, sampleRate: 1000, samples: Array(repeating: 1, count: count))
    }

    func testResumesMidClipWithRewindAndFadeAndKeepsQueuedAudio() {
        var queue = PlaybackQueue()
        queue.enqueue(clip("a"), playing: true, now: 10)
        queue.enqueue(clip("b"), playing: true, now: 10.2)
        XCTAssertEqual(queue.pause(at: 10.75), [])
        XCTAssertEqual(queue.pause(at: 20), [])
        queue.enqueue(clip("c"), playing: false, now: 21)
        let clips = queue.resume(at: 30)
        XCTAssertEqual(clips.map(\.id), ["a", "b", "c"])
        XCTAssertEqual(clips.map { $0.samples.count }, [500, 1000, 1000])
        XCTAssertEqual(clips[0].samples.first, 0)
        XCTAssertEqual(clips[0].samples[5], 0.5, accuracy: 0.06)
        XCTAssertEqual(clips[0].samples[10], 1)
        XCTAssertEqual(clips[1], clip("b"))
        XCTAssertEqual(clips[2], clip("c"))
    }

    func testSecondInterruptionContinuesFromOriginalPCMAtTheAccumulatedOffset() {
        var queue = PlaybackQueue()
        let samples = (0..<1000).map(Float.init)
        queue.enqueue(PlaybackClip(id: "a", sampleRate: 1000, samples: samples), playing: true, now: 0)
        XCTAssertEqual(queue.pause(at: 0.5), [])
        _ = queue.resume(at: 3)
        XCTAssertEqual(queue.pause(at: 3.5), [])
        let tail = queue.resume(at: 5).first?.samples
        XCTAssertEqual(tail?.count, 500)
        XCTAssertEqual(tail?.dropFirst(10).first, 510)
        XCTAssertEqual(tail?.last, 999)
    }

    func testPauseAccountsForExhaustedClipsAndNearEnd() {
        var queue = PlaybackQueue()
        for id in ["a", "b", "c"] { queue.enqueue(clip(id), playing: true, now: 0) }
        XCTAssertEqual(queue.pause(at: 2.23), ["a", "b"])
        XCTAssertEqual(queue.resume(at: 8), [clip("c")])
    }

    func testUnstartedShortClipSurvivesPause() {
        var queue = PlaybackQueue()
        queue.enqueue(clip("a"), playing: true, now: 1)
        queue.enqueue(clip("b", count: 10), playing: true, now: 1)
        XCTAssertEqual(queue.pause(at: 2.25), ["a"])
        XCTAssertEqual(queue.resume(at: 10), [clip("b", count: 10)])
    }

    func testWaitingForWorkerAndExplicitStop() {
        var queue = PlaybackQueue()
        queue.enqueue(clip("a"), playing: false, now: 1)
        queue.enqueue(clip("b"), playing: false, now: 2)
        XCTAssertEqual(queue.pause(at: 20), [])
        XCTAssertEqual(queue.resume(at: 30), [clip("a"), clip("b")])
        XCTAssertEqual(queue.clear(), ["a", "b"])
        XCTAssertTrue(queue.isEmpty)
        XCTAssertEqual(queue.resume(at: 50), [])
        XCTAssertFalse(queue.markCompleted(id: "a", now: 60))
    }

    func testOnlyHeadCompletionAdvancesTheClock() {
        var queue = PlaybackQueue()
        for id in ["a", "b", "c"] { queue.enqueue(clip(id), playing: true, now: 1) }
        XCTAssertTrue(queue.markCompleted(id: "c", now: 1.5))
        XCTAssertTrue(queue.markCompleted(id: "a", now: 2))
        XCTAssertFalse(queue.markCompleted(id: "a", now: 2.25))
        XCTAssertEqual(queue.pause(at: 2.75), [])
        XCTAssertEqual(queue.resume(at: 10).first?.samples.count, 500)
    }
}

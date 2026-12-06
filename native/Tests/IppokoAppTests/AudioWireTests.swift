import Darwin
@testable import IppokoAudioCore
import XCTest

final class AudioWireTests: XCTestCase {
    private func connectedPair() -> (AudioWireConnection, AudioWireConnection) {
        var fds: [Int32] = [-1, -1]
        XCTAssertEqual(socketpair(AF_UNIX, SOCK_STREAM, 0, &fds), 0)
        return (AudioWireConnection(fd: fds[0]), AudioWireConnection(fd: fds[1]))
    }

    func testEveryMessageSurvivesTheSocket() {
        let messages: [AudioWireMessage] = [
            .audioFrame((0..<1280).map { Float($0) / 1280 }),
            .audioLevel(0.375),
            .event(.ready),
            .event(.playbackDone(id: "täg-1")),
            .event(.status(AudioStatus(aecActive: true, micName: "Mic \"quoted\"\n", outputName: "Razer", outputIsHeadphones: true))),
            .event(.status(AudioStatus(aecActive: false, micName: "Mic", outputName: "", outputIsHeadphones: nil))),
            .event(.inputDead),
            .event(.playbackPaused(at: 1500.25)),
            .event(.playbackResumed(at: 1503.75)),
            .event(.relaunch(reason: "route", disableAEC: false, pausedAt: 1500.25)),
            .event(.relaunch(reason: "wedged", disableAEC: true)),
            .event(.defaultInputRestored),
            .event(.pong),
            .playPCM(id: "odd", sampleRate: 22050.5, samples: [0, -1, 0.5]),
            .playPCM(id: "", sampleRate: 24000, samples: []),
            .command(.stopPlayback),
            .command(.restart(reason: "mic", delay: 0.1, micUID: "", restoreOriginalDefault: true)),
            .command(.restartIfStalled(reason: "unlocked")),
            .command(.levelReport(seconds: 6)),
            .command(.ping),
            .command(.stop),
        ]
        let (a, b) = connectedPair()
        messages.forEach { XCTAssertTrue(a.send($0)) }
        a.shutDown()
        for message in messages { XCTAssertEqual(b.receive(), message) }
        XCTAssertNil(b.receive())
    }

    func testConcurrentSendersDoNotInterleaveFrames() {
        let (a, b) = connectedPair()
        let senders = DispatchGroup()
        for sender in 0..<4 {
            DispatchQueue.global().async(group: senders) {
                for _ in 0..<50 { a.send(.playPCM(id: "", sampleRate: 24000, samples: [Float](repeating: Float(sender), count: 20_000))) }
            }
        }
        senders.notify(queue: .global()) { a.shutDown() }
        var received = 0
        while let message = b.receive() {
            guard case .playPCM(_, _, let samples) = message, samples.count == 20_000, Set(samples).count == 1 else { return XCTFail("corrupt frame") }
            received += 1
        }
        XCTAssertEqual(received, 200)
    }

    func testReceiveSkipsMessagesItDoesNotUnderstand() {
        var fds: [Int32] = [-1, -1]
        XCTAssertEqual(socketpair(AF_UNIX, SOCK_STREAM, 0, &fds), 0)
        let reader = AudioWireConnection(fd: fds[1])
        let unknownTag: [UInt8] = [99, 2, 0, 0, 0, 1, 2], badJSON: [UInt8] = [3, 1, 0, 0, 0, 0x7B], truncatedPCM: [UInt8] = [4, 1, 0, 0, 0, 9]
        let bytes = unknownTag + badJSON + truncatedPCM + [UInt8](AudioWireMessage.audioLevel(1).encoded())
        XCTAssertEqual(write(fds[0], bytes, bytes.count), bytes.count)
        close(fds[0])
        XCTAssertEqual(reader.receive(), .audioLevel(1))
        XCTAssertNil(reader.receive())
    }

    private func decodes(_ message: AudioWireMessage, addingBytes extra: Int = 0) -> Bool {
        // Data(...) because older Foundation traps when a shared empty slice gets zero bytes appended.
        let encoded = message.encoded(), payload = Data(encoded.dropFirst(5))
        return AudioWireMessage(tag: encoded[0], payload: Data(extra < 0 ? payload.dropLast(-extra) : payload + Data(count: extra))) != nil
    }

    func testCaptureFrameMustHoldExactly1280Samples() {
        for (count, accepted) in [(0, false), (1279, false), (1280, true), (1281, false)] {
            XCTAssertEqual(decodes(.audioFrame([Float](repeating: 0, count: count))), accepted, "\(count) samples")
        }
        XCTAssertFalse(decodes(.audioFrame([Float](repeating: 0, count: 1280)), addingBytes: 1))
    }

    func testAudioLevelMustBeExactlyFourBytes() {
        for (extra, accepted) in [(-1, false), (0, true), (1, false), (4, false)] {
            XCTAssertEqual(decodes(.audioLevel(0.5), addingBytes: extra), accepted, "\(extra) extra bytes")
        }
    }

    func testPlayPCMRejectsPartialSamplesAndTruncatedHeaders() {
        let message = AudioWireMessage.playPCM(id: "id", sampleRate: 24000, samples: [0.5, -0.5])
        for (extra, accepted) in [(0, true), (1, false), (3, false), (4, true), (-1, false), (-4, true), (-9, false)] {
            XCTAssertEqual(decodes(message, addingBytes: extra), accepted, "\(extra) extra bytes")
        }
        XCTAssertNil(AudioWireMessage(tag: 4, payload: Data([0xFF, 0xFF, 0xFF, 0xFF]) + Data(count: 12)))
    }

    func testPlayPCMRejectsInvalidSampleRates() {
        for rate in [0, -1, .nan, .infinity] { XCTAssertFalse(decodes(.playPCM(id: "id", sampleRate: rate, samples: [0])), "\(rate)") }
        XCTAssertTrue(decodes(.playPCM(id: "id", sampleRate: 24000, samples: [0])))
    }

    func testSendFailsWithoutSignalAfterPeerIsGone() {
        var pair: (AudioWireConnection, AudioWireConnection)? = connectedPair()
        let sender = pair!.0
        pair = nil
        XCTAssertFalse(sender.send(.command(.stop)))
    }

    func testListenerIdentifiesConnectingProcessAndReplacesStaleSocket() throws {
        let path = "/tmp/ippoko-test-\(getpid()).sock"
        defer { unlink(path) }
        close(try XCTUnwrap(AudioWorkerSocket.listen(path: path)))
        XCTAssertNil(AudioWorkerSocket.connect(path: path))
        let listener = try XCTUnwrap(AudioWorkerSocket.listen(path: path))
        defer { close(listener) }
        let client = try XCTUnwrap(AudioWorkerSocket.connect(path: path))
        let server = AudioWireConnection(fd: accept(listener, nil, nil))
        XCTAssertEqual(server.peerPID, getpid())
        client.send(.event(.ready))
        XCTAssertEqual(server.receive(), .event(.ready))
        let attrs = try FileManager.default.attributesOfItem(atPath: path)
        XCTAssertEqual((attrs[.posixPermissions] as? Int).map { $0 & 0o777 }, 0o600)
    }

    func testRuntimeDirEnforcesUserOnlyPermissionsAndFallsBackWhenHomeIsLong() throws {
        let base = URL(fileURLWithPath: "/tmp/jrt-\(getpid())")
        defer { try? FileManager.default.removeItem(at: base) }
        let shortHome = base.appendingPathComponent("h").path
        let dir = IppokoRuntimeDir.directory(home: shortHome, tempDir: base.path)
        XCTAssertTrue(dir.hasSuffix("/Library/Caches/Ippoko/run"))
        let attrs = try FileManager.default.attributesOfItem(atPath: dir)
        XCTAssertEqual((attrs[.posixPermissions] as? Int).map { $0 & 0o777 }, 0o700)

        let longHome = "/" + String(repeating: "a", count: 80)
        let fallback = IppokoRuntimeDir.directory(home: longHome, tempDir: base.path)
        XCTAssertTrue(fallback.hasPrefix(base.path))
    }
}

final class DropOldestQueueTests: XCTestCase {
    /// Pushes 0...`last` while the consumer is stuck on 0 and returns what it got in the end.
    private func delivered(capacity: Int, last: Int) -> [Int] {
        let blocked = DispatchSemaphore(value: 0), release = DispatchSemaphore(value: 0), finished = expectation(description: "delivered \(last)")
        var received: [Int] = []
        let queue = DropOldestQueue<Int>(label: "test", capacity: capacity) {
            received.append($0)
            if $0 == 0 {
                blocked.signal()
                release.wait()
            }
            if $0 == last { finished.fulfill() }
        }
        queue.push(0)
        blocked.wait()
        (1...last).forEach(queue.push)
        release.signal()
        wait(for: [finished], timeout: 5)
        return received
    }

    func testStuckConsumerNeverBlocksPushAndLosesOnlyTheOldest() {
        XCTAssertEqual(delivered(capacity: 25, last: 25), Array(0...25))
        XCTAssertEqual(delivered(capacity: 25, last: 30), [0] + Array(6...30))
        XCTAssertEqual(delivered(capacity: 1, last: 10), [0, 10])
    }

    func testDeliversAgainAfterRunningDry() {
        let delivered = DispatchSemaphore(value: 0)
        let queue = DropOldestQueue<Int>(label: "test", capacity: 25) { _ in delivered.signal() }
        for _ in 0..<200 {
            queue.push(0)
            XCTAssertEqual(delivered.wait(timeout: .now() + 5), .success)
        }
    }
}

final class RespawnThrottleTests: XCTestCase {
    func testOnlyTheFourthRespawnWithinTenSecondsWaits() {
        var throttle = RespawnThrottle()
        XCTAssertEqual([0, 1, 2, 3].map { throttle.delay(now: $0) }, [0, 0, 0, 2])
        XCTAssertEqual(throttle.delay(now: 30), 0)
    }

    func testKeepsTheLongerOfTheCallersDelayAndTheBackoff() {
        var throttle = RespawnThrottle()
        XCTAssertEqual([0, 0.5, 1].map { throttle.delay(now: $0, minimum: 0.5) }, [0.5, 0.5, 0.5])
        XCTAssertEqual(throttle.delay(now: 1.5, minimum: 0.5), 2)
    }
}

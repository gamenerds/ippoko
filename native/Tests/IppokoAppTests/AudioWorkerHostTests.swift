import Darwin
@testable import IppokoApp
import IppokoAudioCore
import XCTest

final class AudioWorkerHostTests: XCTestCase {
    /// netcat gives each socket a real child PID. The test reads and writes that worker's end of the protocol.
    private func worker(path: String) throws -> (Process, AudioWireConnection) {
        var fds: [Int32] = [-1, -1]
        guard socketpair(AF_UNIX, SOCK_STREAM, 0, &fds) == 0 else { throw POSIXError(.EIO) }
        var timeout = timeval(tv_sec: 5, tv_usec: 0)
        setsockopt(fds[0], SOL_SOCKET, SO_RCVTIMEO, &timeout, socklen_t(MemoryLayout.size(ofValue: timeout)))
        let process = Process(), io = FileHandle(fileDescriptor: fds[1], closeOnDealloc: true)
        process.executableURL = URL(fileURLWithPath: "/usr/bin/nc")
        process.arguments = ["-U", path]
        process.standardInput = io
        process.standardOutput = io
        return (process, AudioWireConnection(fd: fds[0]))
    }

    func testReplacementReplaysRemainingPCMAndOnlyExplicitStopCompletesIt() throws {
        let path = "/tmp/ippoko-\(UUID().uuidString).sock"
        let (first, old) = try worker(path: path), (second, new) = try worker(path: path)
        defer {
            old.shutDown()
            new.shutDown()
        }
        var launches = 0
        let host = AudioWorkerHost(sockPath: path) { _ in
            launches += 1
            return launches == 1 ? first : second
        }
        defer { host.stopSync() }
        let done = expectation(description: "active and queued audio cancelled")
        done.expectedFulfillmentCount = 2
        let lock = NSLock()
        var completed: [String] = []
        host.onPlaybackDone = { id in
            lock.withLock { completed.append(id) }
            done.fulfill()
        }
        let samples = Array(repeating: Float(1), count: 4000)
        host.playPCM(id: "active", sampleRate: 1000, samples: samples)
        host.start(aecEnabled: true, preferredMicUID: "")
        let earliestStart = ProcessInfo.processInfo.systemUptime
        old.send(.event(.ready))
        XCTAssertEqual(old.receive(), .playPCM(id: "active", sampleRate: 1000, samples: samples))
        let latestStart = ProcessInfo.processInfo.systemUptime
        Thread.sleep(forTimeInterval: 0.4)
        let interrupted = ProcessInfo.processInfo.systemUptime
        Thread.sleep(forTimeInterval: 0.4) // the route-change debounce
        old.send(.event(.relaunch(reason: "output changed", disableAEC: false, pausedAt: interrupted)))
        XCTAssertEqual(old.receive(), .command(.stop))
        host.playPCM(id: "queued", sampleRate: 1000, samples: [0.25, 0.5])
        new.send(.event(.ready))
        guard case .playPCM("active", 1000, let remaining) = new.receive() else { return XCTFail("missing active clip") }
        let skipped = samples.count - remaining.count
        XCTAssertGreaterThanOrEqual(skipped, Int((interrupted - latestStart - 0.25) * 1000))
        XCTAssertLessThanOrEqual(skipped, Int((interrupted - earliestStart - 0.25) * 1000))
        XCTAssertEqual(remaining.first, 0)
        XCTAssertEqual(new.receive(), .playPCM(id: "queued", sampleRate: 1000, samples: [0.25, 0.5]))
        XCTAssertEqual(lock.withLock { completed }, [])

        host.stopPlayback()
        XCTAssertEqual(new.receive(), .command(.stopPlayback))
        wait(for: [done], timeout: 2)
        XCTAssertEqual(lock.withLock { completed }, ["active", "queued"])
    }

    func testInPlacePauseAndResumeRestartsClockWithoutResending() throws {
        let path = "/tmp/ippoko-\(UUID().uuidString).sock"
        let (first, old) = try worker(path: path), (second, new) = try worker(path: path)
        defer {
            old.shutDown()
            new.shutDown()
        }
        var launches = 0
        let host = AudioWorkerHost(sockPath: path) { _ in
            launches += 1
            return launches == 1 ? first : second
        }
        defer { host.stopSync() }
        let samples = Array(repeating: Float(1), count: 4000)
        let started = expectation(description: "initial clip started")
        host.onPlaybackResumed = { _ in started.fulfill() }
        host.playPCM(id: "clip", sampleRate: 1000, samples: samples)
        host.start(aecEnabled: true, preferredMicUID: "")
        old.send(.event(.ready))
        XCTAssertEqual(old.receive(), .playPCM(id: "clip", sampleRate: 1000, samples: samples))
        wait(for: [started], timeout: 2)

        let paused = expectation(description: "pause reported")
        let resumed = expectation(description: "resume reported")
        host.onPlaybackPaused = { _ in paused.fulfill() }
        host.onPlaybackResumed = { _ in resumed.fulfill() }

        Thread.sleep(forTimeInterval: 0.4)
        let pausedAt = ProcessInfo.processInfo.systemUptime
        old.send(.event(.playbackPaused(at: pausedAt)))
        wait(for: [paused], timeout: 2)

        Thread.sleep(forTimeInterval: 0.3)
        let resumedAt = ProcessInfo.processInfo.systemUptime
        old.send(.event(.playbackResumed(at: resumedAt)))
        wait(for: [resumed], timeout: 2)

        host.onPlaybackPaused = nil
        host.onPlaybackResumed = nil
        // Probe the worker socket: no duplicate playPCM should have been sent before stop.
        old.send(.event(.relaunch(reason: "later switch", disableAEC: false, pausedAt: resumedAt + 0.05)))
        XCTAssertEqual(old.receive(), .command(.stop))
        new.send(.event(.ready))
        guard case .playPCM("clip", 1000, let remaining) = new.receive() else { return XCTFail("missing clip on replacement") }
        // Only the ~0.15s before pause (0.4s - 0.25s rewind) should be trimmed; the 0.3s pause must not advance playback.
        XCTAssertGreaterThan(remaining.count, 3500)
        XCTAssertLessThan(remaining.count, 4000)
    }

    func testReadyWhileWorkerPausedSendsOnceAndWaitsForResumeToStartClock() throws {
        let path = "/tmp/ippoko-\(UUID().uuidString).sock"
        let (first, old) = try worker(path: path), (second, new) = try worker(path: path)
        defer {
            old.shutDown()
            new.shutDown()
        }
        var launches = 0
        let host = AudioWorkerHost(sockPath: path) { _ in
            launches += 1
            return launches == 1 ? first : second
        }
        defer { host.stopSync() }
        let resumed = expectation(description: "resumed once engine starts")
        host.onPlaybackResumed = { _ in resumed.fulfill() }

        let samples = Array(repeating: Float(1), count: 2000)
        host.playPCM(id: "pending", sampleRate: 1000, samples: samples)
        host.start(aecEnabled: true, preferredMicUID: "")
        old.send(.event(.playbackPaused(at: ProcessInfo.processInfo.systemUptime)))
        old.send(.event(.ready))
        XCTAssertEqual(old.receive(), .playPCM(id: "pending", sampleRate: 1000, samples: samples))

        Thread.sleep(forTimeInterval: 0.4)
        let startedAt = ProcessInfo.processInfo.systemUptime
        old.send(.event(.playbackResumed(at: startedAt)))
        wait(for: [resumed], timeout: 2)

        host.onPlaybackResumed = nil
        // Immediate relaunch right after resume must not trim the 0.4s spent paused before resume.
        old.send(.event(.relaunch(reason: "switch", disableAEC: false, pausedAt: startedAt + 0.05)))
        XCTAssertEqual(old.receive(), .command(.stop))
        new.send(.event(.ready))
        XCTAssertEqual(new.receive(), .playPCM(id: "pending", sampleRate: 1000, samples: samples))
    }

    func testPausedPlaybackExpiresWhenEngineNeverRecovers() throws {
        let path = "/tmp/ippoko-\(UUID().uuidString).sock"
        let (first, conn) = try worker(path: path)
        defer { conn.shutDown() }
        let host = AudioWorkerHost(sockPath: path, pauseTimeout: 0.15) { _ in first }
        defer { host.stopSync() }

        let expired = expectation(description: "stale paused clip completed")
        var completed: [String] = []
        host.onPlaybackDone = { id in
            completed.append(id)
            expired.fulfill()
        }

        host.playPCM(id: "stale", sampleRate: 1000, samples: Array(repeating: Float(1), count: 1000))
        host.start(aecEnabled: true, preferredMicUID: "")
        wait(for: [expired], timeout: 2)
        XCTAssertEqual(completed, ["stale"])
        XCTAssertEqual(conn.receive(), .command(.stopPlayback))

        let readyHandled = expectation(description: "ready processed on controlQueue")
        host.onStatusChange = { _ in readyHandled.fulfill() }
        conn.send(.event(.ready))
        conn.send(.event(.status(AudioStatus())))
        wait(for: [readyHandled], timeout: 2)

        host.stopPlayback()
        XCTAssertEqual(conn.receive(), .command(.stopPlayback))
    }
}

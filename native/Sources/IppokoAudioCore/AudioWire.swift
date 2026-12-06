import Darwin
import Foundation

public struct AudioStatus: Equatable {
    public var aecActive: Bool
    public var micName: String, outputName: String
    public var outputIsHeadphones: Bool?

    public init(aecActive: Bool = false, micName: String = "MacBook Pro Microphone", outputName: String = "", outputIsHeadphones: Bool? = nil) {
        self.aecActive = aecActive
        self.micName = micName
        self.outputName = outputName
        self.outputIsHeadphones = outputIsHeadphones
    }
}

public enum AudioWorkerEvent: Equatable {
    /// The first engine start returned, successfully or not. A start that fails (no mic, locked screen) reports no status.
    case ready
    case playbackDone(id: String)
    case status(AudioStatus)
    case inputDead
    case playbackPaused(at: TimeInterval)
    case playbackResumed(at: TimeInterval)
    case relaunch(reason: String, disableAEC: Bool, pausedAt: TimeInterval? = nil)
    /// The engine carried out a requested `restoreOriginalDefault`.
    case defaultInputRestored
    case pong

    fileprivate var json: [String: Any] {
        switch self {
        case .ready: return ["type": "ready"]
        case .playbackDone(let id): return ["type": "playback_done", "id": id]
        case .status(let s):
            var json: [String: Any] = ["type": "status", "aec": s.aecActive, "mic": s.micName, "output": s.outputName]
            json["output_is_headphones"] = s.outputIsHeadphones
            return json
        case .inputDead: return ["type": "input_dead"]
        case .playbackPaused(let at): return ["type": "playback_paused", "at": at]
        case .playbackResumed(let at): return ["type": "playback_resumed", "at": at]
        case .relaunch(let reason, let disableAEC, let pausedAt):
            var json: [String: Any] = ["type": "relaunch", "reason": reason, "disable_aec": disableAEC]
            json["paused_at"] = pausedAt
            return json
        case .defaultInputRestored: return ["type": "default_input_restored"]
        case .pong: return ["type": "pong"]
        }
    }

    fileprivate init?(json: [String: Any]) {
        switch json["type"] as? String {
        case "ready": self = .ready
        case "playback_done":
            guard let id = json["id"] as? String else { return nil }
            self = .playbackDone(id: id)
        case "status":
            guard let aec = json["aec"] as? Bool, let mic = json["mic"] as? String, let output = json["output"] as? String else { return nil }
            self = .status(AudioStatus(aecActive: aec, micName: mic, outputName: output, outputIsHeadphones: json["output_is_headphones"] as? Bool))
        case "input_dead": self = .inputDead
        case "playback_paused":
            guard let at = json["at"] as? Double else { return nil }
            self = .playbackPaused(at: at)
        case "playback_resumed":
            guard let at = json["at"] as? Double else { return nil }
            self = .playbackResumed(at: at)
        case "relaunch":
            guard let reason = json["reason"] as? String, let disableAEC = json["disable_aec"] as? Bool else { return nil }
            self = .relaunch(reason: reason, disableAEC: disableAEC, pausedAt: json["paused_at"] as? Double)
        case "default_input_restored": self = .defaultInputRestored
        case "pong": self = .pong
        default: return nil
        }
    }
}

public enum AudioWorkerCommand: Equatable {
    case stopPlayback
    case restart(reason: String, delay: TimeInterval, micUID: String, restoreOriginalDefault: Bool)
    case restartIfStalled(reason: String)
    case levelReport(seconds: Double)
    case ping
    case stop

    fileprivate var json: [String: Any] {
        switch self {
        case .stopPlayback: return ["type": "stop_playback"]
        case .restart(let reason, let delay, let mic, let restore):
            return ["type": "restart", "reason": reason, "delay": delay, "mic": mic, "restore_original": restore]
        case .restartIfStalled(let reason): return ["type": "restart_if_stalled", "reason": reason]
        case .levelReport(let seconds): return ["type": "level_report", "seconds": seconds]
        case .ping: return ["type": "ping"]
        case .stop: return ["type": "stop"]
        }
    }

    fileprivate init?(json: [String: Any]) {
        switch json["type"] as? String {
        case "stop_playback": self = .stopPlayback
        case "restart":
            guard let reason = json["reason"] as? String, let delay = json["delay"] as? Double, let mic = json["mic"] as? String,
                  let restore = json["restore_original"] as? Bool else { return nil }
            self = .restart(reason: reason, delay: delay, micUID: mic, restoreOriginalDefault: restore)
        case "restart_if_stalled":
            guard let reason = json["reason"] as? String else { return nil }
            self = .restartIfStalled(reason: reason)
        case "level_report":
            guard let seconds = json["seconds"] as? Double else { return nil }
            self = .levelReport(seconds: seconds)
        case "ping": self = .ping
        case "stop": self = .stop
        default: return nil
        }
    }
}

/// One frame on the audio worker socket: tag (UInt8), payload length (UInt32 LE), payload.
public enum AudioWireMessage: Equatable {
    case audioFrame([Float])
    case audioLevel(Float)
    case event(AudioWorkerEvent)
    case playPCM(id: String, sampleRate: Double, samples: [Float])
    case command(AudioWorkerCommand)

    /// 80 ms at 16 kHz, the only length a capture frame may have.
    public static let captureFrameSamples = 1280
    static let headerSize = 5

    func encoded() -> Data {
        let tag: UInt8, payload: Data
        switch self {
        case .audioFrame(let samples): (tag, payload) = (1, samples.withUnsafeBytes { Data($0) })
        case .audioLevel(let level): (tag, payload) = (2, Self.littleEndian(level.bitPattern))
        case .event(let event): (tag, payload) = (3, Self.data(event.json))
        case .playPCM(let id, let sampleRate, let samples):
            let idBytes = Data(id.utf8)
            tag = 4
            payload = Self.littleEndian(UInt32(idBytes.count)) + idBytes + Self.littleEndian(sampleRate.bitPattern)
                + samples.withUnsafeBytes { Data($0) }
        case .command(let command): (tag, payload) = (5, Self.data(command.json))
        }
        return Data([tag]) + Self.littleEndian(UInt32(payload.count)) + payload
    }

    init?(tag: UInt8, payload: Data) {
        switch tag {
        case 1:
            guard payload.count == Self.captureFrameSamples * MemoryLayout<Float>.size else { return nil }
            self = .audioFrame(Self.floats(payload))
        case 2:
            guard payload.count == MemoryLayout<UInt32>.size, let bits = Self.integer(payload, at: 0, as: UInt32.self) else { return nil }
            self = .audioLevel(Float(bitPattern: bits))
        case 3:
            guard let event = Self.json(payload).flatMap(AudioWorkerEvent.init) else { return nil }
            self = .event(event)
        case 4:
            guard let idLength = Self.integer(payload, at: 0, as: UInt32.self).map(Int.init),
                  idLength <= payload.count - 4,
                  let sampleRate = Self.integer(payload, at: 4 + idLength, as: UInt64.self).map(Double.init(bitPattern:)),
                  sampleRate.isFinite, sampleRate > 0,
                  (payload.count - 4 - idLength - 8) % MemoryLayout<Float>.size == 0 else { return nil }
            let body = payload.dropFirst(4)
            self = .playPCM(id: String(decoding: body.prefix(idLength), as: UTF8.self), sampleRate: sampleRate,
                            samples: Self.floats(body.dropFirst(idLength + 8)))
        case 5:
            guard let command = Self.json(payload).flatMap(AudioWorkerCommand.init) else { return nil }
            self = .command(command)
        default: return nil
        }
    }

    private static func littleEndian<T: FixedWidthInteger>(_ value: T) -> Data { withUnsafeBytes(of: value.littleEndian) { Data($0) } }

    static func integer<T: FixedWidthInteger>(_ data: Data, at offset: Int, as: T.Type) -> T? {
        guard data.count >= offset + MemoryLayout<T>.size else { return nil }
        return data.withUnsafeBytes { T(littleEndian: $0.loadUnaligned(fromByteOffset: offset, as: T.self)) }
    }

    private static func floats(_ data: Data) -> [Float] {
        var samples = [Float](repeating: 0, count: data.count / MemoryLayout<Float>.size)
        _ = samples.withUnsafeMutableBytes { data.copyBytes(to: $0) }
        return samples
    }

    private static func data(_ json: [String: Any]) -> Data { (try? JSONSerialization.data(withJSONObject: json)) ?? Data() }
    private static func json(_ data: Data) -> [String: Any]? { (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] }
}

/// Owns a connected stream socket. `shutDown()` unblocks both ends; the descriptor closes only once no thread uses it,
/// so a blocked `receive` can never end up reading a reused descriptor.
public final class AudioWireConnection {
    private static let maxPayload = 256 << 20
    private let fd: Int32
    private let writeLock = NSLock()

    public init(fd: Int32) {
        self.fd = fd
        _ = fcntl(fd, F_SETFD, FD_CLOEXEC)
        _ = fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) & ~O_NONBLOCK)  // inherited from the listener
        var one: Int32 = 1, buffer: Int32 = 256 << 10  // ~4 s of mic audio, so a busy reader doesn't block the audio tap
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, socklen_t(MemoryLayout<Int32>.size))
        setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buffer, socklen_t(MemoryLayout<Int32>.size))
    }

    deinit { Darwin.close(fd) }

    public var peerPID: pid_t {
        var pid: pid_t = 0, size = socklen_t(MemoryLayout<pid_t>.size)
        return getsockopt(fd, SOL_LOCAL, LOCAL_PEERPID, &pid, &size) == 0 ? pid : 0
    }

    public func shutDown() { Darwin.shutdown(fd, SHUT_RDWR) }

    @discardableResult
    public func send(_ message: AudioWireMessage) -> Bool {
        let data = message.encoded()
        return writeLock.withLock {
            data.withUnsafeBytes { bytes in
                var sent = 0
                while sent < bytes.count {
                    let n = Darwin.send(fd, bytes.baseAddress! + sent, bytes.count - sent, 0)
                    if n < 0 && errno == EINTR { continue }
                    if n <= 0 { return false }
                    sent += n
                }
                return true
            }
        }
    }

    /// Blocks for the next message, skipping any it doesn't understand. nil once the connection is over.
    public func receive() -> AudioWireMessage? {
        while let header = read(AudioWireMessage.headerSize),
              let length = AudioWireMessage.integer(header, at: 1, as: UInt32.self), length <= Self.maxPayload,
              let payload = read(Int(length)) {
            if let message = AudioWireMessage(tag: header[0], payload: payload) { return message }
        }
        return nil
    }

    private func read(_ count: Int) -> Data? {
        var data = Data(count: count)
        let complete = data.withUnsafeMutableBytes { bytes in
            var received = 0
            while received < count {
                let n = recv(fd, bytes.baseAddress! + received, count - received, 0)
                if n < 0 && errno == EINTR { continue }
                if n <= 0 { return false }
                received += n
            }
            return true
        }
        return complete ? data : nil
    }
}

public enum IppokoRuntimeDir {
    /// Per-user `0700` directory for Unix sockets, locks, and relaunch handoff files.
    public static func directory(home: String = NSHomeDirectory(), tempDir: String = NSTemporaryDirectory()) -> String {
        let caches = (home as NSString).appendingPathComponent("Library/Caches/Ippoko/run")
        // sockaddr_un.sun_path is 104 bytes on macOS; leave room for the longest filename + NUL.
        let chosen = caches.utf8.count <= 76 ? caches : (tempDir as NSString).appendingPathComponent("ippoko-\(getuid())")
        let fm = FileManager.default
        if !fm.fileExists(atPath: chosen) {
            try? fm.createDirectory(atPath: chosen, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        }
        chmod(chosen, 0o700)
        return chosen
    }

    public static func file(_ name: String) -> String { (directory() as NSString).appendingPathComponent(name) }
}

public enum AudioWorkerSocket {
    /// A non-blocking listening descriptor, or nil with `errno` set.
    public static func listen(path: String) -> Int32? {
        unlink(path)
        return open(path) { fd, addr, size in
            _ = fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) | O_NONBLOCK)
            guard Darwin.bind(fd, addr, size) == 0 else { return false }
            chmod(path, 0o600)
            return Darwin.listen(fd, 4) == 0
        }
    }

    public static func connect(path: String) -> AudioWireConnection? {
        open(path) { Darwin.connect($0, $1, $2) == 0 }.map(AudioWireConnection.init)
    }

    private static func open(_ path: String, _ attach: (Int32, UnsafePointer<sockaddr>, socklen_t) -> Bool) -> Int32? {
        var addr = sockaddr_un()
        addr.sun_family = sa_family_t(AF_UNIX)
        let bytes = Array(path.utf8)
        guard bytes.count < MemoryLayout.size(ofValue: addr.sun_path) else {
            errno = ENAMETOOLONG
            return nil
        }
        withUnsafeMutableBytes(of: &addr.sun_path) { $0.copyBytes(from: bytes) }
        let fd = socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else { return nil }
        _ = fcntl(fd, F_SETFD, FD_CLOEXEC)
        let attached = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { attach(fd, $0, socklen_t(MemoryLayout<sockaddr_un>.size)) }
        }
        if attached { return fd }
        let failure = errno
        Darwin.close(fd)
        errno = failure
        return nil
    }
}

/// Hands values to a slow consumer on a queue of its own, so `push` never blocks. Past `capacity` the oldest is dropped.
public final class DropOldestQueue<Element> {
    private let capacity: Int
    private let queue: DispatchQueue
    private let deliver: (Element) -> Void
    private let lock = NSLock()
    private var buffer: [Element] = []
    private var isDraining = false

    public init(label: String, capacity: Int, deliver: @escaping (Element) -> Void) {
        self.capacity = capacity
        self.deliver = deliver
        queue = DispatchQueue(label: label, qos: .userInteractive)
    }

    public func push(_ element: Element) {
        let wasDraining = lock.withLock {
            if buffer.count == capacity { buffer.removeFirst() }
            buffer.append(element)
            defer { isDraining = true }
            return isDraining
        }
        if !wasDraining { queue.async { self.drain() } }
    }

    private func drain() {
        while let element = next() { deliver(element) }
    }

    private func next() -> Element? {
        lock.withLock {
            isDraining = !buffer.isEmpty
            return isDraining ? buffer.removeFirst() : nil
        }
    }
}

/// Respawns are immediate until more than `limit` fall within `window`, so a permanently broken worker can't spin.
public struct RespawnThrottle {
    static let window: TimeInterval = 10, limit = 3, backoff: TimeInterval = 2
    private var recent: [TimeInterval] = []

    public init() {}

    /// Records a respawn wanted `minimum` seconds from `now` and returns how long to wait for it.
    public mutating func delay(now: TimeInterval, minimum: TimeInterval = 0) -> TimeInterval {
        recent.removeAll { now - $0 >= Self.window }
        let delay = recent.count >= Self.limit ? max(minimum, Self.backoff) : minimum
        recent.append(now + delay)
        return delay
    }
}

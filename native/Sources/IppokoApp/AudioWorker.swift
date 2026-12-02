import Darwin
import Foundation
import IppokoAudioCore

/// The headless `--audio-worker` process: one `NativeAudioEngine` driven over a socket. It exits when the parent asks or goes away.
enum AudioWorkerMain {
    static func run(args: [String]) {
        func value(_ flag: String) -> String? {
            args.firstIndex(of: flag).flatMap { args.indices.contains($0 + 1) ? args[$0 + 1] : nil }
        }
        signal(SIGPIPE, SIG_IGN)
        guard let sock = value("--sock"), let connection = AudioWorkerSocket.connect(path: sock) else {
            NSLog("[IppokoAudio] Audio worker can't connect to %@ (errno %d)", value("--sock") ?? "(no --sock)", errno)
            exit(1)
        }
        let engine = NativeAudioEngine()
        // _exit: atexit handlers can hang behind a wedged Core Audio, and an orphan has no parent left to kill it.
        func quit() -> Never {
            engine.stopSync(timeout: 1.0)
            _exit(0)
        }
        signal(SIGTERM, SIG_IGN)
        let sigterm = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .main)
        sigterm.setEventHandler { quit() }
        sigterm.resume()

        // Off the capture and main threads, so a slow reader can't pile them up in front of events and pongs.
        let frames = DropOldestQueue<[Float]>(label: "com.ippoko.audio-worker.frames", capacity: 25) { connection.send(.audioFrame($0)) }
        let latestLevel = DropOldestQueue<Float>(label: "com.ippoko.audio-worker.level", capacity: 1) { connection.send(.audioLevel($0)) }
        engine.onAudioFrame = frames.push
        engine.onAudioLevel = latestLevel.push
        engine.onPlaybackDone = { connection.send(.event(.playbackDone(id: $0))) }
        engine.onStatusChange = { connection.send(.event(.status($0))) }
        engine.onInputDead = { connection.send(.event(.inputDead)) }
        engine.onRelaunchNeeded = { connection.send(.event(.relaunch(reason: $0, disableAEC: $1))) }
        engine.onDefaultInputRestored = { connection.send(.event(.defaultInputRestored)) }
        CoreAudioHelper.observeSystemAudioChanges { engine.handleSystemRouteChange(reason: $0) }

        NSLog("[IppokoAudio] Audio worker started (pid=%d)", getpid())
        // Before the read loop, so playback sent while we were starting queues behind the engine start.
        engine.start(aecEnabled: value("--aec") == "1", preferredMicUID: value("--mic") ?? "",
                     restoreOriginalDefault: args.contains("--restore-default")) { connection.send(.event(.ready)) }
        Thread.detachNewThread {
            while let message = connection.receive(), message != .command(.stop) { handle(message, engine, connection) }
            quit()
        }
        withExtendedLifetime(sigterm) { RunLoop.main.run() }
    }

    private static func handle(_ message: AudioWireMessage, _ engine: NativeAudioEngine, _ connection: AudioWireConnection) {
        switch message {
        case .playPCM(let id, let sampleRate, let samples): engine.playPCM(id: id, sampleRate: sampleRate, samples: samples)
        case .command(.stopPlayback): engine.stopPlayback()
        case .command(.restart(let reason, let delay, let micUID, let restore)):
            engine.scheduleRestart(reason: reason, delay: delay, preferredMicUID: micUID, restoreOriginalDefault: restore)
        case .command(.restartIfStalled(let reason)): engine.restartIfInputStalled(reason: reason)
        case .command(.levelReport(let seconds)): engine.startLevelReport(seconds: seconds)
        case .command(.ping): engine.ping { connection.send(.event(.pong)) }
        case .command(.stop), .audioFrame, .audioLevel, .event: break
        }
    }
}

/// Runs `NativeAudioEngine` in a child process. Core Audio needs a fresh PID when the output device or Voice Processing
/// changes; replacing the child gives it one without touching the menu bar app.
///
/// All mutable state belongs to `controlQueue` except what `lock` guards. Events carry the `Worker` they came from, and
/// those from a worker that is no longer current are dropped.
final class AudioWorkerHost {
    private final class Worker {
        let process = Process()
        let exited = DispatchGroup()
        var connection: AudioWireConnection?
        var isReady = false
        var awaitingPong = false
        private let retiredLock = NSLock()
        private var _isRetired = false
        private var outbox: [AudioWireMessage] = []
        private let sendQueue = DispatchQueue(label: "com.ippoko.audio-worker.send")

        /// Read off controlQueue, to drop capture that was still in flight when the worker was replaced.
        var isRetired: Bool {
            get { retiredLock.withLock { _isRetired } }
            set { retiredLock.withLock { _isRetired = newValue } }
        }

        /// Messages sent before the worker connects are delivered once it does.
        func send(_ message: AudioWireMessage) {
            guard let connection else { return outbox.append(message) }
            sendQueue.async { connection.send(message) }
        }

        func attach(_ connection: AudioWireConnection) {
            self.connection = connection
            outbox.forEach(send)
            outbox.removeAll()
        }

        /// Blocks until the process is gone, killing it once `timeout` is up.
        func stop(timeout: TimeInterval) {
            if let connection {
                send(.command(.stop))
                sendQueue.async { connection.shutDown() }
            } else if process.isRunning {
                process.terminate()
            }
            if exited.wait(timeout: .now() + timeout * 0.7) == .success { return }
            process.terminate()
            if exited.wait(timeout: .now() + timeout * 0.3) == .success { return }
            NSLog("[IppokoAudio] Audio worker pid=%d did not stop; killing it", process.processIdentifier)
            kill(process.processIdentifier, SIGKILL)
            _ = exited.wait(timeout: .now() + 1)
        }
    }

    private static let startupTimeout: TimeInterval = 10, pingInterval: TimeInterval = 10, pongTimeout: TimeInterval = 5

    var onAudioFrame: (([Float]) -> Void)?
    var onAudioLevel: ((Float) -> Void)?
    var onPlaybackDone: ((String) -> Void)?
    var onStatusChange: ((AudioStatus) -> Void)?
    var onInputDead: (() -> Void)?
    var onAECDisabledByFailure: (() -> Void)?

    private let sockPath = IppokoRuntimeDir.file("audio-worker.sock")
    private let controlQueue = DispatchQueue(label: "com.ippoko.audio-worker.control", qos: .userInitiated)
    private var aecEnabled = true
    private var preferredMicUID = ""
    /// A restore no worker has confirmed yet, so a replacement worker still carries it out.
    private var pendingRestoreOriginalDefault = false
    private var listener: DispatchSourceRead?
    private var worker: Worker?
    private var pendingSpawn: DispatchWorkItem?
    private var throttle = RespawnThrottle()
    private var pendingPlaybackIds: Set<String> = []
    private let playbackDoneQueue = DispatchQueue(label: "com.ippoko.audio-worker.playback-done", qos: .userInitiated)
    /// Python may read slowly; the worker's socket must be drained regardless.
    private let frameForwardQueue = DropOldestQueue<() -> Void>(label: "com.ippoko.audio-worker.forward", capacity: 25) { $0() }

    private let lock = NSLock()
    private var _status = AudioStatus()
    private var _stopped = false

    var status: AudioStatus { lock.withLock { _status } }
    private var isStopped: Bool { lock.withLock { _stopped } }

    func start(aecEnabled: Bool, preferredMicUID: String) {
        controlQueue.async { [self] in
            guard listener == nil, !isStopped, openListener() else { return }
            (self.aecEnabled, self.preferredMicUID) = (aecEnabled, preferredMicUID)
            spawn()
        }
    }

    func respawn(aecEnabled: Bool, preferredMicUID: String, reason: String) {
        controlQueue.async { [self] in
            (self.aecEnabled, self.preferredMicUID) = (aecEnabled, preferredMicUID)
            replaceWorker(reason: reason)
        }
    }

    func scheduleRestart(reason: String, delay: TimeInterval = 0.25, preferredMicUID: String, restoreOriginalDefault: Bool = false) {
        controlQueue.async { [self] in
            self.preferredMicUID = preferredMicUID
            if restoreOriginalDefault { pendingRestoreOriginalDefault = true }
            if !preferredMicUID.isEmpty { pendingRestoreOriginalDefault = false }
            worker?.send(.command(.restart(reason: reason, delay: delay, micUID: preferredMicUID, restoreOriginalDefault: restoreOriginalDefault)))
        }
    }

    func restartIfInputStalled(reason: String) { controlQueue.async { self.worker?.send(.command(.restartIfStalled(reason: reason))) } }

    func startLevelReport(seconds: Double) { controlQueue.async { self.worker?.send(.command(.levelReport(seconds: seconds))) } }

    func playPCM(id: String, sampleRate: Double, samples: [Float]) {
        controlQueue.async { [self] in
            // The worker's decoder drops an invalid rate, which would leave the id pending forever.
            guard let worker, sampleRate.isFinite, sampleRate > 0 else { return playbackDone(id) }
            pendingPlaybackIds.insert(id)
            worker.send(.playPCM(id: id, sampleRate: sampleRate, samples: samples))
        }
    }

    func stopPlayback() {
        controlQueue.async { [self] in
            worker?.send(.command(.stopPlayback))
            finishPendingPlayback()
        }
    }

    /// Bounded, because quitting must not wait for a stuck Core Audio. A worker left behind exits when our socket closes.
    func stopSync(timeout: TimeInterval = 1.5) {
        lock.withLock { _stopped = true }
        let stopped = DispatchSemaphore(value: 0)
        controlQueue.async { [self] in
            pendingSpawn?.cancel()
            retireWorker(timeout: timeout)
            if let listener {
                listener.cancel()
                unlink(sockPath)
            }
            listener = nil
            stopped.signal()
        }
        if stopped.wait(timeout: .now() + timeout + 2) == .timedOut { NSLog("[IppokoAudio] Audio worker did not stop in time; exiting without it") }
    }

    // MARK: controlQueue only

    private func openListener() -> Bool {
        guard let fd = AudioWorkerSocket.listen(path: sockPath) else {
            NSLog("[IppokoAudio] Can't listen on %@ (errno %d); audio is off", sockPath, errno)
            return false
        }
        let source = DispatchSource.makeReadSource(fileDescriptor: fd, queue: controlQueue)
        source.setEventHandler { [weak self] in
            let client = accept(fd, nil, nil)
            if client >= 0 { self?.accepted(AudioWireConnection(fd: client)) }
        }
        source.setCancelHandler { close(fd) }
        source.resume()
        listener = source
        return true
    }

    private func replaceWorker(reason: String, minimumDelay: TimeInterval = 0) {
        guard listener != nil, !isStopped else { return }
        NSLog("[IppokoAudio] Replacing audio worker (%@)", reason)
        pendingSpawn?.cancel()
        retireWorker(timeout: 1.0)
        let delay = throttle.delay(now: ProcessInfo.processInfo.systemUptime, minimum: minimumDelay)
        guard delay > 0 else { return spawn() }
        let work = DispatchWorkItem { [weak self] in self?.spawn() }
        pendingSpawn = work
        controlQueue.asyncAfter(deadline: .now() + delay, execute: work)
    }

    private func retireWorker(timeout: TimeInterval) {
        let retired = worker
        retired?.isRetired = true
        worker = nil
        finishPendingPlayback()
        retired?.stop(timeout: timeout)
    }

    private func finishPendingPlayback() {
        let ids = pendingPlaybackIds
        pendingPlaybackIds.removeAll()
        ids.forEach(playbackDone)
    }

    /// Reporting writes to Python's control socket, which can block.
    private func playbackDone(_ id: String) { playbackDoneQueue.async { self.onPlaybackDone?(id) } }

    private func spawn() {
        guard !isStopped else { return }
        let worker = Worker(), process = worker.process, exited = worker.exited
        process.executableURL = Bundle.main.executableURL
        process.arguments = ["--audio-worker", "--sock", sockPath, "--aec", aecEnabled ? "1" : "0", "--mic", preferredMicUID]
            + (pendingRestoreOriginalDefault ? ["--restore-default"] : [])
        exited.enter()
        process.terminationHandler = { [weak self, weak worker] process in
            NSLog("[IppokoAudio] Audio worker pid=%d exited (%@ %d)", process.processIdentifier,
                  process.terminationReason == .uncaughtSignal ? "signal" : "status", process.terminationStatus)
            exited.leave()
            self?.controlQueue.async { self?.lost(worker, "it exited") }
        }
        self.worker = worker
        do {
            try process.run()
        } catch {
            exited.leave()
            self.worker = nil
            return replaceWorker(reason: "launch failed: \(error.localizedDescription)", minimumDelay: 0.5)
        }
        NSLog("[IppokoAudio] Launched audio worker (pid=%d, AEC=%@)", process.processIdentifier, aecEnabled ? "on" : "off")
        controlQueue.asyncAfter(deadline: .now() + Self.startupTimeout) { [weak self, weak worker] in
            guard let self, let worker, self.worker === worker, !worker.isReady else { return }
            self.replaceWorker(reason: "not ready \(Int(Self.startupTimeout))s after launch")
        }
    }

    /// A pong has to pass through the worker's audioQueue, so a missing one means it is stuck inside Core Audio.
    private func scheduleHealthCheck(of worker: Worker) {
        controlQueue.asyncAfter(deadline: .now() + Self.pingInterval) { [weak self, weak worker] in
            guard let self, let worker, self.worker === worker else { return }
            worker.awaitingPong = true
            worker.send(.command(.ping))
            self.scheduleHealthCheck(of: worker)
            self.controlQueue.asyncAfter(deadline: .now() + Self.pongTimeout) { [weak self, weak worker] in
                guard let self, let worker, self.worker === worker, worker.awaitingPong else { return }
                self.replaceWorker(reason: "audioQueue unresponsive to ping")
            }
        }
    }

    private func accepted(_ connection: AudioWireConnection) {
        guard let worker, worker.connection == nil, connection.peerPID == worker.process.processIdentifier else {
            NSLog("[IppokoAudio] Ignoring audio worker connection from pid=%d", connection.peerPID)
            return
        }
        worker.attach(connection)
        Thread.detachNewThread { [weak self] in
            while let message = connection.receive() { self?.received(message, from: worker) }
            self?.controlQueue.async { self?.lost(worker, "it closed its socket") }
        }
    }

    private func lost(_ worker: Worker?, _ why: String) {
        guard let worker, self.worker === worker else { return }
        replaceWorker(reason: "lost pid \(worker.process.processIdentifier): \(why)", minimumDelay: 0.5)
    }

    /// Reader thread.
    private func received(_ message: AudioWireMessage, from worker: Worker) {
        switch message {
        case .audioFrame(let samples):
            guard !worker.isRetired else { return }
            frameForwardQueue.push { if !worker.isRetired { self.onAudioFrame?(samples) } }
        case .audioLevel(let level): if !worker.isRetired { DispatchQueue.main.async { self.onAudioLevel?(level) } }
        case .event(let event):
            controlQueue.async { [self] in
                if self.worker === worker { handle(event, from: worker) }
            }
        case .playPCM, .command: break
        }
    }

    private func handle(_ event: AudioWorkerEvent, from worker: Worker) {
        switch event {
        case .ready:
            worker.isReady = true
            scheduleHealthCheck(of: worker)
        case .pong: worker.awaitingPong = false
        case .defaultInputRestored: pendingRestoreOriginalDefault = false
        case .playbackDone(let id): if pendingPlaybackIds.remove(id) != nil { playbackDone(id) }
        case .status(let status):
            lock.withLock { _status = status }
            DispatchQueue.main.async { self.onStatusChange?(status) }
        case .inputDead: DispatchQueue.main.async { self.onInputDead?() }
        case .relaunch(let reason, let disableAEC):
            if disableAEC {
                aecEnabled = false
                DispatchQueue.main.async { self.onAECDisabledByFailure?() }
            }
            replaceWorker(reason: reason)
        }
    }
}

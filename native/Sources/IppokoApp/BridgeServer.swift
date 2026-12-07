import Darwin
import Foundation
import IppokoAudioCore

final class BridgeServer {
    let audioSockPath = IppokoRuntimeDir.file("audio.sock")
    let ctrlSockPath = IppokoRuntimeDir.file("ctrl.sock")
    var onControlMessage: ((Data) -> Void)?
    var onBackendConnected: ((Bool) -> Void)?
    /// On the main thread, each time the backend exits on its own and is relaunched.
    var onBackendExited: (() -> Void)?

    private var audioListenFD: Int32 = -1, ctrlListenFD: Int32 = -1
    private var audioClientFD: Int32 = -1, ctrlClientFD: Int32 = -1
    private let audioLock = NSLock(), ctrlLock = NSLock()
    private var backendProc: Process?
    private var adoptedPid: pid_t = 0
    private var adoptedExitSource: DispatchSourceProcess?
    private var stopped = false

    var backendPid: pid_t { backendProc.flatMap { $0.isRunning ? $0.processIdentifier : nil } ?? adoptedPid }

    func start() {
        stopped = false
        audioListenFD = Self.createUnixServer(path: audioSockPath)
        ctrlListenFD = Self.createUnixServer(path: ctrlSockPath)
        let audioFD = audioListenFD, ctrlFD = ctrlListenFD
        DispatchQueue.global(qos: .userInteractive).async { [weak self] in
            self?.acceptLoop(audioFD) { $0.attachAudioClient($1) }
        }
        DispatchQueue.global(qos: .utility).async { [weak self] in self?.acceptLoop(ctrlFD) { $0.serveControl($1) } }
        let handedOff = AppRelauncher.handoff?.backendPid ?? 0
        if adopt(handedOff) {
            NSLog("[IppokoBridge] Adopted running Python backend (pid=%d) after relaunch", handedOff)
        } else {
            launchBackend()
        }
    }

    func stop(keepBackend: Bool = false) {
        stopped = true
        let pid = backendPid
        adoptedExitSource?.cancel()
        adoptedExitSource = nil
        backendProc?.terminationHandler = nil
        backendProc = nil
        adoptedPid = 0
        if !keepBackend { Self.terminateBackend(pid) }
        audioLock.withLock { Self.replace(&audioClientFD, with: -1) }
        ctrlLock.withLock { Self.replace(&ctrlClientFD, with: -1) }
        Self.replace(&audioListenFD, with: -1)
        Self.replace(&ctrlListenFD, with: -1)
        unlink(audioSockPath)
        unlink(ctrlSockPath)
    }

    /// Audio frames go out under `audioLock`, which `stop()` and reconnects also take, so a backend that stops
    /// reading must fail a send quickly instead of holding the lock until it drains. The 256 KB buffer (~4 s of
    /// mic audio) rides out a model load or GIL pause; the default 8 KB holds 130 ms and dropped the feed.
    func attachAudioClient(_ fd: Int32) {
        Self.configureClient(fd, sendTimeoutMs: 200)
        var sendBuffer: Int32 = 256 * 1024
        setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &sendBuffer, socklen_t(MemoryLayout<Int32>.size))
        audioLock.withLock { Self.replace(&audioClientFD, with: fd) }
        NSLog("[IppokoBridge] Python backend connected to audio socket")
    }

    func sendAudioFrame(_ samples: [Float]) {
        audioLock.withLock {
            guard audioClientFD >= 0, let err = samples.withUnsafeBytes({ Self.writeAll(audioClientFD, $0) }) else { return }
            Self.replace(&audioClientFD, with: -1)
            NSLog("[IppokoBridge] Dropped Python audio client: send failed (%@)", String(cString: strerror(err)))
        }
    }

    func sendControl(_ payload: [String: Any]) {
        guard var data = try? JSONSerialization.data(withJSONObject: payload) else { return }
        data.append(0x0A)
        ctrlLock.withLock {
            if ctrlClientFD >= 0, data.withUnsafeBytes({ Self.writeAll(ctrlClientFD, $0) }) != nil { Self.replace(&ctrlClientFD, with: -1) }
        }
    }

    private static func replace(_ fd: inout Int32, with newFD: Int32) {
        if fd >= 0 { Darwin.close(fd) }
        fd = newFD
    }

    private static func configureClient(_ fd: Int32, sendTimeoutMs: Int32) {
        _ = fcntl(fd, F_SETFD, FD_CLOEXEC)
        var one: Int32 = 1
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, socklen_t(MemoryLayout<Int32>.size))
        var timeout = timeval(tv_sec: Int(sendTimeoutMs / 1000), tv_usec: sendTimeoutMs % 1000 * 1000)
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, socklen_t(MemoryLayout<timeval>.size))
    }

    /// Returns `nil` when all bytes went out, or the failing `errno` (`EPIPE` on a zero-byte write) once the peer is gone or timed out.
    private static func writeAll(_ fd: Int32, _ bytes: UnsafeRawBufferPointer) -> Int32? {
        var sent = 0
        while sent < bytes.count {
            let n = Darwin.send(fd, bytes.baseAddress! + sent, bytes.count - sent, 0)
            if n < 0 && errno == EINTR { continue }
            if n < 0 { return errno }
            if n == 0 { return EPIPE }
            sent += n
        }
        return nil
    }

    private static func createUnixServer(path: String) -> Int32 {
        unlink(path)
        let fd = socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else {
            NSLog("[IppokoBridge] Failed to create socket for %@", path)
            return -1
        }
        _ = fcntl(fd, F_SETFD, FD_CLOEXEC) // a relaunch must drop these so Python sees EOF and reconnects
        var addr = sockaddr_un()
        addr.sun_family = sa_family_t(AF_UNIX)
        withUnsafeMutableBytes(of: &addr.sun_path) { raw in
            let bytes = Array(path.utf8.prefix(raw.count - 1))
            raw.copyBytes(from: bytes)
            raw[bytes.count] = 0
        }
        let bound = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { Darwin.bind(fd, $0, socklen_t(MemoryLayout<sockaddr_un>.size)) }
        }
        guard bound == 0 else {
            NSLog("[IppokoBridge] Failed to bind %@ (errno=%d)", path, errno)
            Darwin.close(fd)
            return -1
        }
        chmod(path, 0o600)
        guard listen(fd, 4) == 0 else {
            NSLog("[IppokoBridge] Failed to listen on %@ (errno=%d)", path, errno)
            Darwin.close(fd)
            return -1
        }
        return fd
    }

    private func acceptLoop(_ listenFD: Int32, _ onClient: (BridgeServer, Int32) -> Void) {
        guard listenFD >= 0 else { return }
        while !stopped {
            let fd = accept(listenFD, nil, nil)
            guard fd >= 0 else {
                if stopped { break }
                usleep(100_000)
                continue
            }
            onClient(self, fd)
        }
    }

    private func serveControl(_ fd: Int32) {
        Self.configureClient(fd, sendTimeoutMs: 1000)
        ctrlLock.withLock { Self.replace(&ctrlClientFD, with: fd) }
        NSLog("[IppokoBridge] Python backend connected to control socket")
        DispatchQueue.main.async { [weak self] in self?.onBackendConnected?(true) }
        var buffer = Data()
        var chunk = [UInt8](repeating: 0, count: 65536)
        while !stopped {
            let n = recv(fd, &chunk, chunk.count, 0)
            if n <= 0 { break }
            buffer.append(contentsOf: chunk[0..<n])
            while let nl = buffer.firstIndex(of: 0x0A) {
                let line = buffer[buffer.startIndex..<nl]
                buffer = buffer[(nl + 1)...]
                if !line.isEmpty { onControlMessage?(Data(line)) }
            }
        }
        ctrlLock.withLock { if ctrlClientFD == fd { Self.replace(&ctrlClientFD, with: -1) } }
        DispatchQueue.main.async { [weak self] in self?.onBackendConnected?(false) }
    }

    private func adopt(_ pid: pid_t) -> Bool {
        guard pid > 0, kill(pid, 0) == 0 else { return false }
        var info = proc_bsdinfo()
        let size = Int32(MemoryLayout<proc_bsdinfo>.size)
        guard proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &info, size) == size, info.pbi_uid == getuid(),
              info.pbi_ppid == 1, Self.processArguments(pid).contains(ctrlSockPath) else {
            NSLog("[IppokoBridge] Not adopting pid %d (not our Python backend)", pid)
            return false
        }
        adoptedPid = pid
        let src = DispatchSource.makeProcessSource(identifier: pid, eventMask: .exit, queue: .global())
        src.setEventHandler { [weak self] in
            guard let self else { return }
            self.adoptedExitSource?.cancel()
            self.adoptedExitSource = nil
            self.adoptedPid = 0
            self.relaunchBackendSoon("Adopted Python backend exited")
        }
        src.resume()
        adoptedExitSource = src
        return true
    }

    /// Command-line arguments of another process (KERN_PROCARGS2: argc, exec path, padding, args), or [] if unreadable.
    static func processArguments(_ pid: pid_t) -> [String] {
        var mib: [Int32] = [CTL_KERN, KERN_PROCARGS2, pid]
        var size = 0
        guard sysctl(&mib, 3, nil, &size, nil, 0) == 0, size > 4 else { return [] }
        var buf = [UInt8](repeating: 0, count: size)
        guard sysctl(&mib, 3, &buf, &size, nil, 0) == 0, size > 4 else { return [] }
        let argc = Int(buf.withUnsafeBytes { $0.load(as: Int32.self) })
        var i = 4
        while i < size && buf[i] != 0 { i += 1 }
        while i < size && buf[i] == 0 { i += 1 }
        var args: [String] = []
        while i < size && args.count < argc {
            let start = i
            while i < size && buf[i] != 0 { i += 1 }
            args.append(String(decoding: buf[start..<i], as: UTF8.self))
            i += 1
        }
        return args
    }

    private func relaunchBackendSoon(_ why: String) {
        guard !stopped else { return }
        NSLog("[IppokoBridge] %@; relaunching in 2s...", why)
        DispatchQueue.main.async { [weak self] in self?.onBackendExited?() }
        DispatchQueue.global().asyncAfter(deadline: .now() + 2.0) { self.launchBackend() }
    }

    private func launchBackend() {
        guard !stopped else { return }
        let fm = FileManager.default
        let code = IppokoPaths.codeRoot, data = IppokoPaths.dataHome
        let venvIppoko = code + "/.venv/bin/ippoko", uv = NSHomeDirectory() + "/.local/bin/uv"
        let bridgeArgs = ["run", "--bridge", "--audio-sock", audioSockPath, "--ctrl-sock", ctrlSockPath]
        let uvArgs = ["run", "--directory", code, "ippoko"] + bridgeArgs
        let (exe, args) = fm.isExecutableFile(atPath: venvIppoko) ? (venvIppoko, bridgeArgs)
            : fm.isExecutableFile(atPath: uv) ? (uv, uvArgs) : ("/usr/bin/env", ["uv"] + uvArgs)
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: exe)
        proc.arguments = args
        proc.currentDirectoryURL = URL(fileURLWithPath: data)
        var env = ProcessInfo.processInfo.environment
        env["OMP_NUM_THREADS"] = "1"
        env["IPPOKO_HOME"] = data
        env["PATH"] = env["PATH"] ?? "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"
        proc.environment = env
        proc.terminationHandler = { [weak self] p in self?.relaunchBackendSoon("Python backend exited (code=\(p.terminationStatus))") }
        do {
            try proc.run()
            backendProc = proc
            NSLog("[IppokoBridge] Launched Python MLX backend (pid=%d)", proc.processIdentifier)
        } catch {
            NSLog("[IppokoBridge] Failed to launch Python backend: %@", error.localizedDescription)
        }
    }

    private static func terminateBackend(_ pid: pid_t) {
        guard pid > 0 else { return }
        kill(pid, SIGTERM)
        func isRunning() -> Bool {
            var status: Int32 = 0
            _ = waitpid(pid, &status, WNOHANG) // reap if it is still our child (zombies answer kill(pid, 0))
            return kill(pid, 0) == 0
        }
        let deadline = Date().addingTimeInterval(1.5)
        while isRunning() && Date() < deadline { usleep(50_000) }
        if isRunning() {
            let children = AppMemory.children(of: pid)
            NSLog("[IppokoBridge] Python backend (pid=%d) ignored SIGTERM; killing", pid)
            kill(pid, SIGKILL)
            for child in children {
                kill(-child, SIGTERM)
                kill(child, SIGTERM)
            }
        }
    }
}

import Darwin

enum AppMemory {
    /// Physical footprint (what Activity Monitor shows, GPU memory included) of this process and everything it started.
    static func footprint(of pid: pid_t = getpid()) -> Int64 {
        var info = rusage_info_v4()
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) { proc_pid_rusage(pid, RUSAGE_INFO_V4, $0) }
        }
        return children(of: pid).reduce(result == 0 ? Int64(info.ri_phys_footprint) : 0) { $0 + footprint(of: $1) }
    }

    private static func children(of pid: pid_t) -> [pid_t] {
        var pids = [pid_t](repeating: 0, count: 256)
        let count = proc_listchildpids(pid, &pids, Int32(pids.count * MemoryLayout<pid_t>.size))
        return pids.prefix(max(0, Int(count))).filter { $0 > 0 }
    }
}

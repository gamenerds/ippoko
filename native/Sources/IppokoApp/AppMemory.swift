import Darwin
import Foundation

enum AppMemory {
    /// Physical footprint (what Activity Monitor shows, GPU memory included) of this process and everything it started.
    static func footprint(of pid: pid_t = getpid()) -> Int64 {
        var info = rusage_info_v4()
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) { proc_pid_rusage(pid, RUSAGE_INFO_V4, $0) }
        }
        return children(of: pid).reduce(result == 0 ? Int64(info.ri_phys_footprint) : 0) { $0 + footprint(of: $1) }
    }

    static func totalRAMBytes() -> Int64 { Int64(clamping: ProcessInfo.processInfo.physicalMemory) }

    /// RAM free for a new model now: total minus what Activity Monitor counts as used (app + wired + compressed); nil if unreadable.
    static func availableRAMBytes() -> Int64? {
        let host = mach_host_self()
        defer { mach_port_deallocate(mach_task_self_, host) }
        var stats = vm_statistics64_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<vm_statistics64_data_t>.size / MemoryLayout<integer_t>.size)
        let result = withUnsafeMutablePointer(to: &stats) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { host_statistics64(host, HOST_VM_INFO64, $0, &count) }
        }
        var pageSize: vm_size_t = 0
        guard result == KERN_SUCCESS, host_page_size(host, &pageSize) == KERN_SUCCESS, pageSize > 0 else { return nil }
        let appPages = stats.internal_page_count > stats.purgeable_count ? stats.internal_page_count - stats.purgeable_count : 0
        let usedPages = Int64(appPages) + Int64(stats.wire_count) + Int64(stats.compressor_page_count)
        return max(0, totalRAMBytes() - usedPages * Int64(pageSize))
    }

    /// `proc_listchildpids` answers with a count of PIDs, not bytes.
    static func children(of pid: pid_t) -> [pid_t] {
        var pids = [pid_t](repeating: 0, count: 256)
        let count = proc_listchildpids(pid, &pids, Int32(pids.count * MemoryLayout<pid_t>.size))
        return pids.prefix(max(0, Int(count))).filter { $0 > 0 }
    }
}

import AppKit
import SwiftUI

/// One line of the daemon's log, sorted by the decision it records.
struct TraceEvent: Identifiable, Equatable, Decodable {
    let id = UUID()
    var ts, kind, level, source, text: String

    private enum CodingKeys: String, CodingKey { case ts, kind, level, source, text }
}

/// Kept apart from AppState so a new log line redraws only the Activity window, not the orb and the menu.
final class TraceStore: ObservableObject {
    static let cap = 2000
    @Published private(set) var events: [TraceEvent] = []

    func append(_ ev: TraceEvent) {
        events.append(ev)
        if events.count > Self.cap { events.removeFirst(events.count - Self.cap) }
    }

    func replace(_ all: [TraceEvent]) { events = Array(all.suffix(Self.cap)) }
}

struct TraceKind {
    let id, label, symbol: String
    let color: Color
    let prominent: Bool

    static let all = [
        TraceKind(id: "listen", label: "Listen", symbol: "ear", color: .blue, prominent: false),
        TraceKind(id: "turn", label: "Turn", symbol: "person.wave.2.fill", color: .cyan, prominent: true),
        TraceKind(id: "route", label: "Route", symbol: "arrow.triangle.branch", color: .purple, prominent: false),
        TraceKind(id: "model", label: "Model", symbol: "cpu", color: .indigo, prominent: false),
        TraceKind(id: "reply", label: "Reply", symbol: "bubble.left.fill", color: .green, prominent: true),
        TraceKind(id: "checkin", label: "Check-in", symbol: "bell.fill", color: .pink, prominent: false),
        TraceKind(id: "system", label: "System", symbol: "gearshape", color: .gray, prominent: false),
    ]
    static func of(_ id: String) -> TraceKind { all.first { $0.id == id } ?? all[all.count - 1] }
}

final class ActivityWindowController {
    private var window: NSWindow?
    private unowned let app: IppokoAppDelegate

    init(app: IppokoAppDelegate) { self.app = app }

    var isVisible: Bool { window?.isVisible ?? false }

    func show() {
        if window == nil {
            let view = ActivityView(trace: app.appState.trace, openLog: { [unowned app] in app.openFile("data/logs/ippoko.log") })
            window = NSWindow(contentViewController: NSHostingController(rootView: view))
            window?.styleMask = [.titled, .closable, .miniaturizable, .resizable]
            window?.isReleasedWhenClosed = false
            window?.setContentSize(NSSize(width: 720, height: 560))
            window?.center()
        }
        app.send("trace_history")
        window?.title = "\(app.appState.assistantName) Activity"
        NSApp.activate(ignoringOtherApps: true)
        window?.makeKeyAndOrderFront(nil)
    }
}

struct ActivityView: View {
    @ObservedObject var trace: TraceStore
    let openLog: () -> Void
    @State private var query = ""
    @State private var hidden: Set<String> = []
    @State private var atBottom = true

    private var visible: [TraceEvent] {
        trace.events.filter { !hidden.contains($0.kind) && (query.isEmpty || $0.text.localizedCaseInsensitiveContains(query)) }
    }

    var body: some View {
        let shown = visible
        VStack(spacing: 0) {
            toolbar(counts: Dictionary(grouping: trace.events, by: \.kind).mapValues(\.count), shown: shown)
            Divider()
            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 0) {
                        ForEach(shown) { ActivityRow(event: $0) }
                        Color.clear.frame(height: 1).id("bottom")
                            .onAppear { atBottom = true }
                            .onDisappear { atBottom = false }
                    }
                    .padding(.vertical, 6)
                }
                .defaultScrollAnchor(.bottom)
                .onChange(of: trace.events.last?.id) { _, _ in
                    if atBottom { proxy.scrollTo("bottom", anchor: .bottom) }
                }
                .overlay {
                    if shown.isEmpty {
                        Text(trace.events.isEmpty ? "Nothing yet" : "No matching events").foregroundStyle(.secondary)
                    }
                }
            }
        }
        .frame(minWidth: 480, minHeight: 300)
    }

    private func toolbar(counts: [String: Int], shown: [TraceEvent]) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                HStack(spacing: 4) {
                    Image(systemName: "magnifyingglass").foregroundStyle(.secondary)
                    TextField("Search", text: $query).textFieldStyle(.plain)
                    if !query.isEmpty {
                        Button { query = "" } label: { Image(systemName: "xmark.circle.fill") }.buttonStyle(.plain).foregroundStyle(.secondary)
                    }
                }
                .padding(.horizontal, 8).padding(.vertical, 5)
                .background(Color.primary.opacity(0.06)).clipShape(RoundedRectangle(cornerRadius: 6))
                Button {
                    let text = shown.map { "\($0.ts) [\($0.kind)] \($0.text)" }.joined(separator: "\n")
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(text, forType: .string)
                } label: { Label("Copy", systemImage: "doc.on.doc") }
                    .help("Copy the events shown, as text")
                Button(action: openLog) { Label("Open Log", systemImage: "doc.text.magnifyingglass") }
                    .help("Open the full log file, ippoko.log")
            }
            HStack(spacing: 6) {
                ForEach(TraceKind.all, id: \.id) { kind in
                    let on = !hidden.contains(kind.id)
                    Button {
                        if on { hidden.insert(kind.id) } else { hidden.remove(kind.id) }
                    } label: {
                        HStack(spacing: 4) {
                            Image(systemName: kind.symbol)
                            Text(kind.label)
                            Text("\(counts[kind.id] ?? 0)").monospacedDigit().foregroundStyle(.secondary)
                        }
                        .font(.caption)
                        .padding(.horizontal, 8).padding(.vertical, 4)
                        .foregroundStyle(on ? kind.color : .secondary)
                        .background(on ? kind.color.opacity(0.16) : Color.primary.opacity(0.04))
                        .clipShape(Capsule())
                    }
                    .buttonStyle(.plain)
                    .help(on ? "Hide \(kind.label.lowercased()) events" : "Show \(kind.label.lowercased()) events")
                }
                Spacer(minLength: 0)
            }
        }
        .controlSize(.small)
        .padding(10)
    }
}

private struct ActivityRow: View {
    let event: TraceEvent

    var body: some View {
        let kind = TraceKind.of(event.kind)
        let alert: Color? = event.level == "error" ? .red : event.level == "warning" ? .orange : nil
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text(event.ts).font(.system(size: 11, design: .monospaced)).foregroundStyle(.tertiary)
            Label(kind.label, systemImage: kind.symbol)
                .font(.system(size: 10, weight: .semibold)).foregroundStyle(kind.color)
                .frame(width: 72, alignment: .leading)
            Text(event.text)
                .font(kind.prominent ? .system(size: 13) : .system(size: 12))
                .foregroundStyle(alert ?? (kind.prominent ? .primary : .secondary))
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
        .padding(.horizontal, 12).padding(.vertical, kind.prominent ? 5 : 3)
        .background((alert ?? kind.color).opacity(alert != nil ? 0.12 : kind.prominent ? 0.06 : 0))
        .help(event.source)
    }
}

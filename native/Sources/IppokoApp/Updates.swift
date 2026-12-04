import AppKit
import IppokoUpdateCore
import SwiftUI

/// The Python updater's status (`update` in every state message).
struct UpdateInfo: Equatable, Decodable {
    var phase = "idle", current = "", latest = "", message = ""

    var busy: Bool { ["checking", "downloading", "installing"].contains(phase) }
}

struct ReleaseNote: Identifiable, Equatable, Decodable {
    let version: String, date: String, notesMd: String
    var id: String { version }
}

/// What the What's New window shows: the releases, the installed version, the versions the app rolled back from, and
/// the version an update came from.
struct ReleaseList: Equatable {
    /// nil until the brain first answers.
    var items: [ReleaseNote]?
    var current = "", error = ""
    var failed: [String] = []
    var updatedFrom: String?

    func badge(_ version: String, update: UpdateInfo) -> (label: String, color: Color)? {
        let offered = ["available", "downloading", "ready"].contains(update.phase) ? update.latest : nil
        switch ReleaseBadge.of(version, current: current, offered: offered, failed: failed, updatedFrom: updatedFrom) {
        case .installed: return ("Installed", .green)
        case .didntStart: return ("Didn't start", .red)
        case .available: return ("Available", .orange)
        case .new: return ("New", .accentColor)
        case nil: return nil
        }
    }
}

/// Release notes are the fixed shape scripts/release.py writes: `### Heading` lines and `- item` bullets.
enum NoteBlock: Hashable {
    case heading(String), bullet(String), text(String)

    static func parse(_ markdown: String) -> [NoteBlock] {
        markdown.split(whereSeparator: \.isNewline).compactMap { raw in
            let line = raw.trimmingCharacters(in: .whitespaces)
            if line.hasPrefix("#") { return .heading(line.drop { $0 == "#" }.trimmingCharacters(in: .whitespaces)) }
            if line.hasPrefix("- ") || line.hasPrefix("* ") { return .bullet(String(line.dropFirst(2))) }
            return line.isEmpty ? nil : .text(line)
        }
    }

    static func inline(_ text: String) -> AttributedString {
        (try? AttributedString(markdown: text, options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace))) ?? AttributedString(text)
    }
}

/// The popover's footer row: the version, the update in progress (or why there can't be one), and the update buttons.
struct UpdateFooter: View {
    @ObservedObject var state: AppState
    let app: IppokoAppDelegate

    var body: some View {
        let u = state.update
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Text("Ippoko \(versionLabel)").font(.caption2).foregroundStyle(.secondary)
                Spacer()
                Button("What's New") { app.openWhatsNew() }
                Button("Check for Updates") { app.send("check_update") }.disabled(u.busy || u.phase == "ready")
            }
            statusRow(u)
        }
    }

    private var versionLabel: String {
        state.update.current.nonEmpty ?? (Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String).map { "v\($0)" } ?? ""
    }

    @ViewBuilder private func statusRow(_ u: UpdateInfo) -> some View {
        switch u.phase {
        case "checking": progress("Checking for updates…")
        case "available":  // stays here when automatic updates are off
            HStack(alignment: .firstTextBaseline) {
                note("arrow.down.circle", "\(u.latest) is available")
                Spacer()
                Button("Download") { app.send("check_update") }
            }
        case "downloading": progress("Downloading \(u.latest)…")
        case "installing": progress("Installing \(u.latest)…")
        case "ready":
            Button { app.send("install_update", ["version": u.latest]) } label: {
                Label("Restart to Update (\(u.latest))", systemImage: "arrow.down.circle.fill").frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent).controlSize(.regular)
        case "up_to_date": note("checkmark.circle", u.message.nonEmpty ?? "Ippoko is up to date")
        case "failed":
            HStack(alignment: .firstTextBaseline) {
                Text(u.message).font(.caption2).foregroundStyle(.red).lineLimit(2)
                Spacer()
                Button("Retry") { app.send("check_update") }
            }
        case "unsupported": note("info.circle", u.message)
        default: EmptyView()
        }
    }

    private func progress(_ text: String) -> some View {
        HStack(spacing: 6) {
            ProgressView().controlSize(.mini)
            Text(text).font(.caption2).foregroundStyle(.secondary)
        }
    }

    private func note(_ symbol: String, _ text: String) -> some View {
        Label(text, systemImage: symbol).font(.caption2).foregroundStyle(.secondary).lineLimit(2)
    }
}

struct WhatsNewView: View {
    @ObservedObject var state: AppState

    var body: some View {
        let list = state.releases
        ScrollView {
            VStack(alignment: .leading, spacing: 22) {
                if list.items?.isEmpty != false {
                    Text(list.items == nil ? "Loading release notes…" : list.error.nonEmpty ?? "No releases yet.").foregroundStyle(.secondary)
                }
                ForEach(list.items ?? []) { release($0, list, state.update) }
            }
            .padding(22)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private func release(_ r: ReleaseNote, _ list: ReleaseList, _ update: UpdateInfo) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text(r.version).font(.title3.weight(.semibold))
                if let badge = list.badge(r.version, update: update) {
                    Text(badge.label).font(.caption2.weight(.bold)).padding(.horizontal, 6).padding(.vertical, 2)
                        .background(badge.color.opacity(0.18)).foregroundStyle(badge.color).clipShape(Capsule())
                }
                Spacer()
                Text(r.date).font(.caption).foregroundStyle(.secondary)
            }
            ForEach(Array(NoteBlock.parse(r.notesMd).enumerated()), id: \.offset) { _, block in
                switch block {
                case .heading(let text): Text(text).font(.subheadline.weight(.semibold)).padding(.top, 4)
                case .bullet(let text):
                    HStack(alignment: .firstTextBaseline, spacing: 6) {
                        Text("•").foregroundStyle(.secondary)
                        Text(NoteBlock.inline(text)).fixedSize(horizontal: false, vertical: true)
                    }
                case .text(let text): Text(NoteBlock.inline(text)).fixedSize(horizontal: false, vertical: true)
                }
            }
            .font(.callout)
        }
    }
}

final class WhatsNewWindowController {
    private var window: NSWindow?
    private unowned let app: IppokoAppDelegate

    init(app: IppokoAppDelegate) { self.app = app }

    var isVisible: Bool { window?.isVisible ?? false }

    /// `updatedFrom` marks the releases an update just brought in.
    func show(updatedFrom: String? = nil) {
        if window == nil {
            window = NSWindow(contentViewController: NSHostingController(rootView: WhatsNewView(state: app.appState)))
            window?.styleMask = [.titled, .closable, .miniaturizable, .resizable]
            window?.isReleasedWhenClosed = false
            window?.setContentSize(NSSize(width: 480, height: 560))
            window?.center()
        }
        app.appState.releases.updatedFrom = updatedFrom
        app.send("get_releases")  // dropped while the brain is still starting; the app asks again once it connects
        window?.title = "What's New in Ippoko"
        NSApp.activate(ignoringOtherApps: true)
        window?.makeKeyAndOrderFront(nil)
    }
}

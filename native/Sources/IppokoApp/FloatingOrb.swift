import AppKit
import Combine
import IppokoAvatarCore
import SwiftUI

struct FloatingOrbView: View {
    @ObservedObject var state: AppState
    let onTap: () -> Void
    var onDragChanged: () -> Void = {}
    var onDragEnded: () -> Void = {}
    @State private var dragging = false

    private var statusText: String {
        if !state.toast.isEmpty { return state.toast }
        if state.pttHeld { return "Listening (hold)..." }
        switch (state.daemonState, state.effectiveLiveMode) {
        case ("listening_off", _): return "Listening off"
        case ("hearing_you", _): return "Hearing you..."
        case ("in_conversation", "extended_think"): return "Take your time..."
        case ("in_conversation", "confirm"): return "Yes or no?"
        case ("in_conversation", _): return state.mode == "wake_word" ? "Listening (then standby)" : "Listening..."
        case ("transcribing", _): return "Transcribing..."
        case ("thinking", _): return "Thinking..."
        case ("speaking", _): return "Speaking..."
        case ("muted", _): return "Muted"
        case ("downloading", _): return "Downloading..."
        case ("starting", _): return "Warming up..."
        case (_, "wake_word"): return "Standby"
        case (_, "always_on"): return "Always-On"
        default: return "Say \u{201C}\(state.assistantName)\u{201D}"
        }
    }

    var body: some View {
        VStack(spacing: -4) {
            if state.avatarVisible, let catalog = AvatarAssets.catalog {
                AvatarView(catalog: catalog, look: catalog.look(state.avatarLook),
                           activity: AvatarActivity(daemonState: state.daemonState, pttHeld: state.pttHeld),
                           speech: state.avatarSpeech.eraseToAnyPublisher())
                    .frame(width: AvatarView.size.width, height: AvatarView.size.height)
                    .overlay(Color.clear.contentShape(Rectangle()).gesture(clickOrDrag))
                    .accessibilityHidden(true)
            }
            pill
        }
        // Wide enough for nearly every status, so the avatar doesn't shift when the text changes
        .frame(minWidth: state.avatarVisible ? 210 : nil)
        .padding(Self.margin)
    }

    private var pill: some View {
        HStack(spacing: 8) {
            ZStack {
                Circle()
                    .fill(state.accentColor.opacity(0.28))
                    .frame(width: 24, height: 24)
                    .scaleEffect(1.0 + CGFloat(state.muted ? 0 : state.audioLevel) * 0.45)
                    .animation(.easeOut(duration: 0.1), value: state.audioLevel)
                if state.emoji.isEmpty {
                    Image(systemName: state.stateSymbol).font(.system(size: 12, weight: .semibold)).foregroundStyle(state.accentColor)
                } else {
                    Text(state.emoji).font(.system(size: 14)).transition(.scale.combined(with: .opacity))
                }
            }
            VStack(alignment: .leading, spacing: 0) {
                Text(state.assistantName).font(.system(size: 11, weight: .semibold))
                Text(statusText)
                    .font(.system(size: 10))
                    .foregroundStyle(state.toast.isEmpty ? .secondary : .primary)
                    .lineLimit(1)
                    .fixedSize()
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 7)
        .background(.ultraThinMaterial, in: Capsule())
        .overlay(Capsule().strokeBorder(state.accentColor.opacity(["hearing_you", "speaking"].contains(state.daemonState) ? 0.65 : 0.22),
                                        lineWidth: 1.2))
        .shadow(color: .black.opacity(0.22), radius: 10, y: 4)
        .contentShape(Capsule())
        .gesture(clickOrDrag)
    }

    /// One gesture decides click vs drag, so a slightly shaky click is never swallowed by a competing drag.
    private var clickOrDrag: some Gesture {
        DragGesture(minimumDistance: 0, coordinateSpace: .global)
            .onChanged { v in
                if !dragging && hypot(v.translation.width, v.translation.height) >= 6 { dragging = true }
                if dragging { onDragChanged() }
            }
            .onEnded { _ in
                if dragging { onDragEnded() } else { onTap() }
                dragging = false
            }
    }

    static let margin: CGFloat = 6
}

/// Lives in its own panel so hovering never resizes (and so never shifts) the orb's.
struct OrbTooltipView: View {
    @ObservedObject var state: AppState
    @State private var atBottom = true

    /// Transparent room around the bubble for its shadow.
    static let margin: CGFloat = 16

    static let width: CGFloat = 300
    static let scrollbarGutter: CGFloat = 16
    static let maxTextHeight: CGFloat = 220
    static let font = NSFont.systemFont(ofSize: 12)

    static func textHeight(_ text: String, width: CGFloat = width) -> CGFloat {
        ceil(NSAttributedString(string: text, attributes: [.font: font])
            .boundingRect(with: NSSize(width: width, height: .greatestFiniteMagnitude), options: [.usesLineFragmentOrigin, .usesFontLeading])
            .height)
    }

    var body: some View {
        let text = state.orbTooltip, long = text.count > 44
        let scrolls = long && Self.textHeight(text) > Self.maxTextHeight
        let textWidth: CGFloat? = scrolls ? Self.width - Self.scrollbarGutter : (long ? Self.width : nil)
        let label = Text(text)
            .font(Font(Self.font))
            .multilineTextAlignment(.leading)
            .lineLimit(nil)
            .fixedSize(horizontal: !long, vertical: true)
            .frame(width: textWidth, alignment: .leading)
        Group {
            if scrolls {
                // Past the cap it scrolls, and follows the reply to its end while the user stays at the bottom.
                ScrollViewReader { proxy in
                    ScrollView(.vertical) {
                        LazyVStack(alignment: .leading, spacing: 0) {
                            label
                            Color.clear.frame(height: 1).id("bottom")
                                .onAppear { atBottom = true }
                                .onDisappear { atBottom = false }
                        }
                        .padding(.trailing, Self.scrollbarGutter)
                    }
                    .frame(width: Self.width, height: Self.maxTextHeight)
                    .onAppear {
                        atBottom = true
                        proxy.scrollTo("bottom", anchor: .bottom)
                    }
                    .onChange(of: text) {
                        if atBottom { proxy.scrollTo("bottom", anchor: .bottom) }
                    }
                }
            } else {
                label
            }
        }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous).strokeBorder(Color.primary.opacity(0.12), lineWidth: 0.5))
            .shadow(color: .black.opacity(0.18), radius: 8, y: 3)
            .padding(Self.margin)
    }
}

struct OrbPlacement: Codable, Equatable {
    var screenName: String
    var anchorRight: Bool, anchorBottom: Bool
    var centered: Bool?
    var fx: Double
    var fy: Double

    static let key = "orbPlacement.v1"

    func anchorPoint(of f: NSRect) -> NSPoint {
        NSPoint(x: centered == true ? f.midX : (anchorRight ? f.maxX : f.minX), y: anchorBottom ? f.minY : f.maxY)
    }

    func frame(anchoredAt a: NSPoint, size: NSSize) -> NSRect {
        let x = centered == true ? a.x - size.width / 2 : (anchorRight ? a.x - size.width : a.x)
        return NSRect(x: x, y: anchorBottom ? a.y : a.y - size.height, width: size.width, height: size.height)
    }
}

/// Reports mouse enter/exit even though Ippoko is a background app (`.activeAlways`), and even over the hosting
/// view on top of it (tracking areas notify their owner).
final class HoverTrackingView: NSView {
    var onHoverChange: ((Bool) -> Void)?
    var inset: CGFloat = 0
    private var area: NSTrackingArea?

    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        if let area { removeTrackingArea(area) }
        if inset > 0 {
            area = NSTrackingArea(rect: bounds.insetBy(dx: inset, dy: inset), options: [.mouseEnteredAndExited, .activeAlways], owner: self, userInfo: nil)
        } else {
            area = NSTrackingArea(rect: .zero, options: [.mouseEnteredAndExited, .activeAlways, .inVisibleRect], owner: self, userInfo: nil)
        }
        addTrackingArea(area!)
    }

    override func hitTest(_ point: NSPoint) -> NSView? {
        if inset > 0, !bounds.insetBy(dx: inset, dy: inset).contains(point) { return nil }
        return super.hitTest(point)
    }

    override func mouseEntered(with event: NSEvent) { onHoverChange?(true) }
    override func mouseExited(with event: NSEvent) { onHoverChange?(false) }
}

final class FloatingOrbController {
    private var panel: NSPanel?
    private var hosting: NSHostingView<FloatingOrbView>?
    private var tooltipPanel: NSPanel?
    private var tooltipHosting: NSHostingView<OrbTooltipView>?
    private var observers: [Any?] = []
    private var resizeSub: AnyCancellable?
    private var dragGrabOffset: NSPoint?
    private var hoveringOrb = false
    private var hoveringTooltip = false
    private var hoverWork: DispatchWorkItem?
    private var hideWork: DispatchWorkItem?
    private var savedPlacement = UserDefaults.standard.data(forKey: OrbPlacement.key)
        .flatMap { try? JSONDecoder().decode(OrbPlacement.self, from: $0) }
    private let state: AppState
    private let onTap: () -> Void, onRightClick: () -> Void

    init(state: AppState, onTap: @escaping () -> Void, onRightClick: @escaping () -> Void) {
        self.state = state
        self.onTap = onTap
        self.onRightClick = onRightClick
    }

    func setVisible(_ visible: Bool) {
        guard visible else {
            hoveringOrb = false
            hideTooltip()
            panel?.orderOut(nil)
            return
        }
        if panel == nil { makePanel() }
        panel?.orderFrontRegardless()
        fitToContent()
    }

    private func makePanel() {
        let hosting = NSHostingView(rootView: FloatingOrbView(state: state, onTap: onTap, onDragChanged: { [weak self] in self?.dragMoved() },
                                                              onDragEnded: { [weak self] in self?.dragEnded() }))
        hosting.frame = NSRect(origin: .zero, size: hosting.fittingSize)
        // The hosting view sits in a plain container so its size changes don't resize the window on their own (that
        // keeps the left edge fixed and drifts a right-anchored orb); fitToContent grows it away from the anchor instead.
        let container = HoverTrackingView(frame: hosting.frame)
        container.autoresizesSubviews = false
        container.onHoverChange = { [weak self] inside in self?.hoverChanged(inside) }
        container.addSubview(hosting)
        let p = Self.floatingPanel(container)
        p.allowsToolTipsWhenApplicationIsInactive = true
        self.hosting = hosting
        panel = p
        applyPlacement()

        resizeSub = Publishers.MergeMany(state.$toast.changed, state.$daemonState.changed, state.$pttHeld.changed,
                                         state.$assistantName.changed, state.$lastSpoken.changed, state.$showAvatar.changed)
            .receive(on: DispatchQueue.main)
            .sink { [weak self] in
                self?.fitToContent()
                if self?.tooltipPanel?.isVisible == true { self?.placeTooltip() }
            }
        observers.append(NotificationCenter.default.addObserver(forName: NSApplication.didChangeScreenParametersNotification, object: nil,
                                                                queue: .main) { [weak self] _ in self?.applyPlacement() })
        // SwiftUI taps only see the left button; catch right-clicks on the orb's own panel here
        observers.append(NSEvent.addLocalMonitorForEvents(matching: .rightMouseDown) { [weak self] event in
            guard let self, event.window === self.panel else { return event }
            self.onRightClick()
            return nil
        })
    }

    private static func floatingPanel(_ content: NSView) -> NSPanel {
        let p = NSPanel(contentRect: content.frame, styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
        p.contentView = content
        p.isOpaque = false
        p.backgroundColor = .clear
        p.hasShadow = false
        p.level = .floating
        p.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]
        p.hidesOnDeactivate = false
        return p
    }

    private static var primaryScreen: NSScreen? {
        NSScreen.screens.first {
            $0.visibleFrame.minY > $0.frame.minY + 1 || $0.visibleFrame.minX > $0.frame.minX + 1 || $0.visibleFrame.maxX < $0.frame.maxX - 1
        } ?? NSScreen.main ?? NSScreen.screens.first
    }

    private static func screen(containing f: NSRect) -> NSScreen? {
        NSScreen.screens.first { $0.frame.contains(NSPoint(x: f.midX, y: f.midY)) } ?? primaryScreen
    }

    private var placement: OrbPlacement {
        if let savedPlacement { return savedPlacement }
        let f = Self.primaryScreen?.frame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        return OrbPlacement(screenName: Self.primaryScreen?.localizedName ?? "", anchorRight: true, anchorBottom: true, centered: false,
                            fx: Double((f.width - 16) / f.width), fy: Double(12 / f.height))
    }

    private static func clamp(_ frame: NSRect, to screen: NSScreen?) -> NSRect {
        guard let screen else { return frame }
        var f = frame
        f.origin.x = min(max(f.minX, screen.frame.minX), screen.frame.maxX - f.width)
        f.origin.y = min(max(f.minY, screen.frame.minY), screen.visibleFrame.maxY - f.height)
        return f
    }

    private func applyPlacement() {
        guard let panel else { return }
        let p = placement
        guard let screen = NSScreen.screens.first(where: { $0.localizedName == p.screenName }) ?? Self.primaryScreen else { return }
        let anchor = NSPoint(x: screen.frame.minX + CGFloat(p.fx) * screen.frame.width, y: screen.frame.minY + CGFloat(p.fy) * screen.frame.height)
        panel.setFrame(Self.clamp(p.frame(anchoredAt: anchor, size: panel.frame.size), to: screen), display: true)
        if tooltipPanel?.isVisible == true { placeTooltip() }
    }

    private func savePlacement() {
        guard let f = panel?.frame, let screen = Self.screen(containing: f) else { return }
        let s = screen.frame
        let centered = abs(f.midX - s.midX) < s.width * 0.15, right = f.midX > s.midX, bottom = f.midY < s.midY
        let anchorX = centered ? f.midX : (right ? f.maxX : f.minX)
        let p = OrbPlacement(screenName: screen.localizedName, anchorRight: right, anchorBottom: bottom, centered: centered,
                             fx: Double((anchorX - s.minX) / s.width), fy: Double(((bottom ? f.minY : f.maxY) - s.minY) / s.height))
        if let data = try? JSONEncoder().encode(p) { UserDefaults.standard.set(data, forKey: OrbPlacement.key) }
        savedPlacement = p
    }

    private func hoverChanged(_ inside: Bool) {
        hoveringOrb = inside
        hoverWork?.cancel()
        if inside {
            hideWork?.cancel()
            guard dragGrabOffset == nil else { return }
            if tooltipPanel?.isVisible != true {
                hoverWork = DispatchWorkItem { [weak self] in self?.showTooltip() }
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.35, execute: hoverWork!)
            }
        } else {
            scheduleHideTooltip()
        }
    }

    private func tooltipHoverChanged(_ inside: Bool) {
        hoveringTooltip = inside
        if inside {
            hideWork?.cancel()
        } else {
            scheduleHideTooltip()
        }
    }

    private func scheduleHideTooltip() {
        hideWork?.cancel()
        guard !hoveringOrb && !hoveringTooltip else { return }
        let work = DispatchWorkItem { [weak self] in
            guard let self, !self.hoveringOrb, !self.hoveringTooltip else { return }
            self.hideTooltip()
        }
        hideWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.2, execute: work)
    }

    private func showTooltip() {
        guard panel?.isVisible == true, dragGrabOffset == nil else { return }
        if tooltipPanel == nil {
            let hosting = NSHostingView(rootView: OrbTooltipView(state: state))
            // A plain container, as for the orb: the hosting view must not resize the window on its own
            let container = HoverTrackingView(frame: NSRect(origin: .zero, size: hosting.fittingSize))
            container.inset = OrbTooltipView.margin
            container.autoresizesSubviews = false
            container.onHoverChange = { [weak self] inside in self?.tooltipHoverChanged(inside) }
            container.addSubview(hosting)
            tooltipHosting = hosting
            tooltipPanel = Self.floatingPanel(container)
        }
        placeTooltip()
        tooltipPanel?.orderFrontRegardless()
    }

    private func hideTooltip() {
        hoverWork?.cancel()
        hideWork?.cancel()
        hoveringTooltip = false
        tooltipPanel?.orderOut(nil)
    }

    /// Sizes the tooltip to its text, 4pt off the orb's panel on the side facing the screen's middle. The math runs on the
    /// visible bubble, lined up with the visible pill; the panel is that plus the shadow's margin.
    private func placeTooltip() {
        guard let panel, let tooltipPanel, let tooltipHosting else { return }
        let p = placement, orb = panel.frame, margin = OrbTooltipView.margin
        var anchor = p.anchorPoint(of: orb.insetBy(dx: FloatingOrbView.margin, dy: 0))
        anchor.y = p.anchorBottom ? orb.maxY + 4 : orb.minY - 4
        Self.fit(tooltipPanel, to: tooltipHosting) { size in
            let bubble = p.frame(anchoredAt: anchor, size: NSSize(width: size.width - 2 * margin, height: size.height - 2 * margin))
            return Self.clamp(bubble, to: Self.screen(containing: orb)).insetBy(dx: -margin, dy: -margin)
        }
    }

    private func dragMoved() {
        guard let panel else { return }
        hideTooltip()
        let mouse = NSEvent.mouseLocation, p = placement
        if dragGrabOffset == nil {
            let a = p.anchorPoint(of: panel.frame)
            dragGrabOffset = NSPoint(x: mouse.x - a.x, y: mouse.y - a.y)
        }
        let anchor = NSPoint(x: mouse.x - dragGrabOffset!.x, y: mouse.y - dragGrabOffset!.y)
        panel.setFrame(p.frame(anchoredAt: anchor, size: panel.frame.size), display: true)
    }

    private func dragEnded() {
        dragGrabOffset = nil
        guard let panel else { return }
        panel.setFrame(Self.clamp(panel.frame, to: Self.screen(containing: panel.frame)), display: true)
        savePlacement()
    }

    private func fitToContent() {
        guard let panel, let hosting else { return }
        Self.fit(panel, to: hosting) { size in
            let old = panel.frame
            guard abs(old.width - size.width) > 0.5 || abs(old.height - size.height) > 0.5 else { return old }
            let f = placement.frame(anchoredAt: placement.anchorPoint(of: old), size: size)
            return Self.clamp(f, to: Self.screen(containing: f))
        }
    }

    /// Lays the content out at its new size before the window takes that size, in one transaction, so no frame shows
    /// the old content in the new window.
    private static func fit(_ panel: NSPanel, to hosting: NSView, frame: (NSSize) -> NSRect) {
        hosting.layoutSubtreeIfNeeded()
        let size = hosting.fittingSize
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        hosting.frame = NSRect(origin: .zero, size: size)
        hosting.layoutSubtreeIfNeeded()
        panel.setFrame(frame(size), display: true, animate: false)
        CATransaction.commit()
    }
}

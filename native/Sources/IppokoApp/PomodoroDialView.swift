import AppKit
import IppokoPomodoroCore
import SwiftUI

extension PomodoroPhase {
    var title: String { ["work": "Focus", "break": "Break"][rawValue] ?? "Pomodoro" }

    var colors: [Color] {
        self == .break ? [Color(red: 0.18, green: 0.77, blue: 0.71), Color(red: 0.26, green: 0.85, blue: 0.62)]
            : [Color(red: 1.0, green: 0.36, blue: 0.31), Color(red: 1.0, green: 0.56, blue: 0.25)]
    }
}

private enum PomodoroPalette {
    static let paused = [Color(red: 0.82, green: 0.64, blue: 0.38), Color(red: 0.64, green: 0.61, blue: 0.56)]

    static func colors(_ phase: PomodoroPhase, paused: Bool) -> [Color] { paused ? Self.paused : phase.colors }
}

/// Redraws once a second, on the countdown's own second boundaries, only while the timer runs.
struct PomodoroClock<Content: View>: View {
    let snapshot: PomodoroSnapshot
    @ViewBuilder let content: (TimeInterval) -> Content

    var body: some View {
        if snapshot.status == .running {
            let now = Date().timeIntervalSince1970, endsAt = snapshot.endsAt ?? now
            TimelineView(.periodic(from: Date(timeIntervalSince1970: endsAt - 3600 + 0.02), by: 1)) { content($0.date.timeIntervalSince1970) }
        } else {
            content(Date().timeIntervalSince1970)
        }
    }
}

/// The menu's Pomodoro card: a one-line header that always shows, and the rotary dial below it when expanded.
struct PomodoroCard: View {
    @ObservedObject var state: AppState
    let app: IppokoAppDelegate

    var body: some View {
        VStack(spacing: 0) {
            PomodoroClock(snapshot: state.pomodoro) { header(now: $0) }
            if state.pomodoroExpanded {
                PomodoroDialView(state: state, app: app, showPhaseBadge: false)
                    .padding(.top, 12).padding(.bottom, 2)
                    .transition(.opacity.combined(with: .scale(scale: 0.96, anchor: .top)))
            }
        }
        .padding(10)
        .background(RoundedRectangle(cornerRadius: 10, style: .continuous).fill(Color.primary.opacity(0.045)))
        .overlay(RoundedRectangle(cornerRadius: 10, style: .continuous).strokeBorder(Color.primary.opacity(0.07)))
    }

    private func header(now: TimeInterval) -> some View {
        let p = state.pomodoro, colors = PomodoroPalette.colors(p.phase, paused: p.status == .paused)
        return HStack(spacing: 9) {
            ZStack {
                if p.isActive {
                    Circle().stroke(Color.primary.opacity(0.1), lineWidth: 3)
                    Circle().trim(from: 0, to: p.progress(at: now))
                        .stroke(AngularGradient(colors: colors, center: .center), style: StrokeStyle(lineWidth: 3, lineCap: .round))
                        .rotationEffect(.degrees(-90))
                } else {
                    Image(systemName: "timer").font(.system(size: 14, weight: .semibold)).foregroundStyle(PomodoroPhase.work.colors[0])
                }
            }
            .frame(width: 18, height: 18)
            Text(p.isActive ? p.phase.title : "Pomodoro").font(.callout.weight(.medium))
            if p.status == .paused { Text("Paused").font(.caption2).foregroundStyle(.secondary) }
            Spacer(minLength: 4)
            Text(p.isActive ? PomodoroSnapshot.formatCountdown(p.remainingSeconds(at: now)) : "\(p.workMinutes)m / \(p.breakMinutes)m")
                .font(.system(.callout, design: .rounded).weight(.semibold)).monospacedDigit()
                .foregroundStyle(p.isActive ? Color.primary : Color.secondary)
            Button(action: playPause) {
                Image(systemName: p.status == .running ? "pause.fill" : "play.fill").frame(width: 18, height: 18)
            }
            .buttonStyle(.borderless).help(p.status == .running ? "Pause" : p.isActive ? "Resume" : "Start a \(p.workMinutes)-minute focus")
            Button(action: toggleExpanded) {
                Image(systemName: "chevron.down").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                    .rotationEffect(.degrees(state.pomodoroExpanded ? 180 : 0)).frame(width: 16, height: 18)
            }
            .buttonStyle(.borderless).help(state.pomodoroExpanded ? "Hide the dial" : "Show the dial")
        }
        .contentShape(Rectangle())
        .onTapGesture(perform: toggleExpanded)
    }

    private func toggleExpanded() { withAnimation(.snappy(duration: 0.25)) { state.pomodoroExpanded.toggle() } }

    private func playPause() {
        switch state.pomodoro.status {
        case .idle: app.startPomodoro(phase: .work, minutes: state.pomodoro.workMinutes)
        case .running: app.pausePomodoro()
        case .paused: app.resumePomodoro()
        }
    }
}

/// A mechanical kitchen-timer dial on a 60-minute face: the wedge and arc show the time left, the knob on the arc's tip
/// turns it, and the hub starts or pauses.
struct PomodoroDialView: View {
    @ObservedObject var state: AppState
    let app: IppokoAppDelegate
    var showPhaseBadge = true
    /// The phase the dial sets while idle.
    @State private var idlePhase = PomodoroPhase.work
    /// The minute under the pointer while the knob is held.
    @State private var dragMinutes: Int?
    @Namespace private var pill

    private static let size: CGFloat = 184
    private static let arcRadius: CGFloat = 84
    private static let hubRadius: CGFloat = 46

    private var p: PomodoroSnapshot { state.pomodoro }
    private var dialPhase: PomodoroPhase { p.isActive ? p.phase : idlePhase }
    private var colors: [Color] { PomodoroPalette.colors(dialPhase, paused: p.status == .paused) }

    var body: some View {
        VStack(spacing: 12) {
            if !p.isActive || showPhaseBadge || p.completed > 0 { topBar }
            PomodoroClock(snapshot: p) { dial(seconds: seconds(at: $0)) }
            actions
        }
        .frame(maxWidth: .infinity)
    }

    private func seconds(at now: TimeInterval) -> Int {
        if let dragMinutes { return dragMinutes * 60 }
        return p.isActive ? p.remainingSeconds(at: now) : p.minutes(for: idlePhase) * 60
    }

    // MARK: Top bar

    private var topBar: some View {
        HStack(spacing: 8) {
            if p.isActive {
                if showPhaseBadge { phaseBadge }
            } else {
                phasePicker
            }
            Spacer(minLength: 0)
            if p.completed > 0 { completedBadge }
        }
    }

    private var phasePicker: some View {
        HStack(spacing: 2) {
            ForEach([PomodoroPhase.work, .break], id: \.self) { phase in
                let selected = idlePhase == phase
                Button { withAnimation(.snappy(duration: 0.22)) { idlePhase = phase } } label: {
                    Text("\(phase.title) \(p.minutes(for: phase))m")
                        .font(.caption.weight(.semibold)).monospacedDigit()
                        .padding(.horizontal, 10).padding(.vertical, 4)
                        .foregroundStyle(selected ? Color.white : Color.secondary)
                        .background {
                            if selected {
                                Capsule().fill(LinearGradient(colors: phase.colors, startPoint: .leading, endPoint: .trailing))
                                    .matchedGeometryEffect(id: "selected", in: pill)
                            }
                        }
                        .contentShape(Capsule())
                }
                .buttonStyle(.plain)
            }
        }
        .padding(2)
        .background(Capsule().fill(Color.primary.opacity(0.07)))
    }

    private var phaseBadge: some View {
        let tint = colors[0]
        return HStack(spacing: 6) {
            Circle().fill(tint).frame(width: 7, height: 7)
                .overlay { if p.status == .running { PulseRing(color: tint) } }
            Text(p.phase.title).font(.caption.weight(.semibold))
        }
        .padding(.horizontal, 10).padding(.vertical, 4)
        .foregroundStyle(tint)
        .background(Capsule().fill(tint.opacity(0.14)))
    }

    private var completedBadge: some View {
        HStack(spacing: 3) {
            ForEach(0..<min(p.completed, 4), id: \.self) { _ in
                Circle().fill(LinearGradient(colors: PomodoroPhase.work.colors, startPoint: .top, endPoint: .bottom)).frame(width: 7, height: 7)
            }
            if p.completed > 4 { Text("×\(p.completed)").font(.caption2.weight(.semibold)).foregroundStyle(.secondary) }
        }
        .help("\(p.completed) focus session\(p.completed == 1 ? "" : "s") done")
    }

    // MARK: Dial

    private func dial(seconds: Int) -> some View {
        let degrees = PomodoroDialMath.angleDegrees(forSeconds: seconds), radians = degrees * .pi / 180
        let r = Self.arcRadius, dragging = dragMinutes != nil
        return ZStack {
            face
            DialWedge(degrees: degrees)
                .fill(LinearGradient(colors: colors.map { $0.opacity(0.24) }, startPoint: .top, endPoint: .bottom))
                .frame(width: 2 * (r - 6), height: 2 * (r - 6))
            ticks
            numerals
            Circle().stroke(Color.primary.opacity(0.07), lineWidth: 10).frame(width: 2 * r, height: 2 * r)
            Circle().trim(from: 0, to: degrees / 360)
                .stroke(AngularGradient(colors: colors, center: .center, startAngle: .zero, endAngle: .degrees(max(degrees, 1))),
                        style: StrokeStyle(lineWidth: 10, lineCap: .round))
                .rotationEffect(.degrees(-90))
                .frame(width: 2 * r, height: 2 * r)
            knob(dragging: dragging)
                .offset(x: r * sin(radians), y: -r * cos(radians))
            hub(seconds: seconds)
        }
        .frame(width: Self.size, height: Self.size)
        .contentShape(Circle())
        .gesture(turn(seconds: seconds))
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("\(dialPhase.title) timer")
        .accessibilityValue(PomodoroSnapshot.formatCountdown(seconds))
        .accessibilityAdjustableAction { direction in
            let current = max(1, Int((Double(seconds) / 60).rounded(.up)))
            commit(current + (direction == .increment ? 1 : -1))
        }
    }

    private var face: some View {
        Circle()
            .fill(Color(nsColor: .controlBackgroundColor).shadow(.inner(color: .black.opacity(0.22), radius: 5, y: 2)))
            .overlay(Circle().strokeBorder(Color.primary.opacity(0.1), lineWidth: 1))
            .overlay(Circle().strokeBorder(LinearGradient(colors: [.clear, .white.opacity(0.45)], startPoint: .top, endPoint: .bottom), lineWidth: 1)
                .padding(-1))
    }

    private var ticks: some View {
        ZStack {
            ForEach(0..<60, id: \.self) { i in
                let major = i % 5 == 0, length: CGFloat = major ? 8 : 4
                Capsule()
                    .fill(Color.primary.opacity(major ? 0.5 : 0.2))
                    .frame(width: major ? 2 : 1, height: length)
                    .offset(y: -(75 - length / 2))
                    .rotationEffect(.degrees(Double(i) * 6))
            }
        }
    }

    private var numerals: some View {
        ZStack {
            ForEach([15, 30, 45, 60], id: \.self) { minute in
                let radians = Double(minute) * 6 * .pi / 180
                Text("\(minute)")
                    .font(.system(size: 9, weight: .semibold, design: .rounded)).monospacedDigit()
                    .foregroundStyle(.secondary)
                    .offset(x: 58 * sin(radians), y: -58 * cos(radians))
            }
        }
    }

    private func knob(dragging: Bool) -> some View {
        ZStack {
            Circle().fill(Color.white).shadow(color: .black.opacity(dragging ? 0.32 : 0.24), radius: dragging ? 4 : 2.5, y: dragging ? 2 : 1)
            Circle().strokeBorder(Color.black.opacity(0.1), lineWidth: 1)
            Circle().fill(LinearGradient(colors: colors, startPoint: .top, endPoint: .bottom)).frame(width: 9, height: 9)
        }
        .frame(width: 22, height: 22)
        .scaleEffect(dragging ? 1.12 : 1)
        .animation(.spring(response: 0.2, dampingFraction: 0.6), value: dragging)
    }

    private func hub(seconds: Int) -> some View {
        Button(action: hubTapped) {
            ZStack {
                Circle()
                    .fill(Color(nsColor: .windowBackgroundColor))
                    .shadow(color: .black.opacity(0.2), radius: 6, y: 3)
                    .overlay(Circle().strokeBorder(LinearGradient(colors: [.white.opacity(0.5), .clear], startPoint: .top, endPoint: .bottom), lineWidth: 1))
                VStack(spacing: 1) {
                    Text(PomodoroSnapshot.formatCountdown(seconds))
                        .font(.system(size: 26, weight: .bold, design: .rounded)).monospacedDigit()
                        .contentTransition(.numericText(countsDown: true))
                    hubCaption
                }
                .padding(.top, 4)
            }
            .frame(width: 2 * Self.hubRadius, height: 2 * Self.hubRadius)
            .contentShape(Circle())
        }
        .buttonStyle(HubButtonStyle())
        .help(p.isActive ? (p.status == .running ? "Pause" : "Resume") : "Start \(idlePhase.title.lowercased())")
    }

    @ViewBuilder private var hubCaption: some View {
        let caption = Text(p.status == .paused ? "PAUSED" : p.isActive ? p.phase.title.uppercased() : "TURN DIAL")
            .font(.system(size: 8, weight: .bold, design: .rounded)).tracking(1.2)
        if p.status == .paused {
            caption.foregroundStyle(colors[0]).padding(.horizontal, 6).padding(.vertical, 2)
                .background(Capsule().fill(colors[0].opacity(0.16)))
        } else {
            caption.foregroundStyle(.secondary).padding(.vertical, 2)
        }
    }

    // MARK: Turning

    private func turn(seconds: Int) -> some Gesture {
        DragGesture(minimumDistance: 0, coordinateSpace: .local)
            .onChanged { drag in
                let dx = drag.location.x - Self.size / 2, dy = drag.location.y - Self.size / 2
                // The hub is a button; only a touch on the ring takes hold of the knob.
                guard dragMinutes != nil || hypot(dx, dy) > Self.hubRadius else { return }
                let previous = dragMinutes ?? max(1, Int((Double(seconds) / 60).rounded(.up)))
                let next = PomodoroDialMath.minutes(forPoint: Double(dx), dy: Double(dy), previousMinutes: previous)
                guard next != dragMinutes else { return }
                if PomodoroDialMath.dialTickDelta(from: previous, to: next) > 0 {
                    NSHapticFeedbackManager.defaultPerformer.perform(next % 5 == 0 ? .levelChange : .alignment, performanceTime: .now)
                }
                withAnimation(.interactiveSpring(response: 0.22, dampingFraction: 0.82)) { dragMinutes = next }
            }
            .onEnded { _ in
                if let dragMinutes { commit(dragMinutes) }
            }
    }

    private func commit(_ minutes: Int) {
        app.setPomodoroMinutes(minutes, phase: dialPhase, active: p.isActive)
        dragMinutes = nil
    }

    private func hubTapped() {
        switch p.status {
        case .idle: app.startPomodoro(phase: idlePhase, minutes: p.minutes(for: idlePhase))
        case .running: app.pausePomodoro()
        case .paused: app.resumePomodoro()
        }
    }

    // MARK: Actions

    @ViewBuilder private var actions: some View {
        let tint = colors[0]
        if p.isActive {
            let paused = p.status == .paused
            HStack(spacing: 8) {
                Button(action: paused ? app.resumePomodoro : app.pausePomodoro) {
                    Label(paused ? "Resume" : "Pause", systemImage: paused ? "play.fill" : "pause.fill")
                        .fontWeight(.medium).frame(maxWidth: .infinity).padding(.vertical, 3)
                }
                .buttonStyle(.borderedProminent).tint(tint)
                Button(action: app.skipPomodoro) { Image(systemName: "forward.end.fill").frame(width: 26, height: 20) }
                    .buttonStyle(.bordered).help(p.phase == .work ? "Skip to the break" : "End the break")
                Button(action: app.stopPomodoro) { Image(systemName: "stop.fill").frame(width: 26, height: 20) }
                    .buttonStyle(.bordered).help("Stop and reset")
            }
        } else {
            Button(action: hubTapped) {
                Label("Start \(idlePhase.title)", systemImage: "play.fill")
                    .fontWeight(.medium).frame(maxWidth: .infinity).padding(.vertical, 3)
            }
            .buttonStyle(.borderedProminent).tint(tint)
        }
    }
}

/// The filled sector from 12 o'clock clockwise through `degrees`.
private struct DialWedge: Shape {
    var degrees: Double

    var animatableData: Double {
        get { degrees }
        set { degrees = newValue }
    }

    func path(in rect: CGRect) -> Path {
        let center = CGPoint(x: rect.midX, y: rect.midY), radius = min(rect.width, rect.height) / 2
        var path = Path()
        guard degrees > 0 else { return path }
        path.move(to: center)
        // SwiftUI's y axis points down, so `clockwise: false` draws clockwise on screen.
        path.addArc(center: center, radius: radius, startAngle: .degrees(-90), endAngle: .degrees(-90 + degrees), clockwise: false)
        path.closeSubpath()
        return path
    }
}

private struct HubButtonStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .scaleEffect(configuration.isPressed ? 0.95 : 1)
            .animation(.spring(response: 0.18, dampingFraction: 0.65), value: configuration.isPressed)
    }
}

private struct PulseRing: View {
    let color: Color
    @State private var expanded = false

    var body: some View {
        Circle()
            .stroke(color, lineWidth: 1.5)
            .scaleEffect(expanded ? 2.4 : 1)
            .opacity(expanded ? 0 : 0.8)
            .onAppear { withAnimation(.easeOut(duration: 1.4).repeatForever(autoreverses: false)) { expanded = true } }
    }
}

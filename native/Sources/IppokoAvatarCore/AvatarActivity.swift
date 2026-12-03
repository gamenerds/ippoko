/// What the character is doing. The raw values are the pose names in `Avatar/renderer/src/performer.js`.
public enum AvatarActivity: String, CaseIterable {
    case idle, attentive, hearing, thinking, speaking, resting

    public init(daemonState: String, pttHeld: Bool) {
        if pttHeld {
            self = .hearing
            return
        }
        switch daemonState {
        case "hearing_you": self = .hearing
        case "in_conversation": self = .attentive
        case "transcribing", "thinking": self = .thinking
        case "speaking": self = .speaking
        case "muted", "listening_off", "starting", "downloading": self = .resting
        default: self = .idle
        }
    }
}

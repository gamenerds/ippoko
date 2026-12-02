import CoreAudio

private let virtualDevicePatterns = ["background music", "blackhole", "loom", "juststream", "zoomaudiodevice", "microsoft teams",
                                     "soundflower", "loopback", "vb-cable", "virtual", "immersed", "krisp"]
private let headphoneNamePatterns = ["headphone", "headset", "earbud"]

public struct AudioDeviceInfo: Equatable, Identifiable {
    public let id: AudioDeviceID, uid: String, name: String
    public let inputChannels: Int, outputChannels: Int
    public let transportType: UInt32
    public let canBeDefaultInput: Bool
    public let inputTerminalTypes: [UInt32]

    public init(id: AudioDeviceID, uid: String, name: String, inputChannels: Int, outputChannels: Int = 0, transportType: UInt32 = 0,
                canBeDefaultInput: Bool = true, inputTerminalTypes: [UInt32] = []) {
        self.id = id
        self.uid = uid
        self.name = name
        self.inputChannels = inputChannels
        self.outputChannels = outputChannels
        self.transportType = transportType
        self.canBeDefaultInput = canBeDefaultInput
        self.inputTerminalTypes = inputTerminalTypes
    }

    public var isVirtual: Bool {
        let lowered = name.lowercased()
        return transportType == kAudioDeviceTransportTypeVirtual || virtualDevicePatterns.contains { lowered.contains($0) }
    }

    public var isAggregate: Bool {
        transportType == kAudioDeviceTransportTypeAggregate || transportType == kAudioDeviceTransportTypeAutoAggregate
    }

    public static func isOutputTerminalType(_ tt: UInt32) -> Bool {
        switch tt {
        case kAudioStreamTerminalTypeSpeaker, kAudioStreamTerminalTypeHeadphones, kAudioStreamTerminalTypeLFESpeaker,
             kAudioStreamTerminalTypeReceiverSpeaker, kAudioStreamTerminalTypeHDMI, kAudioStreamTerminalTypeDisplayPort,
             0x0300...0x03FF:  // USB Audio Class output terminals
            return true
        default:
            return false
        }
    }

    /// While this process runs Voice Processing, Core Audio adds loopback input streams to output devices and reports them
    /// as possible default inputs. Those streams carry an output or unknown terminal type; a device with outputs needs a
    /// known non-output one to count as a mic.
    public var hasPhysicalInputStream: Bool {
        guard inputChannels > 0 else { return false }
        if inputTerminalTypes.isEmpty { return outputChannels == 0 }
        return inputTerminalTypes.contains {
            !Self.isOutputTerminalType($0) && (outputChannels == 0 || $0 != kAudioStreamTerminalTypeUnknown)
        }
    }

    public var isPhysicalInput: Bool { canBeDefaultInput && !isAggregate && !isVirtual && hasPhysicalInputStream }
}

public struct AudioOutputInfo: Equatable {
    private static let externalHeadphonesDataSource: UInt32 = 0x6864706E  // 'hdpn', the 3.5 mm jack

    public let name: String
    public let transportType: UInt32
    public let outputTerminalTypes: [UInt32]
    public let outputDataSource: UInt32

    public init(name: String, transportType: UInt32, outputTerminalTypes: [UInt32] = [], outputDataSource: UInt32 = 0) {
        self.name = name
        self.transportType = transportType
        self.outputTerminalTypes = outputTerminalTypes
        self.outputDataSource = outputDataSource
    }

    public var isBluetooth: Bool {
        transportType == kAudioDeviceTransportTypeBluetooth || transportType == kAudioDeviceTransportTypeBluetoothLE
    }

    public static func isHeadphoneTerminalType(_ tt: UInt32) -> Bool {
        switch tt {
        case kAudioStreamTerminalTypeHeadphones, kAudioStreamTerminalTypeReceiverSpeaker,
             0x0302, 0x0402:  // USB Audio Class headphones and headset
            return true
        default:
            return false
        }
    }

    public var isHeadphones: Bool {
        let lowered = name.lowercased()
        return outputDataSource == Self.externalHeadphonesDataSource
            || outputTerminalTypes.contains(where: Self.isHeadphoneTerminalType)
            || headphoneNamePatterns.contains { lowered.contains($0) }
    }

    /// Voice Processing taps the output device, which interrupts music already playing on headphones and Bluetooth.
    public var shouldBypassVoiceProcessing: Bool { isHeadphones || isBluetooth }
}

public struct AudioRoute: Equatable {
    public let inputUID: String
    public let outputUID: String

    public init(inputUID: String, outputUID: String) {
        self.inputUID = inputUID
        self.outputUID = outputUID
    }
}

public enum RouteChangeAction: Equatable { case ignore, rebuild, relaunch }

public enum ConfigChangeAction: Equatable {
    case rewire
    case rebuild(countAsStall: Bool)
    case relaunch
}

public enum AudioRecoveryPolicy {
    /// A configuration change on an unchanged route is Voice Processing settling its channel layout: keep the engine, because
    /// a new one drops the mic back to 1 ch and starts the same change again.
    public static func configChangeAction(activeRoute: AudioRoute?, currentRoute: AudioRoute?, activeVoiceProcessing: Bool,
                                          desiredVoiceProcessing: Bool, rewireAttempts: Int, maxRewires: Int,
                                          receivedInput: Bool) -> ConfigChangeAction {
        if routeChangeAction(activeRoute: activeRoute, desiredRoute: currentRoute, activeVoiceProcessing: activeVoiceProcessing,
                             desiredVoiceProcessing: desiredVoiceProcessing) == .relaunch { return .relaunch }
        if activeRoute != nil, currentRoute == activeRoute, rewireAttempts < maxRewires { return .rewire }
        return .rebuild(countAsStall: !receivedInput)
    }

    /// A new output device or a Voice Processing flip needs a fresh process. Core Audio can leave listeners of the old engine's
    /// AUHAL on the process's default-device aggregate, and a new engine reusing that address hangs inside `inputNode`.
    public static func routeChangeAction(activeRoute: AudioRoute?, desiredRoute: AudioRoute?, activeVoiceProcessing: Bool,
                                         desiredVoiceProcessing: Bool) -> RouteChangeAction {
        guard let activeRoute, let desiredRoute else { return .ignore }
        if desiredRoute.outputUID != activeRoute.outputUID || desiredVoiceProcessing != activeVoiceProcessing { return .relaunch }
        return desiredRoute == activeRoute ? .ignore : .rebuild
    }

    public static func shouldEnableVoiceProcessing(aecPreference: Bool, output: AudioOutputInfo?) -> Bool {
        aecPreference && !(output?.shouldBypassVoiceProcessing ?? false)
    }
}

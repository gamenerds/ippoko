import CoreAudio
import IppokoAudioCore
import XCTest

/// MacBook Pro, Razer BlackShark, Q27G4N, virtual driver, and VPIO aggregate fixtures use the Core Audio values observed while Voice Processing was active.
final class AudioDeviceInfoTests: XCTestCase {
    private let usbMicrophoneTerminal: UInt32 = 0x0201

    private func device(_ name: String, inputs: Int = 1, outputs: Int = 0, transport: UInt32, canBeDefaultInput: Bool = true,
                        terminals: [UInt32]) -> AudioDeviceInfo {
        AudioDeviceInfo(id: 1, uid: name, name: name, inputChannels: inputs, outputChannels: outputs, transportType: transport,
                        canBeDefaultInput: canBeDefaultInput, inputTerminalTypes: terminals)
    }

    private func assertListed(_ device: AudioDeviceInfo, line: UInt = #line) {
        XCTAssertTrue(device.isPhysicalInput, "\(device.name) should be offered as a mic", line: line)
    }

    private func assertHidden(_ device: AudioDeviceInfo, line: UInt = #line) {
        XCTAssertFalse(device.isPhysicalInput, "\(device.name) should not be offered as a mic", line: line)
    }

    func testListsBuiltInMicrophone() {
        assertListed(device("MacBook Pro Microphone", transport: kAudioDeviceTransportTypeBuiltIn, terminals: [usbMicrophoneTerminal]))
        assertListed(device("MacBook Pro Microphone", inputs: 3, transport: kAudioDeviceTransportTypeBuiltIn, terminals: [usbMicrophoneTerminal]))
    }

    func testListsBluetoothHeadsetMicrophone() {
        assertListed(device("Razer BlackShark V2 Pro BT", transport: kAudioDeviceTransportTypeBluetooth,
                            terminals: [kAudioStreamTerminalTypeMicrophone]))
    }

    func testListsInputOnlyUSBMicrophoneWithUnknownTerminal() {
        assertListed(device("Yeti", inputs: 2, transport: kAudioDeviceTransportTypeUSB, terminals: [kAudioStreamTerminalTypeUnknown]))
    }

    func testListsDuplexUSBHeadsetWithMicrophoneAndTapStreams() {
        assertListed(device("USB Headset", inputs: 3, outputs: 2, transport: kAudioDeviceTransportTypeUSB,
                            terminals: [usbMicrophoneTerminal, kAudioStreamTerminalTypeUnknown]))
        assertListed(device("USB Headset", inputs: 3, outputs: 2, transport: kAudioDeviceTransportTypeUSB,
                            terminals: [kAudioStreamTerminalTypeHeadphones, kAudioStreamTerminalTypeHeadsetMicrophone]))
    }

    func testListsInputOnlyDeviceThatReportsNoStreams() {
        assertListed(device("External Microphone", transport: kAudioDeviceTransportTypeBuiltIn, terminals: []))
    }

    func testHidesOutputDevicesWithVoiceProcessingTap() {
        assertHidden(device("MacBook Pro Speakers", inputs: 2, outputs: 2, transport: kAudioDeviceTransportTypeBuiltIn,
                            terminals: [kAudioStreamTerminalTypeUnknown]))
        assertHidden(device("Q27G4N", inputs: 2, outputs: 2, transport: kAudioDeviceTransportTypeHDMI,
                            terminals: [kAudioStreamTerminalTypeUnknown]))
        assertHidden(device("Razer BlackShark V2 Pro BT", inputs: 2, outputs: 2, transport: kAudioDeviceTransportTypeBluetooth,
                            terminals: [kAudioStreamTerminalTypeHeadphones]))
        assertHidden(device("USB Speakers", inputs: 2, outputs: 2, transport: kAudioDeviceTransportTypeUSB, terminals: []))
    }

    func testHidesDevicesWhoseOnlyInputStreamIsAnOutputTerminal() {
        let outputTerminals: [UInt32] = [
            kAudioStreamTerminalTypeSpeaker, kAudioStreamTerminalTypeHeadphones, kAudioStreamTerminalTypeLFESpeaker,
            kAudioStreamTerminalTypeReceiverSpeaker, kAudioStreamTerminalTypeHDMI, kAudioStreamTerminalTypeDisplayPort, 0x0300, 0x0301, 0x03FF,
        ]
        for terminal in outputTerminals {
            for outputs in [0, 2] {
                XCTAssertFalse(device("Tap", outputs: outputs, transport: kAudioDeviceTransportTypeUSB, terminals: [terminal]).isPhysicalInput,
                               "terminal \(terminal), \(outputs) outputs")
            }
        }
        for terminal: UInt32 in [0x02FF, 0x0400] {
            XCTAssertTrue(device("Mic", outputs: 2, transport: kAudioDeviceTransportTypeUSB, terminals: [terminal]).isPhysicalInput,
                          "terminal \(terminal) is outside the USB output range")
        }
    }

    func testHidesOutputOnlyDeviceWithoutInputChannels() {
        assertHidden(device("MacBook Pro Speakers", inputs: 0, outputs: 2, transport: kAudioDeviceTransportTypeBuiltIn, terminals: []))
        assertHidden(device("Muted Mic", inputs: 0, transport: kAudioDeviceTransportTypeUSB, terminals: [usbMicrophoneTerminal]))
    }

    func testHidesDeviceThatCannotBeDefaultInput() {
        assertHidden(device("MacBook Pro Microphone", transport: kAudioDeviceTransportTypeBuiltIn, canBeDefaultInput: false,
                            terminals: [usbMicrophoneTerminal]))
    }

    func testHidesVoiceProcessingAggregates() {
        for name in ["CADefaultDeviceAggregate-89683-0", "VPAUAggregateAudioDevice-0x1234"] {
            assertHidden(device(name, inputs: 3, outputs: 2, transport: kAudioDeviceTransportTypeAggregate, canBeDefaultInput: false,
                                terminals: [usbMicrophoneTerminal, kAudioStreamTerminalTypeUnknown]))
        }
    }

    func testHidesAggregatesThatCanBeDefaultInput() {
        for transport in [kAudioDeviceTransportTypeAggregate, kAudioDeviceTransportTypeAutoAggregate] {
            assertHidden(device("Studio", transport: transport, terminals: [usbMicrophoneTerminal]))
        }
    }

    func testHidesVirtualDriversByTransport() {
        assertHidden(device("Some New Driver", inputs: 2, transport: kAudioDeviceTransportTypeVirtual,
                            terminals: [kAudioStreamTerminalTypeMicrophone]))
    }

    func testHidesKnownVirtualDriversByNameWhateverTheirTransport() {
        for name in ["Background Music", "LoomAudioDevice", "JustStream Audio"] {
            for transport in [kAudioDeviceTransportTypeVirtual, kAudioDeviceTransportTypeUnknown] {
                assertHidden(device(name, inputs: 2, transport: transport, terminals: [kAudioStreamTerminalTypeMicrophone]))
            }
        }
    }
}

final class AudioOutputInfoTests: XCTestCase {
    private let headphonesDataSource: UInt32 = 0x6864706E  // 'hdpn'
    private let internalSpeakerDataSource: UInt32 = 0x6973706B  // 'ispk'

    private func assertOutput(_ output: AudioOutputInfo, headphones: Bool, bluetooth: Bool, bypass: Bool, line: UInt = #line) {
        XCTAssertEqual(output.isHeadphones, headphones, "\(output.name) isHeadphones", line: line)
        XCTAssertEqual(output.isBluetooth, bluetooth, "\(output.name) isBluetooth", line: line)
        XCTAssertEqual(output.shouldBypassVoiceProcessing, bypass, "\(output.name) shouldBypassVoiceProcessing", line: line)
    }

    func testBluetoothHeadsetWithoutHeadphoneNameIsHeadphonesByTerminal() {
        assertOutput(AudioOutputInfo(name: "Razer BlackShark V2 Pro BT", transportType: kAudioDeviceTransportTypeBluetooth,
                                     outputTerminalTypes: [kAudioStreamTerminalTypeHeadphones]),
                     headphones: true, bluetooth: true, bypass: true)
        assertOutput(AudioOutputInfo(name: "Hands-Free", transportType: kAudioDeviceTransportTypeBluetooth,
                                     outputTerminalTypes: [kAudioStreamTerminalTypeReceiverSpeaker]),
                     headphones: true, bluetooth: true, bypass: true)
    }

    func testHeadphonesAreRecognizedByFormFactorWhenCoreAudioReportsNoTerminal() {
        for name in ["USB Headphones", "Gaming Headset", "USB Earbuds"] {
            assertOutput(AudioOutputInfo(name: name, transportType: kAudioDeviceTransportTypeUSB), headphones: true, bluetooth: false, bypass: true)
        }
        assertOutput(AudioOutputInfo(name: "USB Headset", transportType: kAudioDeviceTransportTypeUSB, outputTerminalTypes: [0x0301]),
                     headphones: true, bluetooth: false, bypass: true)
    }

    func testWiredHeadphonesAreRecognizedByDataSourceWhateverTheirName() {
        for name in ["External Headphones", "Built-in Output"] {
            assertOutput(AudioOutputInfo(name: name, transportType: kAudioDeviceTransportTypeBuiltIn, outputDataSource: headphonesDataSource),
                         headphones: true, bluetooth: false, bypass: true)
        }
    }

    func testUSBHeadsetAndHeadphoneTerminals() {
        for terminal: UInt32 in [0x0302, 0x0402] {
            assertOutput(AudioOutputInfo(name: "USB Audio Device", transportType: kAudioDeviceTransportTypeUSB, outputTerminalTypes: [terminal]),
                         headphones: true, bluetooth: false, bypass: true)
        }
        assertOutput(AudioOutputInfo(name: "USB Audio Device", transportType: kAudioDeviceTransportTypeUSB, outputTerminalTypes: [0x0301, 0x0402]),
                     headphones: true, bluetooth: false, bypass: true)
    }

    func testBluetoothSpeakerBypassesWithoutCountingAsHeadphones() {
        for transport in [kAudioDeviceTransportTypeBluetooth, kAudioDeviceTransportTypeBluetoothLE] {
            for name in ["JBL Flip 6", "Bose SoundLink", "Beats Pill"] {
                assertOutput(AudioOutputInfo(name: name, transportType: transport, outputTerminalTypes: [kAudioStreamTerminalTypeSpeaker]),
                             headphones: false, bluetooth: true, bypass: true)
            }
        }
    }

    func testOpenSpeakersKeepVoiceProcessing() {
        assertOutput(AudioOutputInfo(name: "MacBook Pro Speakers", transportType: kAudioDeviceTransportTypeBuiltIn, outputTerminalTypes: [0x0301],
                                     outputDataSource: internalSpeakerDataSource),
                     headphones: false, bluetooth: false, bypass: false)
        assertOutput(AudioOutputInfo(name: "Q27G4N", transportType: kAudioDeviceTransportTypeHDMI, outputTerminalTypes: [kAudioStreamTerminalTypeHDMI]),
                     headphones: false, bluetooth: false, bypass: false)
        assertOutput(AudioOutputInfo(name: "USB Speakers", transportType: kAudioDeviceTransportTypeUSB),
                     headphones: false, bluetooth: false, bypass: false)
    }
}

final class AudioRecoveryPolicyTests: XCTestCase {
    private let builtInMic = AudioRoute(inputUID: "BuiltInMicrophoneDevice", outputUID: "razer:output")
    private let razerMic = AudioRoute(inputUID: "razer:input", outputUID: "razer:output")
    private let builtInMicToSpeakers = AudioRoute(inputUID: "BuiltInMicrophoneDevice", outputUID: "BuiltInSpeakerDevice")

    private let speakers = AudioOutputInfo(name: "MacBook Pro Speakers", transportType: kAudioDeviceTransportTypeBuiltIn, outputTerminalTypes: [0x0301])
    private let razer = AudioOutputInfo(name: "Razer BlackShark V2 Pro BT", transportType: kAudioDeviceTransportTypeBluetooth,
                                        outputTerminalTypes: [kAudioStreamTerminalTypeHeadphones])

    private func action(active: AudioRoute?, current: AudioRoute?, activeVP: Bool = false, desiredVP: Bool = false, rewires: Int = 0,
                        receivedInput: Bool) -> ConfigChangeAction {
        AudioRecoveryPolicy.configChangeAction(activeRoute: active, currentRoute: current, activeVoiceProcessing: activeVP,
                                               desiredVoiceProcessing: desiredVP, rewireAttempts: rewires, maxRewires: 3,
                                               receivedInput: receivedInput)
    }

    private func routeAction(active: AudioRoute?, desired: AudioRoute?, activeVP: Bool = false, desiredVP: Bool = false) -> RouteChangeAction {
        AudioRecoveryPolicy.routeChangeAction(activeRoute: active, desiredRoute: desired, activeVoiceProcessing: activeVP,
                                              desiredVoiceProcessing: desiredVP)
    }

    /// The action when the output switches and Voice Processing follows the AEC preference on each side.
    private func outputSwitch(from: (AudioRoute, AudioOutputInfo), to: (AudioRoute, AudioOutputInfo), aecPreference: Bool) -> RouteChangeAction {
        routeAction(active: from.0, desired: to.0,
                    activeVP: AudioRecoveryPolicy.shouldEnableVoiceProcessing(aecPreference: aecPreference, output: from.1),
                    desiredVP: AudioRecoveryPolicy.shouldEnableVoiceProcessing(aecPreference: aecPreference, output: to.1))
    }

    func testSameRouteRewiresBeforeAndAfterInput() {
        XCTAssertEqual(action(active: builtInMic, current: builtInMic, receivedInput: false), .rewire)
        XCTAssertEqual(action(active: builtInMic, current: builtInMic, receivedInput: true), .rewire)
    }

    func testRewiresUpToTheCapThenRebuilds() {
        XCTAssertEqual(action(active: builtInMic, current: builtInMic, rewires: 2, receivedInput: false), .rewire)
        XCTAssertEqual(action(active: builtInMic, current: builtInMic, rewires: 3, receivedInput: false), .rebuild(countAsStall: true))
        XCTAssertEqual(action(active: builtInMic, current: builtInMic, rewires: 3, receivedInput: true), .rebuild(countAsStall: false))
    }

    func testChangedMicRebuildsAndCountsAsStallOnlyBeforeInput() {
        XCTAssertEqual(action(active: builtInMic, current: razerMic, receivedInput: false), .rebuild(countAsStall: true))
        XCTAssertEqual(action(active: builtInMic, current: razerMic, receivedInput: true), .rebuild(countAsStall: false))
    }

    func testConfigurationChangeRacingABluetoothDisconnectRelaunches() {
        for receivedInput in [false, true] {
            for rewires in [0, 3] {
                XCTAssertEqual(action(active: builtInMic, current: builtInMicToSpeakers, rewires: rewires, receivedInput: receivedInput), .relaunch)
                XCTAssertEqual(action(active: builtInMic, current: builtInMicToSpeakers, desiredVP: true, rewires: rewires,
                                      receivedInput: receivedInput), .relaunch)
                XCTAssertEqual(action(active: razerMic, current: builtInMicToSpeakers, rewires: rewires, receivedInput: receivedInput), .relaunch)
            }
        }
    }

    func testConfigurationChangeThatFlipsVoiceProcessingRelaunchesOnAnUnchangedRoute() {
        XCTAssertEqual(action(active: builtInMicToSpeakers, current: builtInMicToSpeakers, activeVP: true, desiredVP: false, receivedInput: true), .relaunch)
        XCTAssertEqual(action(active: builtInMicToSpeakers, current: builtInMicToSpeakers, activeVP: false, desiredVP: true, receivedInput: false), .relaunch)
    }

    func testVoiceProcessingSettlingItsChannelLayoutStillRewires() {
        XCTAssertEqual(action(active: builtInMicToSpeakers, current: builtInMicToSpeakers, activeVP: true, desiredVP: true, receivedInput: false), .rewire)
    }

    func testMissingRouteNeverRewires() {
        XCTAssertEqual(action(active: nil, current: nil, receivedInput: false), .rebuild(countAsStall: true))
        XCTAssertEqual(action(active: nil, current: builtInMic, receivedInput: true), .rebuild(countAsStall: false))
        XCTAssertEqual(action(active: builtInMic, current: nil, receivedInput: true), .rebuild(countAsStall: false))
        XCTAssertEqual(action(active: builtInMic, current: nil, desiredVP: true, receivedInput: true), .rebuild(countAsStall: false))
    }

    func testNotificationsForTheRouteBeingStartedAreIgnored() {
        XCTAssertEqual(routeAction(active: builtInMic, desired: builtInMic), .ignore)
        XCTAssertEqual(routeAction(active: builtInMicToSpeakers, desired: builtInMicToSpeakers, activeVP: true, desiredVP: true), .ignore)
    }

    func testBluetoothHeadsetDisconnectRelaunchesWhateverTheAECPreference() {
        for aecPreference in [true, false] {
            for headsetRoute in [builtInMic, razerMic] {
                XCTAssertEqual(outputSwitch(from: (headsetRoute, razer), to: (builtInMicToSpeakers, speakers), aecPreference: aecPreference), .relaunch)
            }
        }
    }

    func testBluetoothHeadsetConnectRelaunchesWhateverTheAECPreference() {
        for aecPreference in [true, false] {
            for headsetRoute in [builtInMic, razerMic] {
                XCTAssertEqual(outputSwitch(from: (builtInMicToSpeakers, speakers), to: (headsetRoute, razer), aecPreference: aecPreference), .relaunch)
            }
        }
    }

    func testWiredHeadphonesOnTheSameOutputDeviceRelaunchOnlyWhenVoiceProcessingFlips() {
        let jack = AudioRoute(inputUID: "BuiltInMicrophoneDevice", outputUID: "BuiltInSpeakerDevice")
        let unplugged = AudioOutputInfo(name: "Built-in Output", transportType: kAudioDeviceTransportTypeBuiltIn, outputDataSource: 0x6973_706B)  // 'ispk'
        let plugged = AudioOutputInfo(name: "Built-in Output", transportType: kAudioDeviceTransportTypeBuiltIn, outputDataSource: 0x6864_706E)  // 'hdpn'
        XCTAssertEqual(outputSwitch(from: (jack, unplugged), to: (jack, plugged), aecPreference: true), .relaunch)
        XCTAssertEqual(outputSwitch(from: (jack, plugged), to: (jack, unplugged), aecPreference: true), .relaunch)
        XCTAssertEqual(outputSwitch(from: (jack, unplugged), to: (jack, plugged), aecPreference: false), .ignore)
    }

    func testMicOnlyChangeRebuildsInProcess() {
        XCTAssertEqual(routeAction(active: razerMic, desired: builtInMic), .rebuild)
        XCTAssertEqual(routeAction(active: razerMic, desired: builtInMic, activeVP: true, desiredVP: true), .rebuild)
    }

    func testRouteChangesAreIgnoredWhileStoppedOrWithoutAMic() {
        XCTAssertEqual(routeAction(active: nil, desired: builtInMic, desiredVP: true), .ignore)
        XCTAssertEqual(routeAction(active: builtInMic, desired: nil, desiredVP: true), .ignore)
    }

    func testMicPluggingInAfterStartWithoutOneRebuilds() {
        let noMic = AudioRoute(inputUID: "", outputUID: "razer:output")
        XCTAssertEqual(routeAction(active: noMic, desired: builtInMic), .rebuild)
    }

    func testVoiceProcessingNeedsThePreferenceAndAnOutputThatAllowsIt() {
        XCTAssertTrue(AudioRecoveryPolicy.shouldEnableVoiceProcessing(aecPreference: true, output: speakers))
        XCTAssertTrue(AudioRecoveryPolicy.shouldEnableVoiceProcessing(aecPreference: true, output: nil))
        XCTAssertFalse(AudioRecoveryPolicy.shouldEnableVoiceProcessing(aecPreference: true, output: razer))
        for output in [speakers, razer, nil] {
            XCTAssertFalse(AudioRecoveryPolicy.shouldEnableVoiceProcessing(aecPreference: false, output: output))
        }
    }
}

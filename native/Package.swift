// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "IppokoApp",
    platforms: [.macOS(.v14)],
    products: [.executable(name: "IppokoApp", targets: ["IppokoApp"])],
    targets: [
        .target(name: "IppokoAudioCore", swiftSettings: [.swiftLanguageMode(.v5)]),
        .target(name: "IppokoAvatarCore", swiftSettings: [.swiftLanguageMode(.v5)]),
        .target(name: "IppokoUpdateCore", swiftSettings: [.swiftLanguageMode(.v5)]),
        .target(name: "IppokoPomodoroCore", swiftSettings: [.swiftLanguageMode(.v5)]),
        .target(name: "IppokoOrbCore", swiftSettings: [.swiftLanguageMode(.v5)]),
        .executableTarget(name: "IppokoApp", dependencies: ["IppokoAudioCore", "IppokoAvatarCore", "IppokoUpdateCore", "IppokoPomodoroCore", "IppokoOrbCore"], path: "Sources/IppokoApp",
                          swiftSettings: [.swiftLanguageMode(.v5)]),
        .testTarget(name: "IppokoAppTests", dependencies: ["IppokoAudioCore", "IppokoApp"], swiftSettings: [.swiftLanguageMode(.v5)]),
        .testTarget(name: "IppokoAvatarTests", dependencies: ["IppokoAvatarCore"], swiftSettings: [.swiftLanguageMode(.v5)]),
        .testTarget(name: "IppokoUpdateTests", dependencies: ["IppokoUpdateCore"], swiftSettings: [.swiftLanguageMode(.v5)]),
        .testTarget(name: "IppokoPomodoroTests", dependencies: ["IppokoPomodoroCore"], swiftSettings: [.swiftLanguageMode(.v5)]),
        .testTarget(name: "IppokoOrbTests", dependencies: ["IppokoOrbCore"], swiftSettings: [.swiftLanguageMode(.v5)]),
    ]
)

// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "IppokoApp",
    platforms: [.macOS(.v14)],
    products: [.executable(name: "IppokoApp", targets: ["IppokoApp"])],
    targets: [
        .target(name: "IppokoAudioCore", swiftSettings: [.swiftLanguageMode(.v5)]),
        .executableTarget(name: "IppokoApp", dependencies: ["IppokoAudioCore"], path: "Sources/IppokoApp",
                          swiftSettings: [.swiftLanguageMode(.v5)]),
        .testTarget(name: "IppokoAppTests", dependencies: ["IppokoAudioCore"], swiftSettings: [.swiftLanguageMode(.v5)]),
    ]
)

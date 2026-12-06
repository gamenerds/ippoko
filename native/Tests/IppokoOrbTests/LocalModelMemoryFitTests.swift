import IppokoOrbCore
import XCTest

final class LocalModelMemoryFitTests: XCTestCase {
    private let gib: Int64 = 1_073_741_824

    private func fit(ram: Int, minRam: Int = 0, utility: Bool = false, currentRam: Int = 5, currentUtility: Bool = true,
                     totalGb: Double, freeGb: Double? = nil) -> LocalModelMemoryFit {
        LocalModelMemoryFit.assess(candidateRamGb: ram, candidateIsUtility: utility, candidateMinRamGb: minRam,
                                   currentRamGb: currentRam, currentIsUtility: currentUtility,
                                   totalRamBytes: Int64(totalGb * Double(gib)), availableRamBytes: freeGb.map { Int64($0 * Double(gib)) })
    }

    func testTheToolsAndVisionModelAlwaysFits() {
        XCTAssertEqual(fit(ram: 5, utility: true, totalGb: 8, freeGb: 0.5), .fits)
    }

    func testAModelTooBigForTheMacIsBlocked() {
        XCTAssertEqual(fit(ram: 15, minRam: 29, totalGb: 16), .blockedTotalRAM(minTotalGb: 29, machineTotalGb: 16))
        XCTAssertEqual(fit(ram: 15, minRam: 29, totalGb: 24), .blockedTotalRAM(minTotalGb: 29, machineTotalGb: 24))
        XCTAssertEqual(fit(ram: 15, minRam: 29, totalGb: 32), .fits)
        XCTAssertEqual(fit(ram: 15, minRam: 29, totalGb: 36), .fits)
    }

    func testAModelOfUnknownSizeIsAllowed() {
        XCTAssertEqual(fit(ram: 0, minRam: 0, totalGb: 8, freeGb: 0.5), .fits)
    }

    func testSwitchingUpWarnsWhenFreeRAMIsShort() {
        XCTAssertEqual(fit(ram: 15, minRam: 29, totalGb: 36, freeGb: 5), .warnLowAvailable(additionalGb: 15, availableGb: 5))
        XCTAssertEqual(fit(ram: 15, minRam: 29, currentRam: 8, currentUtility: false, totalGb: 36, freeGb: 5),
                       .warnLowAvailable(additionalGb: 7, availableGb: 5))
        XCTAssertEqual(fit(ram: 15, minRam: 29, currentRam: 8, currentUtility: false, totalGb: 36, freeGb: 12), .fits)
    }

    func testSwitchingDownNeverWarns() {
        XCTAssertEqual(fit(ram: 8, minRam: 22, currentRam: 15, currentUtility: false, totalGb: 36, freeGb: 1), .fits)
        XCTAssertEqual(fit(ram: 5, utility: true, currentRam: 15, currentUtility: false, totalGb: 36, freeGb: 1), .fits)
    }

    func testMemoryIsShownInTheGBMacsAreSoldIn() {
        XCTAssertEqual(LocalModelMemoryFit.formatMemoryGB(36 * gib), "36 GB")
        XCTAssertEqual(LocalModelMemoryFit.formatMemoryGB(24 * gib), "24 GB")
        XCTAssertEqual(LocalModelMemoryFit.formatMemoryGB(Int64(5.3 * Double(gib))), "5.3 GB")
    }
}

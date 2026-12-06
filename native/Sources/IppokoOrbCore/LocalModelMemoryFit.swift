/// Whether a local voice model fits this Mac: the backend's `min_ram_gb` against total RAM, then what a switch adds against free RAM.
public enum LocalModelMemoryFit: Equatable {
    case fits
    /// Fits this Mac, but free RAM right now is short of what the switch adds plus headroom.
    case warnLowAvailable(additionalGb: Int, availableGb: Double)
    /// This Mac's total RAM can't hold the model next to the tools & vision model, speech, macOS and everyday apps.
    case blockedTotalRAM(minTotalGb: Int, machineTotalGb: Int)

    private static let bytesPerGiB = 1_073_741_824.0

    /// `candidateMinRamGb` 0 = fits any Mac or not sized yet; `availableRamBytes` nil = don't judge free RAM.
    public static func assess(
        candidateRamGb: Int, candidateIsUtility: Bool, candidateMinRamGb: Int,
        currentRamGb: Int, currentIsUtility: Bool,
        totalRamBytes: Int64, availableRamBytes: Int64?, freeHeadroomGb: Double = 2.0
    ) -> LocalModelMemoryFit {
        if candidateIsUtility { return .fits }
        if candidateMinRamGb > 0 && totalRamBytes > 0 {
            let totalGb = Double(totalRamBytes) / bytesPerGiB
            if totalGb < Double(candidateMinRamGb) {
                return .blockedTotalRAM(minTotalGb: candidateMinRamGb, machineTotalGb: Int(totalGb.rounded()))
            }
        }
        guard candidateRamGb > 0, let availableRamBytes else { return .fits }
        let currentExtra = currentIsUtility ? 0 : max(0, currentRamGb)  // the utility model stays loaded either way
        let additional = max(0, candidateRamGb - currentExtra)
        let availableGb = Double(availableRamBytes) / bytesPerGiB
        if additional > 0 && availableGb < Double(additional) + freeHeadroomGb {
            return .warnLowAvailable(additionalGb: additional, availableGb: availableGb)
        }
        return .fits
    }

    /// Binary GB the way macOS sells RAM: 36 GiB is "36 GB", not the "38.7 GB" a decimal formatter shows.
    public static func formatMemoryGB(_ bytes: Int64) -> String {
        let gb = Double(bytes) / bytesPerGiB
        let tenths = (gb * 10).rounded() / 10
        return tenths == tenths.rounded() ? "\(Int(tenths)) GB" : String(format: "%.1f GB", tenths)
    }
}

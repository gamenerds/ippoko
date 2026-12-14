@testable import IppokoApp
import XCTest

final class WakeModelStatusTests: XCTestCase {
    /// The bridge's decoder for `state` messages.
    private func decode(_ json: String) throws -> WakeModelStatus {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return try decoder.decode(WakeModelStatus.self, from: Data(json.utf8))
    }

    private func payload(status: String, tier: String = "", fp: String = "null", sizeKb: Int = 0, training: String = "null",
                         extra: String = "") -> String {
        """
        {\(extra)"name": "Dopa", "status": "\(status)", "tier": "\(tier)", "trained_at": "2026-12-07T13:45:00",
         "holdout_fp_per_hr": \(fp), "size_kb": \(sizeKb),
         "tiers": [
           {"id": "basic", "label": "Basic", "summary": "~11 hrs", "download_mb": 185, "cached": true, "est_minutes": "2–3 min"},
           {"id": "full", "label": "Full", "summary": "2,000 hrs", "download_mb": 17465, "cached": false,
            "est_minutes": "6–12 min + download"}
         ],
         "training": \(training)}
        """
    }

    func testNoModel() throws {
        let wake = try decode(payload(status: "none"))
        XCTAssertEqual(wake.status, .none)
        XCTAssertNil(wake.training)
        XCTAssertNil(wake.holdoutFpPerHr)
        XCTAssertEqual(wake.tiers.map(\.id), ["basic", "full"])
        XCTAssertEqual(wake.tiers[1].estMinutes, "6–12 min + download")
    }

    func testBuiltinModel() throws {
        XCTAssertEqual(try decode(payload(status: "builtin")).status, .builtin)
    }

    func testCustomModel() throws {
        let wake = try decode(payload(status: "custom", tier: "basic", fp: "0.93", sizeKb: 402))
        XCTAssertEqual(wake.status, .custom)
        XCTAssertEqual(wake.trainedAt, "2026-12-07T13:45:00")
        XCTAssertEqual(wake.sizeKb, 402)
        XCTAssertEqual(wake.customDetail, "Basic · 402 KB · <1 ms CPU · 0.93 false wakes/hr")
    }

    func testCustomModelWithoutHoldoutScore() throws {
        XCTAssertEqual(try decode(payload(status: "custom", tier: "full", sizeKb: 402)).customDetail,
                       "Full · 402 KB · <1 ms CPU")
    }

    func testActiveTraining() throws {
        let wake = try decode(payload(status: "none", training: """
            {"tier": "full", "name": "Dopa", "stage": "synthesizing", "detail": "Synthesizing voices...", "progress": 0.42}
            """))
        let training = try XCTUnwrap(wake.training)
        XCTAssertEqual(training, WakeTrainingProgress(tier: "full", name: "Dopa", stage: "synthesizing", detail: "Synthesizing voices...", progress: 0.42))
        XCTAssertEqual(training.stageTitle, "Synthesizing")
    }

    func testAnUnknownStatusReadsAsNone() throws {
        XCTAssertEqual(try decode(payload(status: "onnx_v2")).status, .none)
    }

    func testTrainingDataBytes() throws {
        let wake = try decode(payload(status: "custom", extra: #""training_data_bytes": 17465000000, "#))
        XCTAssertEqual(wake.trainingDataBytes, 17_465_000_000)
        XCTAssertEqual(wake.trainingDataLabel, "17.5 GB")
        XCTAssertEqual(WakeModelStatus(name: "Dopa", status: .none, tier: "", trainedAt: "", holdoutFpPerHr: nil, sizeKb: 0, tiers: [],
                                       training: nil, trainingDataBytes: 185_000_000).trainingDataLabel, "185 MB")
    }

    func testTrainingDataBytesDefaultsToZeroFromAnOlderBackend() throws {
        XCTAssertEqual(try decode(payload(status: "none")).trainingDataBytes, 0)
    }

    func testDownloadLabel() throws {
        let tiers = try decode(payload(status: "none")).tiers
        XCTAssertEqual(tiers[0].downloadLabel, "Already downloaded")
        XCTAssertEqual(tiers[1].downloadLabel, "~17.5 GB download")
        XCTAssertEqual(WakeTrainTierOption.defaults[0].downloadLabel, "~185 MB download")
    }
}

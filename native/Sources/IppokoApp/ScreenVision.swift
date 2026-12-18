// Adapted from Benson (MIT, Kenvero): Sources/Jarvis/Hands/ScreenVisionEngine.swift and Sources/Jarvis/Security/PrivacyRedactor.swift
import AppKit
import ApplicationServices
import CoreGraphics
import ScreenCaptureKit
import Vision

/// Text read from a picture of the screen, in global points, top left origin.
struct OCRHit: Equatable {
    let text: String, center: CGPoint, box: CGRect, confidence: Float
}

enum OCRMatcher {
    /// A line that says just that comes before one that only contains it, then the one nearest to `nearPoint`.
    static func selectBest(_ candidates: [(hit: OCRHit, isExact: Bool)], nearPoint: CGPoint?) -> OCRHit? {
        let exact = candidates.filter(\.isExact), pool = (exact.isEmpty ? candidates : exact).map(\.hit)
        guard let nearPoint else { return pool.max { $0.confidence < $1.confidence } }
        func distance(_ hit: OCRHit) -> CGFloat { hypot(hit.center.x - nearPoint.x, hit.center.y - nearPoint.y) }
        return pool.min { a, b in abs(distance(a) - distance(b)) > 1 ? distance(a) < distance(b) : a.confidence > b.confidence }
    }

    static func search(_ observations: [VNRecognizedTextObservation], query: String, logicalBounds: CGRect,
                       in windowFrame: CGRect? = nil, nearPoint: CGPoint? = nil) -> OCRHit? {
        let wanted = normalized(query)
        guard !wanted.isEmpty else { return nil }
        var candidates: [(hit: OCRHit, isExact: Bool)] = []
        for observation in observations {
            guard let top = observation.topCandidates(1).first else { continue }
            let trimmed = top.string.trimmingCharacters(in: .whitespacesAndNewlines)
            // Exact line only: a harmless word such as "Cancel" must never click inside "Cancel Order".
            guard normalized(trimmed) == wanted else { continue }
            let box = global(observation.boundingBox, in: logicalBounds)
            let center = CGPoint(x: box.midX, y: box.midY)
            if let windowFrame, !windowFrame.isEmpty, !windowFrame.contains(center) { continue }
            candidates.append((OCRHit(text: trimmed, center: center, box: box, confidence: top.confidence), true))
        }
        return selectBest(candidates, nearPoint: nearPoint)
    }

    private static func normalized(_ text: String) -> String {
        text.trimmingCharacters(in: .whitespacesAndNewlines).replacingOccurrences(of: "…", with: "")
            .replacingOccurrences(of: "...", with: "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }

    /// Vision counts from the bottom left, from 0 to 1.
    static func global(_ box: CGRect, in bounds: CGRect) -> CGRect {
        CGRect(x: bounds.minX + box.minX * bounds.width, y: bounds.minY + (1 - box.maxY) * bounds.height,
               width: box.width * bounds.width, height: box.height * bounds.height)
    }
}

/// Says when the screen stopped changing after an action.
struct SettleTracker {
    enum Status: Equatable { case waiting, settled }

    var changeThreshold = 2
    /// How long it must hold still after a change, and when nothing changed at all.
    var postChangeQuietMs = 160, noChangeQuietMs: Int
    private var stable: (hash: UInt64, sinceMs: Int)?
    private var sawChange = false

    /// Written out because before Swift 6.4 the private properties make the automatic one private too.
    init(noChangeQuietMs: Int = 320) { self.noChangeQuietMs = noChangeQuietMs }

    mutating func observe(hash: UInt64, elapsedMs: Int) -> Status {
        guard let stable else {
            self.stable = (hash, elapsedMs)
            return .waiting
        }
        if ScreenVision.hammingDistance(hash, stable.hash) > changeThreshold {
            (self.stable, sawChange) = ((hash, elapsedMs), true)
            return .waiting
        }
        return elapsedMs - stable.sinceMs >= (sawChange ? postChangeQuietMs : noChangeQuietMs) ? .settled : .waiting
    }
}

/// Looks at the picture on the screen. Each call blocks, so never on the main thread.
enum ScreenVision {
    /// Bright and dark on a 9 by 8 grid: pictures that look alike differ in few bits.
    static func computeDHash(_ image: CGImage) -> UInt64 {
        var pixels = [UInt8](repeating: 0, count: 72)
        let drawn = pixels.withUnsafeMutableBytes { buffer in
            let context = CGContext(data: buffer.baseAddress, width: 9, height: 8, bitsPerComponent: 8, bytesPerRow: 9,
                                    space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue)
            context?.interpolationQuality = .medium
            context?.draw(image, in: CGRect(x: 0, y: 0, width: 9, height: 8))
            return context != nil
        }
        guard drawn else { return 0 }
        return (0..<64).reduce(0) { hash, bit in
            let at = bit / 8 * 9 + bit % 8
            return pixels[at] > pixels[at + 1] ? hash | 1 << UInt64(bit) : hash
        }
    }

    static func hammingDistance(_ a: UInt64, _ b: UInt64) -> Int { (a ^ b).nonzeroBitCount }

    // MARK: Reading

    static func findText(_ query: String, in image: CGImage, logicalBounds: CGRect, windowFrame: CGRect? = nil, nearPoint: CGPoint? = nil) throws -> OCRHit? {
        let request = VNRecognizeTextRequest()
        request.recognitionLevel = .accurate
        request.usesLanguageCorrection = true
        try VNImageRequestHandler(cgImage: image).perform([request])
        return OCRMatcher.search(request.results ?? [], query: query, logicalBounds: logicalBounds, in: windowFrame, nearPoint: nearPoint)
    }

    /// macOS builds its text reader the first time an app uses it, which takes about half a minute.
    private static let reader: DispatchGroup = {
        let group = DispatchGroup()
        DispatchQueue.global(qos: .utility).async(group: group) {
            let blank = CGContext(data: nil, width: 64, height: 64, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpaceCreateDeviceGray(),
                                  bitmapInfo: CGImageAlphaInfo.none.rawValue)?.makeImage()
            if let blank { _ = try? findText("a", in: blank, logicalBounds: .zero) }
        }
        return group
    }()

    /// Has that done ahead of the first click.
    static func prepareToRead() { _ = reader }

    static func findTextOnScreen(_ query: String, preferredWindowFrame: CGRect?, cursorPoint: CGPoint?, deadline: Date = Date().addingTimeInterval(3)) throws -> OCRHit? {
        let readyWait = min(2.0, max(0.0, deadline.timeIntervalSinceNow))
        guard readyWait > 0, reader.wait(timeout: .now() + readyWait) == .success else {
            throw MacFailure(error: .notFound, detail: "macOS is still preparing to read text")
        }
        let (image, bounds) = try captureDisplayImage(preferredWindowFrame: preferredWindowFrame, cursorPoint: cursorPoint, maxWidth: 1600, deadline: deadline)
        let near = preferredWindowFrame.map { CGPoint(x: $0.midX, y: $0.midY) } ?? cursorPoint
        return try findText(query, in: image, logicalBounds: bounds, windowFrame: preferredWindowFrame, nearPoint: near)
    }

    /// Returns once the screen holds still, or after `maxMs`.
    static func waitForSettle(maxMs: Int, preferredWindowFrame: CGRect?, cursorPoint: CGPoint?, deadline: Date) throws {
        let clampedMs = min(max(maxMs, 100), 4000)
        let start = Date(), end = min(deadline, start.addingTimeInterval(Double(clampedMs) / 1000))
        let view = try DisplayView(preferredWindowFrame: preferredWindowFrame, cursorPoint: cursorPoint, maxWidth: 256, deadline: end)
        var tracker = SettleTracker(noChangeQuietMs: clampedMs >= 2000 ? 800 : 320)
        while Date() < end {
            let shot = Date(), hash = computeDHash(try view.capture(until: end))
            if tracker.observe(hash: hash, elapsedMs: Int(shot.timeIntervalSince(start) * 1000)) == .settled { return }
            Thread.sleep(forTimeInterval: max(0, min(end, shot.addingTimeInterval(0.08)).timeIntervalSinceNow))
        }
    }

    // MARK: Capturing

    static func captureDisplayImage(preferredWindowFrame: CGRect?, cursorPoint: CGPoint?, maxWidth: Int,
                                    deadline: Date = Date().addingTimeInterval(3)) throws -> (image: CGImage, logicalBounds: CGRect) {
        let view = try DisplayView(preferredWindowFrame: preferredWindowFrame, cursorPoint: cursorPoint, maxWidth: maxWidth, deadline: deadline)
        return (try view.capture(until: deadline), view.bounds)
    }

    /// The display the window is on, else the one with the cursor, else the main one, whose corner is the origin.
    static func pickDisplay(_ displays: [CGRect], window: CGRect?, cursor: CGPoint?) -> Int? {
        func holding(_ point: CGPoint) -> Int? { displays.firstIndex { $0.contains(point) } }
        func area(_ i: Int, _ window: CGRect) -> CGFloat {
            let shared = displays[i].intersection(window)
            return shared.width * shared.height
        }
        func overlapping(_ window: CGRect) -> Int? {
            displays.indices.filter { area($0, window) > 0 }.max { area($0, window) < area($1, window) }
        }
        return window.flatMap { holding(CGPoint(x: $0.midX, y: $0.midY)) ?? overlapping($0) } ?? cursor.flatMap(holding)
            ?? holding(.zero) ?? displays.indices.first
    }

    /// Keeps the shape of the display, or ScreenCaptureKit adds bars that shift every point.
    static func pixelSize(_ display: CGSize, scale: CGFloat, maxWidth: Int) -> (width: Int, height: Int) {
        let width = min(display.width * scale, CGFloat(maxWidth)).rounded()
        return (Int(width), max(1, Int((width * display.height / display.width).rounded())))
    }

    /// One display without the apps Ippoko keeps out of, itself among them.
    private struct DisplayView {
        let bounds: CGRect
        private let filter: SCContentFilter, configuration = SCStreamConfiguration()

        init(preferredWindowFrame: CGRect?, cursorPoint: CGPoint?, maxWidth: Int, deadline: Date) throws {
            let content = try ScreenVision.wait(until: deadline) {
                SCShareableContent.getExcludingDesktopWindows(false, onScreenWindowsOnly: true, completionHandler: $0)
            }
            guard let i = pickDisplay(content.displays.map(\.frame), window: preferredWindowFrame, cursor: cursorPoint) else {
                throw MacFailure(error: .failed, detail: "no display")
            }
            let hidden = content.applications.filter { PrivacyShield.isProtected(appName: $0.applicationName, bundleID: $0.bundleIdentifier) }
            bounds = content.displays[i].frame
            filter = SCContentFilter(display: content.displays[i], excludingApplications: hidden, exceptingWindows: [])
            (configuration.width, configuration.height) = pixelSize(bounds.size, scale: CGFloat(filter.pointPixelScale), maxWidth: maxWidth)
            configuration.scalesToFit = true
            configuration.showsCursor = false
        }

        func capture(until deadline: Date) throws -> CGImage {
            try ScreenVision.wait(until: deadline) { SCScreenshotManager.captureImage(contentFilter: filter, configuration: configuration, completionHandler: $0) }
        }
    }

    /// Gives up at `deadline` (at most 3 s), so one lost answer can't overrun the request or stall the queue.
    private static func wait<T>(until deadline: Date, _ start: (@escaping (T?, Error?) -> Void) -> Void) throws -> T {
        let remaining = min(3.0, deadline.timeIntervalSinceNow)
        guard remaining > 0 else { throw MacFailure(error: .failed, detail: "too late") }
        let done = DispatchSemaphore(value: 0)
        var answer: Result<T, Error>?
        start { value, error in
            answer = value.map(Result.success) ?? .failure(error ?? MacFailure(error: .failed, detail: "no picture"))
            done.signal()
        }
        guard done.wait(timeout: .now() + remaining) == .success, let answer else {
            throw MacFailure(error: .failed, detail: "the screen capture didn't answer")
        }
        return try answer.get()
    }
}

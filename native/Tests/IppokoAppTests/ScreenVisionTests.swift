@testable import IppokoApp
import AppKit
import XCTest

final class ScreenVisionTests: XCTestCase {
    // MARK: Choosing among what was read

    private func hit(_ x: CGFloat, confidence: Float = 1) -> OCRHit {
        OCRHit(text: "Send", center: CGPoint(x: x, y: 0), box: .zero, confidence: confidence)
    }

    func testALineThatSaysJustThatComesFirst() {
        let near = hit(0), exact = hit(500, confidence: 0.3)
        XCTAssertEqual(OCRMatcher.selectBest([(near, false), (exact, true)], nearPoint: .zero), exact)
        XCTAssertNil(OCRMatcher.selectBest([], nearPoint: .zero))
    }

    func testThenTheNearestAndOfTwoInOnePlaceTheClearest() {
        let blurred = hit(100, confidence: 0.4), clear = hit(100.5, confidence: 0.9), far = hit(300)
        XCTAssertEqual(OCRMatcher.selectBest([(far, true), (blurred, true), (clear, true)], nearPoint: .zero), clear)
        XCTAssertEqual(OCRMatcher.selectBest([(blurred, true), (far, true), (clear, true)], nearPoint: nil), far)
    }

    func testFindsWholeWordsOnly() {
        func found(_ query: String, _ line: String) -> [String] { OCRMatcher.places(of: query, in: line).map { String(line[$0]) } }
        XCTAssertEqual(found("ok", "OK, Book or ok"), ["OK", "ok"])
        XCTAssertEqual(found("end", "Send"), [])
        XCTAssertEqual(found("Export as PDF", "3. export as pdf…"), ["export as pdf"])
        XCTAssertEqual(found("設定", "詳細設定を開く"), ["設定"])
        XCTAssertEqual(found("", "Send"), [])
    }

    // MARK: Reading a real picture

    private static let size = CGSize(width: 1000, height: 600)

    /// Dark text on white, each label with its top left corner at the point.
    private func picture(_ labels: [(String, CGPoint)]) throws -> CGImage {
        let context = try XCTUnwrap(CGContext(data: nil, width: Int(Self.size.width), height: Int(Self.size.height), bitsPerComponent: 8, bytesPerRow: 0,
                                              space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        NSGraphicsContext.current = NSGraphicsContext(cgContext: context, flipped: false)
        defer { NSGraphicsContext.current = nil }
        NSColor.white.setFill()
        CGRect(origin: .zero, size: Self.size).fill()
        for (text, corner) in labels {
            let shown = NSAttributedString(string: text, attributes: [.font: NSFont.systemFont(ofSize: 26), .foregroundColor: NSColor.black])
            shown.draw(at: CGPoint(x: corner.x, y: Self.size.height - corner.y - shown.size().height))
        }
        return try XCTUnwrap(context.makeImage())
    }

    func testFindsTextInAPictureAndWhereItIsOnTheScreen() throws {
        let image = try picture([("Send later", CGPoint(x: 60, y: 40)), ("Send", CGPoint(x: 700, y: 480)), ("Export as PDF", CGPoint(x: 60, y: 300)),
                                 ("Bookmarks", CGPoint(x: 500, y: 150))])
        // A second display at half the size, up and to the right of the main one.
        let display = CGRect(x: 1920, y: -200, width: 500, height: 300)
        func find(_ query: String, near: CGPoint? = nil) throws -> OCRHit? {
            try ScreenVision.findText(query, in: image, logicalBounds: display, nearPoint: near)
        }
        func isAt(_ hit: OCRHit?, x: ClosedRange<CGFloat>, y: ClosedRange<CGFloat>) -> Bool {
            hit.map { x.contains(($0.center.x - display.minX) * 2) && y.contains(($0.center.y - display.minY) * 2) } ?? false
        }
        let send = try find("send", near: display.origin)
        XCTAssertEqual(send?.text, "Send")
        XCTAssertTrue(isAt(send, x: 700...760, y: 480...512), "\(String(describing: send))")
        let export = try find("export as pdf")
        XCTAssertEqual(export?.text, "Export as PDF")
        XCTAssertTrue(isAt(export, x: 100...200, y: 300...332), "\(String(describing: export))")
        let later = try find("later")
        XCTAssertTrue(isAt(later, x: 125...185, y: 40...72), "the word, not the middle of its line: \(String(describing: later))")
        XCTAssertNil(try find("book"), "a part of a word")
        XCTAssertNil(try find("Delete"))
    }

    func testOfTwoAlikeTheNearestIsFound() throws {
        let image = try picture([("Reply", CGPoint(x: 60, y: 60)), ("Reply", CGPoint(x: 800, y: 500))])
        let bounds = CGRect(origin: .zero, size: Self.size)
        XCTAssertLessThan(try XCTUnwrap(ScreenVision.findText("Reply", in: image, logicalBounds: bounds, nearPoint: .zero)).center.x, 200)
        XCTAssertGreaterThan(try XCTUnwrap(ScreenVision.findText("Reply", in: image, logicalBounds: bounds, nearPoint: CGPoint(x: 1000, y: 600))).center.x, 750)
    }

    // MARK: Holding still

    func testPicturesThatLookAlikeHaveCloseHashes() throws {
        let empty = try picture([]), one = try picture([("Inbox", CGPoint(x: 60, y: 60))])
        let page = try picture((0..<12).map { ("A line of text \($0)", CGPoint(x: 80 * ($0 % 5), y: 45 * $0)) })
        XCTAssertEqual(ScreenVision.computeDHash(page), ScreenVision.computeDHash(page))
        XCTAssertGreaterThan(ScreenVision.hammingDistance(ScreenVision.computeDHash(empty), ScreenVision.computeDHash(page)), 2)
        XCTAssertGreaterThan(ScreenVision.hammingDistance(ScreenVision.computeDHash(one), ScreenVision.computeDHash(page)), 2)
        XCTAssertEqual(ScreenVision.hammingDistance(0b1011, 0b0010), 2)
        XCTAssertEqual(ScreenVision.hammingDistance(0, .max), 64)
    }

    /// When it settles, given the hash at each time; nil when it doesn't.
    private func settles(_ hashes: [(ms: Int, hash: UInt64)]) -> Int? {
        var tracker = SettleTracker()
        return hashes.first { tracker.observe(hash: $0.hash, elapsedMs: $0.ms) == .settled }?.ms
    }

    func testAScreenThatNeverChangedSettlesLater() {
        XCTAssertEqual(settles(stride(from: 0, through: 800, by: 80).map { ($0, 7) }), 320)
        XCTAssertEqual(settles([(50, 7), (320, 7), (370, 7)]), 370, "counted from the first look")
    }

    func testAfterAChangeItSettlesOnceItHoldsStill() {
        XCTAssertEqual(settles([(0, 0), (80, 0xFF), (160, 0xFF), (240, 0xFF)]), 240)
        XCTAssertEqual(settles([(0, 0), (80, 0xFF), (160, 0xFF00), (240, 0xFF00), (320, 0xFF00)]), 320, "each change starts it over")
        XCTAssertNil(settles(stride(from: 0, through: 4000, by: 80).map { ($0, $0 % 160 == 0 ? 0 : 0xFF) }), "a video")
    }

    func testABlinkingCursorIsNoChange() {
        XCTAssertEqual(settles([(0, 0), (80, 0b11), (160, 0), (240, 0b11), (320, 0)]), 320)
        XCTAssertEqual(settles([(0, 0), (80, 0b111), (160, 0b111), (240, 0b111)]), 240, "three bits are one")
    }

    // MARK: Which display, and how big

    func testLooksAtTheDisplayTheWindowIsOn() {
        let left = CGRect(x: -1000, y: 0, width: 1000, height: 800), main = CGRect(x: 0, y: 0, width: 1500, height: 900)
        func pick(_ window: CGRect?, _ cursor: CGPoint?) -> Int? { ScreenVision.pickDisplay([left, main], window: window, cursor: cursor) }
        let onMain = CGPoint(x: 10, y: 10)
        XCTAssertEqual(pick(CGRect(x: -600, y: 0, width: 800, height: 600), onMain), 0, "most of it is there")
        XCTAssertEqual(pick(CGRect(x: -100, y: 700, width: 400, height: 2000), onMain), 1, "its middle is on neither")
        XCTAssertEqual(pick(CGRect(x: 9000, y: 0, width: 10, height: 10), CGPoint(x: -5, y: 5)), 0, "the window is nowhere")
        XCTAssertEqual(pick(nil, CGPoint(x: -5, y: 5)), 0)
        XCTAssertEqual(pick(nil, nil), 1, "the main one")
        XCTAssertNil(ScreenVision.pickDisplay([], window: nil, cursor: onMain))
    }

    func testAPictureKeepsTheShapeOfItsDisplay() {
        func size(_ width: CGFloat, _ height: CGFloat, scale: CGFloat, maxWidth: Int) -> [Int] {
            let size = ScreenVision.pixelSize(CGSize(width: width, height: height), scale: scale, maxWidth: maxWidth)
            return [size.width, size.height]
        }
        XCTAssertEqual(size(1512, 982, scale: 2, maxWidth: 1600), [1600, 1039])
        XCTAssertEqual(size(1280, 800, scale: 1, maxWidth: 1600), [1280, 800], "never bigger than the display")
        XCTAssertEqual(size(1080, 1920, scale: 1, maxWidth: 256), [256, 455])
    }
}

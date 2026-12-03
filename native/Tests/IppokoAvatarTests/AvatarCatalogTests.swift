import IppokoAvatarCore
import XCTest

final class AvatarCatalogTests: XCTestCase {
    private var folder: URL!

    override func setUpWithError() throws {
        folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString).appendingPathComponent("Avatars")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    }

    override func tearDown() { try? FileManager.default.removeItem(at: folder.deletingLastPathComponent()) }

    private func outfit(_ id: String, model: String? = nil) -> [String: Any] {
        ["id": id, "name": id.capitalized, "model": model ?? "\(id).vrm", "preview": "\(id).png"]
    }

    private func character(_ id: String, _ outfits: [[String: Any]], above: Double = 0.2) -> [String: Any] {
        ["id": id, "name": id.capitalized, "framing": ["above": above, "below": 0.3], "outfits": outfits]
    }

    private func catalog(_ characters: [[String: Any]], files: [String] = ["a.vrm", "a.png", "b.vrm", "b.png", "c.vrm", "c.png"]) throws -> AvatarCatalog {
        for file in files { try Data([1]).write(to: folder.appendingPathComponent(file)) }
        try JSONSerialization.data(withJSONObject: ["characters": characters]).write(to: folder.appendingPathComponent("catalog.json"))
        return try AvatarCatalog(directory: folder)
    }

    func testSavedLookIsWornAgain() throws {
        let catalog = try catalog([character("mia", [outfit("a"), outfit("b")]), character("leo", [outfit("c")])])
        for look in catalog.characters.flatMap(\.looks) { XCTAssertEqual(catalog.look(look.key), look) }
        XCTAssertEqual(catalog.look("mia/b").outfit.model, "b.vrm")
    }

    func testMissingLookFallsBackToTheSameCharacterThenTheFirst() throws {
        let catalog = try catalog([character("mia", [outfit("a"), outfit("b")]), character("leo", [outfit("c")])])
        XCTAssertEqual(catalog.look("leo/retired").key, "leo/c")
        XCTAssertEqual(catalog.look("leo").key, "leo/c")
        XCTAssertEqual(catalog.look("gone/b").key, "mia/b")
        XCTAssertEqual(catalog.look("").key, "mia/a")
    }

    func testFirstStartupWearsARandomOutfitOfTheFirstCharacter() throws {
        let catalog = try catalog([character("mia", [outfit("a"), outfit("b")]), character("leo", [outfit("c")])])
        XCTAssertEqual(Set((0..<200).map { _ in catalog.startupLook(saved: "") }), ["mia/a", "mia/b"])
    }

    func testLaterStartupsKeepTheSavedLook() throws {
        let catalog = try catalog([character("mia", [outfit("a"), outfit("b")]), character("leo", [outfit("c")])])
        for saved in ["mia/b", "leo/c", "leo/retired", "gone/b"] { XCTAssertEqual(catalog.startupLook(saved: saved), saved) }
    }

    func testBrokenCatalogsAreRejected() throws {
        func assertInvalid(_ expected: AvatarCatalog.Invalid, _ characters: [[String: Any]], line: UInt = #line) {
            XCTAssertThrowsError(try catalog(characters), line: line) { XCTAssertEqual($0 as? AvatarCatalog.Invalid, expected, line: line) }
        }
        assertInvalid(.noCharacters, [])
        assertInvalid(.noOutfits(character: "mia"), [character("mia", [])])
        assertInvalid(.duplicateId("a"), [character("mia", [outfit("a"), outfit("a")])])
        assertInvalid(.badId("x/y"), [character("x/y", [outfit("a")])])
        assertInvalid(.badFraming(character: "mia"), [character("mia", [outfit("a")], above: 0)])
        assertInvalid(.missingFile("nope.vrm"), [character("mia", [outfit("a", model: "nope.vrm")])])
    }

    func testFilesOutsideTheCatalogAreNotServed() throws {
        let catalog = try catalog([character("mia", [outfit("a")])])
        try Data([1]).write(to: folder.deletingLastPathComponent().appendingPathComponent("secret"))
        XCTAssertNotNil(catalog.file("a.vrm"))
        XCTAssertNil(catalog.file("../secret"))
        XCTAssertNil(catalog.file(""))
    }

    private func bundledCatalog() throws -> AvatarCatalog {
        try AvatarCatalog(directory: URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("../../Resources/Avatars"))
    }

    func testMaleSamplesHoodieIsNowSakuradaFumiriyas() throws {
        let catalog = try bundledCatalog()
        for saved in ["hairsample-male/hoodie", "hairsample-male"] {
            XCTAssertEqual(catalog.look(saved).key, "fumiriya/hoodie")
            XCTAssertEqual(catalog.startupLook(saved: saved), "fumiriya/hoodie")
        }
        XCTAssertEqual(catalog.startupLook(saved: "fumiriya/school"), "fumiriya/school")
    }

    func testBundledCatalogHasEveryCharacterAndOutfit() throws {
        let catalog = try bundledCatalog()
        XCTAssertTrue(catalog.startupLook(saved: "").hasPrefix("shino/"))
        XCTAssertEqual(catalog.characters.map(\.id), ["shino", "darkness", "vita", "victoria", "fumiriya"])
        let looks = catalog.characters.flatMap(\.looks)
        XCTAssertEqual(looks.map(\.key), ["shino/school", "shino/coat", "shino/hoodie", "shino/track", "shino/stage", "shino/apron",
                                          "darkness/coat", "vita/cyber", "victoria/dress", "fumiriya/school", "fumiriya/hoodie"])
        for path in [\AvatarCatalog.Outfit.model, \.preview] {
            XCTAssertEqual(Set(try looks.map { try Data(contentsOf: XCTUnwrap(catalog.file($0.outfit[keyPath: path]))) }).count, looks.count)
        }
        for look in looks {
            let model = try Data(contentsOf: XCTUnwrap(catalog.file(look.outfit.model)))
            XCTAssertEqual(model.prefix(4), Data("glTF".utf8))
            let projectDesigns = ["shino/hoodie", "shino/track", "shino/stage"]
            let licenseMarker = projectDesigns.contains(look.key)
                ? #""otherLicenseUrl":"https://github.com/gamenerds/ippoko/blob/main/LICENSE""#
                : #""licenseName":"CC0""#
            XCTAssertNotNil(model.range(of: Data(licenseMarker.utf8)), "\(look.key) lost its license")
        }
    }
}

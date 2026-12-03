import Foundation

/// The characters in `Resources/Avatars/catalog.json`. A character owns its outfits, and an outfit is one finished VRM
/// file, so exactly one outfit is ever worn and adding either is a data change.
public struct AvatarCatalog: Equatable {
    public struct Outfit: Decodable, Equatable, Identifiable {
        public let id, name: String
        /// Paths relative to the catalog's folder.
        public let model, preview: String
    }

    /// Metres shown above and below the head bone. It belongs to the character so the face stays put between outfits.
    public struct Framing: Decodable, Equatable {
        public let above, below: Double
    }

    public struct Character: Decodable, Equatable, Identifiable {
        public let id, name: String
        public let framing: Framing
        public let outfits: [Outfit]
        public var looks: [Look] { outfits.map { Look(character: self, outfit: $0) } }
    }

    /// What is worn. `key` is the form that gets saved.
    public struct Look: Equatable, Identifiable {
        public let character: Character
        public let outfit: Outfit
        public var key: String { "\(character.id)/\(outfit.id)" }
        public var id: String { key }
    }

    public enum Invalid: Error, Equatable {
        case noCharacters
        case noOutfits(character: String)
        case badId(String)
        case duplicateId(String)
        case badFraming(character: String)
        case missingFile(String)
    }

    public let directory: URL
    public let characters: [Character]

    public init(directory: URL) throws {
        struct File: Decodable { let characters: [Character] }
        self.directory = directory.standardizedFileURL
        characters = try JSONDecoder().decode(File.self, from: Data(contentsOf: directory.appendingPathComponent("catalog.json"))).characters
        try validate()
    }

    private func validate() throws {
        guard !characters.isEmpty else { throw Invalid.noCharacters }
        func checkIds(_ ids: [String]) throws {
            for (i, id) in ids.enumerated() {
                if id.isEmpty || id.contains("/") { throw Invalid.badId(id) }
                if ids[..<i].contains(id) { throw Invalid.duplicateId(id) }
            }
        }
        try checkIds(characters.map(\.id))
        for character in characters {
            guard !character.outfits.isEmpty else { throw Invalid.noOutfits(character: character.id) }
            guard character.framing.above > 0, character.framing.below > 0 else { throw Invalid.badFraming(character: character.id) }
            try checkIds(character.outfits.map(\.id))
            for path in character.outfits.flatMap({ [$0.model, $0.preview] }) where file(path) == nil { throw Invalid.missingFile(path) }
        }
    }

    /// Former characters that are now an outfit of another one. Their looks may still be saved.
    private static let mergedCharacters = ["hairsample-male": "fumiriya/hoodie"]

    private static func currentKey(_ saved: String) -> String {
        mergedCharacters[String(saved.prefix { $0 != "/" })] ?? saved
    }

    /// The look saved as `key`, or the closest one that still exists.
    public func look(_ key: String) -> Look {
        let ids = Self.currentKey(key).split(separator: "/", maxSplits: 1).map(String.init)
        let character = characters.first { $0.id == ids.first } ?? characters[0]
        return Look(character: character, outfit: character.outfits.first { $0.id == ids.last } ?? character.outfits[0])
    }

    /// The key to save at startup: `saved`, or one of the first character's outfits at random if none was ever saved. A merged
    /// character's key becomes its new one. Any other key the catalog no longer has is kept, and `look(_:)` finds its stand-in.
    public func startupLook(saved: String) -> String {
        saved.isEmpty ? characters[0].looks.randomElement()!.key : Self.currentKey(saved)
    }

    /// An existing file inside the catalog's folder, or nil.
    public func file(_ path: String) -> URL? {
        let url = directory.appendingPathComponent(path).standardizedFileURL
        var isFolder: ObjCBool = false
        guard url.path.hasPrefix(directory.path + "/"), FileManager.default.fileExists(atPath: url.path, isDirectory: &isFolder),
              !isFolder.boolValue else { return nil }
        return url
    }
}

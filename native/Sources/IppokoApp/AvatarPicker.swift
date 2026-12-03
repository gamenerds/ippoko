import IppokoAvatarCore
import SwiftUI

/// One card per character, and below them one per finished outfit of the current character. A character with a single
/// look has no outfits to choose from.
struct AvatarPicker: View {
    let catalog: AvatarCatalog
    @Binding var look: String
    @Environment(\.isEnabled) private var isEnabled

    var body: some View {
        let current = catalog.look(look)
        LabeledContent("Character") {
            grid(catalog.characters) { option in
                card(option.name, preview: option.outfits[0].preview, selected: option == current.character) {
                    if option != current.character { look = option.looks[0].key }
                }
            }
        }
        if current.character.outfits.count > 1 {
            LabeledContent("\(current.character.name)'s outfit") {
                grid(current.character.looks) { option in
                    card(option.outfit.name, preview: option.outfit.preview, selected: option == current) { look = option.key }
                }
            }
        }
    }

    private func grid<Option: Identifiable>(_ options: [Option], @ViewBuilder card: @escaping (Option) -> some View) -> some View {
        LazyVGrid(columns: Array(repeating: GridItem(.fixed(104), spacing: 10), count: 3), alignment: .trailing, spacing: 10) {
            ForEach(options, content: card)
        }
        .opacity(isEnabled ? 1 : 0.5)
    }

    private func card(_ name: String, preview: String, selected: Bool, choose: @escaping () -> Void) -> some View {
        Button(action: choose) {
            VStack(spacing: 4) {
                if let image = catalog.file(preview).flatMap(NSImage.init(contentsOf:)) {
                    Image(nsImage: image).resizable().interpolation(.high).scaledToFit().frame(width: 92, height: 92)
                }
                Text(name).font(.caption).foregroundStyle(.primary).lineLimit(1).minimumScaleFactor(0.8)
            }
            .padding(6)
            .background(Color.primary.opacity(selected ? 0.1 : 0.04), in: RoundedRectangle(cornerRadius: 10))
            .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(selected ? Color.accentColor : Color.primary.opacity(0.12), lineWidth: selected ? 2 : 1))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(name)
        .accessibilityAddTraits(selected ? .isSelected : [])
    }
}

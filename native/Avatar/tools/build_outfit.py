#!/usr/bin/env python3
"""Build one finished outfit VRM from pixiv VRoid sample models.

A character keeps its own face, hair, skeleton and expressions. An outfit donor supplies the body and clothing meshes,
which are moved onto the character's skeleton bone by bone. Without a donor the character's own clothes are kept.
Either way the result is a normal VRM 0.x file, slimmed for a bust a couple of hundred points tall.

    uv run python native/Avatar/tools/build_outfit.py character.vrm out.vrm --title "Shino - School" [--outfit donor.vrm]
"""
import argparse
import copy
import io
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image

COMPONENT = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
MAX_TEXTURE, MAX_DETAIL_TEXTURE = 1024, 512


class Vrm:
    def __init__(self, path: Path):
        data = path.read_bytes()
        size = struct.unpack("<I", data[12:16])[0]
        self.json, self.blob = json.loads(data[20 : 20 + size]), data[28 + size :]
        self.ext = self.json["extensions"]["VRM"]

    def view(self, index: int) -> bytes:
        v = self.json["bufferViews"][index]
        start = v.get("byteOffset", 0)
        return self.blob[start : start + v["byteLength"]]

    def array(self, index: int) -> np.ndarray:
        a = self.json["accessors"][index]
        v = self.json["bufferViews"][a["bufferView"]]
        kind, width = np.dtype(COMPONENT[a["componentType"]]), WIDTH[a["type"]]
        start = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        if v.get("byteStride", kind.itemsize * width) != kind.itemsize * width:
            raise SystemExit("interleaved vertex data is not supported")
        return np.frombuffer(self.blob, kind, a["count"] * width, start).reshape(a["count"], width)

    def image(self, index: int) -> Image.Image:
        return Image.open(io.BytesIO(self.view(self.json["images"][index]["bufferView"])))

    def rest_positions(self) -> list[np.ndarray]:
        """World rest position of every node. VRM 0.x rest poses have no rotation or scale."""
        nodes = self.json["nodes"]
        parents = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}

        def world(i: int) -> np.ndarray:
            here = np.array(nodes[i].get("translation", [0, 0, 0]), dtype=np.float64)
            return here + world(parents[i]) if i in parents else here

        return [world(i) for i in range(len(nodes))]


class Output:
    """Collects the accessors and images that are actually used."""

    def __init__(self):
        self.blob, self.views, self.accessors, self.seen = bytearray(), [], [], {}

    def add_view(self, data: bytes, target: int | None = None) -> int:
        self.blob += b"\0" * (-len(self.blob) % 4)
        view = {"buffer": 0, "byteOffset": len(self.blob), "byteLength": len(data)}
        if target:
            view["target"] = target
        self.blob += data
        self.views.append(view)
        return len(self.views) - 1

    def add(self, values: np.ndarray, target: int | None = None) -> int:
        component = next(k for k, v in COMPONENT.items() if v == values.dtype)
        kind = next(k for k, v in WIDTH.items() if v == values.shape[1])
        accessor = {"bufferView": self.add_view(values.tobytes(), target), "componentType": component, "count": len(values), "type": kind}
        if kind == "VEC3":
            accessor |= {"min": values.min(0).tolist(), "max": values.max(0).tolist()}
        self.accessors.append(accessor)
        return len(self.accessors) - 1

    def copy(self, source: Vrm, index: int, key: str = "", change=None, target: int | None = 34962) -> int:
        """Copies an accessor once, however many primitives share it."""
        slot = (id(source), index, key)
        if slot not in self.seen:
            values = source.array(index)
            self.seen[slot] = self.add(change(values) if change else values, target)
        return self.seen[slot]


def used_morphs(vrm: Vrm) -> dict[int, list[int]]:
    used: dict[int, set[int]] = {}
    for group in vrm.ext["blendShapeMaster"]["blendShapeGroups"]:
        for bind in group["binds"]:
            used.setdefault(bind["mesh"], set()).add(bind["index"])
    return {mesh: sorted(indices) for mesh, indices in used.items()}


def is_hair(vrm: Vrm, primitive: dict) -> bool:
    return vrm.json["materials"][primitive["material"]]["name"].endswith("_HAIR")


def skin_tone(image: Image.Image) -> np.ndarray:
    """Median lit skin colour of a VRoid body texture, taken from the hands and feet at the bottom of its layout."""
    pixels = np.asarray(image.convert("RGBA")).reshape(-1, 4).astype(np.float32)
    return np.median(pixels[skin_mask(pixels)], axis=0)[:3]


def skin_mask(pixels: np.ndarray) -> np.ndarray:
    r, g, b, a = np.moveaxis(pixels, -1, 0)
    return (a > 250) & (r > 190) & (r >= g) & (g > 110) & (b > 90) & (r - np.minimum(g, b) < 110)


def match_skin(body: Image.Image, tone: np.ndarray) -> Image.Image:
    pixels = np.asarray(body.convert("RGBA")).astype(np.float32).copy()
    mask = skin_mask(pixels)
    pixels[mask, :3] *= tone / skin_tone(body)
    return Image.fromarray(pixels.clip(0, 255).astype(np.uint8))


def graft(base: Vrm, donor: Vrm) -> tuple[dict, list[int]]:
    """Adds the donor's clothing bones to the base. Returns donor node index -> base node index, and the new nodes."""
    nodes, names = base.json["nodes"], {n["name"]: i for i, n in enumerate(base.json["nodes"])}
    mapping, added = {}, []

    def visit(index: int, parent: int | None):
        node = donor.json["nodes"][index]
        if node["name"].startswith("HairJoint") or "mesh" in node:
            return
        if node["name"] in names:
            mapping[index] = names[node["name"]]
        elif parent is not None:
            nodes.append({"name": node["name"], "translation": node.get("translation", [0, 0, 0])})
            mapping[index] = len(nodes) - 1
            nodes[parent].setdefault("children", []).append(mapping[index])
            added.append(mapping[index])
        for child in node.get("children", []):
            visit(child, mapping.get(index))

    for root in donor.json["scenes"][0]["nodes"]:
        visit(root, None)
    return mapping, added


def build(character: Path, outfit: Path | None, title: str) -> tuple[dict, bytes]:
    base, donor = Vrm(character), Vrm(outfit) if outfit else None
    out, gltf = Output(), base.json
    body = next(i for i, m in enumerate(gltf["meshes"]) if m["name"].startswith("Body"))
    morphs = used_morphs(base)
    images: list[tuple[Vrm, int, Image.Image | None]] = [(base, i, None) for i in range(len(gltf["images"]))]
    clothes: list[dict] = []
    body_joints = gltf["skins"][next(n for n in gltf["nodes"] if n.get("mesh") == body)["skin"]]["joints"]

    if donor:
        mapping, _ = graft(base, donor)
        donor_rest, rest = donor.rest_positions(), base.rest_positions()
        donor_body = next(i for i, m in enumerate(donor.json["meshes"]) if m["name"].startswith("Body"))
        donor_joints = donor.json["skins"][next(n for n in donor.json["nodes"] if n.get("mesh") == donor_body)["skin"]]["joints"]
        base_hips = next(i for i, n in enumerate(gltf["nodes"]) if n["name"] == "J_Bip_C_Hips")
        moved = np.array([rest[mapping.get(j, base_hips)] - donor_rest[j] if j in mapping else np.zeros(3) for j in donor_joints])
        # Both meshes share the Body node's skin, so it lists the character's joints first and the donor's extra ones after.
        for joint in donor_joints:
            if joint in mapping and mapping[joint] not in body_joints:
                body_joints.append(mapping[joint])
        slots = np.array([body_joints.index(mapping[j]) if j in mapping else 0 for j in donor_joints], dtype=np.uint16)

        primitives = [p for p in donor.json["meshes"][donor_body]["primitives"] if not is_hair(donor, p)]
        attributes = primitives[0]["attributes"]
        joints, weights = donor.array(attributes["JOINTS_0"]), donor.array(attributes["WEIGHTS_0"])
        shift = np.einsum("vj,vjc->vc", weights.astype(np.float64), moved[joints])

        material_map, texture_map, image_map = {}, {}, {}
        tone = next(skin_tone(base.image(gltf["textures"][m["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"]))
                    for m in gltf["materials"] if "_Body_" in m["name"])

        def texture(index: int, recolor: bool = False) -> int:
            if index not in texture_map:
                source = donor.json["textures"][index]["source"]
                if source not in image_map:
                    images.append((donor, source, match_skin(donor.image(source), tone) if recolor else None))
                    gltf["images"].append(dict(donor.json["images"][source]))
                    image_map[source] = len(images) - 1
                gltf["textures"].append({"sampler": 0, "source": image_map[source]})
                texture_map[index] = len(gltf["textures"]) - 1
            return texture_map[index]

        def material(index: int) -> int:
            if index not in material_map:
                m, props = copy.deepcopy(donor.json["materials"][index]), copy.deepcopy(donor.ext["materialProperties"][index])
                skin = "_Body_" in m["name"]
                props["textureProperties"] = {k: texture(v, skin and k in ("_MainTex", "_ShadeTexture")) for k, v in props["textureProperties"].items()}
                for owner, key in ((m["pbrMetallicRoughness"], "baseColorTexture"), (m, "normalTexture"), (m, "emissiveTexture")):
                    if key in owner:
                        owner[key]["index"] = texture(owner[key]["index"])
                gltf["materials"].append(m)
                base.ext["materialProperties"].append(props)
                material_map[index] = len(gltf["materials"]) - 1
            return material_map[index]

        for p in primitives:
            if p["attributes"] != attributes:
                raise SystemExit("the donor's body primitives do not share one vertex buffer")
            clothes.append({"material": material(p["material"]), "indices": out.copy(donor, p["indices"], target=34963), "attributes": {
                "POSITION": out.copy(donor, attributes["POSITION"], "moved", lambda v: (v + shift).astype(np.float32)),
                "NORMAL": out.copy(donor, attributes["NORMAL"]),
                "TEXCOORD_0": out.copy(donor, attributes["TEXCOORD_0"]),
                "JOINTS_0": out.copy(donor, attributes["JOINTS_0"], "slots", lambda v: slots[v].astype(np.uint16)),
                "WEIGHTS_0": out.copy(donor, attributes["WEIGHTS_0"])}})

        own = {gltf["nodes"][b]["name"] for g in base.ext["secondaryAnimation"]["boneGroups"] for b in g["bones"]}
        for group in donor.ext["secondaryAnimation"]["boneGroups"]:
            bones = [mapping[b] for b in group["bones"] if b in mapping and gltf["nodes"][mapping[b]]["name"] not in own]
            if bones:
                # Same collider order in every VRoid sample, so the indices carry over.
                base.ext["secondaryAnimation"]["boneGroups"].append({**group, "bones": bones})

    for index, mesh in enumerate(gltf["meshes"]):
        keep = morphs.get(index, [])
        mesh["primitives"] = [p for p in mesh["primitives"] if not (donor and index == body and not is_hair(base, p))]
        for p in mesh["primitives"]:
            p["indices"] = out.copy(base, p["indices"], target=34963)
            p["attributes"] = {k: out.copy(base, v) for k, v in p["attributes"].items()}
            if p.get("targets"):
                # Morph normals are dropped: cel shading barely shows them and they double the size.
                p["targets"] = [{"POSITION": out.copy(base, p["targets"][i]["POSITION"])} for i in keep]
                names = p.get("extras", {}).get("targetNames")
                p["extras"] = {"targetNames": [names[i] for i in keep]} if names else {}
        if index == body:
            mesh["primitives"] = clothes + mesh["primitives"]
        mesh.pop("extras", None)
    for group in base.ext["blendShapeMaster"]["blendShapeGroups"]:
        for bind in group["binds"]:
            bind["index"] = morphs[bind["mesh"]].index(bind["index"])

    for group in base.ext["secondaryAnimation"]["boneGroups"]:
        group["center"] = -1  # VRoid Studio 0.11+ sets a centre bone, and three-vrm then throws skirts up over the chest

    rest = base.rest_positions()
    for skin in gltf["skins"]:
        inverse = np.tile(np.eye(4, dtype=np.float32), (len(skin["joints"]), 1, 1))
        inverse[:, 3, :3] = [-rest[j] for j in skin["joints"]]
        skin["inverseBindMatrices"] = out.add(inverse.reshape(-1, 16))

    prune(gltf, base.ext, images, out)
    base.ext["meta"] |= {"title": title, "licenseName": "CC0", "author": "VRoid Project (pixiv Inc.)",
                         "reference": "https://creativecommons.org/publicdomain/zero/1.0/"}
    base.ext["meta"].pop("texture", None)
    gltf["accessors"], gltf["bufferViews"] = out.accessors, out.views
    gltf["buffers"] = [{"byteLength": len(out.blob)}]
    return gltf, bytes(out.blob)


def prune(gltf: dict, ext: dict, images: list, out: Output) -> None:
    """Keeps only the materials, textures and images the meshes use, and shrinks the images."""
    used = sorted({p["material"] for m in gltf["meshes"] for p in m["primitives"]})
    gltf["materials"], ext["materialProperties"] = [gltf["materials"][i] for i in used], [ext["materialProperties"][i] for i in used]
    for m in gltf["meshes"]:
        for p in m["primitives"]:
            p["material"] = used.index(p["material"])
    kept: dict[int, int] = {}
    textures, sources, detail = [], {}, set()

    def keep(index: int) -> int:
        if index not in kept:
            source = gltf["textures"][index]["source"]
            sources.setdefault(source, len(sources))
            textures.append({"sampler": 0, "source": sources[source]})
            kept[index] = len(textures) - 1
        return kept[index]

    for m, props in zip(gltf["materials"], ext["materialProperties"]):
        for key, value in props["textureProperties"].items():
            if key not in ("_MainTex", "_ShadeTexture"):
                detail.add(gltf["textures"][value]["source"])
        props["textureProperties"] = {k: keep(v) for k, v in props["textureProperties"].items()}
        for owner, key in ((m["pbrMetallicRoughness"], "baseColorTexture"), (m, "normalTexture"), (m, "emissiveTexture")):
            if key in owner:
                owner[key]["index"] = keep(owner[key]["index"])
    for group in ext["blendShapeMaster"]["blendShapeGroups"]:
        group["materialValues"] = [v for v in group.get("materialValues", []) if v["materialName"] in {m["name"] for m in gltf["materials"]}]
    packed = []
    for source in sources:
        vrm, index, replacement = images[source]
        image = replacement or vrm.image(index)
        image = image.convert("RGBA" if image.convert("RGBA").getchannel("A").getextrema()[0] < 255 else "RGB")
        limit = MAX_DETAIL_TEXTURE if source in detail else MAX_TEXTURE
        image.thumbnail((limit, limit), Image.LANCZOS)
        data = io.BytesIO()
        image.save(data, "PNG", optimize=True)
        packed.append({"name": gltf["images"][source]["name"], "mimeType": "image/png", "bufferView": out.add_view(data.getvalue())})
    gltf["textures"], gltf["images"] = textures, packed


def write(output: Path, gltf: dict, blob: bytes) -> None:
    text = json.dumps(gltf, ensure_ascii=False, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    blob += b"\0" * (-len(blob) % 4)
    total = 12 + 8 + len(text) + 8 + len(blob)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(struct.pack("<4sII", b"glTF", 2, total) + struct.pack("<I4s", len(text), b"JSON") + text
                            + struct.pack("<I4s", len(blob), b"BIN\0") + blob)
    print(f"{output}: {total / 1e6:.1f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("character", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--outfit", type=Path, help="VRM whose body and clothes replace the character's own")
    parser.add_argument("--title", required=True)
    args = parser.parse_args()
    write(args.output, *build(args.character, args.outfit, args.title))


if __name__ == "__main__":
    main()

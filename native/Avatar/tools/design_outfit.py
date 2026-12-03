#!/usr/bin/env python3
"""Make one of Ippoko's own outfits: a new garment painted and modelled over the CC0 VRoid sample dress.

`build_outfit.py` first fits the sample dress to the character. A design then repaints the dress by where each pixel sits on
the body, and adds the parts that stand off it (collar, hood, cords, epaulettes). Folds come from HairSample_Female's plain
white fabric.

    uv run python native/Avatar/tools/design_outfit.py track Sendagaya_Shino.vrm out.vrm --title "Shino (Track Jacket)" \\
      --dress Vivi.vrm --fabric HairSample_Female.vrm
"""
import argparse
import copy
import io
from pathlib import Path

import numpy as np
from build_outfit import Vrm, build, match_skin, skin_tone, write
from PIL import Image

PAINT, SAVED = 2048, 1024
GARMENT = "_Tops_01_CLOTH"
LOOSE = 0.004  # metres the cloth stands off the sample's, so the skin below never pokes through
SWATCHES = 12  # the dress leaves the top of its texture empty, so the colours of added parts go there
SWATCH_HEIGHT = 0.07


def rgb(color: str) -> np.ndarray:
    return np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)], dtype=np.float64)


def tint(image: Image.Image, color: str) -> Image.Image:
    """The picture in another colour. Its brightest parts get the full colour."""
    pixels = np.asarray(image.convert("RGBA")).astype(np.float64)
    light = pixels[..., :3].mean(-1)
    light = np.clip(light / np.percentile(light[pixels[..., 3] > 200], 90), 0, 1.15)[..., None]
    return Image.fromarray(np.dstack([rgb(color) * light, pixels[..., 3]]).clip(0, 255).astype(np.uint8))


def spline(points, count: int) -> np.ndarray:
    """A smooth curve through the points (Catmull-Rom)."""
    p = np.array(points, dtype=np.float64)
    p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    t = np.linspace(0, len(p) - 3 - 1e-9, count)
    i, f = t.astype(int), (t % 1)[:, None]
    a, b, c, d = p[i], p[i + 1], p[i + 2], p[i + 3]
    return 0.5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f**2 + (3 * b - a - 3 * c + d) * f**3)


def mirrored(half) -> list:
    """A left-right symmetric path from its front-to-back half. The last point is the middle."""
    return [(-x, *rest) for x, *rest in half] + [tuple(p) for p in half[-2::-1]]


class Garment:
    """The fitted dress, seen as a canvas. The character faces -z and x runs along the arms in the rest pose."""

    def __init__(self, vrm: Vrm, fabric: Vrm):
        self.vrm, self.fabric = vrm, fabric
        body = next(m for m in vrm.json["meshes"] if m["name"].startswith("Body"))
        self.body = body
        self.primitive = next(p for p in body["primitives"] if GARMENT in vrm.json["materials"][p["material"]]["name"])
        self.material = self.primitive["material"]
        attributes = self.primitive["attributes"]
        self.position = vrm.array(attributes["POSITION"]) + LOOSE * vrm.array(attributes["NORMAL"]).astype(np.float64)
        self.joints, self.weights = vrm.array(attributes["JOINTS_0"]), vrm.array(attributes["WEIGHTS_0"])
        self.uv, self.triangles = vrm.array(attributes["TEXCOORD_0"]), vrm.array(self.primitive["indices"]).reshape(-1, 3)
        self.own = np.unique(self.triangles)
        self.parts: list[dict] = []
        self.swatches = 0
        self.replaced: dict[int, Image.Image] = {}
        self.read_positions()
        skin = self.source(vrm, "_Body_")
        self.replaced[skin] = match_skin(fabric.image(self.source(fabric, "_Body_")).resize((SAVED, SAVED)), skin_tone(vrm.image(skin)))
        light = np.asarray(fabric.image(self.source(fabric, GARMENT)).convert("L").resize((PAINT, PAINT)), dtype=np.float64)
        self.light = np.clip(light / 232, 0.35, 1.04)
        v, u = np.mgrid[0:PAINT, 0:PAINT] / PAINT
        self.u, self.v = u, v
        self.skirt = v > 0.522
        self.sleeve = ~self.skirt & ((u < 0.261) | (u > 0.739)) & (v > SWATCH_HEIGHT + 0.01)
        self.torso = ~self.skirt & ~self.sleeve & (v > 0.25)
        self.color = np.zeros((PAINT, PAINT, 3))
        self.alpha = np.where(self.skirt | self.sleeve | self.torso, 1.0, 0.0)

    @staticmethod
    def source(vrm: Vrm, name: str) -> int:
        """The image of the material with `name` in its name."""
        material = next(m for m in vrm.json["materials"] if name in m["name"])
        return vrm.json["textures"][material["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"]

    def read_positions(self) -> None:
        """Where every texture pixel sits on the body, spread a little past the edges of the pattern pieces."""
        place, known = np.zeros((PAINT, PAINT, 3)), np.zeros((PAINT, PAINT), dtype=bool)
        for t in self.triangles:
            c = self.uv[t].astype(np.float64) * PAINT
            x0, y0 = np.maximum(np.floor(c.min(0)).astype(int) - 1, 0)
            x1, y1 = np.minimum(np.ceil(c.max(0)).astype(int) + 2, PAINT)
            m = np.array([c[1] - c[0], c[2] - c[0]]).T
            if abs(np.linalg.det(m)) < 1e-9:
                continue
            ys, xs = np.mgrid[y0:y1, x0:x1]
            b = np.einsum("ij,jyx->iyx", np.linalg.inv(m), np.stack([xs + 0.5 - c[0, 0], ys + 0.5 - c[0, 1]]))
            inside = (b[0] >= -0.02) & (b[1] >= -0.02) & (b.sum(0) <= 1.02)
            p = self.position[t]
            place[ys[inside], xs[inside]] = (p[0] + b[0][..., None] * (p[1] - p[0]) + b[1][..., None] * (p[2] - p[0]))[inside]
            known[ys[inside], xs[inside]] = True
        for _ in range(12):
            for axis, step in ((0, 1), (0, -1), (1, 1), (1, -1)):
                near = np.roll(known, step, axis) & ~known
                place[near] = np.roll(place, step, axis)[near]
                known |= near
        self.x, self.y, self.z = place[..., 0], place[..., 1], place[..., 2]
        self.front = self.z < 0.0

    def paint(self, where, color: str, folds: float = 1.0) -> None:
        """`where` is a mask, or a signed distance in metres that is positive inside and gets a soft edge."""
        amount = np.clip(where / 0.0008 + 0.5, 0, 1) if where.dtype != bool else where.astype(np.float64)
        light = self.light[..., None] ** (folds * np.array([1.15, 1.2, 0.85]))  # shadows lean blue, as in the sample textures
        self.color += (rgb(color) * light - self.color) * amount[..., None]

    def line(self, distance: np.ndarray, width: float, color: str, where=None, folds: float = 1.0) -> None:
        inside = width / 2 - np.abs(distance)
        self.paint(inside if where is None else np.where(where, inside, -1), color, folds)

    def neckline(self, depth: float, height: float = 1.352) -> np.ndarray:
        """Cuts a round neck, `depth` metres below the chin at the front. Returns the distance below its edge."""
        ring = np.where(self.front, np.hypot(self.x * 0.92, self.y - 1.385) - depth, height - self.y)
        self.alpha = np.where(self.torso, np.clip(ring / 0.004 + 0.5, 0, 1), self.alpha)
        return ring

    def surface(self, x: float, y: float) -> float:
        """z of the garment's front at a point of the chest."""
        p = self.position[self.triangles]
        a, b, c = p[:, 0, :2], p[:, 1, :2], p[:, 2, :2]
        d = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
        d = np.where(abs(d) < 1e-12, np.inf, d)
        s = ((x - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (y - a[:, 1])) / d
        t = ((b[:, 0] - a[:, 0]) * (y - a[:, 1]) - (x - a[:, 0]) * (b[:, 1] - a[:, 1])) / d
        hit = (s >= -1e-6) & (t >= -1e-6) & (s + t <= 1 + 1e-6) & np.isfinite(d)
        return float((p[:, 0, 2] + s * (p[:, 1, 2] - p[:, 0, 2]) + t * (p[:, 2, 2] - p[:, 0, 2]))[hit].min())

    def chest(self, x: float, y: float, out: float = 0.004) -> tuple[float, float, float]:
        return x, y, self.surface(x, y) - out

    def around_arm(self, side: int, x: float, angle: float, out: float) -> np.ndarray:
        """A point `out` metres off the shoulder or sleeve. The angle runs from the top of the arm towards the front."""
        ring = self.position[self.own]
        ring = ring[(abs(ring[:, 0] - side * x) < 0.016) & (ring[:, 1] > 1.2)][:, 1:]
        center = np.array([1.295, 0.004])
        direction = np.array([np.cos(angle), -np.sin(angle)])
        return np.array([side * x, *(center + direction * (((ring - center) @ direction).max() + out))])

    def shoes(self, color: str) -> None:
        self.replaced[self.source(self.vrm, "_Shoes_")] = tint(self.fabric.image(self.source(self.fabric, "_Shoes_")), color)

    # Added parts

    def swatch(self, *stops: tuple[float, str]) -> tuple[float, float, float]:
        """Reserves a patch of the texture whose colour changes down its height. Returns u and the v range."""
        x0, x1 = (int(PAINT * (self.swatches + k) / SWATCHES) for k in (0, 1))
        self.swatches += 1
        t = np.linspace(0, 1, int(PAINT * SWATCH_HEIGHT))
        at, colors = [s[0] for s in stops], np.array([rgb(s[1]) for s in stops])
        ramp = np.stack([np.interp(t, at, colors[:, k]) for k in range(3)], -1)
        self.color[: len(t), x0:x1], self.alpha[: len(t), x0:x1] = ramp[:, None], 1
        return (x0 + x1) / 2 / PAINT, 0.004, SWATCH_HEIGHT - 0.004

    def grid(self, points: np.ndarray, swatch, along: bool = False, closed: bool = False) -> None:
        """Adds a sheet of quads. The swatch runs across the rows, or along them."""
        rows, columns = points.shape[:2]
        i = np.arange(rows * columns).reshape(rows, columns)
        a, b, c, d = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]
        triangles = np.stack([a, b, c, a, c, d], -1).reshape(-1, 3)
        p = points.reshape(-1, 3)
        normal = np.zeros_like(p)
        face = np.cross(p[triangles[:, 1]] - p[triangles[:, 0]], p[triangles[:, 2]] - p[triangles[:, 0]])
        for k in range(3):
            np.add.at(normal, triangles[:, k], face)
        if closed:
            seam = normal.reshape(rows, columns, 3)
            seam[:, 0] = seam[:, -1] = seam[:, 0] + seam[:, -1]
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
        u, v0, v1 = swatch
        t = np.linspace(0, 1, rows)[:, None].repeat(columns, 1) if along else np.linspace(0, 1, columns)[None].repeat(rows, 0)
        uv = np.stack([np.full(len(p), u), v0 + (v1 - v0) * t.ravel()], -1)
        self.parts.append({"position": p, "normal": normal, "uv": uv, "triangles": triangles})

    def band(self, base, top, outside, inside, thickness: float = 0.003, count: int = 49) -> None:
        """A standing strip of cloth between two curves, such as a collar, with its own lining."""
        a, b = spline(base, count), spline(top, count)
        sheet = a[:, None] + (b - a)[:, None] * np.linspace(0, 1, 9)[None, :, None]
        sheet = sheet + (np.sin(np.linspace(0, np.pi, 9)) * 0.004)[None, :, None] * self.outward(sheet)
        self.grid(sheet + self.outward(sheet) * thickness, outside)
        # The lining reaches down behind the neck, where the viewer looks over the front edge.
        deep = sheet - (np.sin(np.linspace(0, np.pi, count)) * 0.045)[:, None, None] * np.linspace(1, 0, 9)[None, :, None] * [0, 1, 0]
        self.grid(deep[::-1], inside)

    @staticmethod
    def outward(sheet: np.ndarray) -> np.ndarray:
        n = np.cross(np.gradient(sheet, axis=0), np.gradient(sheet, axis=1))
        return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)

    def tube(self, path, radius, swatch, along: bool = False, count: int = 40, across=(0, 0, 1.0), sides: int = 14) -> None:
        """A cord or a padded roll. `radius` is one number or a list along the path, which must not run along `across`."""
        line = spline(path, count)
        radius = np.atleast_1d(radius)
        r = np.interp(np.linspace(0, 1, count), np.linspace(0, 1, len(radius)), radius)
        ends = np.sqrt(np.clip(1 - np.linspace(-1, 1, count) ** 8, 0.0, 1))
        tangent = np.gradient(line, axis=0)
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        side = np.cross(tangent, across)
        side /= np.linalg.norm(side, axis=1, keepdims=True)
        other = np.cross(tangent, side)
        angle = np.linspace(0, 2 * np.pi, sides + 1)
        ring = np.cos(angle)[None, :, None] * side[:, None] + np.sin(angle)[None, :, None] * other[:, None]
        self.grid(line[:, None] + ring * (r * ends)[:, None, None], swatch, along, closed=True)

    def dome(self, center, size, swatch, axis=(0, 0, -1)) -> None:
        """A button, or any other half-sphere, facing `axis`."""
        n = np.array(axis, dtype=np.float64) / np.linalg.norm(axis)
        side = np.cross([0, 1.0, 0], n)
        side /= np.linalg.norm(side)
        up = np.cross(n, side)
        a, b = np.meshgrid(np.linspace(0, np.pi / 2, 7), np.linspace(0, 2 * np.pi, 17), indexing="ij")
        w, h, depth = size
        p = (np.sin(a) * np.cos(b))[..., None] * side * w + (np.sin(a) * np.sin(b))[..., None] * up * h + np.cos(a)[..., None] * n * depth
        self.grid(np.array(center) + p, swatch, along=True, closed=True)

    def star(self, center, radius: float, depth: float, swatch) -> None:
        angle = np.linspace(0, 2 * np.pi, 11) + np.pi / 2
        r = np.where(np.arange(11) % 2 == 0, radius, radius * 0.48)
        rim = np.stack([np.cos(angle) * r, np.sin(angle) * r, np.zeros(11)], -1)
        tip = np.zeros((11, 3)) + [0, 0, -depth]
        self.grid(np.array(center) + np.stack([tip, rim]), swatch, along=True)

    def wear(self, primitive: dict, source: Vrm, image: Image.Image, move=(0, 0, 0)) -> None:
        """Adds a piece of the character's own clothes with a new texture. Its joint numbers stay valid after fitting."""
        attributes, triangles = primitive["attributes"], source.array(primitive["indices"]).reshape(-1, 3)
        used, triangles = np.unique(triangles, return_inverse=True)
        self.parts.append({"position": source.array(attributes["POSITION"])[used] + np.array(move), "normal": source.array(attributes["NORMAL"])[used],
                           "uv": source.array(attributes["TEXCOORD_0"])[used], "triangles": triangles.reshape(-1, 3), "image": image,
                           "joints": source.array(attributes["JOINTS_0"])[used], "weights": source.array(attributes["WEIGHTS_0"])[used]})

    def skin(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Added parts move with the nearest bit of the garment."""
        near = self.own[np.argsort(((points[:, None] - self.position[self.own][None]) ** 2).sum(-1), axis=1)[:, :6]]
        joints, weights = np.zeros((len(points), 4), np.uint16), np.zeros((len(points), 4), np.float32)
        for i, row in enumerate(near):
            total = np.bincount(self.joints[row].ravel(), self.weights[row].ravel())
            best = np.argsort(total)[::-1][:4]
            joints[i, : len(best)], weights[i, : len(best)] = best, total[best] / total[best].sum()
        return joints, weights

    def finish(self) -> tuple[dict, bytes]:
        """Writes the painting and the added parts into the fitted model."""
        gltf, blob, views = self.vrm.json, bytearray(), []

        def add_view(data: bytes, target: int | None = None) -> int:
            blob.extend(b"\0" * (-len(blob) % 4))
            views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)} | ({"target": target} if target else {}))
            blob.extend(data)
            return len(views) - 1

        def add(values: np.ndarray, target: int) -> int:
            kind = {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4"}[values.shape[1]]
            component = {np.dtype(np.uint16): 5123, np.dtype(np.uint32): 5125, np.dtype(np.float32): 5126}[values.dtype]
            accessor = {"bufferView": add_view(values.tobytes(), target), "componentType": component, "count": len(values), "type": kind}
            gltf["accessors"].append(accessor | ({"min": values.min(0).tolist(), "max": values.max(0).tolist()} if kind == "VEC3" else {}))
            return len(gltf["accessors"]) - 1

        def png(image: Image.Image) -> bytes:
            data = io.BytesIO()
            image.save(data, "PNG", optimize=True)
            return data.getvalue()

        cloth = gltf["materials"][self.material]
        painted = gltf["textures"][cloth["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"]
        pixels = np.dstack([self.color.clip(0, 255), self.alpha * 255]).astype(np.uint8)
        self.replaced[painted] = Image.fromarray(pixels).resize((SAVED, SAVED), Image.LANCZOS)
        used = {a["bufferView"] for a in gltf["accessors"]} | {i["bufferView"] for i in gltf["images"]}
        moved = {i: add_view(self.vrm.view(i), self.vrm.json["bufferViews"][i].get("target")) for i in sorted(used)
                 if i not in {gltf["images"][k]["bufferView"] for k in self.replaced}}
        for owner in (*gltf["accessors"], *(i for k, i in enumerate(gltf["images"]) if k not in self.replaced)):
            owner["bufferView"] = moved[owner["bufferView"]]
        for k, image in self.replaced.items():
            gltf["images"][k]["bufferView"] = add_view(png(image))

        self.primitive["attributes"] = self.primitive["attributes"] | {"POSITION": add(self.position.astype(np.float32), 34962)}
        for part in self.parts:
            material = self.material
            if "image" in part:
                gltf["images"].append({"name": "added", "mimeType": "image/png", "bufferView": add_view(png(part["image"]))})
                gltf["textures"].append({"sampler": 0, "source": len(gltf["images"]) - 1})
                texture = len(gltf["textures"]) - 1
                m, props = copy.deepcopy(cloth), copy.deepcopy(self.vrm.ext["materialProperties"][self.material])
                m["name"] = props["name"] = f"{cloth['name']}_Added"
                m["pbrMetallicRoughness"]["baseColorTexture"]["index"] = texture
                props["textureProperties"] |= {"_MainTex": texture, "_ShadeTexture": texture}
                gltf["materials"].append(m)
                self.vrm.ext["materialProperties"].append(props)
                material = len(gltf["materials"]) - 1
            joints, weights = (part["joints"].astype(np.uint16), part["weights"]) if "joints" in part else self.skin(part["position"])
            self.body["primitives"].append({"material": material, "indices": add(part["triangles"].astype(np.uint32).reshape(-1, 1), 34963), "attributes": {
                "POSITION": add(part["position"].astype(np.float32), 34962), "NORMAL": add(part["normal"].astype(np.float32), 34962),
                "TEXCOORD_0": add(part["uv"].astype(np.float32), 34962), "JOINTS_0": add(joints, 34962), "WEIGHTS_0": add(weights, 34962)}})
        gltf["bufferViews"], gltf["buffers"] = views, [{"byteLength": len(blob)}]
        return gltf, bytes(blob)


def track(g: Garment, character: Vrm) -> None:
    """Red track jacket, half unzipped over a white tee, with white sleeve stripes and a tennis skirt."""
    red, white, navy = "#e0353f", "#fbfaf8", "#27305c"
    g.paint(g.torso | g.sleeve, red)
    g.paint(g.skirt, white)
    g.paint(g.skirt & (abs(g.v - 0.90) < 0.012), red)
    g.shoes(white)
    chest = g.y - (1.222 + 0.28 * abs(g.x))
    g.line(chest, 0.040, white, g.torso)
    g.line(chest, 0.012, navy, g.torso)
    for offset in (-0.012, 0.012):
        g.line(g.z - g.z[g.sleeve].mean() - offset, 0.012, white, g.sleeve & (g.y > 1.28))
    opening = (g.y - 1.262) * 0.55 - abs(g.x)
    shirt = g.torso & g.front & (g.y > 1.25)
    g.paint(np.where(shirt, opening, -1), white)
    g.line(g.neckline(0.058, 1.338) - 0.006, 0.003, "#c9cfde", shirt & (opening > 0))
    g.line(g.x, 0.007, "#dfe3ec", g.torso & g.front & (opening < 0))
    cloth, lining, metal = g.swatch((0, red), (0.72, red), (0.76, white), (0.9, white), (0.94, red), (1, red)), g.swatch((0, "#dfe3ec"), (1, white)), g.swatch((0, "#ffffff"), (1, "#b9c0cf"))
    base = mirrored([g.chest(0.004, 1.262), g.chest(0.028, 1.300), (0.052, 1.334, -0.022), (0.062, 1.350, 0.010), (0.045, 1.356, 0.042), (0, 1.360, 0.056)])
    top = mirrored([g.chest(0.030, 1.268, 0.010), (0.062, 1.318, -0.068), (0.073, 1.362, -0.036), (0.072, 1.386, 0.010), (0.050, 1.396, 0.052), (0, 1.400, 0.070)])
    g.band(base, top, cloth, lining)
    g.dome(g.chest(0, 1.258, 0.001), (0.006, 0.006, 0.005), metal)
    g.tube([g.chest(0, 1.255, 0.005), g.chest(0, 1.236, 0.006)], 0.0035, metal, count=12)


def hoodie(g: Garment, character: Vrm) -> None:
    """Lilac hoodie with a cream-lined hood, drawstrings and a moon on the chest, over a denim skirt."""
    lilac, cream, denim = "#b7a0ea", "#fff4e2", "#5a78ad"
    g.paint(g.torso | g.sleeve, lilac)
    g.paint(g.skirt, denim)
    g.shoes(cream)
    g.paint(np.where(g.torso & g.front, 0.010 - g.neckline(0.054), -1), "#a48bdc")
    chest = g.torso & g.front
    moon = np.minimum(0.017 - np.hypot(g.x - 0.052, g.y - 1.212), np.hypot(g.x - 0.044, g.y - 1.217) - 0.0145)
    g.paint(np.where(chest, moon, -1), cream, 0.4)
    cloth, lining, cord = g.swatch((0, lilac), (1, lilac)), g.swatch((0, cream), (1, cream)), g.swatch((0, cream), (0.8, cream), (0.82, "#e3b04b"), (1, "#e3b04b"))
    roll = mirrored([g.chest(0.006, 1.276, 0.004), g.chest(0.030, 1.300, 0.006), (0.056, 1.328, -0.036), (0.074, 1.350, -0.002), (0.060, 1.362, 0.048), (0, 1.366, 0.080)])
    g.tube(roll, [0.010, 0.014, 0.018, 0.022, 0.028, 0.036, 0.028, 0.022, 0.018, 0.014, 0.010], cloth, count=90, across=(0, 1.0, 0), sides=20)
    inner = mirrored([g.chest(0.004, 1.292, 0.004), g.chest(0.022, 1.314, 0.006), (0.044, 1.344, -0.030), (0.058, 1.364, 0.000), (0.046, 1.372, 0.040), (0, 1.376, 0.058)])
    g.tube(inner, [0.007, 0.010, 0.012, 0.015, 0.019, 0.024, 0.019, 0.015, 0.012, 0.010, 0.007], lining, count=90, across=(0, 1.0, 0), sides=20)
    for side in (-1, 1):
        g.tube([g.chest(side * x, y, 0.006) for x, y in ((0.018, 1.284), (0.024, 1.260), (0.025, 1.232), (0.022, 1.205))], 0.0036, cord, along=True)


def stage(g: Garment, character: Vrm) -> None:
    """Rose idol jacket with gold trim, buttons and fringed epaulettes over a pleated white front, with a star on the bow."""
    white, rose, wine, gold = "#fffdfa", "#f58bb2", "#c22a5e", "#f0b93a"
    g.paint(g.torso | g.sleeve, rose)
    g.paint(g.skirt, white)
    g.paint(g.skirt & (abs(g.v - 0.90) < 0.016), gold)
    g.paint(g.sleeve & (abs(g.v - 0.47) < 0.012), gold)
    g.shoes(rose)
    chest = g.torso & g.front
    edge = abs(g.x) - (0.026 + 0.20 * np.clip(g.y - 1.10, 0, 1))
    g.paint(np.where(chest, -edge, -1), white)
    for pleat in np.arange(-0.056, 0.06, 0.008):
        g.line(g.x - pleat, 0.0016, "#d9cbdc", chest & (edge < 0), 0.5)
    g.line(edge - 0.003, 0.008, gold, chest, 0.4)
    g.line(edge - 0.013, 0.002, gold, chest, 0.4)
    g.paint(g.torso & (g.y > 1.335) & (abs(g.x) < 0.05), white)
    g.neckline(0.040, 1.358)
    cloth, lining = g.swatch((0, white), (0.72, white), (0.76, gold), (1, gold)), g.swatch((0, "#eadfe6"), (1, white))
    metal, fringe = g.swatch((0, "#fff3bd"), (0.4, gold), (1, "#c98a22")), g.swatch((0, "#ffe08a"), (1, "#dc9d2a"))
    base = mirrored([g.chest(0.004, 1.318), (0.042, 1.338, -0.018), (0.052, 1.350, 0.020), (0, 1.356, 0.052)])
    top = mirrored([(0.010, 1.352, -0.052), (0.048, 1.372, -0.026), (0.055, 1.385, 0.020), (0, 1.390, 0.058)])
    g.band(base, top, cloth, lining)
    for side in (-1, 1):
        for y in (1.225, 1.190, 1.155):
            g.dome(g.chest(side * (0.050 + 0.20 * (y - 1.10)), y, 0.001), (0.0065, 0.0065, 0.005), metal)
        angles = np.linspace(-1.0, 1.25, 19)
        along = np.linspace(0, 1, 9)
        pad = np.array([[g.around_arm(side, 0.094 + 0.050 * t, a * np.sin(np.pi * (0.22 + 0.28 * t)), 0.002 + 0.008 * np.sin(np.pi * (0.1 + 0.7 * t)))
                         for a in angles[::side]] for t in along])
        g.grid(pad, metal, along=True)
        for a in angles:
            g.tube([g.around_arm(side, x, a, out) for x, out in ((0.139, 0.005), (0.154, 0.006), (0.172, 0.005))], 0.0046, fringe, along=True, count=10, sides=8)
    source = character.json["materials"]
    bow = next(p for m in character.json["meshes"] for p in m["primitives"] if "_AccessoryNeck_" in source[p["material"]]["name"])
    texture = character.json["textures"][source[bow["material"]]["pbrMetallicRoughness"]["baseColorTexture"]["index"]]
    g.wear(bow, character, tint(character.image(texture["source"]), wine))
    points = character.array(bow["attributes"]["POSITION"])[np.unique(character.array(bow["indices"]))]
    knot = points[abs(points[:, 0]) < 0.012]
    g.star((0, (knot[:, 1].min() + knot[:, 1].max()) / 2, knot[:, 2].min() - 0.001), 0.017, 0.006, metal)


DESIGNS = {f.__name__: f for f in (track, hoodie, stage)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("design", choices=DESIGNS)
    parser.add_argument("character", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dress", type=Path, required=True, help="VRoid one-piece sample whose cut the design starts from")
    parser.add_argument("--fabric", type=Path, required=True, help="HairSample_Female.vrm")
    parser.add_argument("--title", required=True)
    args = parser.parse_args()
    write(args.output, *build(args.character, args.dress, args.title))
    garment = Garment(Vrm(args.output), Vrm(args.fabric))
    DESIGNS[args.design](garment, Vrm(args.character))
    garment.vrm.ext["meta"].update(
        author="Ippoko, from models by VRoid Project (pixiv Inc.)",
        licenseName="Other",
        otherLicenseUrl="https://github.com/gamenerds/ippoko/blob/main/LICENSE",
    )
    write(args.output, *garment.finish())


if __name__ == "__main__":
    main()

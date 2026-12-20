"""Extract the RetainedBay room shell + fixed Layout from 08_factory_v06.usdz.

The source USDZ is expected to be unpacked to --usd-root (scene.usda etc.).
Only /World/RetainedBay/Room and /World/RetainedBay/Layout are exported.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import OrderedDict
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

ROOM_PATH = "/World/RetainedBay/Room"
LAYOUT_PATH = "/World/RetainedBay/Layout"
WINDOW_PATH = "/World/RetainedBay/VisualArchitecture/Window0"
SOURCE_META = {
    "source_dataset": "ESEnv-2k",
    "source_environment": "08_factory",
    "source_variant": "v06",
    "source_url": "https://huggingface.co/datasets/ES-Lab/ESEnv-2k/blob/main/envs/08_factory/08_factory_v06.usdz",
    "source_sha256": "6f23445000d225c0370e21850d62f6cfb05f9bf69f1a6615b374549b2972e250",
    "source_license": "To be announced (ESEnv-2k project hub, 2026-12-21)",
}
TEXTURE_FILES = {
    "room_concrete": "textures/86989fca8b93178eff098591.png",
    "room_ceiling": "textures/7d72931de9a9d389b86fa113.png",
}
# Texture budget: the source map is 2048x2048.  The concrete map is the only
# one used by the room shell; ceiling is white plaster.
TEXTURE_MAX = {"room_concrete": 1024, "room_ceiling": 512}
# UV transform baked from the USD material's UsdTransform2d node.
UV_TRANSFORM = {
    "/World/DomainRandomization/Materials/floor": (90.0, 0.5),
    "/World/DomainRandomization/Materials/wall": (0.0, 0.5),
}
# Solid-colour material names in Layout -> stable export names.
COLOR_MATERIALS = {
    "Wood": "wood",
    "Metal": "metal",
    "Steel": "steel",
    "Worktop_08": "worktop",
    "Red": "red",
    "White": "white",
}
SPECIAL_MATERIALS = {
    "WindowFrames_08": "window_frame",
    "WindowGlass_08": "window_glass",
}
MATERIAL_COLOR_OVERRIDE = {}


def normalize(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-15 else v


def bind_material(prim):
    mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    return mat


def material_path(prim):
    mat = bind_material(prim)
    return str(mat.GetPath()) if mat else None


def material_name(prim):
    mat = bind_material(prim)
    return mat.GetPrim().GetName() if mat else None


def material_diffuse(mat, fallback=(0.8, 0.8, 0.8)):
    for p in Usd.PrimRange(mat.GetPrim()):
        for a in p.GetAttributes():
            if a.GetName().endswith("diffuseColor"):
                v = a.Get()
                if v is not None:
                    return tuple(float(x) for x in v)
    return fallback


def material_opacity(mat, fallback=1.0):
    for p in Usd.PrimRange(mat.GetPrim()):
        for a in p.GetAttributes():
            if a.GetName().endswith("opacity"):
                v = a.Get()
                if v is not None:
                    return float(v)
    return fallback


def room_bbox_factory(stage):
    room = stage.GetPrimAtPath(ROOM_PATH)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    r = cache.ComputeWorldBound(room).ComputeAlignedRange()
    mn, mx = np.array(r.GetMin()), np.array(r.GetMax())
    return (mn + mx) * 0.5, mn, mx


class MeshWriter:
    def __init__(self, group):
        self.group = group
        self.vertices = []
        self.uvs = []
        self.normals = []
        self.faces = []  # (i0,u0,n0, i1,u1,n1, i2,u2,n2) 1-based
        self.triangles = 0

    def add_triangle(self, pts, uvs, normal, textured):
        # pts: 3x3, uvs: 3x2 or None
        i0 = len(self.vertices) + 1
        for p in pts:
            self.vertices.append(tuple(float(x) for x in p))
        if textured:
            self.uvs.extend(tuple(float(x) for x in uv) for uv in uvs)
        ti0 = len(self.uvs) - 3 + 1 if textured else 1
        ni = len(self.normals) + 1
        self.normals.extend([tuple(float(x) for x in normal)] * 3)
        if textured:
            self.faces.append((i0, ti0, ni, i0 + 1, ti0 + 1, ni + 1, i0 + 2, ti0 + 2, ni + 2))
        else:
            self.faces.append((i0, 0, ni, i0 + 1, 0, ni + 1, i0 + 2, 0, ni + 2))
        self.triangles += 1

    def write(self, path: Path):
        with path.open("w", encoding="utf-8") as f:
            f.write(f"# extracted by tools/extract_factory_room.py from 08_factory_v06.usdz\n")
            f.write(f"o {self.group}\n")
            for v in self.vertices:
                f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
            for uv in self.uvs:
                f.write(f"vt {uv[0]:.6f} {uv[1]:.6f}\n")
            for n in self.normals:
                f.write(f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}\n")
            textured = bool(self.uvs)
            for face in self.faces:
                if textured:
                    f.write("f " + " ".join(f"{face[i]}/{face[i+1]}/{face[i+2]}" for i in (0, 3, 6)) + "\n")
                else:
                    f.write("f " + " ".join(f"{face[i]}//{face[i+2]}" for i in (0, 3, 6)) + "\n")


def cube_faces(size):
    h = size * 0.5
    v = np.array(
        [
            [-h, -h, -h], [h, -h, -h], [h, h, -h], [-h, h, -h],
            [-h, -h, h], [h, -h, h], [h, h, h], [-h, h, h],
        ],
        float,
    )
    faces = [
        [0, 3, 2, 1],  # -z
        [4, 5, 6, 7],  # +z
        [0, 1, 5, 4],  # -y
        [2, 3, 7, 6],  # +y
        [0, 4, 7, 3],  # -x
        [1, 2, 6, 5],  # +x
    ]
    return v, faces


def st_lookup(pv, face_vertex_index, point_index, values, indices, interpolation):
    """Return UV for one face vertex.

    faceVarying st values are laid out in face-vertex order (one entry per
    corner), which is *not* the point index.  The previous version indexed the
    st array with the point index, causing the room wall texture to smear.
    """
    if pv is None or not values:
        return None
    if interpolation == "faceVarying":
        if indices:
            return values[indices[face_vertex_index]]
        return values[face_vertex_index]
    if interpolation == "vertex":
        if indices:
            return values[indices[point_index]]
        return values[point_index]
    if interpolation == "constant":
        return values[0]
    return None


def apply_uv_transform(uv, matpath):
    rot, scale = UV_TRANSFORM.get(matpath, (0.0, 1.0))
    a = math.radians(rot)
    u, v = float(uv[0]), float(uv[1])
    return (scale * (u * math.cos(a) - v * math.sin(a)), scale * (u * math.sin(a) + v * math.cos(a)))


def planar_uv(p, normal, scale=0.5):
    if abs(normal[2]) >= max(abs(normal[0]), abs(normal[1])):
        return (p[0] * scale, p[1] * scale)
    if abs(normal[0]) >= abs(normal[1]):
        return (p[1] * scale, p[2] * scale)
    return (p[0] * scale, p[2] * scale)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--usd-root", required=True, help="directory containing scene.usda and textures/")
    ap.add_argument("--out", required=True, help="output asset directory")
    ap.add_argument("--usdz-name", default="08_factory_v06.usdz")
    args = ap.parse_args()

    usd_root = Path(args.usd_root)
    out = Path(args.out)
    textures_out = out / "textures"
    out.mkdir(parents=True, exist_ok=True)
    textures_out.mkdir(parents=True, exist_ok=True)

    stage = Usd.Stage.Open(str(usd_root / "scene.usda"))
    center, mn, mx = room_bbox_factory(stage)
    shift = np.array([-center[0], -center[1], 0.0])
    print("room bbox", mn, mx, "shift", shift)

    groups = OrderedDict()
    # material export metadata
    material_meta = {}

    def group_for_prim(prim):
        mat = bind_material(prim)
        if mat is None:
            return None
        mpath = str(mat.GetPath())
        mname = mat.GetPrim().GetName()
        if "/Labels/" in mpath:
            return None
        if mpath == "/World/DomainRandomization/Materials/floor" or mpath == "/World/DomainRandomization/Materials/wall":
            key = "room_shell"
            meta = {"texture": "room_concrete", "textured": True, "material": "room_concrete"}
        elif mpath == "/World/RetainedBay/ShellPBR/wall_08":
            key = "room_ceiling"
            meta = {"texture": "room_ceiling", "textured": True, "material": "room_ceiling"}
        else:
            if mname in SPECIAL_MATERIALS:
                suffix = SPECIAL_MATERIALS[mname]
                key = suffix
            else:
                suffix = COLOR_MATERIALS.get(mname, re.sub(r"[^A-Za-z0-9]+", "_", mname).lower())
                key = "layout_" + suffix
            meta = {"texture": None, "textured": False, "material": "room_" + suffix,
                    "rgba": material_diffuse(mat), "opacity": material_opacity(mat)}
        if key not in groups:
            groups[key] = MeshWriter(key)
            material_meta[key] = meta
        return key, meta, mpath

    def add_mesh(prim, group, meta, mpath):
        g = UsdGeom.Mesh(prim)
        xf = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(prim)
        pts = [np.array(xf.Transform(Gf.Vec3d(*p))) + shift for p in (g.GetPointsAttr().Get() or [])]
        fvi = list(g.GetFaceVertexIndicesAttr().Get() or [])
        counts = list(g.GetFaceVertexCountsAttr().Get() or [])
        orientation = g.GetOrientationAttr().Get()
        pv = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
        values = list(pv.Get() or []) if pv else []
        indices = list(pv.GetIndices() or []) if pv else []
        interp = pv.GetInterpolation() if pv else None
        cursor = 0
        for n in counts:
            face_indices = fvi[cursor:cursor + n]
            face_uvs = []
            for k in range(n):
                uv = st_lookup(pv, cursor + k, face_indices[k], values, indices, interp) if pv else None
                if uv is not None:
                    uv = apply_uv_transform(uv, mpath)
                else:
                    uv = (0.0, 0.0)
                face_uvs.append(uv)
            if orientation == UsdGeom.Tokens.leftHanded:
                face_indices = list(reversed(face_indices))
                face_uvs = list(reversed(face_uvs))
            # triangulate fan
            for k in range(1, n - 1):
                tri_idx = [face_indices[0], face_indices[k], face_indices[k + 1]]
                tri_pts = [pts[i] for i in tri_idx]
                normal = normalize(np.cross(tri_pts[1] - tri_pts[0], tri_pts[2] - tri_pts[0]))
                if np.linalg.norm(normal) < 1e-12:
                    continue
                if meta["textured"]:
                    tri_uvs = [face_uvs[0], face_uvs[k], face_uvs[k + 1]]
                else:
                    tri_uvs = None
                group.add_triangle(tri_pts, tri_uvs, normal, meta["textured"])
            cursor += n

    def add_cube(prim, group, meta, mpath):
        c = UsdGeom.Cube(prim)
        size = c.GetSizeAttr().Get()
        if size is None:
            size = 2.0
        local_v, faces = cube_faces(size)
        xf = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(prim)
        pts = [np.array(xf.Transform(Gf.Vec3d(*p))) + shift for p in local_v]
        for face in faces:
            tri_pts = [pts[face[0]], pts[face[1]], pts[face[2]]]
            normal = normalize(np.cross(tri_pts[1] - tri_pts[0], tri_pts[2] - tri_pts[0]))
            # second triangle
            for tri in ([face[0], face[1], face[2]], [face[0], face[2], face[3]]):
                tri_pts = [pts[tri[0]], pts[tri[1]], pts[tri[2]]]
                normal = normalize(np.cross(tri_pts[1] - tri_pts[0], tri_pts[2] - tri_pts[0]))
                uvs = [planar_uv(p, normal) for p in tri_pts] if meta["textured"] else None
                group.add_triangle(tri_pts, uvs, normal, meta["textured"])

    stats = {**SOURCE_META, "source": args.usdz_name, "room_prim": ROOM_PATH, "layout_prim": LAYOUT_PATH,
             "recenter_shift": [float(x) for x in shift], "groups": {}}
    for root_path in (ROOM_PATH, LAYOUT_PATH, WINDOW_PATH):
        root = stage.GetPrimAtPath(root_path)
        for prim in Usd.PrimRange(root):
            if not (prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Cube)):
                continue
            got = group_for_prim(prim)
            if got is None:
                continue
            key, meta, mpath = got
            if prim.IsA(UsdGeom.Mesh):
                add_mesh(prim, groups[key], meta, mpath)
            else:
                add_cube(prim, groups[key], meta, mpath)
            stats["groups"].setdefault(key, {"triangles": 0, "gprims": 0})
            stats["groups"][key]["gprims"] += 1

    # write OBJ files and stats
    for key, writer in groups.items():
        writer.write(out / f"{key}.obj")
        stats["groups"][key]["triangles"] = writer.triangles
        stats["groups"][key]["vertices"] = len(writer.vertices)
        meta = material_meta[key]
        stats["groups"][key]["material"] = meta["material"]
        if meta.get("texture"):
            stats["groups"][key]["texture"] = meta["texture"]
        if meta.get("rgba") is not None:
            stats["groups"][key]["rgba"] = list(meta["rgba"]) + [meta.get("opacity", 1.0)]

    # textures
    for key, rel in TEXTURE_FILES.items():
        im = Image.open(usd_root / rel).convert("RGB")
        maxd = TEXTURE_MAX[key]
        im.thumbnail((maxd, maxd), Image.Resampling.LANCZOS)
        # MuJoCo's texture loader supports PNG/KTX (not JPEG).
        dest = textures_out / f"{key}.png"
        im.save(dest, "PNG", optimize=True)
        stats.setdefault("textures", {})[key] = {"source": rel, "output": str(dest.relative_to(out)), "size": im.size}

    # resolve colors for layout groups (fallback white)
    for key, meta in material_meta.items():
        if meta.get("rgba") is None:
            meta["rgba"] = (0.8, 0.8, 0.8)

    # material/geom XML is written by a second small script because the group
    # colours are resolved here.
    (out / "room_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    print("WROTE", out)


if __name__ == "__main__":
    main()

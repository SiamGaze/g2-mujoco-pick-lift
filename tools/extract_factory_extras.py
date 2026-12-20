#!/usr/bin/env python3
"""Extract select RetainedBay visual assets that were omitted from the compact room.

Sections: RichnessPreview (toolbox/hammer/screwdriver), VisualAccents
(screwdriver/wrench), UpgradeStock (storage boxes) and Labels (text signs).
Visual meshes are grouped by material; collision duplicates are skipped.
The much larger VisualDelivery/Stock section is intentionally not included.

Run with an unpacked source USDZ:
  uv run --with usd-core --with numpy --with pillow \
    python tools/extract_factory_extras.py --usd-root /tmp/factory_usd
"""
from __future__ import annotations

import argparse
import json
import re
from collections import OrderedDict
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

import extract_factory_room as base

SECTIONS = [
    ("/World/RetainedBay/RichnessPreview", "richness"),
    ("/World/RetainedBay/VisualAccents", "accents"),
    ("/World/RetainedBay/UpgradeStock", "upgrade_stock"),
    ("/World/RetainedBay/Labels", "labels"),
]
MAX_TEXTURE = 512
BBOX = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])


def valid_world_bound(prim) -> bool:
    try:
        r = BBOX.ComputeWorldBound(prim).ComputeAlignedRange()
        mn, mx = np.array(r.GetMin()), np.array(r.GetMax())
        return bool(np.isfinite(mn).all() and np.isfinite(mx).all() and np.max(mx - mn) < 100.0)
    except Exception:
        return False


def is_collision(prim) -> bool:
    path = str(prim.GetPath()).lower()
    return "/collisions/" in path or path.endswith("/collisions")


def find_material(prim):
    p = prim
    while p:
        mat, _ = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()
        if mat:
            return mat
        p = p.GetParent()
    return None


def texture_asset(value):
    if value is None:
        return None
    if isinstance(value, Sdf.AssetPath):
        return value.path or value.resolvedPath
    return str(value)


def material_texture(mat):
    """Pick the diffuse/albedo texture (labels use the single Texture shader)."""
    best = None
    for p in Usd.PrimRange(mat.GetPrim()):
        if p.GetTypeName() != "Shader":
            continue
        sname = p.GetName().lower()
        for a in p.GetAttributes():
            aname = a.GetName()
            if aname not in ("inputs:file", "inputs:diffuse_texture") and not aname.endswith(":file"):
                continue
            label = (sname + " " + aname).lower()
            if any(k in label for k in ("normal", "rough", "metal", "orm", "opacity", "emissive", "displacement")):
                continue
            path = texture_asset(a.Get())
            if not path:
                continue
            if any(k in path.lower() for k in ("normal", "rough", "metal", "orm")):
                continue
            score = 0
            if "diffuse" in label or aname.endswith("diffuse_texture"):
                score += 10
            if "albedo" in label or "basecolor" in label or "base_color" in label:
                score += 10
            if sname == "texture":
                score += 5
            if best is None or score > best[0]:
                best = (score, path)
    return best[1] if best else None


def scalar_diffuse(mat):
    col = base.material_diffuse(mat, fallback=(1.0, 1.0, 1.0))
    return [float(c) for c in col] + [1.0]


def add_mesh(prim, group, textured, shift):
    if prim.IsA(UsdGeom.Mesh):
        g = UsdGeom.Mesh(prim)
        xf = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(prim)
        raw = g.GetPointsAttr().Get() or []
        if not raw:
            return False
        pts = [np.array(xf.Transform(Gf.Vec3d(*p))) + shift for p in raw]
        fvi = list(g.GetFaceVertexIndicesAttr().Get() or [])
        counts = list(g.GetFaceVertexCountsAttr().Get() or [])
        if not fvi or not counts:
            return False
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
                uv = base.st_lookup(pv, cursor + k, face_indices[k], values, indices, interp) if pv else None
                face_uvs.append(tuple(uv) if uv is not None else (0.0, 0.0))
            if orientation == UsdGeom.Tokens.leftHanded:
                face_indices = list(reversed(face_indices))
                face_uvs = list(reversed(face_uvs))
            for k in range(1, n - 1):
                tri_idx = [face_indices[0], face_indices[k], face_indices[k + 1]]
                tri_pts = [pts[i] for i in tri_idx]
                normal = base.normalize(np.cross(tri_pts[1] - tri_pts[0], tri_pts[2] - tri_pts[0]))
                if np.linalg.norm(normal) < 1e-12:
                    continue
                tri_uvs = [face_uvs[0], face_uvs[k], face_uvs[k + 1]] if textured else None
                group.add_triangle(tri_pts, tri_uvs, normal, textured)
            cursor += n
        return True
    if prim.IsA(UsdGeom.Cube):
        c = UsdGeom.Cube(prim)
        size = c.GetSizeAttr().Get() or 2.0
        local_v, faces = base.cube_faces(size)
        xf = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(prim)
        pts = [np.array(xf.Transform(Gf.Vec3d(*p))) + shift for p in local_v]
        for face in faces:
            for tri in ([face[0], face[1], face[2]], [face[0], face[2], face[3]]):
                tri_pts = [pts[tri[0]], pts[tri[1]], pts[tri[2]]]
                normal = base.normalize(np.cross(tri_pts[1] - tri_pts[0], tri_pts[2] - tri_pts[0]))
                uvs = [base.planar_uv(p, normal) for p in tri_pts] if textured else None
                group.add_triangle(tri_pts, uvs, normal, textured)
        return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--usd-root", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    usd_root = Path(args.usd_root)
    out = Path(args.out) if args.out else root / "assets" / "factory_room" / "extras"
    tex_dir = out / "textures"
    out.mkdir(parents=True, exist_ok=True)
    tex_dir.mkdir(parents=True, exist_ok=True)

    stage = Usd.Stage.Open(str(usd_root / "scene.usda"))
    center, mn, mx = base.room_bbox_factory(stage)
    shift = np.array([-center[0], -center[1], 0.0])

    groups = OrderedDict()
    group_meta = {}
    tex_cache = {}
    tex_manifest = {}
    stats = {
        "sections": [p for p, _ in SECTIONS],
        "source": "08_factory_v06.usdz",
        "license": "ESEnv-2k: To be announced",
        "groups": {},
        "textures": {},
    }

    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/RetainedBay")):
        if not (prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Cube)):
            continue
        path = str(prim.GetPath())
        if is_collision(prim):
            continue
        # Only the selected visual subtrees.
        section = None
        for sp, name in SECTIONS:
            if path == sp or path.startswith(sp + "/"):
                section = name
                break
        if section is None:
            for sp, name in SECTIONS:
                if sp.startswith(path + "/"):
                    section = name
                    break
        if section is None:
            continue
        # Stock assets have a `visuals` and a `collisions` branch; the mesh
        # prim itself is called `visuals`.  Other sections expose direct meshes.
        if path.lower().find("collision") >= 0:
            continue
        mat = find_material(prim)
        if mat is None:
            continue
        mpath = str(mat.GetPath())
        # Skip non-albedo helper meshes with no geometry.
        if mpath in group_meta:
            gname = group_meta[mpath]["group"]
        else:
            idx = len(group_meta)
            gname = f"extra_{idx:03d}"
            texture_path = material_texture(mat)
            color = scalar_diffuse(mat)
            entry = {
                "group": gname,
                "obj": f"{gname}.obj",
                "material": gname,
                "source_material": mpath,
                "section": section,
                "rgba": color,
            }
            if texture_path:
                src = usd_root / texture_path
                if src.exists():
                    if texture_path not in tex_cache:
                        im = Image.open(src)
                        if im.mode == "RGBA":
                            im = im.convert("RGBA")
                        else:
                            im = im.convert("RGB")
                        im.thumbnail((MAX_TEXTURE, MAX_TEXTURE), Image.Resampling.LANCZOS)
                        tex_name = f"extra_tex_{len(tex_cache):03d}"
                        im.save(tex_dir / f"{tex_name}.png", "PNG", optimize=True)
                        tex_cache[texture_path] = tex_name
                        tex_manifest[tex_name] = {
                            "source": texture_path,
                            "file": f"textures/{tex_name}.png",
                            "size": list(im.size),
                        }
                    entry["texture"] = tex_cache[texture_path]
                    entry["rgba"] = [1.0, 1.0, 1.0, 1.0]
            groups[gname] = base.MeshWriter(gname)
            group_meta[mpath] = entry
        entry = group_meta[mpath]
        textured = "texture" in entry
        if not add_mesh(prim, groups[gname], textured, shift):
            continue
        stats["groups"].setdefault(gname, {"section": section, "triangles": 0, "gprims": 0})
        stats["groups"][gname]["gprims"] += 1

    manifest = {"sections": stats["sections"], "groups": [], "textures": tex_manifest}
    for gname, writer in groups.items():
        entry = group_meta[next(mp for mp, e in group_meta.items() if e["group"] == gname)]
        if writer.triangles == 0:
            continue
        writer.write(out / entry["obj"])
        entry = dict(entry)
        entry["triangles"] = writer.triangles
        entry["vertices"] = len(writer.vertices)
        manifest["groups"].append(entry)
        stats["groups"][gname]["triangles"] = writer.triangles
        stats["groups"][gname]["vertices"] = len(writer.vertices)

    (out / "extras.json").write_text(json.dumps(manifest, indent=2))
    (out / "extras_stats.json").write_text(json.dumps(stats, indent=2))
    total_tris = sum(g["triangles"] for g in manifest["groups"])
    print(json.dumps({"groups": len(manifest["groups"]), "textures": len(tex_manifest), "triangles": total_tris}, indent=2))
    print("WROTE", out)


if __name__ == "__main__":
    main()

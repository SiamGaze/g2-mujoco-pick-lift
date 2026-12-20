#!/usr/bin/env python3
"""Build a MuJoCo model of the AgiBot Genie G2 from the official xacro/URDF.

Pipeline:
  1. expand `g2_crsB_swiftpicker.urdf.xacro` with xacro (official AgiBot repo)
  2. convert the COLLADA visual meshes (unsupported by MuJoCo) to OBJ, split
     per material so the official black / white / orange colours survive
  3. rewrite the URDF so it only references STL (collision) + generated OBJ
     (visual), with paths relative to this project
  4. parse the URDF with MuJoCo, add a free joint to the root link, and save
     a clean MJCF (`model/g2_robot.xml`)

Run:
    .venv/bin/python build/build_model.py
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from g2task import config as C  # noqa: E402
VENDOR = ROOT / "vendor" / "genie_sim_robot_model"
XACRO_SRC = VENDOR / "robots" / "genie" / "g2"
MODEL_DIR = ROOT / "model"
VISUAL_DIR = ROOT / "assets" / "visual"
BUILD_DIR = ROOT / ".build"
TOP_XACRO = "g2_crsB_swiftpicker.urdf.xacro"
INERTIA_SOURCE = "sysid"  # same identified-parameter overlay Genie Sim uses for G2 crsB
MESH_ROOT = VENDOR / "robots" / "genie" / "g2" / "meshes"


def run(cmd, **kw):
    print("+", " ".join(str(c) for c in cmd))
    subprocess.run([str(c) for c in cmd], check=True, **kw)


# --------------------------------------------------------------------------- #
# 1. xacro -> flat URDF
# --------------------------------------------------------------------------- #
def generate_urdf() -> Path:
    if BUILD_DIR.exists():
        shutil.rmtree(BUILD_DIR)
    pkg = BUILD_DIR / "genie_sim_robot_model"
    dst = pkg / "robots" / "genie" / "g2"
    shutil.copytree(XACRO_SRC, dst)

    # xacro's $(find <pkg>) needs ROS; point it at our private copy instead.
    for f in dst.rglob("*.xacro"):
        text = f.read_text()
        text = text.replace("$(find genie_sim_robot_model)", str(pkg))
        f.write_text(text)

    # The official entry xacro hardcodes coarse collision spheres for the
    # arms/torso.  We want the fine convex-hull collisions for both physics
    # and (fallback) visuals.
    top = dst / TOP_XACRO
    top.write_text(top.read_text().replace('collision_type="coarse"', 'collision_type="fine"'))

    xacro = ROOT.parent / ".venv" / "bin" / "xacro"
    if not xacro.exists():
        xacro = shutil.which("xacro")
    urdf = MODEL_DIR / "g2_raw.urdf"
    with urdf.open("w") as fh:
        run([xacro, top, f"inertia_source:={INERTIA_SOURCE}"], stdout=fh)
    print(f"  wrote {urdf.relative_to(ROOT)} ({urdf.stat().st_size/1024:.0f} kB)")
    return urdf


# --------------------------------------------------------------------------- #
# 2. COLLADA -> per-material OBJ
# --------------------------------------------------------------------------- #
def _material_rgba(mesh: trimesh.Trimesh) -> np.ndarray:
    """Extract a display RGBA colour from a trimesh visual, robustly."""
    mat = getattr(mesh.visual, "material", None)
    color = None
    if mat is not None:
        for attr in ("baseColorFactor", "diffuse", "ambient"):
            val = getattr(mat, attr, None)
            if val is not None:
                color = np.asarray(val).ravel()
                break
    if color is None:
        # vertex colours fall back to their mean
        vc = getattr(mesh.visual, "vertex_colors", None)
        color = np.asarray(vc).mean(axis=0) if vc is not None else None
    if color is None:
        color = np.array([0.6, 0.6, 0.6, 1.0])
    color = color.astype(float) / 255.0 if color.dtype == np.uint8 else color.astype(float)
    if color.max() > 1.5:  # 0..255 stored as float
        color = color / 255.0
    color = np.clip(color, 0.0, 1.0)
    if color.size == 3:
        color = np.append(color, 1.0)
    return color[:4]


def convert_visual(dae: Path, out_prefix: str) -> list[tuple[Path, np.ndarray]]:
    """Convert one DAE into one OBJ per material colour.

    Returns [(obj_path, rgba), ...].  Geometry is baked into the link frame
    (the URDF visual origin is zero for every G2 link).
    """
    scene = trimesh.load(dae, force="scene")
    groups: dict[tuple, list] = {}
    if isinstance(scene, trimesh.Trimesh):
        scene = trimesh.Scene(scene)
    for node in scene.graph.nodes_geometry:
        transform, geom_name = scene.graph.get(node)
        geom = scene.geometry[geom_name].copy()
        geom.apply_transform(transform)
        rgba = _material_rgba(geom)
        key = tuple(np.round(rgba, 3))
        groups.setdefault(key, []).append(geom)

    out = []
    for i, (key, meshes) in enumerate(sorted(groups.items())):
        merged = trimesh.util.concatenate(meshes)
        obj = VISUAL_DIR / f"{out_prefix}__{i}.obj"
        merged.export(obj, include_texture=False, include_normals=True)
        out.append((obj, np.array(key, dtype=float)))
    return out


# --------------------------------------------------------------------------- #
# 3. rewrite URDF
# --------------------------------------------------------------------------- #
def rewrite_urdf(raw: Path) -> Path:
    VISUAL_DIR.mkdir(parents=True, exist_ok=True)
    for old in VISUAL_DIR.glob("*.obj"):
        old.unlink()

    tree = ET.parse(raw)
    root = tree.getroot()
    model_dir = MODEL_DIR
    converted: dict[str, list[tuple[Path, np.ndarray]]] = {}
    n_vis = 0
    for link in root.findall("link"):
        for visual in list(link.findall("visual")):
            mesh = visual.find("geometry/mesh")
            if mesh is None:
                continue
            fname = mesh.get("filename", "")
            dae = Path(fname.replace("package://genie_sim_robot_model", str(VENDOR)))
            if dae.suffix.lower() != ".dae":
                continue
            key = str(dae)
            if key not in converted:
                stem = "_".join(dae.with_suffix("").parts[-2:])
                converted[key] = convert_visual(dae, stem)
            idx = list(link.findall("visual")).index(visual)
            for j, (obj, rgba) in enumerate(converted[key]):
                new_vis = ET.Element(
                    "visual",
                    {"name": f"{link.get('name', 'link')}_{visual.get('name', 'v')}_{j}"},
                )
                if visual.find("origin") is not None:
                    origin = visual.find("origin")
                    new_vis.append(ET.fromstring(ET.tostring(origin)))
                geo = ET.SubElement(new_vis, "geometry")
                rel = os.path.relpath(obj, model_dir)
                ET.SubElement(geo, "mesh", {"filename": rel})
                mat = ET.SubElement(
                    new_vis,
                    "material",
                    {"name": f"g2_{link.get('name', 'link')}_{idx}_{j}"},
                )
                ET.SubElement(mat, "color", {"rgba": " ".join(f"{c:.4f}" for c in rgba)})
                link.insert(list(link).index(visual), new_vis)
                n_vis += 1
            link.remove(visual)

    # Resolve every remaining (collision) mesh path relative to model/.
    for mesh in root.iter("mesh"):
        fname = mesh.get("filename", "")
        if fname.startswith("package://"):
            abs_path = Path(fname.replace("package://genie_sim_robot_model", str(VENDOR)))
            mesh.set("filename", os.path.relpath(abs_path, model_dir))

    # MuJoCo-specific compiler options inside the URDF.
    old = root.find("mujoco")
    if old is not None:
        root.remove(old)
    mj = ET.Element("mujoco")
    ET.SubElement(
        mj,
        "compiler",
        {
            "discardvisual": "false",  # keep the converted OBJ visuals
            "balanceinertia": "true",  # body_link4 inertia violates triangle inequality
            "fusestatic": "true",
        },
    )
    root.insert(0, mj)
    tree.write(raw, encoding="utf-8", xml_declaration=True)

    # Rename raw -> final, paths inside are relative to model/ either way.
    final = MODEL_DIR / "g2.urdf"
    raw.replace(final)
    print(f"  visual OBJ groups: {n_vis}; wrote {final.relative_to(ROOT)}")
    return final


# --------------------------------------------------------------------------- #
# 4. URDF -> MJCF
# --------------------------------------------------------------------------- #
def build_mjcf(urdf: Path) -> Path:
    spec = mujoco.MjSpec.from_file(str(urdf))
    spec.modelname = "g2"
    spec.compiler.balanceinertia = True
    spec.compiler.fusestatic = True
    # A URDF root is static in MuJoCo; give G2's base a free joint.
    base = spec.body("base_link")
    root = base.add_freejoint()
    root.name = "root"

    # Grasp / tool-centre-point sites: between the two finger pads, 27 cm
    # along the wrist link's +x axis (see README for the measurement).
    for side, link in (("l", "arm_l_link7"), ("r", "arm_r_link7")):
        body = spec.body(link)
        site = body.add_site()
        site.name = f"tcp_{side}"
        site.pos[:] = [0.27, 0.0, 0.0]
    # All mesh file paths are stored relative to model/ (the MJCF's directory).
    spec.meshdir = ""
    # Reflected rotor inertia (not representable in URDF).
    for jname, value in C.ARMATURE.items():
        spec.joint(jname).armature = value

    # Collision geoms are physics-only; put them in group 3 (hidden by default
    # in the viewer/Renderer) so they are not drawn over the visual meshes.
    for geom in spec.geoms:
        if geom.contype:
            geom.group = 3

    for mesh in spec.meshes:
        f = mesh.file
        if os.path.isabs(f):
            mesh.file = os.path.relpath(f, MODEL_DIR)

    xml = spec.to_xml()
    out = MODEL_DIR / "g2_robot.xml"
    out.write_text(xml)
    print(f"  wrote {out.relative_to(ROOT)} ({len(xml)/1024:.0f} kB)")

    # sanity load
    model = mujoco.MjModel.from_xml_path(str(out))
    print(
        f"  nq={model.nq} nv={model.nv} njnt={model.njnt} ngeom={model.ngeom} "
        f"nmesh={model.nmesh} mass={model.body_mass.sum():.2f} kg neq={model.neq}"
    )
    return out


def main() -> int:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    raw = generate_urdf()
    urdf = rewrite_urdf(raw)
    build_mjcf(urdf)
    print("done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

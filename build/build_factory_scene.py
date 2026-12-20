#!/usr/bin/env python3
"""Build the factory-room G2 scene.

The room is the compact ESEnv-2k RetainedBay extraction (visual-only).  The
robot is moved from the original standalone table to the room's handoff table;
the task table is hidden and the handoff table gets a real collision surface.
Extra small workpieces are added as free rigid bodies on that table.

Run:  .venv/bin/python build/build_factory_scene.py
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# Texture/material names and paths, relative to model/.
TEXTURES = {
    "room_concrete_tex": "../assets/factory_room/textures/room_concrete_hd.png",
    "room_ceiling_tex": "../assets/factory_room/textures/room_ceiling_hd.png",
}
MATERIALS = {
    "room_concrete": {"texture": "room_concrete_tex", "specular": 0.08, "shininess": 0.1},
    "room_ceiling": {"texture": "room_ceiling_tex", "specular": 0.03, "shininess": 0.05},
    "room_wood": {"rgba": [0.32, 0.40, 0.43, 1.0], "specular": 0.10, "shininess": 0.10},
    "room_metal": {"rgba": [0.45, 0.50, 0.52, 1.0], "specular": 0.35, "shininess": 0.30},
    "room_steel": {"rgba": [0.54, 0.58, 0.61, 1.0], "specular": 0.40, "shininess": 0.35},
    "room_worktop": {"rgba": [0.43, 0.46, 0.48, 1.0], "specular": 0.15, "shininess": 0.15},
    "room_red": {"rgba": [0.58, 0.13, 0.12, 1.0], "specular": 0.15, "shininess": 0.15},
    "room_white": {"rgba": [0.81, 0.84, 0.85, 1.0], "specular": 0.10, "shininess": 0.10},
    "room_window_frame": {"rgba": [0.15, 0.18, 0.19, 1.0], "specular": 0.35, "shininess": 0.35},
    "room_window_glass": {"rgba": [0.92, 0.97, 1.0, 0.035], "specular": 0.10, "shininess": 0.05},
}
MESHES = {
    "room_shell": "room_shell.obj",
    "room_ceiling": "room_ceiling.obj",
    "layout_wood": "layout_wood.obj",
    "layout_metal": "layout_metal.obj",
    "layout_steel": "layout_steel.obj",
    "layout_worktop": "layout_worktop.obj",
    "layout_red": "layout_red.obj",
    "layout_white": "layout_white.obj",
    "window_frame": "window_frame.obj",
    "window_glass": "window_glass.obj",
}
GEOMS = {
    "room_shell": "room_concrete",
    "room_ceiling": "room_ceiling",
    "layout_wood": "room_wood",
    "layout_metal": "room_metal",
    "layout_steel": "room_steel",
    "layout_worktop": "room_worktop",
    "layout_red": "room_red",
    "layout_white": "room_white",
    "window_frame": "room_window_frame",
    "window_glass": "room_window_glass",
}

# ---- robot / handoff table placement -------------------------------------
# The G2 is moved to the south end of the room and turned to face the room's
# handoff table.  The external cameras are re-aimed at the new task area; the
# G2's head/wrist cameras follow the base because they are body-mounted.
BASE_POS = (0.0, -0.95, 0.04)
BASE_YAW = -math.pi / 2
HANDOFF_TABLE = (0.0, -1.7)
HANDOFF_TOP = 0.76
# The original task targets are in the robot frame; the handoff table is one
# centimetre taller than the old table, so the derived target z is adjusted by
# the actual cube position in tasks/pick_lift.py.
MAIN_CUBE = (-0.18, -1.50, HANDOFF_TOP + 0.025)

# Extra free cubes on the handoff table.  They have the same collision/friction
# semantics as the original red cube and can all be picked by the G2 gripper.
EXTRA_CUBES = [
    ("prop_blue", (-0.45, -1.35, HANDOFF_TOP + 0.0225), 0.0225, (0.16, 0.38, 0.88, 1.0)),
    ("prop_green", (-0.28, -1.37, HANDOFF_TOP + 0.0225), 0.0225, (0.16, 0.58, 0.28, 1.0)),
    ("prop_yellow", (-0.35, -1.53, HANDOFF_TOP + 0.0225), 0.0225, (0.95, 0.78, 0.12, 1.0)),
    ("prop_purple", (-0.15, -1.30, HANDOFF_TOP + 0.0225), 0.0225, (0.52, 0.25, 0.65, 1.0)),
    ("prop_orange", (-0.05, -1.43, HANDOFF_TOP + 0.025), 0.025, (0.98, 0.45, 0.08, 1.0)),
]

# New external cameras aimed at the handoff-table task after the robot moved.
CAMERAS = {
    "front": ((1.75, -3.15, 2.05), (0.0, -1.15, 0.95), 45.0),
    "closeup": ((-0.98, -2.13, 1.12), (-0.18, -1.48, 0.80), 40.0),
    "side": ((-2.05, -1.77, 1.05), (-0.05, -1.37, 0.85), 45.0),
}


def look_at_quat(pos, target, up=(0.0, 0.0, 1.0)):
    """MuJoCo camera quaternion (camera looks down its -z axis)."""
    from scipy.spatial.transform import Rotation

    z = np.asarray(pos, float) - np.asarray(target, float)
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    q = Rotation.from_matrix(np.column_stack([x, y, z])).as_quat()
    return np.array([q[3], q[0], q[1], q[2]])


def add_cube(spec, name: str, pos, half: float, rgba, density: float):
    body = spec.worldbody.add_body()
    body.name = name
    body.pos[:] = pos
    joint = body.add_freejoint()
    joint.name = f"{name}_free"
    geom = body.add_geom()
    geom.name = name
    geom.type = mujoco.mjtGeom.mjGEOM_BOX
    geom.size[:] = [half] * 3
    geom.rgba[:] = rgba
    geom.friction[:] = [1.0, 0.005, 0.0001]
    geom.contype = 2
    geom.conaffinity = 1
    geom.density = density
    return body


def main():
    # Paths inside the source scene are authored relative to model/.
    os.chdir(ROOT / "model")
    spec = mujoco.MjSpec.from_file("scene_pick.xml")

    for name, path in TEXTURES.items():
        t = spec.add_texture()
        t.name = name
        t.type = mujoco.mjtTexture.mjTEXTURE_2D
        t.file = path
        t.colorspace = mujoco.mjtColorSpace.mjCOLORSPACE_SRGB

    for name, props in MATERIALS.items():
        mat = spec.add_material()
        mat.name = name
        mat.specular = props.get("specular", 0.1)
        mat.shininess = props.get("shininess", 0.1)
        if props.get("texture"):
            mat.textures = [props["texture"]] + [""] * 9
        if props.get("rgba") is not None:
            mat.rgba = props["rgba"]

    for name, fn in MESHES.items():
        mesh = spec.add_mesh()
        mesh.name = name
        mesh.file = f"../assets/factory_room/{fn}"
        if name == "window_glass":
            mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL

    for name, mat in GEOMS.items():
        g = spec.worldbody.add_geom()
        g.name = name
        g.type = mujoco.mjtGeom.mjGEOM_MESH
        g.meshname = name
        g.material = mat
        g.contype = 0
        g.conaffinity = 0
        g.group = 1

    # ---- selected RetainedBay extras (tools, labels, stock boxes) ----------
    # These are the visual assets extracted from the source that were omitted
    # from the compact room conversion.  They are visual-only.
    extras_path = ROOT / "assets" / "factory_room" / "extras" / "extras.json"
    extras = json.loads(extras_path.read_text())
    for tex_name, tex in extras["textures"].items():
        t = spec.add_texture()
        t.name = tex_name
        t.type = mujoco.mjtTexture.mjTEXTURE_2D
        t.file = f"../assets/factory_room/extras/{tex['file']}"
        t.colorspace = mujoco.mjtColorSpace.mjCOLORSPACE_SRGB
    for group in extras["groups"]:
        gname = group["material"]
        mat = spec.add_material()
        mat.name = gname
        mat.rgba = group.get("rgba", [1.0, 1.0, 1.0, 1.0])
        if group.get("texture"):
            mat.textures = [group["texture"]] + [""] * 9
        mesh = spec.add_mesh()
        mesh.name = f"{gname}_mesh"
        mesh.file = f"../assets/factory_room/extras/{group['obj']}"
        # thin label planes have no meaningful volume; treat all extras as shells
        mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        geom = spec.worldbody.add_geom()
        geom.name = f"{gname}_geom"
        geom.type = mujoco.mjtGeom.mjGEOM_MESH
        geom.meshname = mesh.name
        geom.material = gname
        geom.contype = 0
        geom.conaffinity = 0
        geom.group = 1

    # ---- lights -----------------------------------------------------------
    # ---- lights -----------------------------------------------------------
    # The room ceiling would shadow the directional key/fill; let those pass
    # through and add interior point lights.  The extra table light makes the
    # work area read better in the closeup and wrist views.
    spec.visual.headlight.ambient = [0.36, 0.36, 0.36]
    spec.visual.headlight.diffuse = [0.50, 0.50, 0.50]
    spec.visual.headlight.specular = [0.06, 0.06, 0.06]
    for light in spec.lights:
        if light.name in ("key", "fill"):
            light.castshadow = False
    for name, pos, diffuse in (
        ("room_light_center", "0 0 2.4", "0.34 0.34 0.34"),
        ("room_light_south", "0 -2.0 2.3", "0.30 0.30 0.32"),
        ("room_light_table", "-0.15 -1.45 2.35", "0.20 0.19 0.18"),
    ):
        light = spec.worldbody.add_light()
        light.name = name
        light.type = mujoco.mjtLightType.mjLIGHT_POINT
        light.pos = [float(x) for x in pos.split()]
        light.diffuse = [float(x) for x in diffuse.split()]
        light.specular = [0.05, 0.05, 0.05]
        light.castshadow = False

    # Overhead spot adds real cast shadows on the worktable and props.
    spot = spec.worldbody.add_light()
    spot.name = "room_spot"
    spot.type = mujoco.mjtLightType.mjLIGHT_SPOT
    spot.pos = [0.0, -1.35, 2.55]
    spot.dir = [0.02, -0.06, -1.0]
    spot.diffuse = [0.62, 0.58, 0.52]
    spot.specular = [0.12, 0.12, 0.12]
    spot.cutoff = 55.0
    spot.exponent = 0.7
    spot.castshadow = True

    # ---- remove the original standalone task table -------------------------
    # The G2 now works at the room's handoff table.  The old table stays in the
    # model only as inactive geometry; its visuals and contacts are disabled.
    for g in spec.geoms:
        if g.name == "floor":
            g.group = 3
        elif (
            g.name == "table_top"
            or (g.name or "").startswith("table_leg_")
            or g.name == "tray_floor"
            or (g.name or "").startswith("tray_wall_")
        ):
            g.group = 3
            g.contype = 0
            g.conaffinity = 0

    # The handoff table is visual-only in the compact room; add its top as a
    # hidden collision surface at the real table height.
    g = spec.worldbody.add_geom()
    g.name = "handoff_table_top"
    g.type = mujoco.mjtGeom.mjGEOM_BOX
    g.pos[:] = [HANDOFF_TABLE[0], HANDOFF_TABLE[1], HANDOFF_TOP - 0.02]
    g.size[:] = [0.80, 0.45, 0.02]
    g.rgba[:] = [0.25, 0.27, 0.30, 1.0]
    g.friction[:] = [0.8, 0.005, 0.0001]
    g.contype = 2
    g.conaffinity = 3
    g.group = 3

    # ---- physical tray inside the room's uncertain_box ---------------------
    # The compact room already draws the open "uncertain box" at
    # (0, -1.7, 0.76..0.90).  Give it matching invisible collision for its
    # bottom, four walls and central divider, and reuse the tray sites added by
    # build_scene.py for the task.
    def add_static_box(name, pos, size):
        b = spec.worldbody.add_geom()
        b.name = name
        b.type = mujoco.mjtGeom.mjGEOM_BOX
        b.pos[:] = pos
        b.size[:] = size
        b.rgba[:] = [0.32, 0.34, 0.37, 1.0]
        b.friction[:] = [0.8, 0.005, 0.0001]
        b.contype = 2
        b.conaffinity = 3
        b.group = 3

    add_static_box("factory_tray_floor", (0.0, -1.70, 0.7675), (0.21, 0.15, 0.0075))
    add_static_box("factory_tray_wall_n", (0.0, -1.8425, 0.83), (0.21, 0.0075, 0.07))
    add_static_box("factory_tray_wall_s", (0.0, -1.5575, 0.83), (0.21, 0.0075, 0.07))
    add_static_box("factory_tray_wall_w", (-0.2025, -1.70, 0.83), (0.0075, 0.135, 0.07))
    add_static_box("factory_tray_wall_e", (0.2025, -1.70, 0.83), (0.0075, 0.135, 0.07))
    add_static_box("factory_tray_divider", (0.0, -1.70, 0.8375), (0.006, 0.135, 0.0575))

    # Drop into the right-hand compartment (negative world x).
    center_site = spec.site("tray_center")
    center_site.type = mujoco.mjtGeom.mjGEOM_BOX
    center_site.pos = [-0.1005, -1.70, 0.8375]
    center_site.size = [0.09, 0.13, 0.06]
    drop_site = spec.site("tray_drop")
    drop_site.pos = [-0.1005, -1.70, 1.04]
    drop_site.size = [0.01, 0.01, 0.01]

    # ---- move the main cube and add extra workpieces -----------------------
    main_body = spec.body("cube")
    main_body.pos[:] = MAIN_CUBE

    # Free-cube density is the same as the original 5 cm, 0.15 kg cube.
    density = 0.15 / (8 * 0.025**3)
    for name, pos, half, rgba in EXTRA_CUBES:
        add_cube(spec, name, pos, half, rgba, density)

    # ---- robot base and cameras -------------------------------------------
    # Robot base: move to the handoff table and face it.
    key = spec.key("home")
    qpos = np.array(key.qpos, dtype=float)
    qpos[0:3] = BASE_POS
    yaw_q = np.array([math.cos(BASE_YAW / 2), 0.0, 0.0, math.sin(BASE_YAW / 2)])
    qpos[3:7] = yaw_q
    # The original cube is the last 7 qpos values before the added free cubes.
    qpos[-7:] = [MAIN_CUBE[0], MAIN_CUBE[1], MAIN_CUBE[2], 1.0, 0.0, 0.0, 0.0]
    # New free cubes are appended after all original qpos entries.
    for _, pos, _, _ in EXTRA_CUBES:
        qpos = np.concatenate([qpos, [pos[0], pos[1], pos[2], 1.0, 0.0, 0.0, 0.0]])
    key.qpos = qpos.tolist()

    # Re-aim the external cameras at the handoff-table task.  The G2's own
    # head/wrist cameras are body-mounted and follow the moved base.
    for name, (pos, target, fovy) in CAMERAS.items():
        cam = spec.camera(name)
        cam.pos = list(pos)
        cam.quat = look_at_quat(pos, target).tolist()
        cam.fovy = fovy

    out = ROOT / "model" / "scene_pick_factory.xml"
    xml = spec.to_xml()
    # MjSpec's material texture list is not serialised as the MJCF `texture`
    # attribute in this version; write it explicitly for the two albedo maps.
    xml = xml.replace('<material name="room_concrete"', '<material name="room_concrete" texture="room_concrete_tex"')
    xml = xml.replace('<material name="room_ceiling"', '<material name="room_ceiling" texture="room_ceiling_tex"')
    for group in extras["groups"]:
        if group.get("texture"):
            xml = xml.replace(
                f'<material name="{group["material"]}"',
                f'<material name="{group["material"]}" texture="{group["texture"]}"',
            )
    out.write_text(xml)
    model = mujoco.MjModel.from_xml_path(str(out))
    print(
        f"wrote {out}\n"
        f"nq={model.nq} ngeom={model.ngeom} nmesh={model.nmesh} ntex={model.ntex} "
        f"ncam={model.ncam} nlight={model.nlight} mass={model.body_mass.sum():.2f}"
    )
    # Sanity check the free cube qpos.
    print("extra cube qpos:")
    for name, _, _, _ in EXTRA_CUBES:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_free")
        adr = int(model.jnt_qposadr[jid])
        print(" ", name, np.round(model.key_qpos[0, adr:adr + 3], 4))


if __name__ == "__main__":
    main()

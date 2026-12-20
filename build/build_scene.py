#!/usr/bin/env python3
"""Assemble the G2 pick-and-lift scene (robot + table + cube + actuators).

Output: model/scene_pick.xml, with a `home` keyframe and position servos.
Run:    .venv/bin/python build/build_scene.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from g2task import config as C  # noqa: E402
from g2task.ik import solve_arm_multistart  # noqa: E402
from g2task.cameras import camera_specs, load_calibration  # noqa: E402


def look_at_quat(pos, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """MuJoCo camera quaternion (camera looks down its -z axis)."""
    z = np.asarray(pos, float) - np.asarray(target, float)
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    mat = np.column_stack([x, y, z])
    q = Rotation.from_matrix(mat).as_quat()  # x y z w
    return np.array([q[3], q[0], q[1], q[2]])  # MuJoCo wants w x y z


def add_position_actuators(spec: mujoco.MjSpec) -> None:
    for name in C.POSITION_JOINTS:
        kp, kv = C.GAINS[name]
        joint = spec.joint(name)
        lo, hi = joint.range[0], joint.range[1]
        if name in C.WHEEL_JOINTS:  # continuous: no useful range from URDF
            ctrl_lo, ctrl_hi = -10.0, 10.0
        elif bool(joint.limited):
            ctrl_lo, ctrl_hi = float(lo), float(hi)
        else:
            ctrl_lo, ctrl_hi = -10.0, 10.0

        act = spec.add_actuator()
        act.name = f"act_{name}"
        act.target = name
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        act.gainprm[0] = kp
        act.biasprm[1] = -kp
        act.biasprm[2] = -kv
        act.ctrlrange[:] = [ctrl_lo, ctrl_hi]
        act.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
        effort = C.EFFORT[name]
        act.forcerange[:] = [-effort, effort]
        act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE


def _set_head(data: mujoco.MjData, model: mujoco.MjModel) -> None:
    for name, value in C.HEAD_HOME.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        data.qpos[model.jnt_qposadr[jid]] = value


def main() -> int:
    spec = mujoco.MjSpec.from_file(str(ROOT / C.ROBOT_XML))

    # ---- solve the home pose on a robot-only model ------------------------
    m = spec.compile()
    d = mujoco.MjData(m)
    root_qadr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "root")]
    home_q = {}
    for side in ("r", "l"):
        d.qpos[:] = m.qpos0
        d.qpos[root_qadr:root_qadr + 3] = [0.0, 0.0, C.BASE_Z]
        _set_head(d, m)
        q = solve_arm_multistart(
            m, d, side, C.HOME_TCP[side], C.R_GRASP, trials=120, seed=7, check_collision=True
        )
        home_q[side] = q
        # seed the next solve from a neutral other arm
        d.qpos[:] = m.qpos0
        d.qpos[root_qadr:root_qadr + 3] = [0.0, 0.0, C.BASE_Z]
    print("home q right:", np.round(home_q["r"], 3))
    print("home q left :", np.round(home_q["l"], 3))

    # ---- collision masks ---------------------------------------------------
    # Turn off self-collision inside the robot.  The CAD-derived fine hulls
    # contain constant overlaps (wheels inside the chassis boxes, arm_link5 vs
    # arm_link7, gripper four-bar internals) that are not real contacts.  Robot
    # geoms keep contype=1/conaffinity=0, while everything in the environment
    # (floor, table, cube) uses contype=2/conaffinity=1, so robot-environment
    # contacts still work.
    for g in spec.geoms:
        if g.contype or g.conaffinity:
            g.conaffinity = 0
            g.group = 3  # physics-only collision geometry: hidden by default

    # ---- world -------------------------------------------------------------
    wb = spec.worldbody
    floor = wb.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size[:] = [0.0, 0.0, 0.05]
    floor.rgba[:] = [0.52, 0.54, 0.57, 1.0]
    floor.friction[:] = [1.0, 0.005, 0.0001]
    floor.contype = 2
    floor.conaffinity = 3

    # table: top + four legs (static geoms on worldbody)
    tx, ty, tz = C.TABLE_CENTER
    hx, hy, _ = C.TABLE_HALF
    top_h = 0.02
    top = wb.add_geom()
    top.name = "table_top"
    top.type = mujoco.mjtGeom.mjGEOM_BOX
    top.pos[:] = [tx, ty, C.TABLE_TOP - top_h]
    top.size[:] = [hx, hy, top_h]
    top.rgba[:] = [0.34, 0.37, 0.42, 1.0]
    top.friction[:] = [0.8, 0.005, 0.0001]
    top.contype = 2
    top.conaffinity = 3

    leg = 0.025
    for sx in (-1, 1):
        for sy in (-1, 1):
            g = wb.add_geom()
            g.name = f"table_leg_{sx}_{sy}"
            g.type = mujoco.mjtGeom.mjGEOM_BOX
            g.pos[:] = [
                tx + sx * (hx - 0.05),
                ty + sy * (hy - 0.05),
                (C.TABLE_TOP - 2 * top_h) / 2,
            ]
            g.size[:] = [leg, leg, (C.TABLE_TOP - 2 * top_h) / 2]
            g.rgba[:] = [0.24, 0.26, 0.30, 1.0]
            g.friction[:] = [0.8, 0.005, 0.0001]
            g.contype = 2
            g.conaffinity = 3

    # cube on the table
    cube = wb.add_body()
    cube.name = "cube"
    cube.pos[:] = C.CUBE_POS
    j = cube.add_freejoint()
    j.name = "cube_free"
    cg = cube.add_geom()
    cg.name = "cube"
    cg.type = mujoco.mjtGeom.mjGEOM_BOX
    cg.size[:] = [C.CUBE_HALF] * 3
    cg.rgba[:] = [0.92, 0.23, 0.14, 1.0]
    cg.friction[:] = [1.0, 0.005, 0.0001]
    cg.contype = 2
    cg.conaffinity = 1
    cg.density = C.CUBE_MASS / (8 * C.CUBE_HALF**3)

    # tray on the table (worldbody sites are read by the pick-and-place task)
    tray_x, tray_y = C.TRAY_CENTER
    tray_hx, tray_hy = C.TRAY_HALF
    tray_w, tray_h = C.TRAY_WALL, C.TRAY_HEIGHT
    tray_floor = wb.add_geom()
    tray_floor.name = "tray_floor"
    tray_floor.type = mujoco.mjtGeom.mjGEOM_BOX
    tray_floor.pos[:] = [tray_x, tray_y, C.TABLE_TOP + C.TRAY_FLOOR / 2]
    tray_floor.size[:] = [tray_hx, tray_hy, C.TRAY_FLOOR / 2]
    tray_floor.rgba[:] = [0.42, 0.54, 0.66, 1.0]
    tray_floor.friction[:] = [0.8, 0.005, 0.0001]
    tray_floor.contype = 2
    tray_floor.conaffinity = 3
    for name, x, y, sx, sy in (
        ("tray_wall_n", tray_x, tray_y - (tray_hy - tray_w / 2), tray_hx, tray_w / 2),
        ("tray_wall_s", tray_x, tray_y + (tray_hy - tray_w / 2), tray_hx, tray_w / 2),
        ("tray_wall_w", tray_x - (tray_hx - tray_w / 2), tray_y, tray_w / 2, tray_hy),
        ("tray_wall_e", tray_x + (tray_hx - tray_w / 2), tray_y, tray_w / 2, tray_hy),
    ):
        g = wb.add_geom()
        g.name = name
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.pos[:] = [x, y, C.TABLE_TOP + tray_h / 2]
        g.size[:] = [sx, sy, tray_h / 2]
        g.rgba[:] = [0.42, 0.54, 0.66, 1.0]
        g.friction[:] = [0.8, 0.005, 0.0001]
        g.contype = 2
        g.conaffinity = 3

    center = wb.add_site()
    center.name = "tray_center"
    center.type = mujoco.mjtGeom.mjGEOM_BOX
    center.pos[:] = [tray_x, tray_y, C.TABLE_TOP + tray_h / 2]
    center.size[:] = [tray_hx - tray_w, tray_hy - tray_w, tray_h / 2]
    drop = wb.add_site()
    drop.name = "tray_drop"
    drop.pos[:] = [tray_x, tray_y, C.TABLE_TOP + tray_h + 0.14]
    drop.size[:] = [0.01, 0.01, 0.01]

    # ---- lighting / look ---------------------------------------------------
    key = wb.add_light()
    key.name = "key"
    key.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    key.dir[:] = [-0.55, 0.4, -1.0]
    key.diffuse[:] = [0.85, 0.85, 0.85]
    key.specular[:] = [0.25, 0.25, 0.25]
    fill = wb.add_light()
    fill.name = "fill"
    fill.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    fill.dir[:] = [0.6, -0.3, -0.8]
    fill.diffuse[:] = [0.35, 0.35, 0.4]
    fill.specular[:] = [0.0, 0.0, 0.0]

    sky = spec.add_texture()
    sky.name = "skybox"
    sky.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
    sky.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
    sky.rgb1[:] = [0.55, 0.62, 0.72]
    sky.rgb2[:] = [0.12, 0.15, 0.22]
    sky.width = 512
    sky.height = 3072

    for name, pos, target, fovy in (
        ("front", (2.05, -1.65, 1.55), (0.33, -0.08, 0.82), 45.0),
        ("closeup", (1.18, -0.98, 1.12), (0.53, -0.18, 0.80), 40.0),
        ("side", (0.82, -2.05, 1.05), (0.42, -0.05, 0.85), 45.0),
    ):
        cam = wb.add_camera()
        cam.name = name
        cam.pos[:] = pos
        cam.quat[:] = look_at_quat(pos, target)
        cam.fovy = fovy

    # Official G2 RGB cameras: head, hand_left, hand_right (see
    # assets/camera_calibration.json for mount frames, extrinsics and the full
    # OpenCV intrinsics).
    for vspec in camera_specs(load_calibration()).values():
        cam = spec.body(vspec["body"]).add_camera()
        cam.name = vspec["name"]
        cam.pos[:] = vspec["pos"]
        cam.quat[:] = vspec["quat"]
        cam.fovy = vspec["fovy"]
        cam.resolution[:] = [vspec["width"], vspec["height"]]

    # ---- actuators ---------------------------------------------------------
    add_position_actuators(spec)
    spec.option.timestep = 0.002
    spec.visual.global_.offwidth = 1920
    spec.visual.global_.offheight = 1080
    spec.visual.global_.fovy = 45.0
    spec.visual.headlight.ambient[:] = [0.28, 0.28, 0.28]
    spec.visual.headlight.diffuse[:] = [0.35, 0.35, 0.35]
    spec.visual.headlight.specular[:] = [0.05, 0.05, 0.05]
    spec.visual.quality.shadowsize = 4096

    # Stiffen the gripper's mimic (four-bar) equalities; the URDF default is
    # very soft and the fingers lag the master joint by ~0.2 rad while closing.
    for eq in spec.equalities:
        eq.solref[:] = [0.005, 1.0]

    # ---- keyframe ----------------------------------------------------------
    m = spec.compile()
    d = mujoco.MjData(m)
    d.qpos[:] = m.qpos0
    d.qpos[root_qadr:root_qadr + 3] = [0.0, 0.0, C.BASE_Z]
    _set_head(d, m)
    for side, q in home_q.items():
        for name, val in zip(C.arm_joint_names(side), q):
            d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)]] = val
    cube_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
    d.qpos[m.jnt_qposadr[cube_jid]:m.jnt_qposadr[cube_jid] + 3] = C.CUBE_POS
    d.qpos[m.jnt_qposadr[cube_jid] + 3:m.jnt_qposadr[cube_jid] + 7] = [1.0, 0.0, 0.0, 0.0]

    ctrl = np.zeros(m.nu)
    for ai in range(m.nu):
        aname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, ai)
        jname = aname.removeprefix("act_")
        if jname in C.LEFT_ARM_JOINTS:
            ctrl[ai] = home_q["l"][C.LEFT_ARM_JOINTS.index(jname)]
        elif jname in C.RIGHT_ARM_JOINTS:
            ctrl[ai] = home_q["r"][C.RIGHT_ARM_JOINTS.index(jname)]
        else:
            ctrl[ai] = C.HOLD_TARGET[jname]

    key = spec.add_key()
    key.name = C.KEYFRAME
    key.qpos = d.qpos.tolist()
    key.ctrl = ctrl.tolist()

    # Debug site markers (TCPs/trays) are useful for IK but look like floating
    # spheres in renders; make them transparent without removing their data.
    for site in spec.sites:
        site.rgba = [0.0, 0.0, 0.0, 0.0]

    out = ROOT / C.SCENE_XML
    out.write_text(spec.to_xml())
    print(f"wrote {out}")

    model = mujoco.MjModel.from_xml_path(str(out))
    print(
        f"nq={model.nq} nv={model.nv} nu={model.nu} ngeom={model.ngeom} "
        f"nkey={model.nkey} ncam={model.ncam} mass={model.body_mass.sum():.2f}"
    )
    # quick self-collision check at home (excluding cube/table/floor contacts)
    dd = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, dd, 0)
    mujoco.mj_forward(model, dd)
    for i in range(dd.ncon):
        c = dd.contact[i]
        n1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[c.geom1])
        n2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[c.geom2])
        print("contact", i, "dist", round(c.dist, 4), n1, "<->", n2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

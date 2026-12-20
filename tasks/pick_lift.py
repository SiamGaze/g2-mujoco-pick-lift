#!/usr/bin/env python3
"""G2 task in MuJoCo: pick a cube and place it in the tray.

The robot drives no wheels: its wheel servos act as brakes.  The right arm
tracks a smooth Cartesian path with closed-loop damped-least-squares IK, closes
its two-finger gripper on a selected cube, carries it over the tray, releases
it, and retracts.

When rendering, the task also records the three official G2 RGB camera views
(head, left wrist, right wrist), both as individual streams and as a combined
three-view video.

Run:
    MUJOCO_GL=glfw .venv/bin/python tasks/pick_lift.py
    .venv/bin/python tasks/pick_lift.py --no-render
    .venv/bin/python tasks/pick_lift.py --no-views
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Must be set before importing mujoco on macOS for the GLFW renderer.
os.environ.setdefault("MUJOCO_GL", "glfw")

import mujoco  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from g2task import config as C  # noqa: E402
from g2task.cameras import compose_four_view, compose_three_view, load_calibration  # noqa: E402
from g2task.ik import ArmIK  # noqa: E402


def smoothstep(s: float) -> float:
    """Minimum-jerk 0->1 interpolation."""
    s = min(max(s, 0.0), 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


@dataclass
class Phase:
    name: str
    duration: float
    start: np.ndarray | None = None
    end: np.ndarray | None = None
    grip_from: float = C.GRIPPER_OPEN
    grip_to: float = C.GRIPPER_OPEN


def build_phases(home=None, cube=None, tray_drop=None, tray_retract=None) -> list[Phase]:
    """Build pick-and-place phases from the actual scene poses.

    The tray is read from worldbody sites by :class:`PickLift`; passing scene
    poses keeps the controller usable when a variant moves the robot, table or
    tray, instead of hard-coding the original coordinates.
    """
    home = C.HOME_TCP["r"] if home is None else np.asarray(home)
    cube = C.CUBE_POS if cube is None else np.asarray(cube)
    cube_z = C.CUBE_POS[2]
    pre = np.array(
        [cube[0], cube[1], cube[2] + (C.PREGRASP_Z - cube_z)]
    )
    grasp = np.array(
        [cube[0], cube[1], cube[2] + (C.GRASP_Z - cube_z)]
    )
    lift = np.array(
        [cube[0], cube[1], cube[2] + (C.LIFT_Z - cube_z)]
    )
    if tray_drop is None or tray_retract is None:
        raise ValueError("tray_drop and tray_retract site poses are required")
    tray_drop = np.asarray(tray_drop, dtype=float)
    tray_retract = np.asarray(tray_retract, dtype=float)
    return [
        Phase("settle", 1.0, home, home),
        Phase("move_to_pre", 2.0, home, pre),
        Phase("hold_pre", 0.35, pre, pre),
        Phase("descend", 0.85, pre, grasp),
        Phase("hold_grasp", 0.35, grasp, grasp),
        Phase("close_gripper", 0.7, grasp, grasp, C.GRIPPER_OPEN, C.GRIPPER_CLOSE),
        Phase("hold_grip", 0.35, grasp, grasp),
        Phase("lift", 1.0, grasp, lift),
        Phase("move_to_tray", 1.3, lift, tray_drop),
        Phase("hold_tray", 0.25, tray_drop, tray_drop),
        Phase("open_gripper", 0.6, tray_drop, tray_drop, C.GRIPPER_CLOSE, C.GRIPPER_OPEN),
        Phase("release", 0.4, tray_drop, tray_drop),
        Phase("retract", 0.8, tray_drop, tray_retract),
        Phase("hold_end", 0.4, tray_retract, tray_retract),
    ]


class PickLift:
    def __init__(
        self,
        scene: str = C.SCENE_XML,
        render: bool = False,
        views: bool = True,
        out_dir: str = "results",
        target: str = "cube",
    ):
        self.m = mujoco.MjModel.from_xml_path(str(ROOT / scene))
        self.d = mujoco.MjData(self.m)
        mujoco.mj_resetDataKeyframe(self.m, self.d, 0)
        mujoco.mj_forward(self.m, self.d)
        self.home_ctrl = self.m.key_ctrl[0].copy()
        self.d.ctrl[:] = self.home_ctrl
        self.ik = ArmIK(self.m, mujoco.MjData(self.m), "r")
        self.arm_act = np.array(
            [
                mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{n}")
                for n in C.RIGHT_ARM_JOINTS
            ]
        )
        self.grip_act = mujoco.mj_name2id(
            self.m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{C.RIGHT_GRIPPER_JOINT}"
        )
        # Gravity / Coriolis feed-forward for both arms.  The position servos
        # alone sag by ~0.03 rad at the shoulder, which is centimetres at the
        # TCP; adding the bias torque removes that steady-state error.
        self.comp_dofs = np.array(
            [
                self.m.jnt_dofadr[
                    mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)
                ]
                for n in C.LEFT_ARM_JOINTS + C.RIGHT_ARM_JOINTS
            ]
        )
        self.target = target
        target_joint = f"{target}_free"
        target_jid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, target_joint)
        if target_jid < 0:
            raise ValueError(f"target {target!r} has no free joint {target_joint!r}")
        self.cube_qadr = int(self.m.jnt_qposadr[target_jid])
        self.cube_initial = self.d.qpos[self.cube_qadr:self.cube_qadr + 3].copy()
        self.tcp_site = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "tcp_r")
        self.home_tcp = self._tcp_actual()
        self.tray_center_site = mujoco.mj_name2id(
            self.m, mujoco.mjtObj.mjOBJ_SITE, "tray_center"
        )
        self.tray_drop_site = mujoco.mj_name2id(
            self.m, mujoco.mjtObj.mjOBJ_SITE, "tray_drop"
        )
        if self.tray_center_site < 0 or self.tray_drop_site < 0:
            raise ValueError("scene needs `tray_center` and `tray_drop` sites for pick-and-place")
        self.tray_center = self.d.site_xpos[self.tray_center_site].copy()
        self.tray_drop = self.d.site_xpos[self.tray_drop_site].copy()
        self.tray_half = self.m.site_size[self.tray_center_site].copy()
        self.render = render
        self.views = bool(render and views)
        self.out_dir = ROOT / out_dir
        self.views_dir = self.out_dir / "views"
        self.calibration = load_calibration() if self.views else None
        self.log: list[dict] = []
        self.phases = build_phases(
            home=self.home_tcp,
            cube=self.cube_initial,
            tray_drop=self.tray_drop,
            tray_retract=self.tray_drop + np.array([0.0, 0.0, 0.12]),
        )
        self.total_time = sum(p.duration for p in self.phases)
        self._writers: dict[str, object] = {}
        self._comp_writer = None
        self._four_view_writer = None
        self._imageio = None
        self._iio = None
        self.renderer = None
        self._view_renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        self._full_renderers: dict[tuple[int, int], mujoco.Renderer] = {}

    # -- control helpers ----------------------------------------------------
    def set_right_arm_target(self, q: np.ndarray) -> None:
        self.d.ctrl[self.arm_act] = q

    def set_other_targets_home(self) -> None:
        self.d.ctrl[:] = self.home_ctrl

    # -- render helpers -----------------------------------------------------
    def _view_renderer(self, cam: str) -> mujoco.Renderer:
        w, h = C.VIEW_VIDEO_RES[cam]
        key = (h, w)
        if key not in self._view_renderers:
            self._view_renderers[key] = mujoco.Renderer(self.m, h, w)
        return self._view_renderers[key]

    def _full_renderer(self, cam: str) -> mujoco.Renderer:
        w, h = C.VIEW_FULL_RES[cam]
        key = (h, w)
        if key not in self._full_renderers:
            self._full_renderers[key] = mujoco.Renderer(self.m, h, w)
        return self._full_renderers[key]

    def _save_view_stills(self, tag: str) -> None:
        if not self.views:
            return
        images = {}
        for cam in C.VIEW_CAMERAS:
            r = self._full_renderer(cam)
            r.update_scene(self.d, camera=cam)
            img = r.render()
            images[cam] = img
            self._iio.imwrite(self.views_dir / f"{cam}_{tag}.png", img)
        self._iio.imwrite(self.views_dir / f"three_view_{tag}.png", compose_three_view(images))
        # 2x2 composite with the external main view
        self.renderer.update_scene(self.d, camera="front")
        main_img = self.renderer.render()
        self._iio.imwrite(
            self.views_dir / f"four_view_{tag}.png",
            compose_four_view({"main": main_img, **images}),
        )

    def _close_video_writers(self) -> None:
        for w in self._writers.values():
            w.close()
        self._writers.clear()
        if self._comp_writer is not None:
            self._comp_writer.close()
            self._comp_writer = None
        if self._four_view_writer is not None:
            self._four_view_writer.close()
            self._four_view_writer = None

    def _close_renderers(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
        for r in self._view_renderers.values():
            r.close()
        self._view_renderers.clear()
        for r in self._full_renderers.values():
            r.close()
        self._full_renderers.clear()

    # -- main loop -----------------------------------------------------------
    def run(self, video: str | None = None) -> dict:
        d, m = self.d, self.m
        dt = float(m.opt.timestep)
        render_dt = 1.0 / 30.0
        next_render = 0.0

        if self.render:
            import imageio
            import imageio.v3 as iio

            self._imageio = imageio
            self._iio = iio
            self.out_dir.mkdir(parents=True, exist_ok=True)
            self.renderer = mujoco.Renderer(m, 720, 1280)
            self.renderer.update_scene(d, camera="front")
            if video:
                out = Path(video)
                out.parent.mkdir(parents=True, exist_ok=True)
                self._writers["main"] = imageio.get_writer(out, fps=30, quality=8, macro_block_size=1)
            if self.views:
                self.views_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / C.CAMERA_CALIBRATION, self.views_dir / "camera_calibration.json")
                for cam in C.VIEW_CAMERAS:
                    self._writers[cam] = imageio.get_writer(
                        self.views_dir / f"{cam}.mp4", fps=30, quality=8, macro_block_size=1
                    )

        # current desired end-effector pose, starting at home
        command_pos = self.home_tcp.copy()
        command_rot = C.R_GRASP.copy()
        grip_command = C.GRIPPER_OPEN
        q_target = self.home_ctrl[self.arm_act].copy()
        t_global = 0.0
        started = time.time()

        # log start
        self._log_row(0.0, "start")

        try:
            for phase in self.phases:
                # how many physics steps this phase lasts (round to dt)
                n_steps = max(1, int(round(phase.duration / dt)))
                for k in range(n_steps):
                    t_phase = k * dt
                    s = smoothstep(t_phase / max(phase.duration, dt))
                    command_pos = (1 - s) * phase.start + s * phase.end
                    if phase.name in ("close_gripper", "open_gripper"):
                        grip_command = (1 - s) * phase.grip_from + s * phase.grip_to

                    # closed-loop IK from the current state, update every 5 ms
                    if k % 5 == 0:
                        self.ik.data.qpos[:] = d.qpos
                        q_target, pe, re = self.ik.solve(
                            command_pos, command_rot, q_seed=q_target, iters=30, max_step=0.2
                        )
                        mujoco.mj_forward(m, d)
                        d.qfrc_applied[:] = 0.0
                        d.qfrc_applied[self.comp_dofs] = d.qfrc_bias[self.comp_dofs]

                    self.set_other_targets_home()
                    self.set_right_arm_target(q_target)
                    self.d.ctrl[self.grip_act] = grip_command

                    mujoco.mj_step(m, d)
                    t_global += dt

                    if t_global >= next_render - 1e-9:
                        next_render += render_dt
                        if self.render and (video or self.views):
                            self.renderer.update_scene(d, camera="front")
                            main_img = self.renderer.render()
                            if video:
                                self._writers["main"].append_data(main_img)
                            if self.views:
                                frames = {}
                                for cam in C.VIEW_CAMERAS:
                                    r = self._view_renderer(cam)
                                    r.update_scene(d, camera=cam)
                                    img = r.render()
                                    frames[cam] = img
                                    self._writers[cam].append_data(img)
                                composite = compose_three_view(frames)
                                if self._comp_writer is None:
                                    self._comp_writer = self._imageio.get_writer(
                                        self.views_dir / "three_view.mp4", fps=30, quality=8, macro_block_size=1
                                    )
                                self._comp_writer.append_data(composite)
                                four = compose_four_view({"main": main_img, **frames})
                                if self._four_view_writer is None:
                                    self._four_view_writer = self._imageio.get_writer(
                                        self.views_dir / "four_view.mp4",
                                        fps=30,
                                        quality=8,
                                        macro_block_size=1,
                                    )
                                self._four_view_writer.append_data(four)

                    if int(round(t_global / dt)) % 50 == 0:
                        self._log_row(t_global, phase.name, command_pos)

                if self.views and phase.name in ("hold_grasp", "hold_end"):
                    self._save_view_stills("grasp" if phase.name == "hold_grasp" else "final")
                self._log_row(t_global, phase.name + "_end", command_pos)

            self._close_video_writers()

            # close-up stills at the end for the report
            if self.render:
                for cam in ("closeup", "front"):
                    self.renderer.update_scene(d, camera=cam)
                    img = self.renderer.render()
                    path = self.out_dir / f"pick_lift_final_{cam}.png"
                    self._iio.imwrite(path, img)

            metrics = self._metrics(t_global, time.time() - started)
            metrics["controller"] = {
                "phases": [
                    {"name": p.name, "duration": p.duration} for p in self.phases
                ]
            }
            if self.views:
                metrics["views"] = {
                    "cameras": list(C.VIEW_CAMERAS),
                    "video_dir": str(self.views_dir.relative_to(ROOT)),
                    "individual_video": {
                        cam: str((self.views_dir / f"{cam}.mp4").relative_to(ROOT))
                        for cam in C.VIEW_CAMERAS
                    },
                    "composite_video": str((self.views_dir / "three_view.mp4").relative_to(ROOT)),
                    "quad_video": str((self.views_dir / "four_view.mp4").relative_to(ROOT)),
                    "stills": {
                        tag: {
                            "individual": {
                                cam: str((self.views_dir / f"{cam}_{tag}.png").relative_to(ROOT))
                                for cam in C.VIEW_CAMERAS
                            },
                            "composite": str(
                                (self.views_dir / f"three_view_{tag}.png").relative_to(ROOT)
                            ),
                            "quad": str(
                                (self.views_dir / f"four_view_{tag}.png").relative_to(ROOT)
                            ),
                        }
                        for tag in ("grasp", "final")
                    },
                    "video_resolution": {
                        cam: list(C.VIEW_VIDEO_RES[cam]) for cam in C.VIEW_CAMERAS
                    },
                    "full_resolution": {
                        cam: list(C.VIEW_FULL_RES[cam]) for cam in C.VIEW_CAMERAS
                    },
                    "calibration": str((self.views_dir / "camera_calibration.json").relative_to(ROOT)),
                }
            if video:
                metrics["video"] = str(Path(video).resolve().relative_to(ROOT)) if Path(video).resolve().is_relative_to(ROOT) else str(video)
            return metrics
        finally:
            self._close_video_writers()
            self._close_renderers()

    # -- logging -------------------------------------------------------------
    def _tcp_actual(self):
        return self.d.site_xpos[self.tcp_site].copy()

    def _log_row(self, t: float, phase: str, command_pos=None) -> None:
        d, m = self.d, self.m
        cube = d.qpos[self.cube_qadr:self.cube_qadr + 3].copy()
        tcp = self._tcp_actual()
        row = {
            "t": round(t, 3),
            "phase": phase,
            "cube": np.round(cube, 4).tolist(),
            "tcp": np.round(tcp, 4).tolist(),
            "base": np.round(d.qpos[:3], 4).tolist(),
            "gripper": round(float(d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, C.RIGHT_GRIPPER_JOINT)]]), 4),
            "ncon": int(d.ncon),
        }
        if command_pos is not None:
            row["tcp_target"] = np.round(np.asarray(command_pos), 4).tolist()
            row["tcp_err"] = round(float(np.linalg.norm(tcp - np.asarray(command_pos))), 4)
        self.log.append(row)

    def _metrics(self, t: float, wall: float) -> dict:
        d = self.d
        cube = d.qpos[self.cube_qadr:self.cube_qadr + 3].copy()
        tcp = self._tcp_actual()
        lifted = float(cube[2] - self.cube_initial[2])
        peak_lift = (
            max(float(row["cube"][2]) for row in self.log if "cube" in row)
            - float(self.cube_initial[2])
        )
        in_gripper = float(np.linalg.norm(cube - tcp))
        # target-gripper contacts
        target_bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, self.target)
        contact_force = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            if self.m.geom_bodyid[c.geom1] == target_bid or self.m.geom_bodyid[c.geom2] == target_bid:
                f = np.zeros(6)
                mujoco.mj_contactForce(self.m, d, i, f)
                contact_force += float(np.linalg.norm(f[:3]))
        dx = float(cube[0] - self.tray_center[0])
        dy = float(cube[1] - self.tray_center[1])
        in_tray = bool(
            abs(dx) <= float(self.tray_half[0])
            and abs(dy) <= float(self.tray_half[1])
            and cube[2] <= self.tray_center[2] + float(self.tray_half[2]) + 0.02
        )
        success = bool(in_tray)
        return {
            "task": "pick_and_place",
            "success": success,
            "cube_initial": np.round(self.cube_initial, 4).tolist(),
            "cube_final": np.round(cube, 4).tolist(),
            "cube_lift_m": round(lifted, 4),
            "peak_lift_m": round(peak_lift, 4),
            "in_tray": in_tray,
            "tray_center": np.round(self.tray_center, 4).tolist(),
            "tray_half": np.round(self.tray_half, 4).tolist(),
            "target": self.target,
            "cube_tcp_distance_m": round(in_gripper, 4),
            "tcp_final": np.round(tcp, 4).tolist(),
            "base_final": np.round(d.qpos[:3], 4).tolist(),
            "contact_force_on_cube_n": round(contact_force, 2),
            "sim_time_s": round(t, 3),
            "wall_time_s": round(wall, 2),
            "log": self.log,
        }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--no-views", action="store_true")
    ap.add_argument("--video", default=None)
    ap.add_argument("--metrics", default=None)
    ap.add_argument("--scene", default=C.SCENE_XML)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--target", default="cube", help="free body to pick on the factory table")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    video = args.video or str(ROOT / out_dir / "pick_lift.mp4")
    metrics_path = args.metrics or str(ROOT / out_dir / "pick_lift_metrics.json")
    task = PickLift(
        scene=args.scene,
        render=not args.no_render,
        views=not args.no_views,
        out_dir=args.out_dir,
        target=args.target,
    )
    metrics = task.run(video=video if not args.no_render else None)
    out = Path(metrics_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if k != "log"}, indent=2))
    return 0 if metrics["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

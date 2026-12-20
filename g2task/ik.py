"""Small damped-least-squares inverse kinematics helper for G2's arms."""

from __future__ import annotations

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .config import ARM_JOINT_BASE


class ArmIK:
    """Solve a 6-D pose task for one 7-DoF arm using a scratch MjData."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, side: str):
        assert side in ("l", "r")
        self.model = model
        self.data = data
        self.side = side
        base = ARM_JOINT_BASE[side]
        self.joint_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"idx{base + i}_arm_{side}_joint{i + 1}")
            for i in range(7)
        ]
        self.qpos_adr = np.array([model.jnt_qposadr[j] for j in self.joint_ids])
        self.dof_adr = np.array([model.jnt_dofadr[j] for j in self.joint_ids])
        self.lo = model.jnt_range[self.joint_ids, 0].copy()
        self.hi = model.jnt_range[self.joint_ids, 1].copy()
        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"tcp_{side}")
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    # -- kinematics ---------------------------------------------------------
    def q(self) -> np.ndarray:
        return self.data.qpos[self.qpos_adr].copy()

    def set_q(self, q: np.ndarray) -> None:
        self.data.qpos[self.qpos_adr] = np.clip(q, self.lo, self.hi)

    def pose(self) -> tuple[np.ndarray, np.ndarray]:
        d = self.data
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)
        return d.site_xpos[self.site_id].copy(), d.site_xmat[self.site_id].reshape(3, 3).copy()

    # -- solver -------------------------------------------------------------
    def solve(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        q_seed: np.ndarray | None = None,
        *,
        iters: int = 80,
        pos_tol: float = 1.5e-3,
        rot_tol: float = 1.5e-2,
        pos_weight: float = 1.0,
        rot_weight: float = 0.6,
        damping: float = 0.03,
        max_step: float = 0.25,
    ) -> tuple[np.ndarray, float, float]:
        """Solve; returns (q, position_error_m, rotation_error_rad)."""
        d = self.data
        if q_seed is not None:
            self.set_q(np.asarray(q_seed, dtype=float))
        q = self.q()
        target_pos = np.asarray(target_pos, dtype=float)
        target_rot = np.asarray(target_rot, dtype=float)

        for _ in range(iters):
            self.set_q(q)
            p, r = self.pose()
            e_pos = target_pos - p
            e_rot = Rotation.from_matrix(target_rot @ r.T).as_rotvec()
            if np.linalg.norm(e_pos) < pos_tol and np.linalg.norm(e_rot) < rot_tol:
                break
            mujoco.mj_jacSite(self.model, d, self._jacp, self._jacr, self.site_id)
            jac = np.vstack(
                [
                    pos_weight * self._jacp[:, self.dof_adr],
                    rot_weight * self._jacr[:, self.dof_adr],
                ]
            )
            err = np.concatenate([pos_weight * e_pos, rot_weight * e_rot])
            dq = jac.T @ np.linalg.solve(jac @ jac.T + damping * np.eye(6), err)
            step = np.linalg.norm(dq)
            if step > max_step:
                dq *= max_step / step
            q = np.clip(q + dq, self.lo, self.hi)

        self.set_q(q)
        p, r = self.pose()
        pos_err = float(np.linalg.norm(target_pos - p))
        rot_err = float(np.linalg.norm(Rotation.from_matrix(target_rot @ r.T).as_rotvec()))
        return q, pos_err, rot_err

    def self_collision_count(self) -> int:
        """Contacts between this arm side and any other body (robot-only model)."""
        mujoco.mj_forward(self.model, self.data)
        d = self.data
        if d.ncon == 0:
            return 0
        arm_bodies = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, b)
            for b in (
                [f"arm_{self.side}_link{i}" for i in range(1, 8)]
                + [f"gripper_{self.side}_{n}" for n in (
                    "left_inner_link", "left_outer_link", "left_support_link",
                    "right_inner_link", "right_outer_link", "right_support_link",
                )]
            )
        }
        arm_bodies = {b for b in arm_bodies if b >= 0}
        count = 0
        for i in range(d.ncon):
            con = d.contact[i]
            b1 = self.model.geom_bodyid[con.geom1]
            b2 = self.model.geom_bodyid[con.geom2]
            if (b1 in arm_bodies) != (b2 in arm_bodies):
                count += 1
        return count


def solve_arm_multistart(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    side: str,
    target_pos: np.ndarray,
    target_rot: np.ndarray,
    *,
    trials: int = 80,
    seed: int = 0,
    min_margin: float = 0.02,
    check_collision: bool = True,
) -> np.ndarray:
    """Random-restart IK, returning the lowest-norm collision-free solution."""
    ik = ArmIK(model, data, side)
    rng = np.random.default_rng(seed)
    best = None
    for trial in range(trials):
        q0 = rng.uniform(ik.lo, ik.hi)
        q_seed = None if trial == 0 else q0
        q, pe, re = ik.solve(target_pos, target_rot, q_seed=q_seed, iters=120)
        if pe > 3e-3 or re > 2e-2:
            continue
        margin = float(np.min(np.minimum(q - ik.lo, ik.hi - q)))
        if margin < min_margin:
            continue
        if check_collision:
            ik.set_q(q)
            if ik.self_collision_count() > 0:
                continue
        cost = float(np.linalg.norm(q))
        if best is None or cost < best[0]:
            best = (cost, q)
    if best is None:
        raise RuntimeError(f"no IK solution for side={side} target={target_pos} rot={target_rot.tolist()}")
    return best[1]

"""Damped least-squares inverse kinematics for the tcp site."""

import mujoco
import numpy as np

from envs.robots import Robot


class IKError(RuntimeError):
    pass


class IKSolver:
    def __init__(self, model: mujoco.MjModel, robot: Robot):
        self.model, self.data = model, mujoco.MjData(model)
        self.site = model.site("tcp").id
        joints = [model.joint(name) for name in robot.arm_joints]
        self.qpos = np.array([j.qposadr[0] for j in joints])
        self.dofs = np.array([j.dofadr[0] for j in joints])
        self.low, self.high = np.array([j.range for j in joints]).T

    def error(self, q: np.ndarray, pos: np.ndarray, rot: np.ndarray) -> np.ndarray:
        """World-frame position (m) and rotation (rad) error, and refreshed kinematics."""
        self.data.qpos[self.qpos] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        delta = rot @ self.data.site_xmat[self.site].reshape(3, 3).T
        quat, rotvec = np.zeros(4), np.zeros(3)
        mujoco.mju_mat2Quat(quat, delta.ravel())
        mujoco.mju_quat2Vel(rotvec, quat, 1.0)
        return np.concatenate([pos - self.data.site_xpos[self.site], rotvec])

    def solve(self, pos, rot, q0, iterations=200, pos_tol=2e-4, rot_tol=np.deg2rad(0.5)) -> np.ndarray:
        q = np.array(q0, dtype=float)
        jac = np.zeros((6, self.model.nv))
        weight = np.array([1, 1, 1, 0.1, 0.1, 0.1])  # 0.1 m per rad
        for _ in range(iterations):
            err = self.error(q, pos, rot)
            if np.linalg.norm(err[:3]) < pos_tol and np.linalg.norm(err[3:]) < rot_tol:
                return q
            mujoco.mj_jacSite(self.model, self.data, jac[:3], jac[3:], self.site)
            j = weight[:, None] * jac[:, self.dofs]
            dq = j.T @ np.linalg.solve(j @ j.T + 1e-6 * np.eye(6), weight * err)
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.low, self.high)
        raise IKError(f"no solution: off by {1e3 * np.linalg.norm(err[:3]):.1f} mm, "
                      f"{np.rad2deg(np.linalg.norm(err[3:])):.1f} deg")

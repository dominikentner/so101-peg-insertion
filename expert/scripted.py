"""Scripted expert. Uses true object poses, which the learned policies never see."""

from collections.abc import Iterator

import numpy as np

from envs.peg_insertion import CONTROL_HZ, PegInsertionEnv, rot_z
from expert.ik import IKError, IKSolver

GRASP_HEIGHT = 0.040  # tcp height above the bottom of the peg
APPROACH_CLEARANCE = 0.012  # height of the open fingertips / carried peg over obstacles
CONTACT_NOISE = 0.1  # disturbance scale near contact, relative to free motion
QUARTER_TURNS = np.arange(4) * np.pi / 2  # the peg and hole look the same every 90 deg


class Expert:
    def __init__(self, env: PegInsertionEnv):
        self.env, self.robot = env, env.robot
        self.ik = IKSolver(env.model, env.robot)

    def actions(self) -> Iterator[np.ndarray]:
        """Yield one joint target per control step; the caller steps the env in between."""
        env, robot, task = self.env, self.robot, self.env.task
        self.q = np.array(robot.home)
        self.grip = robot.gripper_open
        self.noise_scale = 1.0  # how much disturbance the current step tolerates

        # Approach with the non-moving finger held clear of the peg, then close onto it.
        peg_pos, peg_rot = env.pose("peg")
        peg_yaw = np.arctan2(peg_rot[1, 0], peg_rot[0, 0])
        grasp = np.array([*peg_pos[:2], GRASP_HEIGHT])
        yaw, _ = self._best_yaw(grasp, peg_yaw + QUARTER_TURNS, np.array(robot.home))
        shifted = grasp - rot_z(yaw)[:, 0] * robot.fixed_finger_clearance
        above = shifted + [0, 0, task.peg_length - GRASP_HEIGHT + 0.008 + APPROACH_CLEARANCE]
        yield from self._joint_move(above, yaw, 1.3)
        yield from self._line(above, shifted, yaw, 0.8, noise=(1.0, CONTACT_NOISE))
        yield from self._line(shifted, grasp, yaw, 0.3)
        self.grip = robot.gripper_closed
        yield from self._hold(0.5)

        # Plan the rest for the peg as it actually sits in the gripper.
        peg_pos, peg_rot = env.pose("peg")
        tcp = env.data.site("tcp")
        tcp_rot = tcp.xmat.reshape(3, 3)
        in_hand = tcp_rot.T @ (peg_pos - tcp.xpos)
        in_hand_rot = tcp_rot.T @ peg_rot
        in_hand_yaw = np.arctan2(in_hand_rot[1, 0], in_hand_rot[0, 0])

        carry = np.array([0, 0, task.hole_depth + APPROACH_CLEARANCE])
        yield from self._line(grasp, grasp + carry, yaw, 0.7, noise=(CONTACT_NOISE, 1.0))

        hole_pos, hole_rot = env.pose("hole")
        hole_yaw = np.arctan2(hole_rot[1, 0], hole_rot[0, 0])
        centre = hole_pos + [0, 0, task.peg_length / 2]
        yaw, _ = self._best_yaw(centre - in_hand + carry, hole_yaw - in_hand_yaw + QUARTER_TURNS, self.q)
        inserted = centre - rot_z(yaw) @ in_hand
        yield from self._joint_move(inserted + carry, yaw, 1.6)
        yield from self._hold(0.3, noise=(1.0, CONTACT_NOISE))
        yield from self._line(inserted + carry, inserted + [0, 0, 0.001], yaw, 1.4)

        self.grip = robot.gripper_open
        yield from self._hold(0.4)
        yield from self._line(inserted + [0, 0, 0.001], inserted + carry, yaw, 0.6, noise=(CONTACT_NOISE, 1.0))
        yield from self._hold(0.3)

    def _best_yaw(self, pos, yaws, q0) -> tuple[float, np.ndarray]:
        """Of the equivalent yaws, the one needing the least joint motion from q0."""
        solutions = []
        for yaw in yaws:
            try:
                q = self.ik.solve(pos, rot_z(yaw), q0)
            except IKError:
                continue
            solutions.append((np.abs(q - q0).max(), yaw, q))
        if not solutions:
            raise IKError(f"no reachable yaw at {np.round(pos, 3)}")
        return min(solutions, key=lambda s: s[0])[1:]

    def _action(self) -> np.ndarray:
        return np.array([*self.q, self.grip])

    # `noise` is the disturbance scale at the start and end of a segment; by default it
    # keeps its current value.

    def _hold(self, seconds: float, noise=None):
        for s in _smooth(seconds):
            self._set_noise(noise, s)
            yield self._action()

    def _joint_move(self, pos, yaw, seconds, noise=None):
        start, goal = self.q, self.ik.solve(pos, rot_z(yaw), self.q)
        for s in _smooth(seconds):
            self.q = start + s * (goal - start)
            self._set_noise(noise, s)
            yield self._action()

    def _line(self, start, goal, yaw, seconds, noise=None):
        for s in _smooth(seconds):
            self.q = self.ik.solve(start + s * (np.asarray(goal) - start), rot_z(yaw), self.q)
            self._set_noise(noise, s)
            yield self._action()

    def _set_noise(self, noise, s: float) -> None:
        if noise is not None:
            self.noise_scale = noise[0] + s * (noise[1] - noise[0])


def _smooth(seconds: float) -> np.ndarray:
    t = np.arange(1, round(seconds * CONTROL_HZ) + 1) / round(seconds * CONTROL_HZ)
    return t * t * (3 - 2 * t)

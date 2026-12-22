"""Peg-in-hole task: pick up a square peg and insert it into a square hole."""

from dataclasses import dataclass

import mujoco
import numpy as np

from envs.calibration import CalibrationError
from envs.robots import SO101, Robot, look_at

CONTROL_HZ = 30
SUBSTEPS = 20


@dataclass(frozen=True)
class Task:
    peg_width: float = 0.016
    peg_length: float = 0.055
    clearance: float = 0.001  # gap on each side of a centred peg (m)
    hole_depth: float = 0.025
    wall: float = 0.012
    # Layout, in polar coordinates around the robot's first joint.
    peg_angle: tuple[float, float] = (-50.0, -15.0)  # deg
    hole_angle: tuple[float, float] = (15.0, 50.0)  # deg
    yaw: float = 30.0  # +/- deg relative to the radial direction


def rot_z(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def yaw_quat(yaw: float) -> np.ndarray:
    return np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])


def build_model(robot: Robot, task: Task) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(robot.scene_xml))
    robot.customize(spec)
    spec.option.timestep = 1 / (CONTROL_HZ * SUBSTEPS)
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10  # limits slow creep of the grasped peg
    spec.material("groundplane").reflectance = 0
    world, box = spec.worldbody, mujoco.mjtGeom.mjGEOM_BOX

    peg = world.add_body(name="peg", pos=[0.2, -0.1, task.peg_length / 2])
    peg.add_freejoint(name="peg")
    peg.add_geom(
        name="peg",
        type=box,
        size=[task.peg_width / 2, task.peg_width / 2, task.peg_length / 2],
        mass=0.02,
        rgba=[0.85, 0.2, 0.15, 1],
        condim=4,
        friction=[0.6, 0.005, 0.0001],
    )

    # The hole is open at the bottom: an inserted peg stands on the floor.
    hole = world.add_body(name="hole", mocap=True, pos=[0.2, 0.1, 0])
    inner = task.peg_width / 2 + task.clearance
    offset, half_long = inner + task.wall / 2, inner + task.wall
    for name, x, y, sx, sy in (
        ("x+", offset, 0, task.wall / 2, half_long),
        ("x-", -offset, 0, task.wall / 2, half_long),
        ("y+", 0, offset, inner, task.wall / 2),
        ("y-", 0, -offset, inner, task.wall / 2),
    ):
        hole.add_geom(
            name=f"hole_{name}",
            type=box,
            pos=[x, y, task.hole_depth / 2],
            size=[sx, sy, task.hole_depth / 2],
            rgba=[0.2, 0.45, 0.8, 1],
            friction=[0.3, 0.005, 0.0001],
        )

    front = np.array([0.50, 0.0, 0.32])
    world.add_camera(name="front", pos=front, quat=look_at(front, [0.16, 0, 0.04], [0, 0, 1]), fovy=40)
    return spec.compile()


class PegInsertionEnv:
    """Actions and `state` are joint positions in rad: arm joints, then gripper.

    Both are in the robot's own, possibly miscalibrated, encoder readings.
    """

    def __init__(self, robot: Robot = SO101, task: Task = Task(), image_size: tuple[int, int] = (240, 320)):
        self.robot, self.task, self.image_size = robot, task, image_size
        self.model = build_model(robot, task)
        self.data = mujoco.MjData(self.model)
        self.qpos_ids = np.array([self.model.joint(n).qposadr[0] for n in robot.actuators])
        self.act_ids = np.array([self.model.actuator(n).id for n in robot.actuators])
        self.ctrl_low, self.ctrl_high = self.model.actuator_ctrlrange[self.act_ids].T
        self._peg_qpos = self.model.joint("peg").qposadr[0]
        self._peg_body = self.model.body("peg").id
        hand = self.model.body(self.model.site("tcp").bodyid[0]).rootid[0]
        self._robot_bodies = set(np.flatnonzero(self.model.body_rootid == hand))
        self._renderer = None
        self._nominal_cameras = tuple(
            getattr(self.model, name).copy() for name in ("cam_pos", "cam_quat", "cam_fovy")
        )
        self.set_calibration_error(CalibrationError())

    def set_calibration_error(self, error: CalibrationError) -> None:
        """Replace the current error. Joint offsets take effect at the next reset."""
        model = self.model
        model.cam_pos[:], model.cam_quat[:], model.cam_fovy[:] = self._nominal_cameras
        for name in ("front", "wrist"):
            camera, camera_error = model.camera(name).id, getattr(error, name)
            shift, turn, quat = np.zeros(3), np.zeros(4), model.cam_quat[camera].copy()
            mujoco.mju_rotVecQuat(shift, np.array(camera_error.shift_mm) / 1e3, quat)
            model.cam_pos[camera] += shift
            rotation = np.deg2rad(camera_error.rotation_deg)
            angle = np.linalg.norm(rotation)
            mujoco.mju_axisAngle2Quat(turn, rotation / angle if angle else np.array([1.0, 0, 0]), angle)
            mujoco.mju_mulQuat(model.cam_quat[camera], quat, turn)
            half = np.tan(np.deg2rad(model.cam_fovy[camera]) / 2) / camera_error.focal_scale
            model.cam_fovy[camera] = np.rad2deg(2 * np.arctan(half))
        self._joint_offset = np.zeros(len(self.act_ids))
        if error.joint_offset_deg is not None:
            self._joint_offset[:-1] = np.deg2rad(error.joint_offset_deg)

    def reset(self, seed: int | None = None) -> None:
        rng = np.random.default_rng(seed)
        robot, task = self.robot, self.task
        mujoco.mj_resetData(self.model, self.data)
        start = np.array([*robot.home, robot.gripper_open]) + self._joint_offset
        self.data.qpos[self.qpos_ids] = start
        self.data.ctrl[self.act_ids] = start

        def place(angle_range):
            angle = np.deg2rad(rng.uniform(*angle_range))
            radius = rng.uniform(*robot.radius_range)
            xy = np.add(robot.base_xy, radius * np.array([np.cos(angle), np.sin(angle)]))
            return xy, angle + np.deg2rad(rng.uniform(-task.yaw, task.yaw))

        xy, yaw = place(task.peg_angle)
        self.data.qpos[self._peg_qpos : self._peg_qpos + 7] = [*xy, task.peg_length / 2, *yaw_quat(yaw)]
        xy, yaw = place(task.hole_angle)
        self.data.mocap_pos[0] = [*xy, 0]
        self.data.mocap_quat[0] = yaw_quat(yaw)
        mujoco.mj_forward(self.model, self.data)

    def step(self, action: np.ndarray) -> None:
        self.data.ctrl[self.act_ids] = np.clip(action + self._joint_offset, self.ctrl_low, self.ctrl_high)
        mujoco.mj_step(self.model, self.data, SUBSTEPS)
        mujoco.mj_forward(self.model, self.data)

    @property
    def state(self) -> np.ndarray:
        return self.data.qpos[self.qpos_ids] - self._joint_offset

    def pose(self, body: str) -> tuple[np.ndarray, np.ndarray]:
        """World position and rotation matrix. For evaluation and the expert only."""
        view = self.data.body(body)
        return view.xpos.copy(), view.xmat.reshape(3, 3).copy()

    def render(self, camera: str) -> np.ndarray:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, *self.image_size)
        self._renderer.update_scene(self.data, camera)
        return self._renderer.render()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def touching_peg(self) -> bool:
        pairs = self.model.geom_bodyid[self.data.contact.geom].reshape(-1, 2)
        return any(
            self._peg_body in pair and self._robot_bodies.intersection(pair) for pair in pairs.tolist()
        )

    def outcome(self) -> str:
        """`success`, or how the episode ended instead."""
        task = self.task
        peg_pos, peg_rot = self.pose("peg")
        hole_pos, hole_rot = self.pose("hole")
        offset = hole_rot.T @ (peg_pos - hole_pos)
        upright = peg_rot[2, 2] > np.cos(np.deg2rad(5))
        inside = np.all(np.abs(offset[:2]) < 2 * task.clearance + 0.001)
        bottom = peg_pos[2] - task.peg_length / 2
        if inside and upright and bottom < 0.003:
            return "still_held" if self.touching_peg() else "success"
        if self.touching_peg():
            return "not_inserted_held"
        near = np.linalg.norm(offset[:2]) < task.peg_width / 2 + task.wall + 0.02
        return "dropped_at_hole" if near else "dropped_elsewhere"

"""Robot descriptions. Everything specific to one arm lives here.

Tool frame convention: the `tcp` site sits midway between the closed fingertips,
with x along the closing direction and z pointing back towards the wrist, so the
gripper points straight down when the tcp z axis points up.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

ASSETS = Path(__file__).resolve().parents[1] / "assets"


@dataclass(frozen=True)
class Robot:
    name: str
    scene_xml: Path
    arm_joints: tuple[str, ...]  # actuators share the joint names
    gripper: str
    home: tuple[float, ...]  # arm joints (rad)
    gripper_open: float
    gripper_closed: float
    fixed_finger_clearance: float  # tcp shift along -x that frees a non-moving finger (m)
    base_xy: tuple[float, float]  # axis of the first joint
    radius_range: tuple[float, float]  # usable distance from that axis (m)
    customize: Callable[[mujoco.MjSpec], None]  # adds tcp, finger pads, wrist camera

    @property
    def actuators(self) -> tuple[str, ...]:
        return (*self.arm_joints, self.gripper)


def look_at(pos, target, up) -> np.ndarray:
    """Quaternion of a MuJoCo camera at `pos` facing `target` (cameras look along -z)."""
    z = np.subtract(pos, target)
    z = z / np.linalg.norm(z)
    x = np.cross(up, z)
    x = x / np.linalg.norm(x)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.column_stack([x, np.cross(z, x), z]).ravel())
    return quat


def _customize_so101(spec: mujoco.MjSpec) -> None:
    hand = spec.body("gripper")
    jaw = spec.body("moving_jaw_so101_v1")

    # MuJoCo collides meshes as convex hulls, which would fill the space between the
    # fingers. Replace the two finger meshes with boxes fitted to their inner faces.
    for body, mesh in ((hand, "wrist_roll_follower_so101_v1"), (jaw, "moving_jaw_so101_v1")):
        for geom in body.geoms:
            if geom.meshname == mesh:
                geom.contype = geom.conaffinity = 0

    # Boxes given in the hand frame as (x_min, x_max, half_y, z_min, z_max), jaw at 0 rad.
    fixed = {"pad": (-0.0119, -0.0079, 0.005, -0.106, -0.090), "back": (-0.0200, -0.0105, 0.007, -0.090, -0.060)}
    moving = {"pad": (0.0079, 0.0119, 0.005, -0.106, -0.090), "back": (0.0120, 0.0240, 0.007, -0.090, -0.060)}
    jaw_rot = np.zeros(9)
    mujoco.mju_quat2Mat(jaw_rot, jaw.quat / np.linalg.norm(jaw.quat))
    jaw_rot = jaw_rot.reshape(3, 3)
    jaw_quat_inv = np.zeros(4)
    mujoco.mju_negQuat(jaw_quat_inv, jaw.quat / np.linalg.norm(jaw.quat))

    for body, side, boxes in ((hand, "fixed", fixed), (jaw, "moving", moving)):
        for part, (x0, x1, half_y, z0, z1) in boxes.items():
            pos, quat = np.array([(x0 + x1) / 2, 0.0, (z0 + z1) / 2]), [1, 0, 0, 0]
            if body is jaw:
                pos, quat = jaw_rot.T @ (pos - jaw.pos), jaw_quat_inv
            geom = body.add_geom(
                name=f"{side}_finger_{part}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[(x1 - x0) / 2, half_y, (z1 - z0) / 2],
                pos=pos,
                quat=quat,
                group=3,
                mass=0,
            )
            if part == "pad":
                geom.condim = 4
                geom.friction = [1.2, 0.01, 0.0001]
                # Stiff and dominant: with MuJoCo's default soft contact the light peg
                # sinks into the pads and creeps out of the grasp.
                geom.priority = 1
                geom.solref = [0.004, 1]
                geom.solimp = [0.95, 0.99, 0.001, 0.5, 2]

    # Limit the grip to about 8 N at the fingertips (0.6 Nm over 75 mm). The full motor
    # torque would press with about 45 N.
    spec.actuator("gripper").forcerange = [-0.6, 0.6]

    hand.add_site(name="tcp", pos=[0, 0, -0.098], group=4)
    cam_pos = [0.0, 0.065, -0.030]
    hand.add_camera(name="wrist", pos=cam_pos, quat=look_at(cam_pos, [0.005, 0, -0.105], [0, 0, 1]), fovy=70)


SO101 = Robot(
    name="so101",
    scene_xml=ASSETS / "SO101" / "scene.xml",
    arm_joints=("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"),
    gripper="gripper",
    home=(0.0, -0.6, 0.6, 1.2, 0.0),
    gripper_open=0.45,
    gripper_closed=-0.17,
    fixed_finger_clearance=0.004,
    base_xy=(0.0388, 0.0),
    radius_range=(0.13, 0.19),
    customize=_customize_so101,
)

ROBOTS = {robot.name: robot for robot in (SO101,)}

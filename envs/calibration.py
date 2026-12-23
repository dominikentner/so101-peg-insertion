"""Calibration errors: the difference between the real setup and the assumed one."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CameraError:
    """Displacement of a camera from its nominal pose, in its own frame.

    x points right in the image, y up and z towards the viewer.
    """

    shift_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)  # rotation vector
    focal_scale: float = 1.0  # real focal length / nominal focal length


@dataclass(frozen=True)
class CalibrationError:
    front: CameraError = CameraError()
    wrist: CameraError = CameraError()
    # Encoder zero error per arm joint: real angle = reported angle + offset.
    joint_offset_deg: tuple[float, ...] | None = None


KINDS = {
    "front_shift": "mm",
    "front_rotation": "deg",
    "front_focal": "%",
    "wrist_shift": "mm",
    "wrist_rotation": "deg",
    "wrist_focal": "%",
    "joint_offset": "deg",
}


def random_error(kind: str, size: float, joints: int, seed: int) -> CalibrationError:
    """An error of the given size in a random direction.

    The direction depends only on the seed, so different sizes and policies are compared
    on the same directions. For joint offsets, `size` is the RMS over the arm joints.
    """
    rng = np.random.default_rng([seed, 2])  # independent of layout and disturbance
    if kind == "joint_offset":
        direction = rng.standard_normal(joints)
        offsets = size * direction / np.sqrt(np.mean(direction**2))
        return CalibrationError(joint_offset_deg=tuple(offsets))
    camera, what = kind.split("_")
    if what == "focal":
        error = CameraError(focal_scale=1 + rng.choice([-1, 1]) * size / 100)
    else:
        direction = rng.standard_normal(3)
        vector = tuple(size * direction / np.linalg.norm(direction))
        error = CameraError(**{"shift_mm" if what == "shift" else "rotation_deg": vector})
    return CalibrationError(**{camera: error})


def random_cameras(max_shift_mm: float, max_rotation_deg: float, seed: int) -> CalibrationError:
    """Both cameras displaced at random within the limits, for domain randomization.

    Directions are random and sizes uniform up to the limit. Doubling a limit doubles the
    displacement for the same seed.
    """
    rng = np.random.default_rng([seed, 3])  # independent of layout, disturbance and test errors

    def displace(limit: float) -> tuple[float, ...]:
        direction = rng.standard_normal(3)
        return tuple(limit * rng.uniform() * direction / np.linalg.norm(direction))

    front, wrist = (
        CameraError(shift_mm=displace(max_shift_mm), rotation_deg=displace(max_rotation_deg)) for _ in range(2)
    )
    return CalibrationError(front=front, wrist=wrist)

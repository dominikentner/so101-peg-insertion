"""Calibration errors must match the geometry they stand for.

    python -m unittest discover tests
"""

import unittest

import numpy as np

from envs.calibration import KINDS, CalibrationError, CameraError, random_error
from envs.peg_insertion import PegInsertionEnv


def peg_pixels(image: np.ndarray) -> tuple[np.ndarray, int]:
    """Centre (x right, y down) and area of the red peg in the image."""
    r, g, b = image.astype(int).transpose(2, 0, 1)
    rows, cols = np.nonzero((r > 60) & (r > 2 * g) & (r > 2 * b))
    return np.array([cols.mean(), rows.mean()]), len(rows)


def assert_same_image(actual: np.ndarray, expected: np.ndarray, message: str = "") -> None:
    # Two renders of an unchanged scene can already differ by 2 of 255 levels.
    np.testing.assert_allclose(actual.astype(int), expected.astype(int), atol=2, err_msg=message)


class CalibrationErrorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = PegInsertionEnv(image_size=(480, 640))
        cls.model, cls.data = cls.env.model, cls.env.data

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def look(self, error=CalibrationError(), camera="front"):
        self.env.set_calibration_error(error)
        self.env.reset(0)
        return self.env.render(camera)

    def project(self, camera="front"):
        """Pinhole projection of the peg centre with the current camera, in pixels."""
        i = self.model.camera(camera).id
        p = self.data.cam_xmat[i].reshape(3, 3).T @ (self.env.pose("peg")[0] - self.data.cam_xpos[i])
        focal = 240 / np.tan(np.deg2rad(self.model.cam_fovy[i]) / 2)
        return np.array([p[0], -p[1]]) / -p[2] * focal, focal, -p[2]

    def test_zero_error_changes_nothing(self):
        nominal = self.look()
        cameras = [getattr(self.model, name).copy() for name in ("cam_pos", "cam_quat", "cam_fovy")]
        for kind in KINDS:
            assert_same_image(self.look(random_error(kind, 0, 5, 3)), nominal, kind)
            for name, value in zip(("cam_pos", "cam_quat", "cam_fovy"), cameras):
                np.testing.assert_allclose(getattr(self.model, name), value, atol=1e-12)

    def test_errors_do_not_accumulate(self):
        nominal = self.look()
        self.look(CalibrationError(front=CameraError((20, 5, 0), (3, 0, 0), 1.1), joint_offset_deg=(2,) * 5))
        assert_same_image(self.look(), nominal)

    def test_camera_shift_moves_image(self):
        before = peg_pixels(self.look())[0]
        _, focal, depth = self.project()
        moved = peg_pixels(self.look(CalibrationError(front=CameraError(shift_mm=(10, 0, 0)))))[0] - before
        # Camera to the right by 10 mm: the scene moves left by focal * 10 mm / depth.
        np.testing.assert_allclose(moved, [-focal * 0.010 / depth, 0], atol=0.7)

    def test_camera_rotation_moves_image(self):
        before, start = peg_pixels(self.look())[0], self.project()[0]
        moved = peg_pixels(self.look(CalibrationError(front=CameraError(rotation_deg=(0, 2, 0)))))[0] - before
        # Turning left about the image's up axis moves the scene right.
        self.assertGreater(moved[0], 10)
        np.testing.assert_allclose(moved, self.project()[0] - start, atol=0.7)

    def test_focal_length_scales_image(self):
        (_, area), (_, larger) = (
            peg_pixels(self.look(CalibrationError(front=CameraError(focal_scale=f)))) for f in (1.0, 1.1)
        )
        self.assertAlmostEqual(larger / area, 1.1**2, delta=0.04)

    def test_wrist_error_leaves_front_view_alone(self):
        error = CalibrationError(wrist=CameraError(shift_mm=(10, 0, 0)))
        assert_same_image(self.look(error), self.look())
        change = np.abs(self.look(error, "wrist").astype(int) - self.look(camera="wrist"))
        self.assertGreater(change.max(), 50)

    def test_joint_offset_is_invisible_to_the_robot(self):
        env, offset = self.env, np.array([2.0, -1.0, 1.5, 0.5, 3.0])
        env.set_calibration_error(CalibrationError(joint_offset_deg=tuple(offset)))
        env.reset(0)
        home = np.array([*env.robot.home, env.robot.gripper_open])
        for _ in range(30):
            env.step(home)
        true = self.data.qpos[env.qpos_ids]
        np.testing.assert_allclose(env.state, home, atol=np.deg2rad(0.1))  # looks fine
        np.testing.assert_allclose(np.rad2deg(true - home)[:-1], offset, atol=0.1)  # is not

    def test_random_errors_have_the_requested_size(self):
        for seed in range(20):
            shift = random_error("front_shift", 7, 5, seed).front.shift_mm
            offsets = random_error("joint_offset", 2, 5, seed).joint_offset_deg
            self.assertAlmostEqual(np.linalg.norm(shift), 7)
            self.assertAlmostEqual(np.sqrt(np.mean(np.square(offsets))), 2)
            double = random_error("front_shift", 14, 5, seed).front.shift_mm
            np.testing.assert_allclose(double, 2 * np.array(shift))


if __name__ == "__main__":
    unittest.main()

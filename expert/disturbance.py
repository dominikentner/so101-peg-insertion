"""Smooth random joint offsets that push the arm off the expert's path.

Only the executed command is disturbed. The recorded action stays the expert's
undisturbed target, so the data shows how to get back on course (the idea behind
DART, Laskey et al. 2017).
"""

import numpy as np

from envs.peg_insertion import CONTROL_HZ


class Disturbance:
    """Ornstein-Uhlenbeck noise: random, but correlated over `correlation_s`."""

    def __init__(self, joints: int, std_deg: float, seed: int, correlation_s: float = 0.4):
        self.rng = np.random.default_rng([seed, 1])  # independent of the layout's stream
        self.std = np.deg2rad(std_deg)
        self.decay = np.exp(-1 / (CONTROL_HZ * correlation_s))
        self.offset = np.zeros(joints)

    def apply(self, action: np.ndarray, scale: float) -> np.ndarray:
        """Return the action with noise on the arm joints; the gripper is left alone."""
        kick = np.sqrt(1 - self.decay**2) * self.rng.standard_normal(self.offset.size)
        self.offset = self.decay * self.offset + kick
        disturbed = action.copy()
        disturbed[:-1] += scale * self.std * self.offset
        return disturbed

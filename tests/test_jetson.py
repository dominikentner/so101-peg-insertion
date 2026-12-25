import unittest
from types import SimpleNamespace

import numpy as np

from jetson.client import JetsonPolicy
from jetson.networks import Networks


class PlannedPolicy(JetsonPolicy):
    """Its plan for control step t is simply t, so every action shows which moment it was meant for."""

    def __init__(self, delay, n, chunk):
        self.delay, self.n, self.chunk, self.seen = delay, n, chunk, []

    def decide(self, images, state):
        now = int(state[-1, 0])
        self.seen.append((state[:, 0].tolist(), images[0, :, 0, 0, 0].tolist()))
        return np.repeat(np.arange(now, now + self.chunk, dtype=float)[:, None], 6, axis=1)


def run(policy, steps):
    policy.reset()
    actions = []
    for step in range(steps):
        image = np.full((2, 2, 3), step, np.uint8)
        observation = SimpleNamespace(image=lambda camera, image=image: image, state=np.full(6, step))
        actions.append(policy.act(observation)[0])
    return actions


class DelayTest(unittest.TestCase):
    def test_every_action_is_used_at_its_time(self):
        for delay, n, chunk in ((0, 1, 10), (1, 1, 10), (4, 2, 12), (0, 2, 8)):
            with self.subTest(delay=delay, n=n):
                actions = run(PlannedPolicy(delay, n, chunk), 60)
                # Until the first decision arrives, the arm waits; it then runs its first plan in full.
                self.assertEqual(actions[:delay], [0] * delay)
                first_plan = actions[delay : delay + chunk]
                self.assertEqual(first_plan, list(range(chunk)))
                self.assertEqual(actions[delay + chunk :], list(range(delay + chunk, 60)))

    def test_observations_are_recent_and_in_order(self):
        policy = PlannedPolicy(4, 2, 12)
        run(policy, 60)
        self.assertEqual(policy.seen[0], ([0, 0], [0, 0]))  # an episode starts with a copy
        for states, images in policy.seen[1:]:
            self.assertEqual(states[1], states[0] + 1)
            self.assertEqual(states, images)


class SamplerTest(unittest.TestCase):
    def test_fewer_rounds_reach_the_same_clean_sample(self):
        """With a perfect noise estimate, DDIM returns the clean actions for any number of rounds."""
        clean = np.random.default_rng(0).uniform(-0.9, 0.9, (1, 64, 6)).astype(np.float32)
        alphas = np.linspace(0.999, 0.001, 100)
        networks = Networks.__new__(Networks)
        networks.act, networks.encoder = None, lambda **_: None
        networks.unet = lambda sample, timestep, condition: (
            (sample - np.sqrt(alphas[timestep[0]]) * clean) / np.sqrt(1 - alphas[timestep[0]]))
        networks.sampler = dict(alphas_cumprod=alphas, timesteps=np.arange(0, 100, 10)[::-1], final_alpha=1.0,
                                clip=1.0, start=1, n_action_steps=32, scale=2.0, offset=0.5)
        noise = np.random.default_rng(1).standard_normal((1, 64, 6)).astype(np.float32)
        for rounds in (None, 10, 5):
            actions = networks.decide(None, None, None, noise, steps=36, rounds=rounds)
            np.testing.assert_allclose(actions, clean[0, 1:37] * 2 + 0.5, atol=1e-3)


if __name__ == "__main__":
    unittest.main()

"""Policies behind one small interface, so the evaluation does not care where they run."""

import time
from collections import deque
from pathlib import Path
from typing import Protocol

import numpy as np

from envs.peg_insertion import PegInsertionEnv
from expert.ik import IKError
from expert.scripted import Expert


class Observation:
    """What a real robot would sense. Images are only rendered when a policy asks."""

    def __init__(self, env: PegInsertionEnv):
        self._env = env
        self.state = env.state

    def image(self, camera: str) -> np.ndarray:
        return self._env.render(camera)


class Policy(Protocol):
    decision_times: list[float]  # seconds per decision, over all episodes

    def reset(self) -> None: ...

    def act(self, observation: Observation) -> np.ndarray:
        """Joint targets in rad: arm joints, then gripper."""
        ...


class HoldPolicy:
    """Never moves. Its success rate must be zero, which checks the scoring."""

    def __init__(self):
        self.decision_times = []

    def reset(self) -> None:
        self._target = None

    def act(self, observation: Observation) -> np.ndarray:
        if self._target is None:
            self._target = observation.state
        return self._target


class ExpertPolicy:
    """The scripted expert as an upper reference. It reads true object poses."""

    def __init__(self, env: PegInsertionEnv):
        self._env = env
        self.decision_times = []

    def reset(self) -> None:
        self._actions = Expert(self._env).actions()
        self._last = None

    def act(self, observation: Observation) -> np.ndarray:
        try:
            self._last = next(self._actions, self._last)
        except IKError:
            pass  # hold the last target; the episode then counts as a failure
        return self._last if self._last is not None else observation.state


class LeRobotPolicy:
    """A trained LeRobot checkpoint (the `pretrained_model` folder)."""

    def __init__(self, path: Path, device: str, task: str, n_action_steps: int | None = None):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        self._torch = torch
        config = PreTrainedConfig.from_pretrained(path)
        config.device = device
        if n_action_steps is not None:
            config.n_action_steps = n_action_steps
        self.policy = get_policy_class(config.type).from_pretrained(path, config=config)
        self.policy.to(device).eval()
        self._pre, self._post = make_pre_post_processors(
            config,
            pretrained_path=str(path),
            preprocessor_overrides={"device_processor": {"device": device}},
        )
        self._device, self._task = device, task
        self._cameras = [key.removeprefix("observation.images.") for key in config.image_features]
        # A policy that predicts chunks only needs the last observations before each decision.
        # Skipping the others saves most of the rendering.
        self._chunked = getattr(config, "temporal_ensemble_coeff", None) is None
        self._steps = config.n_action_steps
        self._queue = deque()
        self._history = deque(maxlen=config.n_obs_steps)
        torch.manual_seed(0)  # a diffusion policy starts from random noise
        self._hidden = {}
        self.decision_times = []

    def hide(self, camera: str, fill: str) -> None:
        """Replace a camera by a `black` image or by its `average` training colour."""
        if camera not in self._cameras:
            raise ValueError(f"the policy has no camera {camera!r}")
        self._hidden[camera] = fill

    def reset(self) -> None:
        self.policy.reset()
        self._queue.clear()
        self._history.clear()

    def act(self, observation: Observation) -> np.ndarray:
        if len(self._queue) >= self._history.maxlen:
            return self._queue.popleft()
        batch = self._read(observation)
        start = time.perf_counter()
        batch = self._normalize(batch)
        self._history.append(batch)
        if self._queue:
            return self._queue.popleft()
        with self._torch.inference_mode():
            if self._chunked:
                actions = self._post(self.policy.predict_action_chunk(self._stacked(batch))[:, : self._steps])[0]
            else:
                actions = self._post(self.policy.select_action(batch))
            actions = actions.float().cpu().numpy()
        self.decision_times.append(time.perf_counter() - start)
        self._queue.extend(actions)
        return self._queue.popleft()

    def _read(self, observation: Observation) -> dict:
        torch = self._torch
        batch = {"observation.state": torch.from_numpy(observation.state.astype(np.float32)), "task": self._task}
        for camera in self._cameras:
            image = torch.from_numpy(observation.image(camera).copy()).permute(2, 0, 1)
            batch[f"observation.images.{camera}"] = image.float() / 255
            if self._hidden.get(camera) == "black":
                batch[f"observation.images.{camera}"].zero_()
        return batch

    def _normalize(self, batch: dict) -> dict:
        with self._torch.inference_mode():
            batch = self._pre(batch)
            for camera, fill in self._hidden.items():
                if fill == "average":
                    batch[f"observation.images.{camera}"].zero_()  # images are normalized to zero mean
        return batch

    def _stacked(self, batch: dict) -> dict:
        """Add the time dimension for policies that use several observations."""
        if self._history.maxlen == 1:
            return batch
        missing = self._history.maxlen - len(self._history)
        history = [self._history[0]] * missing + list(self._history)  # an episode starts with copies
        keys = ["observation.state", *(f"observation.images.{camera}" for camera in self._cameras)]
        return {key: self._torch.stack([past[key] for past in history], dim=1) for key in keys}

"""Decisions from the exported networks, with NumPy only.

`load(path)` has to return a function that maps named input arrays to the output array. That can be
an ONNX Runtime session or a TensorRT engine, so both are used in exactly the same way.
"""

from pathlib import Path

import numpy as np


class Networks:
    def __init__(self, folder: Path, load):
        self.act = self.sampler = None
        if (folder / "act.onnx").exists():
            self.act = load(folder / "act.onnx")
        else:
            self.encoder, self.unet = load(folder / "encoder.onnx"), load(folder / "unet.onnx")
            self.sampler = dict(np.load(folder / "sampler.npz"))

    def decide(self, front, wrist, state, noise=None, steps=None, rounds=None) -> np.ndarray:
        """Images (n, 3, H, W) in [0, 1] and joints (n, 6) in rad -> joint targets (steps, 6) in rad.

        `noise`, `steps` (actions to return) and `rounds` (denoising steps) are only for diffusion.
        """
        if self.act is not None:
            return self.act(front=front, wrist=wrist, state=state)[0]
        s = self.sampler
        alphas, timesteps = s["alphas_cumprod"], s["timesteps"]
        if rounds is not None:
            timesteps = np.arange(rounds)[::-1] * (len(alphas) // rounds)
        condition = self.encoder(front=front, wrist=wrist, state=state)
        sample = noise
        for i, t in enumerate(timesteps):  # DDIM without added noise
            eps = self.unet(sample=sample, timestep=np.array([t], np.int64), condition=condition)
            now, then = alphas[t], alphas[timesteps[i + 1]] if i + 1 < len(timesteps) else s["final_alpha"]
            clean = np.clip((sample - np.sqrt(1 - now) * eps) / np.sqrt(now), -s["clip"], s["clip"])
            sample = (np.sqrt(then) * clean + np.sqrt(1 - then) * eps).astype(np.float32)
        start = int(s["start"])
        return sample[0, start : start + int(steps or s["n_action_steps"])] * s["scale"] + s["offset"]


def to_input(images: np.ndarray) -> np.ndarray:
    """Camera images (n, H, W, 3) with values up to 255 -> network input."""
    return np.ascontiguousarray(images.transpose(0, 3, 1, 2), np.float32) / 255

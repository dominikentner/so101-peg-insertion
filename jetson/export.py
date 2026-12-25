"""Convert a trained policy to ONNX and check it against the original.

    pip install -r jetson/requirements.txt
    python -m jetson.export --policy outputs/train/act/checkpoints/last/pretrained_model --name act

Normalization is part of the network: it takes images in [0, 1] and joint positions in rad and returns
joint targets in rad. A diffusion policy becomes two networks, because the `encoder` runs once per
decision and the `unet` once per denoising step.
"""

import argparse
from pathlib import Path

import numpy as np
import onnxruntime
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class
from safetensors.torch import load_file

from envs.peg_insertion import PegInsertionEnv
from eval.policies import ExpertPolicy, Observation
from eval.run import load_policy
from jetson.networks import Networks, to_input

CAMERAS = ("front", "wrist")


class Norm(torch.nn.Module):
    def __init__(self, stats: dict, key: str, mode: str):
        super().__init__()
        if mode == "MEAN_STD":
            offset, scale = stats[f"{key}.mean"], stats[f"{key}.std"] + 1e-8
        else:
            low, high = stats[f"{key}.min"], stats[f"{key}.max"]
            offset, scale = (low + high) / 2, (high - low) / 2
        self.register_buffer("offset", offset.float())
        self.register_buffer("scale", scale.float())

    def forward(self, x):
        return (x - self.offset) / self.scale

    def undo(self, x):
        return x * self.scale + self.offset


class Inputs(torch.nn.Module):
    def __init__(self, stats: dict, modes: dict):
        super().__init__()
        self.front, self.wrist = (Norm(stats, f"observation.images.{c}", modes["VISUAL"]) for c in CAMERAS)
        self.state = Norm(stats, "observation.state", modes["STATE"])

    def forward(self, front, wrist, state):
        return self.front(front), self.wrist(wrist), self.state(state)


class ACT(torch.nn.Module):
    def __init__(self, policy, inputs: Inputs, action: Norm):
        super().__init__()
        self.model, self.inputs, self.action = policy.model, inputs, action

    def forward(self, front, wrist, state):
        front, wrist, state = self.inputs(front, wrist, state)
        batch = {"observation.state": state, "observation.images": [front, wrist]}
        return self.action.undo(self.model(batch)[0])


class Encoder(torch.nn.Module):
    def __init__(self, policy, inputs: Inputs):
        super().__init__()
        self.encoders, self.inputs = policy.diffusion.rgb_encoder, inputs

    def forward(self, front, wrist, state):
        front, wrist, state = self.inputs(front, wrist, state)
        features = [encoder(x) for encoder, x in zip(self.encoders, (front, wrist), strict=True)]
        return torch.cat([state, *features], dim=-1).reshape(1, -1)


class Unet(torch.nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.unet = policy.diffusion.unet

    def forward(self, sample, timestep, condition):
        return self.unet(sample, timestep, global_cond=condition)


def save(module, example, path: Path, inputs: list[str], output: str) -> None:
    torch.onnx.export(
        module.eval(), example, str(path), input_names=inputs, output_names=[output],
        opset_version=18, dynamo=True, external_data=False,
    )
    print(f"{path}: {path.stat().st_size / 1e6:.0f} MB")


def convert(source: Path, out: Path) -> None:
    config = PreTrainedConfig.from_pretrained(source)
    config.device = "cpu"
    policy = get_policy_class(config.type).from_pretrained(source, config=config).eval()
    stats = load_file(next(source.glob("policy_preprocessor_step_*_normalizer_processor.safetensors")))
    modes = {key: getattr(mode, "value", mode) for key, mode in config.normalization_mapping.items()}
    inputs, action = Inputs(stats, modes), Norm(stats, "action", modes["ACTION"])
    n = config.n_obs_steps
    example = (torch.rand(n, 3, 240, 320), torch.rand(n, 3, 240, 320), torch.zeros(n, 6))
    names = [*CAMERAS, "state"]
    with torch.no_grad():
        if config.type == "act":
            save(ACT(policy, inputs, action), example, out / "act.onnx", names, "actions")
            return
        encoder = Encoder(policy, inputs)
        condition = encoder(*example)
        save(encoder, example, out / "encoder.onnx", names, "condition")
        example = (torch.rand(1, config.horizon, 6), torch.tensor([0]), condition)
        save(Unet(policy), example, out / "unet.onnx", ["sample", "timestep", "condition"], "noise")
    scheduler = policy.diffusion.noise_scheduler
    scheduler.set_timesteps(policy.diffusion.num_inference_steps)
    np.savez(
        out / "sampler.npz",
        timesteps=scheduler.timesteps.numpy(), alphas_cumprod=scheduler.alphas_cumprod.numpy(),
        final_alpha=float(scheduler.final_alpha_cumprod), clip=config.clip_sample_range,
        horizon=config.horizon, start=n - 1, n_action_steps=config.n_action_steps,
        offset=action.offset.numpy(), scale=action.scale.numpy(),
    )


def record_reference(source: Path, out: Path) -> dict:
    """Save 30 moments along the expert's path and what the original policy decides there."""
    env = PegInsertionEnv()
    policy, _ = load_policy(str(source), env)
    n, rng = policy._history.maxlen, np.random.default_rng(0)
    data = {key: [] for key in (*CAMERAS, "state", "noise", "actions")}
    for seed in range(6):
        env.reset(seed)
        expert, window = ExpertPolicy(env), []
        expert.reset()
        for step in range(200):
            observation, moment = Observation(env), step % 40
            if moment >= 40 - n:
                images = {camera: observation.image(camera).copy() for camera in CAMERAS}
                window.append((images, observation.state.astype(np.float32), policy._read(observation)))
            env.step(expert.act(observation))
            if moment != 39:
                continue
            noise = rng.standard_normal((1, 64, 6)).astype(np.float32)
            policy._history.clear()
            for _, _, raw in window:
                policy._history.append(batch := policy._normalize(raw))
            with torch.inference_mode():
                extra = {"noise": torch.from_numpy(noise)} if n > 1 else {}
                chunk = policy.policy.predict_action_chunk(policy._stacked(batch), **extra)
                actions = policy._post(chunk[:, : policy._steps])[0].float().cpu().numpy()
            for camera in CAMERAS:
                data[camera].append(np.stack([images[camera] for images, _, _ in window]))
            data["state"].append(np.stack([state for _, state, _ in window]))
            data["noise"].append(noise)
            data["actions"].append(actions)
            window = []
    data = {key: np.stack(value) for key, value in data.items()}
    np.savez_compressed(out / "reference.npz", **data)
    return data


def load_onnx(path: Path):
    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return lambda **inputs: session.run(None, inputs)[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--policy", type=Path, required=True, help="pretrained_model folder")
    parser.add_argument("--name", required=True, help="folder in outputs/jetson/models")
    args = parser.parse_args()
    out = Path("outputs/jetson/models") / args.name
    out.mkdir(parents=True, exist_ok=True)
    convert(args.policy, out)
    data = record_reference(args.policy, out)
    networks = Networks(out, load_onnx)
    actions = [
        networks.decide(to_input(front), to_input(wrist), state, noise)
        for front, wrist, state, noise in zip(*(data[key] for key in (*CAMERAS, "state", "noise")))
    ]
    difference = np.degrees(np.abs(np.stack(actions) - data["actions"]).max())
    print(f"Largest difference to the original in {len(actions)} decisions: {difference:.5f} deg")


if __name__ == "__main__":
    main()

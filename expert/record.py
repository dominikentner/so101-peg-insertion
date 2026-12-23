"""Record successful expert episodes as a LeRobot dataset.

    python -m expert.record --episodes 100

Each frame pairs what the robot senses (two images, joint positions) with the
expert's undisturbed command. Layout seeds start at 10000 and are saved with the
dataset; use lower seeds for evaluation so policies are tested on unseen layouts.
"""

import argparse
import json
import multiprocessing as mp
from functools import partial
from itertools import count
from pathlib import Path

import numpy as np

from envs.peg_insertion import CONTROL_HZ, PegInsertionEnv
from expert.disturbance import Disturbance
from expert.ik import IKError
from expert.scripted import Expert

FIRST_SEED = 10_000
CAMERAS = ("front", "wrist")
TASK = "Pick up the red peg and insert it into the blue hole."

_env = None


def collect(seed: int, disturbance: float) -> tuple[int, str, dict | None]:
    global _env
    if _env is None:
        _env = PegInsertionEnv()
    _env.reset(seed)
    expert = Expert(_env)
    noise = Disturbance(len(_env.robot.arm_joints), disturbance, seed)
    columns = {key: [] for key in ("state", "action", *CAMERAS)}
    try:
        for action in expert.actions():
            columns["state"].append(_env.state)
            columns["action"].append(action)
            for camera in CAMERAS:
                columns[camera].append(_env.render(camera))
            _env.step(noise.apply(action, expert.noise_scale))
    except IKError:
        return seed, "ik_failure", None
    outcome = _env.outcome()
    if outcome != "success":
        return seed, outcome, None
    return seed, outcome, {key: np.array(values) for key, values in columns.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--first-seed", type=int, default=FIRST_SEED)
    parser.add_argument("--disturbance", type=float, default=0.5, help="joint noise, std in deg")
    parser.add_argument("--root", type=Path, default=Path("data/so101_peg_insertion"))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.first_seed < FIRST_SEED:
        parser.error(f"seeds below {FIRST_SEED} are reserved for evaluation")
    if args.root.exists():
        parser.error(f"{args.root} already exists; choose another --root or remove it first")

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    env = PegInsertionEnv()
    height, width = env.image_size
    joints = {"dtype": "float32", "shape": (len(env.robot.actuators),), "names": list(env.robot.actuators)}
    image = {"dtype": "video", "shape": (height, width, 3), "names": ["height", "width", "channels"]}
    dataset = LeRobotDataset.create(
        repo_id=f"local/{args.root.name}",
        root=args.root,
        fps=CONTROL_HZ,
        robot_type=env.robot.name,
        features={
            "observation.state": joints,
            "action": joints,
            **{f"observation.images.{camera}": image for camera in CAMERAS},
        },
        streaming_encoding=True,
        encoder_drop_on_full=False,  # never lose frames, wait instead
    )

    kept, rejected = [], {}
    with mp.get_context("spawn").Pool(args.workers) as pool:
        # Submit in batches so finished episodes do not pile up in memory.
        for first in count(args.first_seed, args.workers):
            batch = range(first, first + args.workers)
            for seed, outcome, episode in pool.map(partial(collect, disturbance=args.disturbance), batch, 1):
                if len(kept) == args.episodes:
                    break
                if episode is None:
                    rejected[seed] = outcome
                    continue
                for i in range(len(episode["state"])):
                    dataset.add_frame(
                        {
                            "observation.state": episode["state"][i].astype(np.float32),
                            "action": episode["action"][i].astype(np.float32),
                            **{f"observation.images.{c}": episode[c][i] for c in CAMERAS},
                            "task": TASK,
                        }
                    )
                dataset.save_episode()
                kept.append(seed)
            print(f"{len(kept)}/{args.episodes} recorded, {len(rejected)} rejected", flush=True)
            if len(kept) == args.episodes:
                break
    dataset.finalize()

    details = {"disturbance_deg": args.disturbance, "seeds": kept, "rejected": rejected}
    (args.root / "meta" / "recording.json").write_text(json.dumps(details, indent=2) + "\n")
    print(f"Saved to {args.root}")


if __name__ == "__main__":
    main()

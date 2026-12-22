"""Run the scripted expert over random layouts and report how episodes end.

    python -m expert.run --episodes 100
    python -m expert.run --episodes 4 --video outputs/expert.mp4
    mjpython -m expert.run --episodes 4 --view      # live viewer (plain python off macOS)
"""

import argparse
import multiprocessing as mp
import time
from collections import Counter
from functools import partial
from pathlib import Path

import numpy as np

from envs.peg_insertion import CONTROL_HZ, PegInsertionEnv
from expert.scripted import Expert
from expert.disturbance import Disturbance
from expert.ik import IKError

_env = None


def run_episode(seed: int, frames: list | None = None, viewer=None, disturbance: float = 0.0) -> tuple[int, str, int]:
    global _env
    if _env is None:
        _env = PegInsertionEnv()
    _env.reset(seed)
    steps, start = 0, time.perf_counter()
    expert = Expert(_env)
    noise = Disturbance(len(_env.robot.arm_joints), disturbance, seed)
    try:
        for action in expert.actions():
            if frames is not None:
                frames.append(np.hstack([_env.render("front"), _env.render("wrist")]))
            _env.step(noise.apply(action, expert.noise_scale))
            steps += 1
            if viewer is not None:
                if not viewer.is_running():
                    return seed, "viewer_closed", steps
                viewer.sync()
                time.sleep(max(0.0, start + steps / CONTROL_HZ - time.perf_counter()))
    except IKError as error:
        return seed, f"ik_failure ({error})", steps
    return seed, _env.outcome(), steps


def watch(seeds, disturbance: float) -> list[tuple[int, str, int]]:
    global _env
    from mujoco import viewer as mj_viewer

    _env = PegInsertionEnv()
    results = []
    with mj_viewer.launch_passive(_env.model, _env.data) as viewer:
        viewer.cam.lookat[:] = [0.17, 0, 0.05]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 0.6, 150, -30
        for seed in seeds:
            results.append(run_episode(seed, viewer=viewer, disturbance=disturbance))
            print(f"seed {seed}: {results[-1][1]}")
            if not viewer.is_running():
                break
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--video", type=Path, help="record front and wrist views (single process)")
    parser.add_argument("--disturbance", type=float, default=0.0, help="joint noise, std in deg")
    parser.add_argument("--view", action="store_true", help="watch live in real time")
    args = parser.parse_args()
    seeds = range(args.first_seed, args.first_seed + args.episodes)

    if args.view:
        results = watch(seeds, args.disturbance)
    elif args.video:
        from envs.video import write_video

        frames = []
        results = [run_episode(seed, frames, disturbance=args.disturbance) for seed in seeds]
        write_video(args.video, frames, CONTROL_HZ)
        print(f"Wrote {args.video}")
    else:
        with mp.get_context("spawn").Pool(args.workers) as pool:
            results = pool.map(partial(run_episode, disturbance=args.disturbance), seeds, chunksize=5)

    counts = Counter(outcome for _, outcome, _ in results)
    print(f"Success: {counts['success']}/{len(results)}, "
          f"mean length {np.mean([n for *_, n in results]) / CONTROL_HZ:.1f} s")
    for seed, outcome, _ in results:
        if outcome != "success":
            print(f"  seed {seed}: {outcome}")


if __name__ == "__main__":
    main()

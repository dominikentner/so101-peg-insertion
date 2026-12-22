"""Measure how success drops as one calibration error grows.

    python -m eval.calibration --policy expert --error joint_offset --sizes 0 0.5 1 2 4
    python -m eval.calibration --policy outputs/train/act/checkpoints/last/pretrained_model \\
        --error front_shift --sizes 0 2 5 10 20

Every size uses the same layouts and the same random error directions.
Results go to outputs/calibration/<policy>_<error>.json.
"""

import argparse
import json
from pathlib import Path

from envs.calibration import KINDS, random_error
from envs.peg_insertion import PegInsertionEnv
from eval.run import load_policy, run_episode, summarize
from expert.record import FIRST_SEED


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--policy", required=True, help="expert, hold, or a pretrained_model folder")
    parser.add_argument("--error", required=True, choices=KINDS)
    parser.add_argument("--sizes", type=float, nargs="+", required=True, help="error sizes; see units in KINDS")
    parser.add_argument("--episodes", type=int, default=50, help="per size")
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--n-action-steps", type=int)
    args = parser.parse_args()
    seeds = range(args.first_seed, args.first_seed + args.episodes)
    if seeds.stop > FIRST_SEED:
        parser.error(f"seeds from {FIRST_SEED} are training layouts")

    env = PegInsertionEnv()
    try:
        policy, name = load_policy(args.policy, env, args.device, args.n_action_steps)
    except FileNotFoundError as error:
        parser.error(str(error))
    unit, joints = KINDS[args.error], len(env.robot.arm_joints)

    levels = []
    print(f"{name}, {args.error} ({unit}), {args.episodes} layouts per size")
    for size in args.sizes:
        episodes = []
        for seed in seeds:
            env.set_calibration_error(random_error(args.error, size, joints, seed))
            episodes.append(run_episode(env, policy, seed))
        summary = summarize(episodes, [])
        levels.append({"size": size, **summary, "per_episode": episodes})
        low, high = summary["success_95ci"]
        failures = ", ".join(f"{k} {v}" for k, v in summary["results"].items() if k != "success")
        print(f"{size:>8g}  {summary['success_rate']:>4.0%}  ({low:.0%}-{high:.0%})  {failures}", flush=True)
    env.close()

    output = Path("outputs/calibration") / f"{name}_{args.error}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    result = {"policy": args.policy, "error": args.error, "unit": unit, "levels": levels}
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()

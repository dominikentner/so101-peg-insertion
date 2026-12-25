"""Evaluate a policy on fixed, unseen layouts.

    python -m eval.run --policy expert
    python -m eval.run --policy outputs/train/act/checkpoints/last/pretrained_model
    mjpython -m eval.run --policy expert --episodes 4 --view

Results go to outputs/eval/<name>.json. Seeds start at 0; training layouts start at
10000, so no layout is ever used for both.
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from envs.peg_insertion import CONTROL_HZ, PegInsertionEnv
from eval.policies import ExpertPolicy, HoldPolicy, LeRobotPolicy, Observation, Policy
from expert.record import FIRST_SEED, TASK

LIFTED_M = 0.010
TIME_LIMIT_S = 12.0  # the expert needs 8.2 s
SETTLE_S = 0.5  # success must last this long


def run_episode(env: PegInsertionEnv, policy: Policy, seed: int, on_step=None) -> dict:
    """Run one episode and describe how it ended.

    Results, in order of progress: not_touched, not_lifted, dropped_on_the_way,
    never_reached_hole, missed_hole, not_released, success.
    """
    env.reset(seed)
    policy.reset()
    rest_height = env.pose("peg")[0][2]
    touched = lifted = at_hole = False
    held_success = 0
    for step in range(round(TIME_LIMIT_S * CONTROL_HZ)):
        env.step(policy.act(Observation(env)))
        if on_step is not None and on_step() is False:
            return {"seed": seed, "result": "stopped", "seconds": step / CONTROL_HZ}

        peg = env.pose("peg")[0]
        touched |= env.touching_peg()
        lifted |= bool(touched and peg[2] > rest_height + LIFTED_M)
        reach = env.task.peg_width / 2 + env.task.clearance + env.task.wall
        at_hole |= bool(lifted and np.linalg.norm(peg[:2] - env.pose("hole")[0][:2]) < reach)
        outcome = env.outcome()
        held_success = held_success + 1 if outcome == "success" else 0
        if held_success >= SETTLE_S * CONTROL_HZ:
            break

    if outcome == "success":
        result = "success"
    elif outcome == "still_held":
        result = "not_released"
    elif at_hole:
        result = "missed_hole"
    elif lifted:
        result = "dropped_on_the_way" if outcome != "not_inserted_held" else "never_reached_hole"
    else:
        result = "not_lifted" if touched else "not_touched"
    return {"seed": seed, "result": result, "seconds": round((step + 1) / CONTROL_HZ, 2)}


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for a success rate; sensible even at 0% and 100%."""
    p, z2 = successes / trials, z * z
    centre = (p + z2 / (2 * trials)) / (1 + z2 / trials)
    half = z * np.sqrt(p * (1 - p) / trials + z2 / (4 * trials**2)) / (1 + z2 / trials)
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def summarize(episodes: list[dict], decision_times: list[float]) -> dict:
    counts = Counter(episode["result"] for episode in episodes)
    summary = {
        "episodes": len(episodes),
        "success_rate": counts["success"] / len(episodes),
        "success_95ci": wilson_interval(counts["success"], len(episodes)),
        "results": dict(counts.most_common()),
    }
    if len(decision_times) > 1:  # the first decision includes warm-up
        times = 1e3 * np.array(decision_times[1:])
        summary["decision_ms"] = {"median": float(np.median(times)), "p95": float(np.percentile(times, 95))}
    return summary


def load_policy(source: str, env: PegInsertionEnv, device=None, n_action_steps=None) -> tuple[Policy, str]:
    """`expert`, `hold`, `jetson:...` or a pretrained_model folder. Also returns a name for the results."""
    if source == "expert":
        return ExpertPolicy(env), source
    if source == "hold":
        return HoldPolicy(), source
    if source.startswith("jetson:"):
        from jetson.client import JetsonPolicy

        policy = JetsonPolicy(source.removeprefix("jetson:"))
        return policy, policy.name
    path = Path(source)
    if not (path / "config.json").exists():
        raise FileNotFoundError(f"{path} is not a pretrained_model folder")
    import torch

    best = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    checkpoint = path.resolve().parent
    name = f"{checkpoint.parents[1].name}_{checkpoint.name}"
    if n_action_steps is not None:
        name += f"_steps_{n_action_steps}"  # keep the results of the normal setting
    return LeRobotPolicy(path, device or best, TASK, n_action_steps), name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--policy", required=True,
                        help="expert, hold, a pretrained_model folder, or jetson:MODEL:PRECISION:DELAY")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--training-layouts", action="store_true",
                        help="use the recorded layouts instead, to measure overfitting")
    parser.add_argument("--device", default=None, help="cuda, mps or cpu; best available by default")
    parser.add_argument("--n-action-steps", type=int, help="actions to use from each predicted chunk")
    parser.add_argument("--hide-camera", choices=("front", "wrist"), help="test how much the policy uses it")
    parser.add_argument("--hide-with", choices=("black", "average"), default="average")
    parser.add_argument("--name", help="name of the result file")
    parser.add_argument("--video", type=Path, help="record front and wrist views")
    parser.add_argument("--view", action="store_true", help="watch live in real time")
    args = parser.parse_args()
    first_seed = args.first_seed + (FIRST_SEED if args.training_layouts else 0)
    seeds = range(first_seed, first_seed + args.episodes)
    if seeds.stop > FIRST_SEED and not args.training_layouts:
        parser.error(f"seeds from {FIRST_SEED} are training layouts")

    env = PegInsertionEnv()
    try:
        policy, name = load_policy(args.policy, env, args.device, args.n_action_steps)
    except FileNotFoundError as error:
        parser.error(str(error))
    if args.hide_camera:
        if not isinstance(policy, LeRobotPolicy):
            parser.error("--hide-camera needs a trained policy")
        policy.hide(args.hide_camera, args.hide_with)
        name += f"_no_{args.hide_camera}_{args.hide_with}"
    if args.training_layouts:
        name += "_training_layouts"
    name = args.name or name

    frames, viewer = [], None
    clock = {"steps": 0, "start": time.perf_counter()}

    def on_step():
        if args.video:
            frames.append(np.hstack([env.render("front"), env.render("wrist")]))
        if viewer is not None:
            viewer.sync()
            clock["steps"] += 1
            time.sleep(max(0.0, clock["start"] + clock["steps"] / CONTROL_HZ - time.perf_counter()))
            return viewer.is_running()

    if args.view:
        from mujoco import viewer as mj_viewer

        viewer = mj_viewer.launch_passive(env.model, env.data)
        viewer.cam.lookat[:] = [0.17, 0, 0.05]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 0.6, 150, -30

    episodes = []
    for seed in seeds:
        clock.update(steps=0, start=time.perf_counter())
        episode = run_episode(env, policy, seed, on_step)
        if episode["result"] == "stopped":
            break
        episodes.append(episode)
        if viewer is not None:
            print(f"seed {seed}: {episode['result']}")
    if viewer is not None:
        viewer.close()
    env.close()
    if not episodes:
        return

    summary = summarize(episodes, policy.decision_times)
    low, high = summary["success_95ci"]
    print(f"{name}: {summary['success_rate']:.0%} success over {len(episodes)} episodes "
          f"(95% interval {low:.0%}-{high:.0%})")
    for result, count in summary["results"].items():
        print(f"  {result:<20}{count}")
    if "decision_ms" in summary:
        print("  decision time: {median:.0f} ms median, {p95:.0f} ms 95th percentile".format(**summary["decision_ms"]))

    output = Path("outputs/eval") / f"{name}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"policy": args.policy, **summary, "per_episode": episodes}, indent=2) + "\n")
    print(f"Saved {output}")
    if args.video:
        from envs.video import write_video

        write_video(args.video, frames, CONTROL_HZ)
        print(f"Saved {args.video}")


if __name__ == "__main__":
    main()

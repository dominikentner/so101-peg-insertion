"""Compare the engines with the original policy and measure their time and power.

    python3 -m jetson.check models/act

Time is measured twice: without breaks, and at the pace the robot needs. With breaks the Jetson
lowers its clock, so a single decision takes longer.
"""

import argparse
import re
import subprocess
import time
from pathlib import Path

import numpy as np

from jetson.engine import load_engines
from jetson.networks import to_input

CONTROL_HZ = 30


def measure(networks, data: dict, count: int, period: float, rounds) -> tuple[np.ndarray, list, float]:
    """Milliseconds per decision, the actions, and the mean power of the whole board in watts."""
    power = subprocess.Popen(["tegrastats", "--interval", "100"], stdout=subprocess.PIPE, text=True)
    times, decisions = [], []
    try:
        for i in range(count):
            k = i % len(data["actions"])
            start = time.perf_counter()
            front, wrist = to_input(data["front"][k]), to_input(data["wrist"][k])
            decisions.append(networks.decide(front, wrist, data["state"][k], data["noise"][k], rounds=rounds))
            times.append(time.perf_counter() - start)
            time.sleep(max(0.0, period - times[-1]))
    finally:
        power.terminate()
    watts = [int(value) / 1e3 for value in re.findall(r"VDD_IN (\d+)mW", power.stdout.read())]
    return 1e3 * np.array(times), decisions, float(np.mean(watts))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", type=Path)
    parser.add_argument("--rounds", type=int, help="denoising steps of a diffusion policy")
    args = parser.parse_args()
    data = dict(np.load(args.model / "reference.npz"))
    period = data["actions"].shape[1] / CONTROL_HZ
    for precision in ("fp16", "fp32"):
        networks = load_engines(args.model, precision)
        full, decisions, full_power = measure(networks, data, 150, 0, args.rounds)
        error = np.degrees(np.abs(np.stack(decisions[: len(data["actions"])]) - data["actions"]))
        paced, _, paced_power = measure(networks, data, 1 + round(20 / period), period, args.rounds)
        print(f"{args.model.name} {precision}")
        print(f"  difference to the original: arm {error[..., :-1].mean():.3f} deg on average, "
              f"{error[..., :-1].max():.2f} at most; gripper {error[..., -1].max():.2f} at most")
        results = ("without breaks", full[10:], full_power), ("at robot pace", paced[1:], paced_power)
        for label, times, watts in results:
            print(f"  {label}: {np.median(times):.0f} ms median, {times.max():.0f} ms longest, {watts:.1f} W")


if __name__ == "__main__":
    main()

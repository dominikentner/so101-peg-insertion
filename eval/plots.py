"""Plot saved evaluation results for the README.

    python -m eval.plots

Reads outputs/eval and outputs/calibration, writes assets/plots. Shaded areas are 95%
Wilson intervals.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS, PLOTS = Path("outputs"), Path("assets/plots")
RUNS = (("act", "100 demonstrations", 100_000), ("act_400", "400 demonstrations", 200_000))
CHECKPOINT_EVERY = 20_000
CALIBRATED = "act_400_200000"  # policy in the calibration plot
BLUE, ORANGE, GREEN, GRAY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 10.5, "axes.titlelocation": "left", "legend.frameon": False,
    "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
})  # fmt: skip


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def draw(ax, x, results: list[dict], label: str, color: str, **style) -> None:
    low, high = zip(*(result["success_95ci"] for result in results))
    ax.fill_between(x, [100 * v for v in low], [100 * v for v in high], color=color, alpha=0.12, linewidth=0)
    ax.plot(x, [100 * result["success_rate"] for result in results], label=label, color=color, linewidth=2,
            marker="o", markersize=7, markeredgecolor="white", markeredgewidth=1.5, clip_on=False, zorder=3, **style)


def format_axis(ax) -> None:
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.tick_params(length=0, pad=7)
    ax.set_axisbelow(True)


def plot_training() -> None:
    """Training against unseen layouts: a growing gap means overfitting."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.1), sharey=True, layout="constrained", width_ratios=(1, 1.6))
    for ax, (run, title, last) in zip(axes, RUNS):
        steps = range(CHECKPOINT_EVERY, last + 1, CHECKPOINT_EVERY)
        x = [step / 1000 for step in steps]
        for suffix, label, color, nudge in (("_training_layouts", "Layouts used for training", ORANGE, 3),
                                            ("", "Unseen layouts", BLUE, -3)):
            results = [load(RESULTS / "eval" / f"{run}_{step:06d}{suffix}.json") for step in steps]
            draw(ax, x, results, label, color)
            ax.annotate(f"{results[-1]['success_rate']:.0%}", (x[-1], 100 * results[-1]["success_rate"]),
                        xytext=(9, nudge), textcoords="offset points", va="center")
        format_axis(ax)
        ticks = x if len(x) <= 5 else x[1::2]
        ax.set_xticks(ticks, [f"{v:.0f}k" for v in ticks])
        ax.set_xlabel("Training steps")
        ax.set_title(title)
    axes[1].legend(loc="lower right")
    fig.savefig(PLOTS / "training.png")
    plt.close(fig)


def plot_calibration() -> None:
    nominal = load(RESULTS / "eval" / f"{CALIBRATED}.json")
    front, wrist = ("Front camera", BLUE), ("Wrist camera", ORANGE)
    panels = (
        ("Camera rotated", "Error (deg)", ((f"{CALIBRATED}_front_rotation", *front), (f"{CALIBRATED}_wrist_rotation", *wrist))),
        ("Camera shifted", "Error (mm)", ((f"{CALIBRATED}_front_shift", *front), (f"{CALIBRATED}_wrist_shift", *wrist))),
        ("Focal length", "Error (%)", ((f"{CALIBRATED}_front_focal", *front), (f"{CALIBRATED}_wrist_focal", *wrist))),
        ("Joint offsets", "Error (deg RMS)",
         ((f"{CALIBRATED}_joint_offset", "ACT", GREEN), ("expert_joint_offset", "Scripted expert", GRAY))),
    )  # fmt: skip
    fig, axes = plt.subplots(2, 2, figsize=(8, 6.2), sharey=True, layout="constrained")
    for ax, (title, xlabel, series) in zip(axes.flat, panels):
        for name, label, color in series:
            levels = load(RESULTS / "calibration" / f"{name}.json")["levels"]
            if levels[0]["size"] != 0:
                levels = [{"size": 0, **nominal}, *levels]
            draw(ax, [level["size"] for level in levels], levels, label, color)
        format_axis(ax)
        ax.set_xlim(left=0)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.legend(loc="lower right", bbox_to_anchor=(1.02, 0.98), ncols=2, fontsize=9, columnspacing=1.2, handlelength=1.4)
    fig.suptitle("ACT, 400 demonstrations, 200k steps, 100 layouts per point", x=0.01, ha="left", fontsize=12)
    fig.savefig(PLOTS / "calibration.png")
    plt.close(fig)


if __name__ == "__main__":
    PLOTS.mkdir(parents=True, exist_ok=True)
    plot_training()
    plot_calibration()
    print(f"Saved plots to {PLOTS}")

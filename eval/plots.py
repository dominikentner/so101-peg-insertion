"""Plot saved evaluation results for the report.

    python -m eval.plots

Reads outputs/eval and outputs/calibration, writes assets/plots.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS, PLOTS = Path("outputs"), Path("assets/plots")
RUNS = (("act", "100 demonstrations", 100_000), ("act_400", "400 demonstrations", 200_000))
CHECKPOINT_EVERY = 20_000
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

POLICIES = (("act_400", "ACT, fixed cameras", BLUE), ("act_400_cameras", "ACT, varied cameras", ORANGE),
            ("diffusion_400", "Diffusion, fixed cameras", GREEN))  # fmt: skip
SEEDS = ("", "_seed2")  # endings of the run names
COMPARED_AT = "200000"  # training steps
ERRORS = (
    ("front_rotation", "Front camera turned", "Error (deg)"),
    ("front_shift", "Front camera moved", "Error (mm)"),
    ("front_focal", "Front focal length", "Error (%)"),
    ("wrist_rotation", "Wrist camera turned", "Error (deg)"),
    ("wrist_shift", "Wrist camera moved", "Error (mm)"),
    ("joint_offset", "Joint offsets", "Error (deg RMS)"),
)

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
    """Training against unseen layouts, with 95% Wilson intervals. A growing gap means overfitting."""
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


def curve(name: str, error: str) -> tuple[list[float], list[float]]:
    """Error sizes and success in percent, starting with the test without an error."""
    levels = {level["size"]: level for level in load(RESULTS / "calibration" / f"{name}_{error}.json")["levels"]}
    levels[0.0] = load(RESULTS / "eval" / f"{name}.json")
    sizes = sorted(levels)
    return sizes, [100 * levels[size]["success_rate"] for size in sizes]


def plot_tolerance() -> None:
    """Both runs of every policy: dots are runs, lines their mean, shaded areas their range."""
    fig, axes = plt.subplots(2, 3, figsize=(9.5, 6), sharey=True, layout="constrained")
    for ax, (error, title, xlabel) in zip(axes.flat, ERRORS):
        for policy, label, color in POLICIES:
            (x, first), (_, second) = (curve(f"{policy}{seed}_{COMPARED_AT}", error) for seed in SEEDS)
            ax.fill_between(x, np.minimum(first, second), np.maximum(first, second), color=color, alpha=0.18, linewidth=0)
            ax.plot(x, np.mean([first, second], axis=0), color=color, linewidth=2, label=label, zorder=3)
            for run in (first, second):
                ax.plot(x, run, "o", color=color, markersize=5, markeredgecolor="white", markeredgewidth=0.8,
                        clip_on=False, zorder=4)
        format_axis(ax)
        ax.set_xlim(left=0)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
    for ax in axes[:, 0]:
        ax.set_ylabel("Success on unseen layouts")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper left", ncols=3)
    fig.savefig(PLOTS / "tolerance.png")
    plt.close(fig)


def plot_learning() -> None:
    """Success on unseen layouts for every checkpoint that was evaluated."""
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.3), sharey=True, layout="constrained", width_ratios=(2, 2, 1.1))
    fig.get_layout_engine().set(wspace=0.05)
    styles = ({"marker": "o", "markeredgecolor": "white", "label": "Run 1"},
              {"marker": "D", "markerfacecolor": "white", "linestyle": "--", "label": "Run 2"})  # fmt: skip
    for ax, (policy, title, color) in zip(axes, POLICIES):
        last = 0
        for seed, style in zip(SEEDS, styles):
            files = sorted((RESULTS / "eval").glob(f"{policy}{seed}_[0-9][0-9][0-9][0-9][0-9][0-9].json"))
            steps = [int(file.stem[-6:]) / 1000 for file in files]
            ax.plot(steps, [100 * load(file)["success_rate"] for file in files], color=color, linewidth=2,
                    markersize=6, clip_on=False, zorder=3, **style)
            last = max(last, *steps)
        format_axis(ax)
        ticks = range(0, int(last) + 1, 100)
        ax.set_xlim(0, last)
        ax.set_xticks(ticks, [f"{tick}k" if tick else "0" for tick in ticks])
        ax.set_title(title)
        ax.set_xlabel("Training steps")
        ax.legend(loc="lower right" if last > 200 else "upper left")
    axes[0].set_ylabel("Success on unseen layouts")
    fig.savefig(PLOTS / "learning.png")
    plt.close(fig)


if __name__ == "__main__":
    PLOTS.mkdir(parents=True, exist_ok=True)
    plot_training()
    plot_tolerance()
    plot_learning()
    print(f"Saved plots to {PLOTS}")

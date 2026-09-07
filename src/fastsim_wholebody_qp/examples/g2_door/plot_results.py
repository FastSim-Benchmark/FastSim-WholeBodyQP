"""Plot measured door motion and obstacle response from physical run traces."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--avoidance", type=Path, required=True)
    parser.add_argument("--ablation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, layout="constrained")
    runs = [
        ("Door only", args.baseline, "#6a7883"),
        ("Moving obstacle + avoidance", args.avoidance, "#057d86"),
        ("Moving obstacle, avoidance disabled", args.ablation, "#d45d38"),
    ]
    for label, directory, color in runs:
        trace = json.loads((directory / "trace.json").read_text())
        t = np.array([row["time"] for row in trace])
        angle = -np.rad2deg([row["angle"] for row in trace])
        axes[0].plot(t, angle, color=color, label=label, linewidth=1.7)
        if directory != args.baseline:
            clearance = [1000.0 * row["distances"]["intruder"] for row in trace]
            axes[1].plot(t, clearance, color=color, linewidth=1.7)
        joint = "idx23_arm_l_joint3"
        q0 = trace[0]["joints"][joint]
        axes[2].plot(
            t,
            np.rad2deg([row["joints"][joint] - q0 for row in trace]),
            color=color,
            linewidth=1.7,
        )
    axes[0].axhline(50, color="#929292", linestyle="--", linewidth=0.8)
    axes[0].set(ylabel="Measured door angle (deg)", ylim=(-2, 55))
    axes[0].legend(loc="lower right", fontsize=9, frameon=False)
    axes[1].axhline(15, color="#929292", linestyle="--", linewidth=0.8)
    axes[1].axhline(0, color="#d45d38", linewidth=0.8)
    axes[1].set(ylabel="Obstacle clearance (mm)", ylim=(-5, 105))
    axes[2].set(ylabel="Left arm joint 3 change (deg)", xlabel="Simulated time (s)")
    for ax in axes:
        ax.grid(alpha=0.16)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "G2: physical door opening and whole-body obstacle response", fontsize=14
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()

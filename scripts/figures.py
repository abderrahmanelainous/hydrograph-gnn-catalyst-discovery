"""Plot held-out results from the synthetic benchmark."""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    data = json.loads(
        Path("backend/app/data/benchmark.json").read_text(encoding="utf8")
    )
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.26, top=0.72, wspace=0.33)
    fig.text(
        0.065,
        0.9,
        "Copper surfaces with hydrogen",
        size=19,
        weight="bold",
        color="#12323b",
    )
    fig.text(
        0.065,
        0.83,
        "ASE EMT  /  48 training structures  /  12 held out  /  seed 42",
        color="#48666c",
    )
    for k, label, col in [
        ("Mean", "Mean + zero forces", "#748496"),
        ("schnet", "SchNet-style", "#be602d"),
        ("v2", "Periodic V2", "#04776a"),
    ]:
        rows = data["models"][k]["predictions"]
        x = np.array([r["actual"] for r in rows])
        y = np.array([r["predicted"] for r in rows])
        axes[0].scatter(x, y, s=26, c=col, alpha=0.85, label=label)
        sizes = sorted(set(r["atoms"] for r in rows))
        axes[1].plot(
            sizes,
            [np.mean([r["force_mae"] for r in rows if r["atoms"] == n]) for n in sizes],
            "-o",
            color=col,
        )
        axes[2].plot(
            sizes,
            [np.median([r["ms"] for r in rows if r["atoms"] == n]) for n in sizes],
            "-o",
            color=col,
        )
    axes[0].plot([min(x), max(x)], [min(x), max(x)], "--", color="#99aab0", lw=1)
    for i, (ax, title) in enumerate(
        zip(
            axes,
            [
                "Predicted energy (eV)",
                "Mean frame force MAE (eV/Å)",
                "Median time (ms)",
            ],
        )
    ):
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("Reference energy (eV)" if not i else "Atoms per structure")
        if i:
            ax.set_xticks(sizes)
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    fig.legend(loc="lower center", ncol=3, frameon=False)
    fig.savefig("reports/benchmark.png", dpi=150)


if __name__ == "__main__":
    main()

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIGURES_DIR = PROJECT_ROOT / "06_Results" / "Figures"


def savefig(name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / name, dpi=220, bbox_inches="tight")
    plt.close()


def methodology_workflow() -> None:
    fig, ax = plt.subplots(figsize=(12, 5.8))
    ax.axis("off")

    steps = [
        "NASA CMAPSS\nFD001-FD004",
        "Preprocessing\nRUL cap, scaling,\nunit split",
        "Baselines\nXGBoost and GRU",
        "Hybrid Model\nGRU + XGBoost\nresidual correction",
        "Experiments\nsensitivity and\nofficial test sets",
        "Report Outputs\ntables, figures,\nfindings",
    ]
    x = np.linspace(0.07, 0.93, len(steps))
    y = 0.55

    for i, (xi, label) in enumerate(zip(x, steps)):
        ax.text(
            xi,
            y,
            label,
            ha="center",
            va="center",
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#eef3f8", edgecolor="#2f5f8f", linewidth=1.4),
            transform=ax.transAxes,
        )
        if i < len(steps) - 1:
            ax.annotate(
                "",
                xy=(x[i + 1] - 0.07, y),
                xytext=(xi + 0.07, y),
                xycoords=ax.transAxes,
                arrowprops=dict(arrowstyle="->", lw=1.6, color="#2f5f8f"),
            )

    ax.set_title("Overall Research Workflow", fontsize=14, weight="bold")
    savefig("methodology_workflow.png")


def hybrid_architecture() -> None:
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.axis("off")

    boxes = {
        "seq": (0.08, 0.62, "Sequence Window\n(sensor + setting history)"),
        "gru": (0.35, 0.62, "GRU Stage\nTemporal RUL prediction"),
        "res": (0.62, 0.62, "Residual Target\nactual RUL - GRU prediction"),
        "tab": (0.08, 0.25, "Final-cycle Features\nsettings + sensors"),
        "xgb": (0.35, 0.25, "XGBoost Stage\nResidual correction"),
        "out": (0.72, 0.25, "Final Prediction\nGRU + residual"),
    }

    for key, (x, y, label) in boxes.items():
        color = "#eaf4ef" if key in {"gru", "xgb"} else "#f6f0e8"
        ax.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.55", facecolor=color, edgecolor="#3f6b54", linewidth=1.4),
            transform=ax.transAxes,
        )

    arrows = [
        ("seq", "gru"),
        ("gru", "res"),
        ("gru", "xgb"),
        ("tab", "xgb"),
        ("xgb", "out"),
        ("gru", "out"),
    ]
    centers = {key: (x, y) for key, (x, y, _) in boxes.items()}
    for start, end in arrows:
        sx, sy = centers[start]
        ex, ey = centers[end]
        ax.annotate(
            "",
            xy=(ex - 0.11 if ex > sx else ex + 0.11, ey),
            xytext=(sx + 0.11 if ex > sx else sx - 0.11, sy),
            xycoords=ax.transAxes,
            arrowprops=dict(arrowstyle="->", lw=1.5, color="#3f6b54"),
        )

    ax.set_title("Two-Stage GRU-XGBoost Residual Hybrid Architecture", fontsize=14, weight="bold")
    savefig("hybrid_architecture.png")


def dataset_complexity() -> None:
    subsets = ["FD001", "FD002", "FD003", "FD004"]
    conditions = [1, 6, 1, 6]
    faults = [1, 1, 2, 2]

    x = np.arange(len(subsets))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, conditions, width, label="Operating conditions", color="#4c78a8")
    ax.bar(x + width / 2, faults, width, label="Fault modes", color="#f58518")
    ax.set_xticks(x)
    ax.set_xticklabels(subsets)
    ax.set_ylabel("Count")
    ax.set_title("CMAPSS Subset Complexity")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    savefig("cmapss_subset_complexity.png")


def validation_comparison() -> None:
    data = pd.DataFrame(
        {
            "Subset": ["FD001", "FD002", "FD003", "FD004"],
            "XGBoost_RMSE": [16.8675, 19.7141, 15.8481, 19.6920],
            "GRU_RMSE": [11.2358, 19.1051, 11.0741, 19.8218],
            "XGBoost_MAE": [12.1346, 14.3863, 10.6171, 13.8464],
            "GRU_MAE": [8.5036, 14.1151, 7.8815, 14.5256],
        }
    )
    x = np.arange(len(data))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True)
    for ax, metric in zip(axes, ["RMSE", "MAE"]):
        ax.bar(x - 0.18, data[f"XGBoost_{metric}"], 0.36, label="XGBoost", color="#4c78a8")
        ax.bar(x + 0.18, data[f"GRU_{metric}"], 0.36, label="GRU", color="#54a24b")
        ax.set_title(f"Validation {metric}")
        ax.set_xticks(x)
        ax.set_xticklabels(data["Subset"])
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Cycles")
    axes[0].legend()
    fig.suptitle("Validation-Split Baseline Comparison")
    savefig("validation_baseline_comparison.png")


def official_test_comparison() -> None:
    data = pd.DataFrame(
        {
            "Subset": ["FD001", "FD002", "FD003", "FD004"],
            "XGBoost_RMSE": [17.8593, 29.0047, 21.7736, 30.0786],
            "GRU_RMSE": [17.9830, 35.3960, 15.0639, 31.3834],
            "XGBoost_MAE": [13.0812, 20.6039, 16.5118, 22.5770],
            "GRU_MAE": [13.7899, 23.8744, 12.1029, 22.1992],
            "XGBoost_Score": [766.5482, 10208.6793, 2212.0561, 8257.7372],
            "GRU_Score": [494.0451, 56606.4785, 365.6365, 12589.0282],
        }
    )
    x = np.arange(len(data))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharex=True)
    for ax, metric, ylabel in zip(axes, ["RMSE", "MAE", "Score"], ["Cycles", "Cycles", "PHM08 Score"]):
        ax.bar(x - 0.18, data[f"XGBoost_{metric}"], 0.36, label="XGBoost", color="#4c78a8")
        ax.bar(x + 0.18, data[f"GRU_{metric}"], 0.36, label="GRU", color="#54a24b")
        ax.set_title(metric if metric != "Score" else "PHM08 Score")
        ax.set_xticks(x)
        ax.set_xticklabels(data["Subset"])
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend()
    fig.suptitle("Official Test-Set Baseline Comparison")
    savefig("official_test_comparison.png")


def residual_shrinkage() -> None:
    data = pd.DataFrame(
        {
            "alpha": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0],
            "RMSE": [11.2358, 11.2047, 11.1802, 11.1622, 11.1509, 11.1462, 11.1636, 11.2223],
            "MAE": [8.5036, 8.4481, 8.3978, 8.3524, 8.3118, 8.2769, 8.2112, 8.1767],
            "PHM08 Score": [5886.8071, 5942.9716, 6007.3269, 6079.9760, 6160.9843, 6250.7125, 6513.3988, 6832.9106],
        }
    )
    fig, axes = plt.subplots(3, 1, figsize=(8, 10), sharex=True)
    colors = ["#4c78a8", "#54a24b", "#e45756"]
    for ax, metric, color in zip(axes, ["RMSE", "MAE", "PHM08 Score"], colors):
        ax.plot(data["alpha"], data[metric], marker="o", color=color)
        ax.set_ylabel(metric)
        ax.grid(True, alpha=0.25)
    axes[-1].set_xlabel("Residual shrinkage factor")
    fig.suptitle("Residual Shrinkage Trade-Off on FD001")
    savefig("residual_shrinkage_tradeoff.png")


def official_winner_heatmap() -> None:
    subsets = ["FD001", "FD002", "FD003", "FD004"]
    metrics = ["RMSE", "MAE", "PHM08"]
    winners = np.array(
        [
            [0, 0, 1],
            [0, 0, 0],
            [1, 1, 1],
            [0, 1, 0],
        ]
    )
    fig, ax = plt.subplots(figsize=(8, 4.5))
    im = ax.imshow(winners, cmap=plt.get_cmap("Set2", 2), aspect="auto")
    ax.set_xticks(np.arange(len(metrics)))
    ax.set_xticklabels(metrics)
    ax.set_yticks(np.arange(len(subsets)))
    ax.set_yticklabels(subsets)
    for i in range(len(subsets)):
        for j in range(len(metrics)):
            ax.text(j, i, "GRU" if winners[i, j] else "XGB", ha="center", va="center", fontsize=11, weight="bold")
    ax.set_title("Official Test-Set Metric Winners")
    savefig("official_test_metric_winners.png")


def main() -> None:
    methodology_workflow()
    hybrid_architecture()
    dataset_complexity()
    validation_comparison()
    official_test_comparison()
    residual_shrinkage()
    official_winner_heatmap()
    print(f"Wrote report figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()

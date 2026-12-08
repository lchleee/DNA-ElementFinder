# -*- coding: utf-8 -*-
"""生成论文新增图：A/B 三种子消融、真泄漏两臂对照。

输出：
    results/figures/ablation_multiseed.png
    results/figures/leak_control.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
M = REPO / "results" / "metrics"
FIG = REPO / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

MODELS = ["E1", "E2", "E3", "E4", "E5"]
COLORS = ["#7f8c8d", "#e67e22", "#2e8b57"]


def load(name: str) -> dict:
    return json.loads((M / name).read_text(encoding="utf-8"))


def plot_ablation() -> None:
    data = load("summary_ablation.json")
    agg = data["aggregate"]
    conds = [("chromosome", "Chromosome", COLORS[0]),
             ("dinuc", "A: dinuc shuffle", COLORS[1]),
             ("fixed", "B: fixed size", COLORS[2])]
    x = np.arange(len(MODELS))
    w = 0.26
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    for i, (key, label, color) in enumerate(conds):
        means = [agg[key][j]["mcc_mean"] for j in range(5)]
        stds = [agg[key][j]["mcc_std"] for j in range(5)]
        ax.bar(x + (i - 1) * w, means, w, yerr=stds, capsize=3,
               label=label, color=color, edgecolor="black", linewidth=0.4)
    ax.set_xticks(x, MODELS)
    ax.set_ylabel("Test MCC")
    ax.set_ylim(0, 0.78)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("A/B ablations (mean ± std, seeds 42/7/2026)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "ablation_multiseed.png")
    plt.close(fig)


def plot_leak() -> None:
    data = load("summary_leak_control.json")
    rows = data["models"]
    labels = [r["model"].replace("SVM+", "SVM+").replace("RF+", "RF+") for r in rows]
    noleak = [r["mcc_noleak"] for r in rows]
    leak = [r["mcc_leak"] for r in rows]
    dmcc = [r["d_mcc"] for r in rows]
    x = np.arange(len(rows))
    w = 0.36
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    b1 = ax.bar(x - w / 2, noleak, w, label="No leak", color="#4c72b0",
                edgecolor="black", linewidth=0.4)
    b2 = ax.bar(x + w / 2, leak, w, label="Leak (+6 126 windows)", color="#c44e52",
                edgecolor="black", linewidth=0.4)
    for xi, d in zip(x, dmcc):
        ax.text(xi, max(noleak[xi], leak[xi]) + 0.012, f"{d:+.4f}",
                ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("Test MCC")
    ax.set_ylim(0.42, 0.66)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.set_title("True leakage control (fixed 5 000 test / 23 923 train)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "leak_control.png")
    plt.close(fig)


if __name__ == "__main__":
    plot_ablation()
    plot_leak()
    print("saved", FIG / "ablation_multiseed.png")
    print("saved", FIG / "leak_control.png")

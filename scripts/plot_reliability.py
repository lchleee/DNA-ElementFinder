# -*- coding: utf-8 -*-
"""可靠性图（Reliability Diagram）与校准分析（12/9 任务）。

分数处理策略：
- RF：predict_proba 概率，直接使用；
- 1D CNN：logit 过 sigmoid 转概率；
- SVM：decision_function 非概率，用验证集分数拟合 Platt 缩放
  （LogisticRegression 单变量）后映射为概率——论文中须注明校准方法。

输出：
    results/figures/reliability_E1_E5.png   五模型同图
    results/metrics/reliability.json        各模型分箱数据与 ECE

用法：python scripts/plot_reliability.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import joblib
import numpy as np
import torch
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from src.features.kmer import build_kmer_matrix
from src.features.onehot import build_onehot_batch
from src.models.cnn import PromoterCNN
from src.training.train import SPLIT_FILES, load_data

METRICS_DIR = REPO / "results" / "metrics"
FIGURES_DIR = REPO / "results" / "figures"
N_BINS = 10


def test_scores() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{名称: (y_true, probability)}，概率口径统一为 [0,1]。"""
    df, split_map = load_data(SPLIT_FILES["chromosome"])
    df = df[df["id"].map(split_map).notna()].reset_index(drop=True)
    va = (df["id"].map(split_map) == "val").to_numpy()
    te = (df["id"].map(split_map) == "test").to_numpy()
    y = df["label"].to_numpy()
    seqs = df["sequence"].tolist()
    out = {}
    for exp, model, k in [("E1", "svm", 3), ("E2", "svm", 4),
                          ("E3", "rf", 3), ("E4", "rf", 4)]:
        subdir = "svm" if model == "svm" else "random_forest"
        path = REPO / "models" / subdir / f"{model}_k{k}_seed42.joblib"
        if not path.exists():
            print(f"    跳过 {exp}（无模型文件）")
            continue
        X = build_kmer_matrix(seqs, k)
        clf = joblib.load(path)
        if model == "svm":
            s_va, s_te = clf.decision_function(X[va]), clf.decision_function(X[te])
            platt = LogisticRegression().fit(s_va.reshape(-1, 1), y[va])
            prob = platt.predict_proba(s_te.reshape(-1, 1))[:, 1]
        else:
            prob = clf.predict_proba(X[te])[:, 1]
        out[exp] = (y[te], prob)
        del X
    ckpt = REPO / "models" / "cnn" / "cnn_seed42.pt"
    if ckpt.exists():
        X = build_onehot_batch(seqs, 300)
        net = PromoterCNN()
        net.load_state_dict(torch.load(ckpt, weights_only=True)["state_dict"])
        net.eval()
        with torch.no_grad():
            prob = expit(net(torch.from_numpy(X[te])).numpy())
        out["E5"] = (y[te], prob)
        del X
    return out


def reliability_bins(y: np.ndarray, prob: np.ndarray, n_bins: int = N_BINS) -> dict:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(prob, edges) - 1, 0, n_bins - 1)
    bin_conf, bin_acc, bin_frac = [], [], []
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            bin_conf.append(None); bin_acc.append(None); bin_frac.append(0.0)
            continue
        conf, acc = float(prob[m].mean()), float(y[m].mean())
        bin_conf.append(round(conf, 4)); bin_acc.append(round(acc, 4))
        bin_frac.append(round(float(m.mean()), 4))
        ece += float(m.mean()) * abs(acc - conf)
    return {"bin_confidence": bin_conf, "bin_accuracy": bin_acc,
            "bin_fraction": bin_frac, "ece": round(ece, 4),
            "mean_predicted_prob": round(float(prob.mean()), 4),
            "positive_rate": round(float(y.mean()), 4)}


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print("[1] 加载各模型测试集分数并统一为概率：")
    scores = test_scores()
    labels = {"E1": "SVM+3mer (Platt)", "E2": "SVM+4mer (Platt)",
              "E3": "RF+3mer", "E4": "RF+4mer", "E5": "1D CNN"}
    result = {}
    for exp, (y, prob) in scores.items():
        result[exp] = reliability_bins(y, prob)
        print(f"    {exp}: ECE={result[exp]['ece']:.4f}  "
              f"mean_prob={result[exp]['mean_predicted_prob']:.4f}")

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    (METRICS_DIR / "reliability.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(5.2, 5), dpi=150)
    for exp, r in result.items():
        xs = [c for c in r["bin_confidence"] if c is not None]
        ys = [a for c, a in zip(r["bin_confidence"], r["bin_accuracy"]) if c is not None]
        ax.plot(xs, ys, "o-", ms=3.5, lw=1.4, label=f"{labels.get(exp, exp)} (ECE={r['ece']:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", lw=1.0, color="grey", label="Perfectly calibrated")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Empirical positive fraction")
    ax.set_title("Reliability diagram (test, seed 42)", fontsize=11)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "reliability_E1_E5.png")
    plt.close(fig)
    print(f"[2] 已保存 reliability_E1_E5.png 与 reliability.json")


if __name__ == "__main__":
    main()

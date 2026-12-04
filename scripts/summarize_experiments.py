# -*- coding: utf-8 -*-
"""汇总 E1—E5 全部实验结果（12/9 任务）。

功能：
1. 多种子汇总：E1—E5 各 3 个随机种子的六项指标均值±标准差
2. E6 数据泄漏对照：随机划分 vs 按染色体划分（seed 42）逐指标差异
3. 合并 ROC 曲线图（E1—E5 同图，按染色体划分 seed 42）

输出：
    results/metrics/summary_multiseed.json
    results/metrics/summary_e6_leakage.json
    results/figures/roc_combined_E1_E5.png

用法：python scripts/summarize_experiments.py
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

from src.evaluation.metrics import compute_metrics
from src.features.kmer import build_kmer_matrix
from src.features.onehot import build_onehot_batch
from src.models.cnn import PromoterCNN
from src.training.train import SPLIT_FILES, load_data

METRICS_DIR = REPO / "results" / "metrics"
FIGURES_DIR = REPO / "results" / "figures"

EXPERIMENTS = {
    "E1": ("svm", 3), "E2": ("svm", 4), "E3": ("rf", 3), "E4": ("rf", 4),
}
SEEDS = [42, 7, 2026]
METRIC_KEYS = ["accuracy", "precision", "recall", "f1", "roc_auc", "mcc"]


def load_record(name: str) -> dict | None:
    p = METRICS_DIR / f"{name}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def summarize_multiseed() -> dict:
    out = {}
    for exp, (model, k) in EXPERIMENTS.items():
        records = [load_record(f"{exp}_{model}_k{k}_seed{s}") for s in SEEDS]
        if any(r is None for r in records):
            print(f"    缺少 {exp} 部分种子结果，跳过")
            continue
        stats = {}
        for key in METRIC_KEYS:
            vals = np.array([r["test_metrics"][key] for r in records])
            stats[key] = {"mean": round(float(vals.mean()), 4),
                          "std": round(float(vals.std(ddof=1)), 4),
                          "values": [round(float(v), 4) for v in vals]}
        out[exp] = {"model": model, "k": k, "seeds": SEEDS, "test": stats}
        print(f"    {exp} {model} k={k}: "
              + "  ".join(f"{key}={stats[key]['mean']:.4f}±{stats[key]['std']:.4f}"
                          for key in METRIC_KEYS))
    # E5 CNN
    records = [load_record(f"E5_cnn_seed{s}") for s in SEEDS]
    if all(r is not None for r in records):
        stats = {}
        for key in METRIC_KEYS:
            vals = np.array([r["test_metrics"][key] for r in records])
            stats[key] = {"mean": round(float(vals.mean()), 4),
                          "std": round(float(vals.std(ddof=1)), 4),
                          "values": [round(float(v), 4) for v in vals]}
        out["E5"] = {"model": "cnn", "seeds": SEEDS, "test": stats}
        print("    E5 cnn: " + "  ".join(f"{key}={stats[key]['mean']:.4f}±{stats[key]['std']:.4f}"
                                          for key in METRIC_KEYS))
    return out


def summarize_e6(multiseed: dict) -> dict:
    """随机划分 vs 按染色体划分，seed 42；染色体侧用多种子均值。"""
    out = {}
    for exp, (model, k) in EXPERIMENTS.items():
        rnd = load_record(f"{exp}_{model}_k{k}_seed42_random")
        if rnd is None or exp not in multiseed:
            continue
        chrom = multiseed[exp]["test"]
        diff = {
            key: round(rnd["test_metrics"][key] - chrom[key]["mean"], 4)
            for key in METRIC_KEYS
        }
        out[exp] = {
            "model": model, "k": k,
            "chromosome_mean": {key: chrom[key]["mean"] for key in METRIC_KEYS},
            "random_seed42": {key: rnd["test_metrics"][key] for key in METRIC_KEYS},
            "random_minus_chromosome": diff,
        }
        print(f"    {exp}: ΔAUC={diff['roc_auc']:+.4f}  ΔMCC={diff['mcc']:+.4f}  "
              f"ΔF1={diff['f1']:+.4f}")
    rnd = load_record("E5_cnn_seed42_random")
    if rnd is not None and "E5" in multiseed:
        chrom = multiseed["E5"]["test"]
        diff = {key: round(rnd["test_metrics"][key] - chrom[key]["mean"], 4)
                for key in METRIC_KEYS}
        out["E5"] = {"model": "cnn",
                     "chromosome_mean": {key: chrom[key]["mean"] for key in METRIC_KEYS},
                     "random_seed42": {key: rnd["test_metrics"][key] for key in METRIC_KEYS},
                     "random_minus_chromosome": diff}
        print(f"    E5: ΔAUC={diff['roc_auc']:+.4f}  ΔMCC={diff['mcc']:+.4f}  "
              f"ΔF1={diff['f1']:+.4f}")
    return out


def test_scores_chromosome() -> dict[str, tuple[np.ndarray, np.ndarray, str]]:
    """加载 seed 42 各模型，返回 {名称: (y_true, scores, score_type)}。"""
    df, split_map = load_data(SPLIT_FILES["chromosome"])
    df = df[df["id"].map(split_map).notna()].reset_index(drop=True)
    te = (df["id"].map(split_map) == "test").to_numpy()
    y = df["label"].to_numpy()
    seqs = df["sequence"].tolist()
    out = {}
    for exp, (model, k) in EXPERIMENTS.items():
        path = REPO / "models" / ("svm" if model == "svm" else "random_forest") / f"{model}_k{k}_seed42.joblib"
        if not path.exists():
            print(f"    跳过 {exp}（无模型文件）")
            continue
        X = build_kmer_matrix(seqs, k)
        clf = joblib.load(path)
        if model == "svm":
            scores = clf.decision_function(X[te])
            stype = "decision"
        else:
            scores = clf.predict_proba(X[te])[:, 1]
            stype = "probability"
        m = compute_metrics(y[te], (scores >= 0 if model == "svm" else scores >= 0.5).astype(int), scores)
        out[exp] = (y[te], scores, stype)
        print(f"    {exp} 复算 {m['roc_auc']:.4f}（与记录一致则加载无误）")
        del X
    # CNN
    ckpt = REPO / "models" / "cnn" / "cnn_seed42.pt"
    if ckpt.exists():
        X = build_onehot_batch(seqs, 300)
        net = PromoterCNN()
        net.load_state_dict(torch.load(ckpt, weights_only=True)["state_dict"])
        net.eval()
        with torch.no_grad():
            logits = net(torch.from_numpy(X[te])).numpy()
        out["E5"] = (y[te], logits, "logit")
        del X
    return out


def plot_combined_roc(scores: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_auc_score, roc_curve

    labels = {"E1": "SVM+3mer", "E2": "SVM+4mer", "E3": "RF+3mer",
              "E4": "RF+4mer", "E5": "1D CNN"}
    fig, ax = plt.subplots(figsize=(5.5, 5), dpi=150)
    for exp, (y, sc, _) in scores.items():
        fpr, tpr, _ = roc_curve(y, sc)
        auc = roc_auc_score(y, sc)
        ax.plot(fpr, tpr, lw=1.6, label=f"{labels.get(exp, exp)} (AUC={auc:.4f})")
    ax.plot([0, 1], [0, 1], ls="--", lw=1.0, color="grey", label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC curves on held-out chromosomes (seed 42)", fontsize=11)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "roc_combined_E1_E5.png")
    plt.close(fig)
    print(f"    已保存 {FIGURES_DIR / 'roc_combined_E1_E5.png'}")


def main() -> None:
    print("[1] 多种子汇总（均值±std）：")
    multiseed = summarize_multiseed()
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    (METRICS_DIR / "summary_multiseed.json").write_text(
        json.dumps(multiseed, ensure_ascii=False, indent=2), encoding="utf-8")

    print("[2] E6 数据泄漏对照（random - chromosome）：")
    e6 = summarize_e6(multiseed)
    (METRICS_DIR / "summary_e6_leakage.json").write_text(
        json.dumps(e6, ensure_ascii=False, indent=2), encoding="utf-8")

    print("[3] 合并 ROC（按染色体划分，seed 42）：")
    scores = test_scores_chromosome()
    plot_combined_roc(scores)


if __name__ == "__main__":
    main()

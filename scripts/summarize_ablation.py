# -*- coding: utf-8 -*-
"""汇总 A（组成匹配）与 B（固定训练规模）两组消融实验的指标。

现在按 3 个种子（42/7/2026）汇总为均值±std；同时保留每个种子的明细，
并保留 seed 42 的逐项数值，便于论文表格引用。

输出：
    results/metrics/summary_ablation.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parents[1]
M = REPO / "results" / "metrics"

SEEDS = [42, 7, 2026]
MODELS = [("E1", "svm", 3), ("E2", "svm", 4), ("E3", "rf", 3), ("E4", "rf", 4), ("E5", "cnn", None)]
LABELS = ["E1 SVM+3mer", "E2 SVM+4mer", "E3 RF+3mer", "E4 RF+4mer", "E5 CNN"]
CONDITIONS = ["chromosome", "dinuc", "fixed", "random"]


def file_name(exp: str, model: str, k: int | None, seed: int, cond: str) -> str:
    if model == "cnn":
        stem = f"{exp}_cnn_seed{seed}"
    else:
        stem = f"{exp}_{model}_k{k}_seed{seed}"
    return stem + ("" if cond == "chromosome" else f"_{cond}") + ".json"


def detect_seeds() -> list[int]:
    """只汇总实际存在的完整种子，兼容 46 步只跑 seed 42 的 A/B。"""
    out = []
    for seed in SEEDS:
        ok = True
        for cond in CONDITIONS:
            for exp, model, k in MODELS:
                if not (M / file_name(exp, model, k, seed, cond)).exists():
                    ok = False
                    break
            if not ok:
                break
        if ok:
            out.append(seed)
    return out


SEEDS = detect_seeds()
if not SEEDS:
    raise FileNotFoundError("未找到任何完整种子的 A/B 指标文件，请先运行 A/B 训练")


def _std(values: list[float]) -> float:
    return 0.0 if len(values) < 2 else float(np.std(values, ddof=1))


def load_row(path: Path, label: str) -> dict:
    rec = json.loads(path.read_text(encoding="utf-8"))
    te = rec["test_metrics"]
    return {
        "model": label,
        "n_train": rec["n_train"],
        "n_test": rec["n_test"],
        "acc": round(te["accuracy"], 4),
        "f1": round(te["f1"], 4),
        "auc": round(te["roc_auc"], 4),
        "mcc": round(te["mcc"], 4),
        "train_s": rec.get("train_seconds"),
    }


def load_condition(cond: str) -> dict[int, list[dict]]:
    out = {}
    for seed in SEEDS:
        rows = []
        for (exp, model, k), label in zip(MODELS, LABELS):
            path = M / file_name(exp, model, k, seed, cond)
            if not path.exists():
                raise FileNotFoundError(f"缺少 {cond} seed={seed} 指标文件：{path.name}")
            rows.append(load_row(path, label))
        out[seed] = rows
    return out


def aggregate(per_seed: dict[int, list[dict]]) -> list[dict]:
    rows = []
    for idx, label in enumerate(LABELS):
        mccs = np.array([per_seed[s][idx]["mcc"] for s in SEEDS], dtype=float)
        aucs = np.array([per_seed[s][idx]["auc"] for s in SEEDS], dtype=float)
        rows.append({
            "model": label,
            "mcc_mean": round(float(mccs.mean()), 4),
            "mcc_std": round(_std(mccs.tolist()), 4),
            "mcc_values": [round(float(v), 4) for v in mccs],
            "auc_mean": round(float(aucs.mean()), 4),
            "auc_std": round(_std(aucs.tolist()), 4),
            "auc_values": [round(float(v), 4) for v in aucs],
        })
    return rows


def delta_rows(per_seed_a: dict[int, list[dict]], per_seed_b: dict[int, list[dict]],
               key_a: str, key_b: str) -> list[dict]:
    rows = []
    for idx, label in enumerate(LABELS):
        d_mcc = [per_seed_b[s][idx]["mcc"] - per_seed_a[s][idx]["mcc"] for s in SEEDS]
        d_auc = [per_seed_b[s][idx]["auc"] - per_seed_a[s][idx]["auc"] for s in SEEDS]
        rows.append({
            "model": label,
            f"mcc_{key_a}": round(float(np.mean([per_seed_a[s][idx]["mcc"] for s in SEEDS])), 4),
            f"mcc_{key_b}": round(float(np.mean([per_seed_b[s][idx]["mcc"] for s in SEEDS])), 4),
            "d_mcc_mean": round(float(np.mean(d_mcc)), 4),
            "d_mcc_std": round(_std(d_mcc), 4),
            "d_auc_mean": round(float(np.mean(d_auc)), 4),
            "d_auc_std": round(_std(d_auc), 4),
            "per_seed": [
                {"seed": s,
                 f"mcc_{key_a}": per_seed_a[s][idx]["mcc"],
                 f"mcc_{key_b}": per_seed_b[s][idx]["mcc"],
                 "d_mcc": round(d_mcc[i], 4)}
                for i, s in enumerate(SEEDS)
            ],
            "n_train": per_seed_b[SEEDS[0]][idx]["n_train"],
            "n_test": per_seed_b[SEEDS[0]][idx]["n_test"],
        })
    return rows


conditions = {cond: load_condition(cond) for cond in CONDITIONS}
raw = {cond: {str(s): rows for s, rows in per_seed.items()} for cond, per_seed in conditions.items()}
agg = {cond: aggregate(per_seed) for cond, per_seed in conditions.items()}

print(f"== 多种子（{SEEDS}）MCC 均值±std ==")
for cond in CONDITIONS:
    print(f"-- {cond}")
    for row in agg[cond]:
        print(f"  {row['model']:<14}{row['mcc_mean']:.4f}±{row['mcc_std']:.4f}"
              f"   AUC {row['auc_mean']:.4f}±{row['auc_std']:.4f}")

a_rows = delta_rows(conditions["chromosome"], conditions["dinuc"], "chrom", "dinuc")
b_rows = delta_rows(conditions["chromosome"], conditions["fixed"], "chrom", "fixed")

print("\n== A 组：负样本二核苷酸重排（多种子均值）==")
print(f"{'模型':<14}{'原始MCC':>10}{'重排MCC':>10}{'ΔMCC':>16}")
for r in a_rows:
    print(f"{r['model']:<14}{r['mcc_chrom']:>10.4f}{r['mcc_dinuc']:>10.4f}"
          f"{r['d_mcc_mean']:>+10.4f}±{r['d_mcc_std']:.4f}")

print("\n== B 组：固定训练规模（多种子均值）==")
print(f"{'模型':<14}{'原始MCC':>10}{'控量MCC':>10}{'ΔMCC':>16}")
for r in b_rows:
    print(f"{r['model']:<14}{r['mcc_chrom']:>10.4f}{r['mcc_fixed']:>10.4f}"
          f"{r['d_mcc_mean']:>+10.4f}±{r['d_mcc_std']:.4f}")

out = {
    "seeds": SEEDS,
    "A_dinuc": a_rows,
    "B_fixed": b_rows,
    "aggregate": agg,
    "raw": raw,
}
(M / "summary_ablation.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
print("\nsaved: results/metrics/summary_ablation.json")

# -*- coding: utf-8 -*-
"""汇总 B 组“真泄漏”对照的两臂指标。

两臂共享同一个 5,000 条测试子集、同样的训练规模（23,923）与验证规模（16,327），
唯一差别是训练池是否包含测试染色体（chr15+）上的非测试窗口：
- `fixed_noleak`：训练/验证只来自 chr1—chr14；
- `fixed_leak`：训练/验证来自全部非测试序列，含 6,126 条测试染色体窗口。

输出：
    results/metrics/summary_leak_control.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parents[1]
M = REPO / "results" / "metrics"
DATA_STATS = M / "leak_control_data_stats.json"

MODELS = [("E1", "svm", 3), ("E2", "svm", 4), ("E3", "rf", 3), ("E4", "rf", 4), ("E5", "cnn", None)]
LABELS = ["E1 SVM+3mer", "E2 SVM+4mer", "E3 RF+3mer", "E4 RF+4mer", "E5 CNN"]
ARMS = {"noleak": "fixed_noleak", "leak": "fixed_leak"}


def path_of(exp: str, model: str, k: int | None, arm: str) -> Path:
    stem = f"{exp}_cnn_seed42" if model == "cnn" else f"{exp}_{model}_k{k}_seed42"
    return M / f"{stem}_{arm}.json"


def load(path: Path) -> dict:
    rec = json.loads(path.read_text(encoding="utf-8"))
    te = rec["test_metrics"]
    return {
        "acc": round(te["accuracy"], 4), "f1": round(te["f1"], 4),
        "auc": round(te["roc_auc"], 4), "mcc": round(te["mcc"], 4),
        "n_train": rec["n_train"], "n_val": rec["n_val"], "n_test": rec["n_test"],
        "train_s": rec.get("train_seconds"),
    }


def main() -> None:
    rows = []
    for (exp, model, k), label in zip(MODELS, LABELS):
        nl = load(path_of(exp, model, k, ARMS["noleak"]))
        lk = load(path_of(exp, model, k, ARMS["leak"]))
        rows.append({
            "model": label,
            "n_train": nl["n_train"], "n_val": nl["n_val"], "n_test": nl["n_test"],
            "mcc_noleak": nl["mcc"], "mcc_leak": lk["mcc"],
            "d_mcc": round(lk["mcc"] - nl["mcc"], 4),
            "auc_noleak": nl["auc"], "auc_leak": lk["auc"],
            "d_auc": round(lk["auc"] - nl["auc"], 4),
            "acc_noleak": nl["acc"], "acc_leak": lk["acc"],
            "f1_noleak": nl["f1"], "f1_leak": lk["f1"],
        })

    print("== B 组真泄漏对照（同测试集 5,000 条 / 同训练规模 23,923）==")
    print(f"{'模型':<14}{'无泄漏MCC':>11}{'泄漏MCC':>10}{'ΔMCC':>9}"
          f"{'无泄漏AUC':>11}{'泄漏AUC':>10}{'ΔAUC':>9}")
    for r in rows:
        print(f"{r['model']:<14}{r['mcc_noleak']:>11.4f}{r['mcc_leak']:>10.4f}"
              f"{r['d_mcc']:>+9.4f}{r['auc_noleak']:>11.4f}{r['auc_leak']:>10.4f}"
              f"{r['d_auc']:>+9.4f}")

    mean_d_mcc = round(float(np.mean([r["d_mcc"] for r in rows])), 4)
    data_stats = (json.loads(DATA_STATS.read_text(encoding="utf-8"))
                  if DATA_STATS.exists() else None)
    out = {
        "design": ("测试集 T 固定为 5,000 条（标准测试集随机子集）；训练/验证规模固定为 "
                   "23,923 / 16,327；无泄漏臂训练池只含 chr1—chr14，泄漏臂训练池含 chr15+ "
                   "测试染色体的非测试窗口 6,126 条；两臂差值即染色体级泄漏（同规模、同测试集）"),
        "seed": 42,
        "data_stats": data_stats,
        "models": rows,
        "mean_d_mcc": mean_d_mcc,
    }
    (M / "summary_leak_control.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n平均 ΔMCC = {mean_d_mcc:+.4f}")
    print("saved: results/metrics/summary_leak_control.json")


if __name__ == "__main__":
    main()

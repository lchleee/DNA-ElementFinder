# -*- coding: utf-8 -*-
"""汇总 A（组成匹配）与 B（固定训练规模）两组消融实验的指标。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parents[1]
M = REPO / "results" / "metrics"

CONDITIONS = {
    "chromosome": [("E1_svm_k3_seed42.json",), ("E2_svm_k4_seed42.json",),
                   ("E3_rf_k3_seed42.json",), ("E4_rf_k4_seed42.json",),
                   ("E5_cnn_seed42.json",)],
    # 新版 train.py 只保留一个 split 后缀；旧版曾生成 E1_dinuc_svm_k3_seed42_dinuc.json
    "dinuc": [("E1_svm_k3_seed42_dinuc.json", "E1_dinuc_svm_k3_seed42_dinuc.json"),
              ("E2_svm_k4_seed42_dinuc.json", "E2_dinuc_svm_k4_seed42_dinuc.json"),
              ("E3_rf_k3_seed42_dinuc.json", "E3_dinuc_rf_k3_seed42_dinuc.json"),
              ("E4_rf_k4_seed42_dinuc.json", "E4_dinuc_rf_k4_seed42_dinuc.json"),
              ("E5_cnn_seed42_dinuc.json",)],
    "fixed": [("E1_svm_k3_seed42_fixed.json", "E1_fixed_svm_k3_seed42_fixed.json"),
              ("E2_svm_k4_seed42_fixed.json", "E2_fixed_svm_k4_seed42_fixed.json"),
              ("E3_rf_k3_seed42_fixed.json", "E3_fixed_rf_k3_seed42_fixed.json"),
              ("E4_rf_k4_seed42_fixed.json", "E4_fixed_rf_k4_seed42_fixed.json"),
              ("E5_cnn_seed42_fixed.json",)],
    "random": [("E1_svm_k3_seed42_random.json",), ("E2_svm_k4_seed42_random.json",),
               ("E3_rf_k3_seed42_random.json",), ("E4_rf_k4_seed42_random.json",),
               ("E5_cnn_seed42_random.json",)],
}
LABELS = ["E1 SVM+3mer", "E2 SVM+4mer", "E3 RF+3mer", "E4 RF+4mer", "E5 CNN"]

summary: dict = {}
for cond, files in CONDITIONS.items():
    rows = []
    for label, names in zip(LABELS, files):
        path = next((M / n for n in names if (M / n).exists()), None)
        if path is None:
            raise FileNotFoundError(f"缺少 {cond} 指标文件，候选：{names}")
        rec = json.loads(path.read_text(encoding="utf-8"))
        te = rec["test_metrics"]
        rows.append({
            "model": label,
            "n_train": rec["n_train"],
            "n_test": rec["n_test"],
            "acc": round(te["accuracy"], 4),
            "f1": round(te["f1"], 4),
            "auc": round(te["roc_auc"], 4),
            "mcc": round(te["mcc"], 4),
            "train_s": rec.get("train_seconds"),
        })
    summary[cond] = rows

# 表 A：组成匹配前后对比
print("== A 组：负样本二核苷酸重排（组成完全匹配）==")
print(f"{'模型':<14}{'原始MCC':>9}{'重排MCC':>9}{'ΔMCC':>8}{'原始AUC':>9}{'重排AUC':>9}{'ΔAUC':>8}")
a_delta = []
for c, d in zip(summary["chromosome"], summary["dinuc"]):
    print(f"{c['model']:<14}{c['mcc']:>9.4f}{d['mcc']:>9.4f}{d['mcc']-c['mcc']:>+8.4f}"
          f"{c['auc']:>9.4f}{d['auc']:>9.4f}{d['auc']-c['auc']:>+8.4f}")
    a_delta.append({"model": c["model"], "mcc_chrom": c["mcc"], "mcc_dinuc": d["mcc"],
                    "d_mcc": round(d["mcc"] - c["mcc"], 4),
                    "auc_chrom": c["auc"], "auc_dinuc": d["auc"],
                    "d_auc": round(d["auc"] - c["auc"], 4)})

print("\n== B 组：固定训练集规模（测试集与按染色体划分一致）==")
print(f"{'模型':<14}{'染色体MCC':>10}{'控量MCC':>9}{'ΔMCC':>8}{'染色体AUC':>10}{'控量AUC':>9}{'ΔAUC':>8}")
b_delta = []
for c, f in zip(summary["chromosome"], summary["fixed"]):
    print(f"{c['model']:<14}{c['mcc']:>10.4f}{f['mcc']:>9.4f}{f['mcc']-c['mcc']:>+8.4f}"
          f"{c['auc']:>10.4f}{f['auc']:>9.4f}{f['auc']-c['auc']:>+8.4f}")
    b_delta.append({"model": c["model"], "mcc_chrom": c["mcc"], "mcc_fixed": f["mcc"],
                    "d_mcc": round(f["mcc"] - c["mcc"], 4),
                    "auc_chrom": c["auc"], "auc_fixed": f["auc"],
                    "d_auc": round(f["auc"] - c["auc"], 4),
                    "n_train": f["n_train"], "n_test": f["n_test"]})

print("\n== 对照：E6 原始随机划分（训练集 47 260，测试集 5 908）==")
for c, r in zip(summary["chromosome"], summary["random"]):
    print(f"{c['model']:<14}{'随机MCC':>9}{r['mcc']:>13.4f}{'随机AUC':>10}{r['auc']:>10.4f}")

out = {"A_dinuc": a_delta, "B_fixed": b_delta,
       "raw": {k: v for k, v in summary.items()}}
(M / "summary_ablation.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
print("\nsaved: results/metrics/summary_ablation.json")

# -*- coding: utf-8 -*-
"""传统机器学习模型训练入口（SVM / Random Forest，k-mer 特征）。

用法示例：
    python -m src.training.train --model svm --k 3 --seed 42
    python -m src.training.train --model rf  --k 4 --seed 42

实验编号约定：E1=SVM+3mer, E2=SVM+4mer, E3=RF+3mer, E4=RF+4mer。
输出：
    models/{svm|random_forest}/{model}_k{k}_seed{seed}.joblib
    results/metrics/{exp}_{model}_k{k}_seed{seed}.json
    results/figures/roc_{exp}_{model}_k{k}_seed{seed}.png
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from src.evaluation.metrics import compute_metrics, environment_info, plot_roc, save_metrics
from src.features.kmer import build_kmer_matrix

REPO = Path(__file__).resolve().parents[2]
DATASET_TSV = REPO / "data" / "processed" / "dataset.tsv"
SPLIT_FILES = {
    "chromosome": REPO / "data" / "splits" / "split_by_chromosome.tsv",
    "random": REPO / "data" / "splits" / "split_random.tsv",
    "dinuc": REPO / "data" / "splits" / "split_dinuc.tsv",
    "fixed": REPO / "data" / "splits" / "split_fixed.tsv",
    # 真泄漏对照（scripts/build_leak_control.py）：同一测试子集、同一训练规模，
    # 只改变训练池是否包含测试染色体上的非测试窗口
    "fixed_noleak": REPO / "data" / "splits" / "split_fixed_noleak.tsv",
    "fixed_leak": REPO / "data" / "splits" / "split_fixed_leak.tsv",
}
METRICS_DIR = REPO / "results" / "metrics"
FIGURES_DIR = REPO / "results" / "figures"
MODELS_DIR = REPO / "models"

EXPERIMENT_NO = {("svm", 3): "E1", ("svm", 4): "E2", ("rf", 3): "E3", ("rf", 4): "E4"}


def split_suffix(split: str) -> str:
    """实验/文件名的划分后缀：chromosome 为空，其余为 ``_{split}``。"""
    return "" if split == "chromosome" else f"_{split}"


def experiment_name(model: str, k: int, split: str) -> str:
    """实验编号（带划分后缀）：E1、E1_random、E1_fixed_leak…"""
    return EXPERIMENT_NO[(model, k)] + split_suffix(split)


def experiment_tag(model: str, k: int, seed: int, split: str) -> str:
    """指标/模型文件基名，只带一次 split 后缀：E1_svm_k3_seed42_random。

    旧版会把 split 后缀拼两次（E1_random_svm_k3_seed42_random），这里固定为一次。
    """
    return f"{EXPERIMENT_NO[(model, k)]}_{model}_k{k}_seed{seed}{split_suffix(split)}"


def load_data(split_file: Path,
              dataset_file: Path | None = None) -> tuple[pd.DataFrame, dict[str, str]]:
    df = pd.read_csv(dataset_file or DATASET_TSV, sep="\t", dtype={"sequence": str})
    split_df = pd.read_csv(split_file, sep="\t")
    split_map = dict(zip(split_df["id"], split_df["split"]))
    return df, split_map


def train_model(model_name: str, cfg: dict, seed: int, X_train, y_train):
    if model_name == "svm":
        params = cfg["training"]["svm"]
        clf = SVC(kernel=params["kernel"], C=params["C"], random_state=seed, cache_size=500)
    elif model_name == "rf":
        params = cfg["training"]["rf"]
        clf = RandomForestClassifier(
            n_estimators=params["n_estimators"],
            n_jobs=params["n_jobs"],
            random_state=seed,
        )
    else:
        raise ValueError(f"未知模型: {model_name}")
    t0 = time.time()
    clf.fit(X_train, y_train)
    return clf, time.time() - t0


def main() -> None:
    parser = argparse.ArgumentParser(description="k-mer + SVM/RF 训练与评估")
    parser.add_argument("--model", choices=["svm", "rf"], required=True)
    parser.add_argument("--k", type=int, required=True, choices=[3, 4])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--split", default="chromosome",
                        help="chromosome | random（E6 对照）| dinuc（A 组）| fixed（B 组）"
                             "| fixed_noleak / fixed_leak（真泄漏对照两臂）")
    parser.add_argument("--dataset", default=None,
                        help="自定义数据集 TSV，默认 data/processed/dataset.tsv")
    args = parser.parse_args()

    cfg = yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8"))
    seed = args.seed if args.seed is not None else cfg["training"]["seeds"][0]
    exp = experiment_name(args.model, args.k, args.split)
    # 文件名只带一次 split 后缀：E1_svm_k3_seed42_random（旧版会生成 ..._random_random）
    tag = experiment_tag(args.model, args.k, seed, args.split)

    dataset_path = Path(args.dataset) if args.dataset else DATASET_TSV
    df, split_map = load_data(SPLIT_FILES[args.split], dataset_path)
    df = df[df["id"].map(split_map).notna()].reset_index(drop=True)
    splits = df["id"].map(split_map)
    print(f"[1] 数据加载：共 {len(df)} 条（train={int((splits=='train').sum())}, "
          f"val={int((splits=='val').sum())}, test={int((splits=='test').sum())}）")

    print(f"[2] 提取 {args.k}-mer 特征（{4 ** args.k} 维）...")
    t0 = time.time()
    feats = build_kmer_matrix(df["sequence"].tolist(), args.k)
    print(f"    特征矩阵 {feats.shape}，耗时 {time.time() - t0:.1f}s")

    tr = (splits == "train").to_numpy()
    va = (splits == "val").to_numpy()
    te = (splits == "test").to_numpy()
    y = df["label"].to_numpy()
    X_tr, y_tr = feats[tr], y[tr]
    X_va, y_va = feats[va], y[va]
    X_te, y_te = feats[te], y[te]

    print(f"[3] 训练 {args.model.upper()}（seed={seed}）...")
    clf, train_seconds = train_model(args.model, cfg, seed, X_tr, y_tr)
    print(f"    训练耗时 {train_seconds:.1f}s")

    if args.model == "svm":
        score_va, score_te = clf.decision_function(X_va), clf.decision_function(X_te)
        pred_va, pred_te = score_va >= 0, score_te >= 0
    else:
        prob_va = clf.predict_proba(X_va)[:, 1]
        prob_te = clf.predict_proba(X_te)[:, 1]
        score_va, score_te = prob_va, prob_te
        pred_va, pred_te = prob_va >= 0.5, prob_te >= 0.5

    m_val = compute_metrics(y_va, pred_va, score_va)
    m_test = compute_metrics(y_te, pred_te, score_te)
    print("[4] 验证集指标：", {k: round(v, 4) for k, v in m_val.items() if isinstance(v, float)})
    print("    测试集指标：", {k: round(v, 4) for k, v in m_test.items() if isinstance(v, float)})

    model_dir = MODELS_DIR / ("svm" if args.model == "svm" else "random_forest")
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f"{args.model}_k{args.k}_seed{seed}{split_suffix(args.split)}.joblib"
    joblib.dump(clf, model_path)

    params = (cfg["training"]["svm"] if args.model == "svm" else cfg["training"]["rf"])
    record = {
        "experiment": exp,
        "model": args.model,
        "features": f"{args.k}-mer frequency",
        "n_features": int(4 ** args.k),
        "seed": seed,
        "split_method": args.split,
        "split_file": str(SPLIT_FILES[args.split].relative_to(REPO)),
        "dataset_file": str(dataset_path.relative_to(REPO)) if dataset_path.is_relative_to(REPO) else str(dataset_path),
        "n_train": int(tr.sum()),
        "n_val": int(va.sum()),
        "n_test": int(te.sum()),
        "params": params,
        "train_seconds": round(train_seconds, 2),
        "model_path": str(model_path.relative_to(REPO)),
        "val_metrics": m_val,
        "test_metrics": m_test,
        "environment": environment_info(),
    }
    metrics_path = METRICS_DIR / f"{tag}.json"
    save_metrics(record, metrics_path)
    plot_roc(y_te, score_te, f"{exp}: {args.model.upper()} + {args.k}-mer (test)",
             FIGURES_DIR / f"roc_{tag}.png")
    print(f"[5] 已保存：模型 {model_path.name}，指标 {metrics_path.name}，ROC 图 roc_{tag}.png")


if __name__ == "__main__":
    main()

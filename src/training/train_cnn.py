# -*- coding: utf-8 -*-
"""1D CNN 训练入口（实验 E5）。

用法：
    python -m src.training.train_cnn --seed 42                 # 全量训练
    python -m src.training.train_cnn --seed 42 --subset 2000   # 小样本试跑
    python -m src.training.train_cnn --seed 42 --split random  # E6 对照

流程：one-hot 编码 -> 逐 epoch 训练（记录损失与验证 AUC）-> 以最佳验证 AUC
保存模型状态 -> 用最佳状态评估测试集六项指标 -> 保存曲线图与指标 JSON。
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import roc_auc_score

from src.evaluation.metrics import (
    compute_metrics,
    environment_info,
    plot_roc,
    save_metrics,
)
from src.features.onehot import build_onehot_batch
from src.models.cnn import PromoterCNN, count_parameters
from src.training.train import SPLIT_FILES, load_data

REPO = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO / "models" / "cnn"
METRICS_DIR = REPO / "results" / "metrics"
FIGURES_DIR = REPO / "results" / "figures"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate(model, X, y, device, batch_size: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """返回 (logits, labels)。"""
    model.eval()
    logits = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i : i + batch_size]).to(device)
            logits.append(model(xb).cpu().numpy())
    return np.concatenate(logits), y


def main() -> None:
    parser = argparse.ArgumentParser(description="1D CNN 训练与评估（E5）")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--subset", type=int, default=0,
                        help="仅用 train/val 前 N 条试跑，0 为全量")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--split", default="chromosome",
                        choices=["chromosome", "random", "dinuc", "fixed",
                                 "fixed_noleak", "fixed_leak"])
    parser.add_argument("--dataset", default=None,
                        help="自定义数据集 TSV，默认 data/processed/dataset.tsv")
    args = parser.parse_args()

    cfg = yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8"))
    tcfg = cfg["training"]["cnn"]
    epochs = args.epochs or tcfg["epochs"]
    batch_size, lr = tcfg["batch_size"], tcfg["learning_rate"]

    set_seed(args.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    tag = f"E5_cnn_seed{args.seed}" + ("" if args.split == "chromosome" else f"_{args.split}")
    if args.subset:
        tag += f"_trial{args.subset}"

    # ---- 数据 ----
    dataset_path = Path(args.dataset) if args.dataset else (REPO / "data" / "processed" / "dataset.tsv")
    df, split_map = load_data(SPLIT_FILES[args.split], dataset_path)
    df = df[df["id"].map(split_map).notna()].reset_index(drop=True)
    splits = df["id"].map(split_map)
    print(f"[1] 数据加载：train={int((splits=='train').sum())}, "
          f"val={int((splits=='val').sum())}, test={int((splits=='test').sum())}")

    seqs = df["sequence"].tolist()
    y_all = df["label"].to_numpy(dtype=np.float32)
    tr_idx = np.where((splits == "train").to_numpy())[0]
    va_idx = np.where((splits == "val").to_numpy())[0]
    te_idx = np.where((splits == "test").to_numpy())[0]
    if args.subset:
        # dataset.tsv 按染色体分块且正负样本成段存储，直接切片会取到单一类别，须先打乱
        rng = np.random.default_rng(args.seed)
        tr_idx = rng.permutation(tr_idx)[: args.subset]
        va_idx = rng.permutation(va_idx)[: args.subset // 2]
        te_idx = rng.permutation(te_idx)[: args.subset // 2]

    print("[2] one-hot 编码...")
    t0 = time.time()
    X_all = build_onehot_batch(seqs, cfg["data"]["sequence_length"])
    print(f"    {X_all.shape}，耗时 {time.time() - t0:.1f}s")

    device = torch.device("cpu")
    X_tr = torch.from_numpy(X_all[tr_idx])
    y_tr = torch.from_numpy(y_all[tr_idx])
    X_va, y_va_np = X_all[va_idx], y_all[va_idx]
    X_te, y_te_np = X_all[te_idx], y_all[te_idx]

    # ---- 模型 ----
    model = PromoterCNN().to(device)
    print(f"[3] 模型参数量：{count_parameters(model):,}，开始训练（epochs={epochs}, batch={batch_size}, lr={lr}）")
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {"train_loss": [], "val_auc": [], "epoch_seconds": []}
    best_auc, best_state = -1.0, None
    n = len(X_tr)
    t_start = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n)
        total_loss = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            xb, yb = X_tr[idx], y_tr[idx]
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)
        train_loss = total_loss / n

        logits_va, _ = evaluate(model, X_va, y_va_np, device)
        val_auc = roc_auc_score(y_va_np, logits_va)
        history["train_loss"].append(round(train_loss, 5))
        history["val_auc"].append(round(float(val_auc), 5))
        ep_s = time.time() - t_start - sum(history["epoch_seconds"])
        history["epoch_seconds"].append(round(ep_s, 1))
        if val_auc > best_auc:
            best_auc = val_auc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        print(f"    epoch {epoch:2d}/{epochs}  loss={train_loss:.4f}  val_auc={val_auc:.4f}"
              f"  ({ep_s:.1f}s)")

    total_s = time.time() - t_start
    print(f"[4] 训练完成，总耗时 {total_s:.0f}s，最佳 val AUC={best_auc:.4f}")

    # ---- 测试评估（用最佳验证状态）----
    model.load_state_dict(best_state)
    logits_te, _ = evaluate(model, X_te, y_te_np, device)
    pred_te = (logits_te >= 0.0).astype(int)
    m_test = compute_metrics(y_te_np.astype(int), pred_te, logits_te)
    logits_va, _ = evaluate(model, X_va, y_va_np, device)
    m_val = compute_metrics(y_va_np.astype(int), (logits_va >= 0).astype(int), logits_va)
    print("[5] 测试集指标：", {k: round(v, 4) for k, v in m_test.items() if isinstance(v, float)})

    # ---- 保存 ----
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    split_suffix = "" if args.split == "chromosome" else f"_{args.split}"
    trial_suffix = f"_trial{args.subset}" if args.subset else ""
    model_path = MODELS_DIR / f"cnn_seed{args.seed}{split_suffix}{trial_suffix}.pt"
    torch.save({"state_dict": best_state, "arch": "PromoterCNN",
                "config": {"dropout": 0.3, "seq_len": cfg["data"]["sequence_length"]}},
               model_path)

    hist_path = METRICS_DIR / f"{tag}_history.json"
    hist_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    _plot_curves(history, tag)

    record = {
        "experiment": ("E5" if args.split == "chromosome" else
                       ("E6_cnn" if args.split == "random" else f"E5_{args.split}")),
        "model": "1d_cnn",
        "features": "one-hot (4 channels, N->0.25)",
        "n_features": int(X_all.shape[1] * X_all.shape[2]),
        "seed": args.seed,
        "split_method": args.split,
        "split_file": str(SPLIT_FILES[args.split].relative_to(REPO)),
        "dataset_file": (str(dataset_path.relative_to(REPO))
                         if dataset_path.is_relative_to(REPO) else str(dataset_path)),
        "n_train": int(len(tr_idx)), "n_val": int(len(va_idx)), "n_test": int(len(te_idx)),
        "params": {"batch_size": batch_size, "epochs": epochs, "lr": lr,
                   "dropout": 0.3, "n_parameters": count_parameters(model)},
        "train_seconds": round(total_s, 1),
        "model_path": str(model_path.relative_to(REPO)),
        "best_val_auc": round(best_auc, 5),
        "history_file": str(hist_path.relative_to(REPO)),
        "val_metrics": m_val,
        "test_metrics": m_test,
        "environment": environment_info(),
    }
    metrics_path = METRICS_DIR / f"{tag}.json"
    save_metrics(record, metrics_path)
    plot_roc(y_te_np.astype(int), logits_te, f"E5: 1D CNN one-hot (test)",
             FIGURES_DIR / f"roc_{tag}.png")
    print(f"[6] 已保存：模型 {model_path.name}，指标 {metrics_path.name}，曲线 {hist_path.name}")


def _plot_curves(history: dict, tag: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = range(1, len(history["train_loss"]) + 1)
    fig, ax1 = plt.subplots(figsize=(6, 4), dpi=150)
    ax1.plot(epochs, history["train_loss"], "o-", ms=3, color="tab:blue", label="Train loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss", color="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(epochs, history["val_auc"], "s-", ms=3, color="tab:red", label="Val AUC")
    ax2.set_ylabel("Val ROC-AUC", color="tab:red")
    ax1.set_title("E5: 1D CNN training curves", fontsize=11)
    ax1.grid(alpha=0.3)
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"curves_{tag}.png")
    plt.close(fig)


if __name__ == "__main__":
    main()

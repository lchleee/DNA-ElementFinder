# -*- coding: utf-8 -*-
"""DNA-ElementFinder 命令行预测工具。

用法：
    python main.py predict --input queries.fasta --model cnn
    python main.py predict --input queries.fasta --model svm --k 4 --output result.csv

说明：
- 模型为训练时固定超参的 seed42 版本（按染色体划分）；
- SVM 输出 margin 分数（阈值 0），RF/CNN 输出概率（阈值 0.5）；
- 训练窗口固定为 300 bp（TSS 上游 250 / 下游 50），输入序列长度必须为 300，
  否则拒绝预测并提示。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent
SEQ_LEN = 300
ALLOWED_CHARS = set("ACGTN")
DEFAULT_SEED = 42

MODEL_PATHS = {
    "svm": REPO / "models" / "svm",
    "rf": REPO / "models" / "random_forest",
    "cnn": REPO / "models" / "cnn",
}

TRAIN_HINTS = {
    "svm": "python -m src.training.train --model svm --k {k} --seed 42",
    "rf": "python -m src.training.train --model rf --k {k} --seed 42",
    "cnn": "python -m src.training.train_cnn --seed 42",
}


class CliError(Exception):
    """带用户友好消息的 CLI 错误（main 捕获后以退出码 2 终止）。"""


# ---------- 输入读取与校验 ----------

def parse_fasta_text(text: str) -> list[tuple[str, str]]:
    """解析 FASTA 文本，返回 [(id, sequence)]。校验格式与碱基合法性。

    与 read_fasta 共用，供 CLI 与 Streamlit 页面复用（校验规则单一来源）。
    """
    records: list[tuple[str, str]] = []
    cur_id: str | None = None
    chunks: list[str] = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if cur_id is not None:
                records.append((cur_id, "".join(chunks)))
            cur_id = line[1:].split()[0] if line[1:].split() else f"seq{len(records) + 1}"
            chunks = []
        else:
            if cur_id is None:
                raise CliError(f"FASTA 格式错误（第 {lineno} 行）：序列出现在首个 '>' 头之前")
            chunks.append(line.upper())
    if cur_id is not None:
        records.append((cur_id, "".join(chunks)))
    if not records:
        raise CliError("FASTA 中没有找到任何序列（内容为空或缺少 '>' 头）")

    for seq_id, seq in records:
        if not seq:
            raise CliError(f"序列 {seq_id} 为空")
        bad = sorted(set(seq) - ALLOWED_CHARS)
        if bad:
            raise CliError(
                f"序列 {seq_id} 含非法碱基字符: {''.join(bad)}（仅允许 A/C/G/T/N）"
            )
        if len(seq) != SEQ_LEN:
            raise CliError(
                f"序列 {seq_id} 长度为 {len(seq)} bp，模型要求 {SEQ_LEN} bp"
                f"（本项目窗口为 TSS 上游 250 / 下游 50，请先截取窗口再预测）"
            )
    return records


def read_fasta(path: Path) -> list[tuple[str, str]]:
    """解析 FASTA 文件。校验文件存在后委托 parse_fasta_text。"""
    if not path.exists():
        raise CliError(f"输入文件不存在: {path}")
    return parse_fasta_text(path.read_text(encoding="utf-8"))


# ---------- 模型加载 ----------

def model_path(model: str, k: int | None, seed: int = DEFAULT_SEED) -> Path:
    if model == "cnn":
        return MODEL_PATHS["cnn"] / f"cnn_seed{seed}.pt"
    return MODEL_PATHS[model] / f"{model}_k{k}_seed{seed}.joblib"


def load_model(model: str, k: int | None, models_dir: Path | None = None):
    """加载模型，返回 (kind, model)；kind in {'svm','rf','cnn'}。

    models_dir 参数仅供测试注入临时目录，默认使用仓库 models/。
    """
    path = model_path(model, k)
    if models_dir is not None:  # 测试用：重定向到临时目录
        sub = {"svm": "svm", "rf": "random_forest", "cnn": "cnn"}[model]
        path = models_dir / sub / path.name
    if not path.exists():
        raise CliError(
            f"模型文件不存在: {path}\n"
            f"请先训练模型：{TRAIN_HINTS[model].format(k=k)}"
        )
    if model == "cnn":
        import torch

        from src.models.cnn import PromoterCNN

        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        net = PromoterCNN(dropout=ckpt.get("config", {}).get("dropout", 0.3))
        net.load_state_dict(ckpt["state_dict"])
        net.eval()
        return "cnn", net
    import joblib

    return model, joblib.load(path)


# ---------- 预测 ----------

def predict_scores(records: list[tuple[str, str]], kind: str, model) -> np.ndarray:
    """返回每条序列的分数（SVM 为 margin，RF/CNN 为正类概率）。"""
    seqs = [s for _, s in records]
    if kind == "cnn":
        import torch

        from src.features.onehot import build_onehot_batch
        from src.interpretation.saliency import predict_logits

        X = build_onehot_batch(seqs, length=SEQ_LEN)
        logits = predict_logits(model, X, batch_size=256)
        return 1.0 / (1.0 + np.exp(-logits))
    from src.features.kmer import build_kmer_matrix

    k = infer_k(model)
    if kind == "svm":
        return model.decision_function(build_kmer_matrix(seqs, k))
    return model.predict_proba(build_kmer_matrix(seqs, k))[:, 1]


def infer_k(model) -> int:
    """从训练好的模型反推 k（特征数为 4^k，避免与文件名约定不一致）。"""
    n_features = len(model.feature_importances_) if hasattr(model, "feature_importances_") \
        else model.support_vectors_.shape[1]
    k = round(np.log2(n_features) / 2)
    if 4 ** k != n_features:
        raise CliError(f"无法从模型推断 k（特征数 {n_features} 不是 4 的幂）")
    return k


def run_predict(input_path: Path, model_name: str, k: int | None,
                output_path: Path, models_dir: Path | None = None) -> pd.DataFrame:
    """完整预测流程，返回结果 DataFrame（同时写入 CSV）。"""
    if model_name in ("svm", "rf") and k not in (3, 4):
        raise CliError(f"模型 {model_name} 需要通过 --k 指定 k-mer 长度（3 或 4）")

    records = read_fasta(input_path)
    kind, model = load_model(model_name, k, models_dir=models_dir)
    scores = predict_scores(records, kind, model)
    threshold = 0.0 if kind == "svm" else 0.5
    preds = (scores >= threshold).astype(int)

    df = pd.DataFrame({
        "id": [sid for sid, _ in records],
        "length": [len(s) for _, s in records],
        "score": np.round(scores, 4),
        "prediction": preds,
    })
    df.to_csv(output_path, index=False)
    return df


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="DNA-ElementFinder",
        description="人类启动子识别：给定 300 bp 序列窗口，输出启动子置信分数与二分类结果",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("predict", help="对 FASTA 序列执行启动子预测")
    p.add_argument("--input", required=True, type=Path, help="输入 FASTA 文件（序列长度须为 300 bp）")
    p.add_argument("--model", required=True, choices=["svm", "rf", "cnn"],
                   help="预测模型（训练时的 seed42 版本）")
    p.add_argument("--k", type=int, choices=[3, 4], default=None,
                   help="k-mer 长度（仅 svm/rf 需要）")
    p.add_argument("--output", type=Path, default=Path("predictions.csv"),
                   help="输出 CSV 路径（默认 predictions.csv）")
    args = parser.parse_args(argv)

    try:
        df = run_predict(args.input, args.model, args.k, args.output)
    except CliError as exc:
        print(f"[错误] {exc}", file=sys.stderr)
        return 2

    n_pos = int(df["prediction"].sum())
    print(f"共预测 {len(df)} 条序列：判定为启动子 {n_pos} 条，非启动子 {len(df) - n_pos} 条")
    print(df.to_string(index=False))
    print(f"结果已写入 {args.output}"
          + ("（score 为 SVM margin，阈值 0）" if args.model == "svm"
             else "（score 为启动子概率，阈值 0.5）"))
    return 0


if __name__ == "__main__":
    sys.exit(main())

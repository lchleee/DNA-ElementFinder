# -*- coding: utf-8 -*-
"""随机森林 k-mer 特征重要性（论文 §5.6 的 RF 证据链）。

做三件事：
1. 读取按染色体划分、seed 42 训练好的 RF 模型
   （``models/random_forest/rf_k3_seed42.joblib``、``rf_k4_seed42.joblib``）；
2. 取 ``feature_importances_``（长度 4^k，顺序同 ``kmer_vocab``），
   用 ``src.interpretation.feature_importance.top_kmers`` 映射回 k-mer 并取 top 20；
3. 写出 ``results/metrics/rf_feature_importance.json``，顶层键为 ``k3`` / ``k4``。

输出与论文 §5.6 引用的数值逐位一致（3-mer：GCG 0.075244、CGC 0.061452、
CGG 0.045037、CCG 0.035054、TCG 0.024174；4-mer：CGCG 0.032182 …），
重跑不会改变仓库中已提交的 JSON，可用 ``git diff`` 核对。

注意：本脚本已并入 ``scripts/run_all_experiments.py`` 第 34 步“可解释性”
（与 ``saliency_analysis.py`` 串行执行，主实验仍 34 步、加 ``--with-ablation`` 为
46 步），也可以单独运行；它只读取 E3/E4 已训练模型，不重新训练，秒级完成。

用法：
    python scripts/rf_feature_importance.py
    python scripts/rf_feature_importance.py --seed 7 --split random   # 其他种子/划分
    python scripts/rf_feature_importance.py --k 3 --top 30            # 只算 3-mer、取 top30
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import joblib

from src.interpretation.feature_importance import top_kmers

METRICS_DIR = REPO / "results" / "metrics"
MODELS_DIR = REPO / "models"
DEFAULT_TOP = 20


def model_path(k: int, seed: int, split: str) -> Path:
    """与 src/training/train.py 的命名规则保持一致（随机/消融划分带 split 后缀）。"""
    suffix = "" if split == "chromosome" else f"_{split}"
    return MODELS_DIR / "random_forest" / f"rf_k{k}_seed{seed}{suffix}.joblib"


def _display(path: Path) -> str:
    return str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="随机森林 k-mer 特征重要性（论文 5.6；在 run_all 第 34 步内，也可单独跑）")
    parser.add_argument("--seed", type=int, default=42, help="模型种子，默认 42（论文口径）")
    parser.add_argument("--split", default="chromosome",
                        choices=["chromosome", "random", "dinuc", "fixed"],
                        help="模型划分，默认 chromosome（论文口径）")
    parser.add_argument("--k", type=int, nargs="+", default=[3, 4], choices=[3, 4],
                        help="k-mer 长度，可给多个，默认 3 4")
    parser.add_argument("--top", type=int, default=DEFAULT_TOP, help="每个 k 取前多少条，默认 20")
    parser.add_argument("--output", default=None,
                        help="输出路径，默认 results/metrics/rf_feature_importance.json")
    args = parser.parse_args()

    output = Path(args.output) if args.output else METRICS_DIR / "rf_feature_importance.json"
    split_flag = "" if args.split == "chromosome" else f" --split {args.split}"
    record: dict[str, list[dict]] = {}

    for k in args.k:
        path = model_path(k, args.seed, args.split)
        if not path.exists():
            print(f"[错误] 缺少模型 {_display(path)}。\n"
                  f"       请先训练（模型未随仓库分发）：\n"
                  f"       python -m src.training.train --model rf --k {k} "
                  f"--seed {args.seed}{split_flag}",
                  file=sys.stderr)
            return 1
        clf = joblib.load(path)
        # 强制单进程计算特征重要性：n_jobs=-1 会走 joblib/multiprocessing 的管道，
        # 在无命名管道权限的受限环境下直接报 PermissionError；单进程的求和顺序与
        # 并行版一致，数值逐位不变（已用 seed 42 的 k3/k4 模型核对）。
        clf.set_params(n_jobs=1)
        importances = clf.feature_importances_
        try:
            rows = top_kmers(importances, k, top=args.top)
        except ValueError as exc:
            print(f"[错误] {_display(path)} 与 k={k} 不匹配：{exc}", file=sys.stderr)
            return 1
        record[f"k{k}"] = rows

        top5 = rows[:5]
        top5_mass = sum(r["importance"] for r in top5)
        detail = "、".join(f"{r['kmer']} {r['importance']:.4f}" for r in top5)
        print(f"[{k}-mer] 维度 {len(importances)}，top5：{detail}"
              f"；top5 合计 {top5_mass:.4f}（{top5_mass * 100:.2f}%）")

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[写出] {_display(output)}（每个 k 取 top {args.top}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())

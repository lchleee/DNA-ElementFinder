# -*- coding: utf-8 -*-
"""一键复现脚本：从原始数据到最终指标表与图表。

用法：
    python scripts/run_all_experiments.py            # 主实验 34 步（数小时，CPU）
    python scripts/run_all_experiments.py --skip-data  # 跳过数据构建（dataset.tsv 已存在时）
    python scripts/run_all_experiments.py --with-ablation  # 追加 A/B 消融 12 步（共 46 步）
    python scripts/run_all_experiments.py --dry-run    # 仅打印执行计划

步骤：
    1. 数据构建（src/data/preprocess.py）        -> data/processed/dataset.tsv
    2. E1-E4 传统模型（svm/rf x k3/k4 x 3 种子 x 2 划分）
    3. E5 CNN（3 种子 x 2 划分）
    4. 汇总与图表（summarize_experiments / plot_reliability / saliency_analysis）
    5. 可选：A/B 消融（build_ablation_data + 10 次训练 + summarize_ablation）
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable
SEEDS = [42, 7, 2026]

DATASET_TSV = REPO / "data" / "processed" / "dataset.tsv"


def build_plan(skip_data: bool, with_ablation: bool = False) -> list[tuple[str, list[str]]]:
    steps: list[tuple[str, list[str]]] = []
    if not skip_data:
        steps.append(("数据构建（正负样本 + 划分清单）", [PY, "-m", "src.data.preprocess"]))
    for split in ("chromosome", "random"):
        suffix = "" if split == "chromosome" else "（随机划分，E6 对照）"
        for seed in SEEDS:
            for model in ("svm", "rf"):
                for k in (3, 4):
                    exp = {"svm": "E1/E2", "rf": "E3/E4"}[model]
                    steps.append(
                        (f"{exp} {model.upper()} k={k} seed={seed} {suffix}",
                         [PY, "-m", "src.training.train", "--model", model,
                          "--k", str(k), "--seed", str(seed), "--split", split]))
            steps.append(
                (f"E5 CNN seed={seed} {suffix}",
                 [PY, "-m", "src.training.train_cnn", "--seed", str(seed), "--split", split]))
    steps.append(("汇总：多种子 + E6 泄漏对照 + 合并 ROC",
                  [PY, "scripts/summarize_experiments.py"]))
    steps.append(("可靠性图与 ECE 校准分析", [PY, "scripts/plot_reliability.py"]))
    steps.append(("Saliency / Logo / Motif 富集分析", [PY, "scripts/saliency_analysis.py"]))

    if with_ablation:
        steps.append(("A/B 消融：构建 dinuc 数据与 fixed 划分",
                      [PY, "scripts/build_ablation_data.py"]))
        for split, dataset in (("dinuc", "data/processed/dataset_dinuc.tsv"),
                               ("fixed", None)):
            for model in ("svm", "rf"):
                for k in (3, 4):
                    cmd = [PY, "-m", "src.training.train", "--model", model,
                           "--k", str(k), "--seed", "42", "--split", split]
                    if dataset:
                        cmd += ["--dataset", dataset]
                    steps.append((f"A/B {split} {model.upper()} k={k}", cmd))
            cmd = [PY, "-m", "src.training.train_cnn", "--seed", "42", "--split", split]
            if dataset:
                cmd += ["--dataset", dataset]
            steps.append((f"A/B {split} CNN", cmd))
        steps.append(("A/B 消融汇总", [PY, "scripts/summarize_ablation.py"]))
    return steps


def main() -> int:
    parser = argparse.ArgumentParser(description="DNA-ElementFinder 一键复现")
    parser.add_argument("--skip-data", action="store_true",
                        help="跳过数据构建（data/processed/dataset.tsv 已存在时使用）")
    parser.add_argument("--dry-run", action="store_true", help="仅打印执行计划后退出")
    parser.add_argument("--with-ablation", action="store_true",
                        help="追加 A/B 消融 12 步（数据构建 + 10 次训练 + 汇总）")
    args = parser.parse_args()

    if args.skip_data and not DATASET_TSV.exists():
        parser.error("--skip-data 需要已存在 data/processed/dataset.tsv，请先执行数据构建")

    steps = build_plan(args.skip_data, args.with_ablation)
    print(f"共 {len(steps)} 个步骤：")
    for i, (name, _cmd) in enumerate(steps, 1):
        print(f"  [{i:2d}] {name}")
    if args.dry_run:
        print("(dry-run，未执行)")
        return 0

    t_all = time.time()
    for i, (name, cmd) in enumerate(steps, 1):
        print(f"\n=== [{i}/{len(steps)}] {name} ===", flush=True)
        t0 = time.time()
        subprocess.run(cmd, cwd=REPO, check=True)
        print(f"--- 完成，耗时 {time.time() - t0:.1f}s ---")
    print(f"\n全部复现完成，总耗时 {(time.time() - t_all) / 60:.1f} 分钟。"
          "指标见 results/metrics/，图表见 results/figures/。")
    return 0


if __name__ == "__main__":
    sys.exit(main())

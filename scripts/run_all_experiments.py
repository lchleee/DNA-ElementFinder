# -*- coding: utf-8 -*-
"""一键复现脚本：从原始数据到最终指标表与图表。

用法：
    python scripts/run_all_experiments.py            # 主实验 34 步（数小时，CPU）
    python scripts/run_all_experiments.py --skip-data  # 跳过数据构建（dataset.tsv 已存在时）
    python scripts/run_all_experiments.py --with-ablation  # 追加 seed 42 的 A/B 消融 12 步（共 46 步）
    python scripts/run_all_experiments.py --dry-run    # 仅打印执行计划

步骤（步数与论文 §6.4 的 34 步口径一致）：
    1. 数据构建（src/data/preprocess.py）        -> data/processed/dataset.tsv
    2. E1-E4 传统模型（svm/rf x k3/k4 x 3 种子 x 2 划分）
    3. E5 CNN（3 种子 x 2 划分）
    4. 汇总与图表（summarize_experiments / plot_reliability / saliency_analysis）
       可解释性这一步同时调用 rf_feature_importance，生成论文 5.6 的 RF 特征重要性
    5. 可选：A/B 消融（seed 42；build_ablation_data + 10 次训练 + summarize_ablation）

说明：一个步骤可以包含多条命令（如可解释性步骤含 Saliency 与 RF 特征重要性两个脚本），
串行执行后仍计为一步，因此 --dry-run 仍是 34 步、加 --with-ablation 为 46 步。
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

# 一个步骤 = (步骤名, 该步骤内按顺序执行的命令列表)
Step = tuple[str, list[list[str]]]


def build_plan(skip_data: bool, with_ablation: bool = False) -> list[Step]:
    steps: list[Step] = []
    if not skip_data:
        steps.append(("数据构建（正负样本 + 划分清单）", [[PY, "-m", "src.data.preprocess"]]))
    for split in ("chromosome", "random"):
        suffix = "" if split == "chromosome" else "（随机划分，E6 对照）"
        for seed in SEEDS:
            for model in ("svm", "rf"):
                for k in (3, 4):
                    exp = {"svm": "E1/E2", "rf": "E3/E4"}[model]
                    steps.append(
                        (f"{exp} {model.upper()} k={k} seed={seed} {suffix}",
                         [[PY, "-m", "src.training.train", "--model", model,
                           "--k", str(k), "--seed", str(seed), "--split", split]]))
            steps.append(
                (f"E5 CNN seed={seed} {suffix}",
                 [[PY, "-m", "src.training.train_cnn", "--seed", str(seed), "--split", split]]))
    steps.append(("汇总：多种子 + E6 泄漏对照 + 合并 ROC",
                  [[PY, "scripts/summarize_experiments.py"]]))
    steps.append(("可靠性图与 ECE 校准分析", [[PY, "scripts/plot_reliability.py"]]))
    # 论文 5.6 的两条证据链合并为一步：CNN 显著性/基序回收，以及只读 E3/E4 模型的
    # RF 特征重要性（不重新训练、秒级完成）。合并而非新增第 35 步，以保持论文 §6.4
    # 与附录 1 的 34 步口径不变。
    steps.append(("可解释性：Saliency / Logo / Motif 富集 + RF 特征重要性（论文 5.6）",
                  [[PY, "scripts/saliency_analysis.py"],
                   [PY, "scripts/rf_feature_importance.py"]]))

    if with_ablation:
        steps.append(("A/B 消融：构建 dinuc 数据与 fixed 划分",
                      [[PY, "scripts/build_ablation_data.py"]]))
        for split, dataset in (("dinuc", "data/processed/dataset_dinuc.tsv"),
                               ("fixed", None)):
            for model in ("svm", "rf"):
                for k in (3, 4):
                    cmd = [PY, "-m", "src.training.train", "--model", model,
                           "--k", str(k), "--seed", "42", "--split", split]
                    if dataset:
                        cmd += ["--dataset", dataset]
                    steps.append((f"A/B {split} {model.upper()} k={k}", [cmd]))
            cmd = [PY, "-m", "src.training.train_cnn", "--seed", "42", "--split", split]
            if dataset:
                cmd += ["--dataset", dataset]
            steps.append((f"A/B {split} CNN", [cmd]))
        steps.append(("A/B 消融汇总", [[PY, "scripts/summarize_ablation.py"]]))
    return steps


def main() -> int:
    parser = argparse.ArgumentParser(description="DNA-ElementFinder 一键复现")
    parser.add_argument("--skip-data", action="store_true",
                        help="跳过数据构建（data/processed/dataset.tsv 已存在时使用）")
    parser.add_argument("--dry-run", action="store_true", help="仅打印执行计划后退出")
    parser.add_argument("--with-ablation", action="store_true",
                        help="追加 seed 42 的 A/B 消融 12 步（数据构建 + 10 次训练 + 汇总）")
    args = parser.parse_args()

    if args.skip_data and not DATASET_TSV.exists():
        parser.error("--skip-data 需要已存在 data/processed/dataset.tsv，请先执行数据构建")

    steps = build_plan(args.skip_data, args.with_ablation)
    print(f"共 {len(steps)} 个步骤：")
    for i, (name, cmds) in enumerate(steps, 1):
        extra = f"（含 {len(cmds)} 条命令）" if len(cmds) > 1 else ""
        print(f"  [{i:2d}] {name}{extra}")
    if args.dry_run:
        print("(dry-run，未执行)")
        return 0

    t_all = time.time()
    for i, (name, cmds) in enumerate(steps, 1):
        print(f"\n=== [{i}/{len(steps)}] {name} ===", flush=True)
        t0 = time.time()
        for cmd in cmds:
            subprocess.run(cmd, cwd=REPO, check=True)
        print(f"--- 完成，耗时 {time.time() - t0:.1f}s ---")
    print(f"\n全部复现完成，总耗时 {(time.time() - t_all) / 60:.1f} 分钟。"
          "指标见 results/metrics/，图表见 results/figures/。")
    return 0


if __name__ == "__main__":
    sys.exit(main())

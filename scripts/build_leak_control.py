# -*- coding: utf-8 -*-
"""构建 B 组“真泄漏”对照的两个划分（论文 5.8.2 的 2×2 设计之一）。

问题：原 B 组（`split_fixed.tsv`）把全部测试染色体排除在训练池之外，
训练集不含任何测试染色体位点，因此它只能说明“训练池构成不解释 E6 差值”，
无法把“染色体级泄漏”与“训练数据量”分开。

本脚本固定**测试集**与**训练/验证规模**，只改变训练池是否包含测试染色体：

- 测试集 T：从标准按染色体划分的测试集（chr15—chr22/X/Y，18,824 条）中
  随机抽 5,000 条并固定（seed 42）；
- 无泄漏臂 `split_fixed_noleak.tsv`：训练/验证池只取 chr1—chr14（不含 T），
  随机抽 23,923 条训练、16,327 条验证；
- 泄漏臂 `split_fixed_leak.tsv`：训练/验证池取**全部非 T 序列**，其中包含
  测试染色体（chr15+）上的其余窗口（与 T 同染色体、近邻），同样抽
  23,923 条训练、16,327 条验证；
- 两臂共享同一个 T、同样的训练与验证规模，因此两臂 MCC 之差只能来自
  “训练集是否包含测试染色体上的非测试窗口”。

输出：
    data/splits/split_fixed_noleak.tsv
    data/splits/split_fixed_leak.tsv
    results/metrics/leak_control_data_stats.json

用法：python scripts/build_leak_control.py
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DATASET = REPO / "data" / "processed" / "dataset.tsv"
SPLIT_CHR = REPO / "data" / "splits" / "split_by_chromosome.tsv"
OUT_NL = REPO / "data" / "splits" / "split_fixed_noleak.tsv"
OUT_LEAK = REPO / "data" / "splits" / "split_fixed_leak.tsv"
OUT_STATS = REPO / "results" / "metrics" / "leak_control_data_stats.json"

TRAIN_CHR = {f"chr{i}" for i in range(1, 8)}
VAL_CHR = {f"chr{i}" for i in range(8, 15)}
TEST_CHR = {f"chr{i}" for i in range(15, 23)} | {"chrX", "chrY"}

TEST_SIZE = 5000
TRAIN_SIZE = 23923
VAL_SIZE = 16327
SEED = 42


def build_arm(pool: list[str], rng: np.random.Generator) -> tuple[dict[str, str], dict]:
    """从 pool 随机抽训练/验证集，返回 {id: split} 与说明。"""
    order = rng.permutation(len(pool))
    train = [pool[k] for k in order[:TRAIN_SIZE]]
    val = [pool[k] for k in order[TRAIN_SIZE:TRAIN_SIZE + VAL_SIZE]]
    unused = len(pool) - TRAIN_SIZE - VAL_SIZE
    return {i: "train" for i in train} | {i: "val" for i in val}, {
        "pool": len(pool), "n_train": len(train), "n_val": len(val), "unused": unused,
    }


def main() -> None:
    df = pd.read_csv(DATASET, sep="\t", usecols=["id", "chrom", "label"])
    split_df = pd.read_csv(SPLIT_CHR, sep="\t")
    chr_map = dict(zip(split_df["id"], split_df["split"]))
    chrom_of = dict(zip(df["id"], df["chrom"]))

    test_ids = [i for i in df["id"] if chr_map.get(i) == "test"]
    rng = np.random.default_rng(SEED)
    test_sample = sorted(rng.choice(test_ids, size=TEST_SIZE, replace=False).tolist())
    test_set = set(test_sample)

    all_ids = df["id"].tolist()
    pool_nl = [i for i in all_ids if i not in test_set and (chrom_of[i] in TRAIN_CHR | VAL_CHR)]
    pool_leak = [i for i in all_ids if i not in test_set]

    rng_nl = np.random.default_rng(SEED + 1)
    rng_leak = np.random.default_rng(SEED + 2)
    map_nl, info_nl = build_arm(pool_nl, rng_nl)
    map_leak, info_leak = build_arm(pool_leak, rng_leak)
    map_nl.update({i: "test" for i in test_sample})
    map_leak.update({i: "test" for i in test_sample})

    for path, mapping in ((OUT_NL, map_nl), (OUT_LEAK, map_leak)):
        with path.open("w", encoding="utf-8") as fh:
            fh.write("id\tsplit\n")
            for sid in df["id"]:
                if sid in mapping:          # 未被抽中的序列不写入，训练/评估都不使用
                    fh.write(f"{sid}\t{mapping[sid]}\n")

    def chrom_counts(ids: set[str]) -> dict[str, int]:
        c = Counter(chrom_of[i] for i in ids)
        return {"test_chromosomes": sum(v for k, v in c.items() if k in TEST_CHR),
                "train_val_chromosomes": sum(v for k, v in c.items() if k in TRAIN_CHR | VAL_CHR)}

    train_nl = {i for i, s in map_nl.items() if s == "train"}
    train_leak = {i for i, s in map_leak.items() if s == "train"}
    labels = dict(zip(df["id"], df["label"]))

    stats = {
        "design": {
            "purpose": "固定测试集与训练/验证规模，只改变训练池是否包含测试染色体",
            "test_size": TEST_SIZE, "train_size": TRAIN_SIZE, "val_size": VAL_SIZE,
            "seed": SEED,
            "test_source": "标准按染色体划分的测试集（chr15—chr22/X/Y）随机子集",
        },
        "test": {
            "n": len(test_sample),
            "label_counts": {str(k): v for k, v in Counter(labels[i] for i in test_sample).items()},
            "chromosome_counts": dict(sorted(Counter(chrom_of[i] for i in test_sample).items())),
        },
        "noleak": {**info_nl, "train_chromosome_counts": chrom_counts(train_nl)},
        "leak": {**info_leak, "train_chromosome_counts": chrom_counts(train_leak)},
    }
    OUT_STATS.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

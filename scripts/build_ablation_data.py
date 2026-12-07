# -*- coding: utf-8 -*-
"""构建 A（二核苷酸重排负样本）与 B（固定训练集规模）两组消融实验的数据与划分。

A：正样本保持原序列；负样本由对应正样本做 Altschul-Erickson 二核苷酸重排得到，
   因此每条负样本与它的正样本具有完全相同的碱基组成与二核苷酸频率（GC 差值为 0），
   模型只能依靠三核苷酸及以上的序列组织信息区分两类。
B：测试集与按染色体划分完全一致；训练集从“非测试集序列”中随机抽取 23 923 条
   （与按染色体划分的训练集规模相同），其余 16 326 条作验证集。由于按染色体划分
   已把 chr15—chr22/X/Y 全部划为测试集，非测试序列只剩 chr1—chr14，因此训练集
   不含任何测试染色体位点；该对照只保留“非测试染色体内部的 train/val 重排”，
   不能用于估计训练—测试泄漏，论文 5.8.2 节据此如实表述。

输出：
    data/processed/dataset_dinuc.tsv
    data/splits/split_dinuc.tsv
    data/splits/split_fixed.tsv
    results/metrics/ablation_data_stats.json
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DATASET = REPO / "data" / "processed" / "dataset.tsv"
SPLIT_CHR = REPO / "data" / "splits" / "split_by_chromosome.tsv"
OUT_DATASET = REPO / "data" / "processed" / "dataset_dinuc.tsv"
OUT_SPLIT_DINUC = REPO / "data" / "splits" / "split_dinuc.tsv"
OUT_SPLIT_FIXED = REPO / "data" / "splits" / "split_fixed.tsv"
OUT_STATS = REPO / "results" / "metrics" / "ablation_data_stats.json"

TRAIN_CHR = {f"chr{i}" for i in range(1, 8)}
VAL_CHR = {f"chr{i}" for i in range(8, 15)}
SEED = 42


def dinuc_shuffle(seq: str, rng: random.Random) -> str:
    """Altschul-Erickson 二核苷酸重排：保持碱基与二核苷酸计数不变。"""
    adj: dict[tuple[str, str], list[str]] = defaultdict(list)
    for i in range(len(seq) - 2):
        adj[(seq[i], seq[i + 1])].append(seq[i + 2])
    for key in adj:
        rng.shuffle(adj[key])

    stack = [(seq[0], seq[1])]
    path: list[tuple[str, str]] = []
    while stack:
        v = stack[-1]
        nxt = adj.get(v)
        if nxt:
            c = nxt.pop()
            stack.append((v[1], c))
        else:
            path.append(stack.pop())
    path.reverse()

    out = [path[0][0], path[0][1]]
    for _, second in path[1:]:
        out.append(second)
    return "".join(out)


def split_of(chrom: str) -> str:
    if chrom in TRAIN_CHR:
        return "train"
    if chrom in VAL_CHR:
        return "val"
    return "test"


def main() -> None:
    df = pd.read_csv(DATASET, sep="\t", dtype={"sequence": str})
    split_df = pd.read_csv(SPLIT_CHR, sep="\t")
    chr_map = dict(zip(split_df["id"], split_df["split"]))

    # ---------------- A：二核苷酸重排负样本 ----------------
    rng = random.Random(SEED)
    pos = df[df["label"] == 1].reset_index(drop=True)
    rows = []
    bad = 0
    for _, r in pos.iterrows():
        seq = r["sequence"].upper()
        shuf = dinuc_shuffle(seq, rng)
        if len(shuf) != len(seq) or Counter(seq[i:i + 2] for i in range(len(seq) - 1)) != \
                Counter(shuf[i:i + 2] for i in range(len(shuf) - 1)):
            bad += 1
            continue
        rows.append(dict(id=r["id"], chrom=r["chrom"], tss=r["tss"], strand=r["strand"],
                         label=1, gc=r["gc"], sequence=seq))
        rows.append(dict(id="shuf:" + r["id"], chrom=r["chrom"], tss=r["tss"], strand=r["strand"],
                         label=0, gc=r["gc"], sequence=shuf))
    ds_a = pd.DataFrame(rows)
    ds_a.to_csv(OUT_DATASET, sep="\t", index=False)

    sp_a = pd.DataFrame({"id": ds_a["id"], "split": ds_a["chrom"].map(split_of)})
    sp_a.to_csv(OUT_SPLIT_DINUC, sep="\t", index=False)

    # ---------------- B：固定训练集规模的随机划分 ----------------
    test_ids = {i for i, s in chr_map.items() if s == "test"}
    pool = [i for i in df["id"] if i not in test_ids]
    rnd = np.random.default_rng(SEED)
    perm = rnd.permutation(len(pool))
    n_train = int((split_df["split"] == "train").sum())
    train_ids = {pool[k] for k in perm[:n_train]}
    val_ids = {pool[k] for k in perm[n_train:]}
    order = {"train": 0, "val": 1, "test": 2}
    rows_b = []
    for i in df["id"]:
        s = "test" if i in test_ids else ("train" if i in train_ids else "val")
        rows_b.append((i, s))
    sp_b = pd.DataFrame(rows_b, columns=["id", "split"])
    sp_b["ord"] = sp_b["split"].map(order)
    sp_b = sp_b.sort_values(["ord", "id"]).drop(columns="ord")
    sp_b.to_csv(OUT_SPLIT_FIXED, sep="\t", index=False)

    # ---------------- 统计 ----------------
    def gc_stats(frame: pd.DataFrame, label: int) -> dict:
        g = frame[frame["label"] == label]["gc"]
        return {"n": int(len(g)), "mean": round(float(g.mean()), 4),
                "median": round(float(g.median()), 4), "p90": round(float(g.quantile(0.9)), 4)}

    stats = {
        "A_dinuc": {
            "n_total": int(len(ds_a)),
            "pos": gc_stats(ds_a, 1), "neg": gc_stats(ds_a, 0),
            "shuffle_errors": bad,
            "split_counts": {k: int(v) for k, v in sp_a["split"].value_counts().items()},
        },
        "B_fixed": {
            "n_total": int(len(sp_b)),
            "split_counts": {k: int(v) for k, v in sp_b["split"].value_counts().items()},
        },
        "chromosome": {
            "split_counts": {k: int(v) for k, v in split_df["split"].value_counts().items()},
        },
    }
    OUT_STATS.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

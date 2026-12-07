# -*- coding: utf-8 -*-
"""DNA-ElementFinder 数据集构建模块。

流水线：读取 EPDnew SGA 注释 -> 按染色体批量提取正样本窗口 ->
构建按 GC 排序贪心匹配的负样本（高 GC 尾部随机回填）-> 数据清洗 -> 按染色体分组与随机两种方式划分 ->
输出数据集文件、划分清单与统计报告。

窗口约定（已经 scripts/validate_window_extraction.py 验证）：
- SGA 第 3 列为 TSS 的 1-based 坐标，第 4 列为链方向；
- 正链窗口为 1-based 闭区间 [tss - up, tss + down - 1]；
- 负链窗口为 [tss - down + 1, tss + up]，取反向互补；
- 转录方向坐标上 TSS 恰位于窗口第 up + 1 个碱基（0-based 下标 up）。
"""

from __future__ import annotations

import bisect
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
GENOME_DIR = REPO / "data" / "raw" / "genome" / "chroms"
SGA_PATH = REPO / "data" / "raw" / "Hs_EPDnew_006_hg38.sga"
PROCESSED_DIR = REPO / "data" / "processed"
SPLITS_DIR = REPO / "data" / "splits"
FIGURES_DIR = REPO / "results" / "figures"
METRICS_DIR = REPO / "results" / "metrics"

COMP = str.maketrans("ACGTN", "TGCAN")

# NCBI 登录号 -> UCSC 染色体名（GRCh38 主染色体；23 号为 chrX，24 号为 chrY）
_ACCESSION_VERSIONS = [
    (1, 11), (2, 12), (3, 12), (4, 12), (5, 10), (6, 12), (7, 14),
    (8, 11), (9, 12), (10, 11), (11, 10), (12, 12), (13, 11),
    (14, 9), (15, 10), (16, 10), (17, 11), (18, 10), (19, 10),
    (20, 11), (21, 9), (22, 11), (23, 11), (24, 10),
]
_CHROM_NAMES = [f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY"]
ACCESSION_TO_CHROM = {
    f"NC_{i:06d}.{v}": name
    for (i, v), name in zip(_ACCESSION_VERSIONS, _CHROM_NAMES)
}

INR_RE = re.compile(r"[CT][CT]A.A[CT][CT]")


# ---------------------------------------------------------------- 基础工具

def read_fasta(path: Path) -> str:
    parts = []
    with path.open("r", encoding="ascii") as fh:
        for line in fh:
            if not line.startswith(">"):
                parts.append(line.strip())
    return "".join(parts).upper()


def revcomp(seq: str) -> str:
    return seq.translate(COMP)[::-1]


def genomic_interval(tss: int, strand: str, up: int, down: int) -> tuple[int, int]:
    """窗口的 1-based 闭区间。"""
    if strand == "+":
        return tss - up, tss + down - 1
    return tss - down + 1, tss + up


def extract_window(chrom_seq: str, tss: int, strand: str, up: int, down: int) -> str | None:
    s, e = genomic_interval(tss, strand, up, down)
    if s < 1 or e > len(chrom_seq):
        return None
    w = chrom_seq[s - 1 : e]
    return w if strand == "+" else revcomp(w)


def gc_content(seq: str) -> float:
    seq = seq.replace("N", "")
    if not seq:
        return 0.0
    gc = seq.count("G") + seq.count("C")
    return gc / len(seq)


def n_ratio(seq: str) -> float:
    return seq.count("N") / len(seq)


def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """合并重叠区间并排序。"""
    if not intervals:
        return []
    intervals = sorted(intervals)
    merged = [intervals[0]]
    for s, e in intervals[1:]:
        if s <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def masked(chrom_len: int, merged: list[tuple[int, int]], start: int, end: int) -> bool:
    """判断 [start, end] 是否与合并后的屏蔽区间重叠。"""
    if not merged:
        return False
    starts = [m[0] for m in merged]
    idx = bisect.bisect_right(starts, end)
    if idx == 0:
        return False
    s, e = merged[idx - 1]
    return s <= end and e >= start


# ---------------------------------------------------------------- 注释解析

def load_tss_entries(config: dict) -> dict[str, list[tuple[int, str, str]]]:
    """解析 SGA，返回 {chrom: [(tss, strand, name), ...]}。"""
    entries: dict[str, list[tuple[int, str, str]]] = {}
    with SGA_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 6:
                continue
            accession, feature, pos, strand, _score, name = fields[:6]
            if feature != "TSS":
                continue
            chrom = ACCESSION_TO_CHROM.get(accession)
            if chrom is None:
                continue
            entries.setdefault(chrom, []).append((int(pos), strand, name))
    return entries


# ---------------------------------------------------------------- 构建流程

def build_dataset(config_path: Path | None = None) -> None:
    t0 = time.time()
    cfg = yaml.safe_load((config_path or REPO / "config.yaml").read_text(encoding="utf-8"))
    d = cfg["data"]
    up, down = d["window_upstream"], d["window_downstream"]
    win_len = d["sequence_length"]
    assert up + down == win_len, "config.yaml 中窗口上下游之和须等于 sequence_length"
    rng = random.Random(d["random_seed"])

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []

    def log(msg: str) -> None:
        print(msg)
        log_lines.append(msg)

    tss_entries = load_tss_entries(cfg)
    total_pos_raw = sum(len(v) for v in tss_entries.values())
    log(f"[1] 读取注释完成：{total_pos_raw} 条 TSS，覆盖 {len(tss_entries)} 条染色体")

    # 每染色体流程：提取正样本 -> 建屏蔽区 -> 采负样本候选
    records: list[dict] = []
    for chrom, entries in sorted(tss_entries.items(), key=lambda kv: int(kv[0][3:]) if kv[0][3:].isdigit() else 99):
        fasta = GENOME_DIR / f"{chrom}.fa"
        if not fasta.exists():
            log(f"    跳过 {chrom}（缺少序列文件）")
            continue
        chrom_seq = read_fasta(fasta)
        seq_len = len(chrom_seq)

        # --- 正样本提取 ---
        pos_raw = len(entries)
        n_drop_bounds = n_drop_n = 0
        positives: list[tuple[int, str, str, str]] = []  # (tss, strand, name, seq)
        promoter_spans: list[tuple[int, int]] = []
        for tss, strand, name in entries:
            s, e = genomic_interval(tss, strand, up, down)
            promoter_spans.append((s, e))
            w = extract_window(chrom_seq, tss, strand, up, down)
            if w is None:
                n_drop_bounds += 1
                continue
            if n_ratio(w) > d["max_n_ratio"]:
                n_drop_n += 1
                continue
            positives.append((tss, strand, name, w))

        # --- 屏蔽区（比窗口更宽松：TSS 上下各 up bp）---
        mask = merge_intervals(
            [(max(1, t - up), min(seq_len, t + up)) for t, _, _, _ in positives]
        )

        # --- 负样本候选采样（按该染色体正样本数等额 24 倍候选）---
        n_needed = len(positives)
        candidates: list[tuple[int, str, str]] = []
        attempts = 0
        while len(candidates) < n_needed * 24 and attempts < n_needed * 240:
            attempts += 1
            tss = rng.randint(up + 1, seq_len - up)
            strand = rng.choice("+-")
            s, e = genomic_interval(tss, strand, up, down)
            if masked(seq_len, mask, s, e):
                continue
            w = extract_window(chrom_seq, tss, strand, up, down)
            if w is None or n_ratio(w) > d["max_n_ratio"]:
                continue
            candidates.append((tss, strand, w))

        # --- GC 匹配：正样本与候选均按 GC 升序，依次取第一个不低于目标值的候选 ---
        # 注意：这是“按 GC 排序的贪心匹配”，不是分位数分箱配对。候选耗尽时 break，
        # 剩余高 GC 正样本从未使用候选中随机回填；当前数据集约 23.75% 的正样本走回填。
        pos_gc = [gc_content(w) for *_, w in positives]
        cand_gc = [gc_content(w) for _, _, w in candidates]
        order_c = sorted(range(len(candidates)), key=lambda i: cand_gc[i])
        order_p = sorted(range(n_needed), key=lambda i: pos_gc[i])
        chosen_idx: list[int] = []
        ci = 0
        for pi in order_p:
            target = pos_gc[pi]
            while ci < len(order_c) and cand_gc[order_c[ci]] < target:
                ci += 1
            if ci >= len(order_c):
                break
            chosen_idx.append(order_c[ci])
            ci += 1
        # 候选不足时从未用候选中随机补齐，保证数量 1:1
        if len(chosen_idx) < n_needed:
            rest = [i for i in order_c if i not in set(chosen_idx)]
            rng.shuffle(rest)
            chosen_idx.extend(rest[: n_needed - len(chosen_idx)])
        negatives = [candidates[i] for i in chosen_idx[:n_needed]]

        for tss, strand, pname, w in positives:
            records.append(
                dict(chrom=chrom, tss=tss, strand=strand, name=pname,
                     label=1, gc=round(gc_content(w), 4), sequence=w)
            )
        for tss, strand, w in negatives:
            records.append(
                dict(chrom=chrom, tss=tss, strand=strand, name=f"{chrom}_{tss}{strand}_neg",
                     label=0, gc=round(gc_content(w), 4), sequence=w)
            )
        log(
            f"    {chrom}: 正样本 {len(positives)}（越界丢弃 {n_drop_bounds}，N 超限丢弃 {n_drop_n}，原始 {pos_raw}）"
            f"，负样本 {len(negatives)}（候选 {len(candidates)}）"
        )
        del chrom_seq

    # --- 全局清洗：精确去重（含跨标签）---
    log(f"[2] 清洗前样本总数：{len(records)}")
    seen: set[str] = {}
    dedup_drop = 0
    cleaned: list[dict] = []
    for r in records:
        if r["sequence"] in seen:
            dedup_drop += 1
            continue
        seen[r["sequence"]] = r["label"]
        cleaned.append(r)
    log(f"    精确重复序列去除：{dedup_drop} 条")
    log(f"    清洗后样本总数：{len(cleaned)}")

    # --- 两种划分 ---
    sp = cfg["split"]
    def chrom_split(chrom: str) -> str:
        if chrom in sp["train_chromosomes"]:
            return "train"
        if chrom in sp["val_chromosomes"]:
            return "val"
        return "test"

    rng2 = random.Random(d["random_seed"] + 1)
    ids = [f"{r['chrom']}:{r['tss']}{r['strand']}" for r in cleaned]
    shuffled = ids[:]
    rng2.shuffle(shuffled)
    n = len(shuffled)
    n_train, n_val = int(n * 0.8), int(n * 0.1)
    random_split = {}
    for i, sid in enumerate(shuffled):
        random_split[sid] = "train" if i < n_train else ("val" if i < n_train + n_val else "test")

    # --- 写文件 ---
    tsv_path = PROCESSED_DIR / "dataset.tsv"
    with tsv_path.open("w", encoding="utf-8") as fh:
        fh.write("id\tchrom\ttss\tstrand\tlabel\tgc\tsequence\n")
        for r, sid in zip(cleaned, [f"{r['chrom']}:{r['tss']}{r['strand']}" for r in cleaned]):
            fh.write(f"{sid}\t{r['chrom']}\t{r['tss']}\t{r['strand']}\t{r['label']}\t{r['gc']}\t{r['sequence']}\n")

    for method, mapping in [("by_chromosome", {f"{r['chrom']}:{r['tss']}{r['strand']}": chrom_split(r["chrom"]) for r in cleaned}),
                            ("random", random_split)]:
        with (SPLITS_DIR / f"split_{method}.tsv").open("w", encoding="utf-8") as fh:
            fh.write("id\tsplit\n")
            for sid in ids:
                fh.write(f"{sid}\t{mapping[sid]}\n")

    # --- FASTA（按染色体划分的 train/val/test，正负合并标注）---
    for split_name in ["train", "val", "test"]:
        with (PROCESSED_DIR / f"{split_name}.fasta").open("w", encoding="ascii") as fh:
            for r, sid in zip(cleaned, ids):
                if chrom_split(r["chrom"]) == split_name:
                    fh.write(f">{sid}|label={r['label']}\n{r['sequence']}\n")

    # --- 统计报告 ---
    stats = summarize(cleaned, mapping={f"{r['chrom']}:{r['tss']}{r['strand']}": chrom_split(r["chrom"]) for r in cleaned})
    (METRICS_DIR / "dataset_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_gc_distribution(cleaned, FIGURES_DIR / "gc_distribution.png")

    for line in json.dumps(stats, ensure_ascii=False, indent=2).splitlines():
        log("    " + line)
    log(f"[3] 全部完成，耗时 {time.time() - t0:.1f} s")
    log(f"    输出：{tsv_path}")
    (PROCESSED_DIR / "build_log.txt").write_text("\n".join(log_lines), encoding="utf-8")


def summarize(records: list[dict], mapping: dict[str, str]) -> dict:
    from collections import Counter

    def dist(values):
        c = Counter(values)
        return dict(sorted(c.items()))

    pos_gcs = [r["gc"] for r in records if r["label"] == 1]
    neg_gcs = [r["gc"] for r in records if r["label"] == 0]
    return {
        "total": len(records),
        "label_counts": dist(r["label"] for r in records),
        "split_counts_by_chromosome": dist(mapping[f"{r['chrom']}:{r['tss']}{r['strand']}"] for r in records),
        "chromosome_counts": dist(r["chrom"] for r in records),
        "gc_mean_positive": round(float(np.mean(pos_gcs)), 4),
        "gc_mean_negative": round(float(np.mean(neg_gcs)), 4),
        "gc_median_positive": round(float(np.median(pos_gcs)), 4),
        "gc_median_negative": round(float(np.median(neg_gcs)), 4),
        "gc_p90_positive": round(float(np.percentile(pos_gcs, 90)), 4),
        "gc_p90_negative": round(float(np.percentile(neg_gcs, 90)), 4),
    }


def plot_gc_distribution(records: list[dict], out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pos = [r["gc"] for r in records if r["label"] == 1]
    neg = [r["gc"] for r in records if r["label"] == 0]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(pos, bins=40, alpha=0.6, label=f"promoter (n={len(pos)})", density=True)
    ax.hist(neg, bins=40, alpha=0.6, label=f"negative (n={len(neg)})", density=True)
    ax.set_xlabel("GC content")
    ax.set_ylabel("density")
    ax.set_title("GC content distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    build_dataset()

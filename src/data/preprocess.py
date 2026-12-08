# -*- coding: utf-8 -*-
"""DNA-ElementFinder 数据集构建模块。

流水线：读取 EPDnew SGA 注释 -> 按染色体批量提取正样本窗口 ->
构建按 GC 分箱配对（箱宽 gc_bin_width、容差 gc_tolerance_bins 箱、未匹配率记录）的负样本
-> 数据清洗 -> 按染色体分组与随机两种方式划分 -> 输出数据集文件、划分清单与统计报告。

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


def masked(merged: list[tuple[int, int]], start: int, end: int,
           starts: list[int] | None = None) -> bool:
    """判断 [start, end] 是否与合并后的屏蔽区间重叠。

    ``starts`` 是 ``[m[0] for m in merged]``，可由调用方在循环外预计算一次，
    避免每个候选窗口都重建列表（候选池放大到上百倍时这是主要开销）。
    """
    if not merged:
        return False
    if starts is None:
        starts = [m[0] for m in merged]
    idx = bisect.bisect_right(starts, end)
    if idx == 0:
        return False
    return merged[idx - 1][1] >= start


def assign_negatives_by_gc(pos_gc: list[float],
                           cand_gc: list[float],
                           bin_width: float = 0.02,
                           tolerance_bins: int = 2,
                           rng: random.Random | None = None) -> tuple[list[int], dict]:
    """按 GC 分箱为每个正样本配一个负样本候选（返回候选下标，-1 表示无候选）。

    规则（论文 3.3 节）：
    1. 精确分箱：正负样本按 GC 落入宽度 ``bin_width`` 的箱，箱内随机一一配对；
    2. 容差：同箱候选不足时，向两侧逐箱扩展（最多 ``tolerance_bins`` 箱），
       优先取距离最近的箱，箱内随机取；
    3. 兜底：仍无候选的正样本从全部未用候选中随机回填，并计入未匹配率。

    每个候选至多被使用一次；未匹配率 = 随机回填数 / 正样本数。返回的 ``info``
    记录各级匹配数量、容差分布、未匹配率与分箱参数，供 dataset_stats.json 与构建日志使用。
    """
    rng = rng or random.Random(0)
    n_pos, n_cand = len(pos_gc), len(cand_gc)
    nbins = max(1, int(round(1.0 / bin_width)))

    def bin_of(gc: float) -> int:
        return min(nbins - 1, max(0, int(gc / bin_width)))

    pos_by_bin: dict[int, list[int]] = {}
    for i, g in enumerate(pos_gc):
        pos_by_bin.setdefault(bin_of(g), []).append(i)
    avail: dict[int, list[int]] = {}
    for j, g in enumerate(cand_gc):
        avail.setdefault(bin_of(g), []).append(j)

    assign = [-1] * n_pos
    pending: list[int] = []
    matched_same_bin = 0
    for b, ps in pos_by_bin.items():
        rng.shuffle(ps)                       # 箱内正样本顺序随机
        pool = avail.get(b, [])
        rng.shuffle(pool)                     # 箱内候选顺序随机
        k = min(len(ps), len(pool))
        for p in ps[:k]:
            assign[p] = pool.pop()
        matched_same_bin += k
        avail[b] = pool
        pending.extend(ps[k:])

    tolerance_hist: dict[int, int] = {}
    rng.shuffle(pending)
    for t in range(1, tolerance_bins + 1):
        still: list[int] = []
        for p in pending:
            b = bin_of(pos_gc[p])
            chosen = None
            for bb in (b - t, b + t):         # 距离 t 的两侧，先左后右
                if 0 <= bb < nbins and avail.get(bb):
                    chosen = rng.choice(avail[bb])
                    avail[bb].remove(chosen)
                    break
            if chosen is None:
                still.append(p)
            else:
                assign[p] = chosen
                tolerance_hist[t] = tolerance_hist.get(t, 0) + 1
        pending = still
        if not pending:
            break

    filled_random = 0
    if pending:
        rest = [j for pool in avail.values() for j in pool]
        rng.shuffle(rest)
        for p, j in zip(pending, rest):
            assign[p] = j
            filled_random += 1

    assigned = sum(1 for a in assign if a >= 0)
    info = {
        "n_positive": n_pos,
        "n_candidates": n_cand,
        "matched_same_bin": matched_same_bin,
        "matched_with_tolerance": sum(tolerance_hist.values()),
        "tolerance_hist": {str(k): v for k, v in sorted(tolerance_hist.items())},
        "filled_random": filled_random,
        "unassigned": n_pos - assigned,
        "unmatched_rate": round(filled_random / n_pos, 4) if n_pos else 0.0,
        "bin_width": bin_width,
        "tolerance_bins": tolerance_bins,
        "n_bins": nbins,
    }
    return assign, info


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
    gc_bin_width = float(d["gc_bin_width"])
    gc_tolerance_bins = int(d["gc_tolerance_bins"])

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
    gc_match_by_chrom: dict[str, dict] = {}
    all_pair_diff: list[float] = []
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

        # --- 屏蔽区（比窗口更宽松：TSS 上下各 up bp）；starts 预计算一次 ---
        mask = merge_intervals(
            [(max(1, t - up), min(seq_len, t + up)) for t, _, _, _ in positives]
        )
        mask_starts = [m[0] for m in mask]

        # --- 负样本候选采样（按该染色体正样本数等额 multiplier 倍候选）---
        n_needed = len(positives)
        multiplier = int(d.get("negative_candidate_multiplier", 24))
        candidates: list[tuple[int, str, str]] = []
        attempts = 0
        while len(candidates) < n_needed * multiplier and attempts < n_needed * multiplier * 10:
            attempts += 1
            tss = rng.randint(up + 1, seq_len - up)
            strand = rng.choice("+-")
            s, e = genomic_interval(tss, strand, up, down)
            if masked(mask, s, e, mask_starts):
                continue
            w = extract_window(chrom_seq, tss, strand, up, down)
            if w is None or n_ratio(w) > d["max_n_ratio"]:
                continue
            candidates.append((tss, strand, w))

        # --- GC 分箱配对：同箱随机配对；同箱不足时向两侧扩展容差箱；仍无候选者随机回填 ---
        # 与旧版“按 GC 升序贪心”不同，这里每条正样本都有明确的配对规则与容差记录，
        # 未匹配率写入 dataset_stats.json 与 build_log.txt。
        pos_gc = [gc_content(w) for *_, w in positives]
        cand_gc = [gc_content(w) for _, _, w in candidates]
        assign, match_info = assign_negatives_by_gc(
            pos_gc, cand_gc,
            bin_width=gc_bin_width, tolerance_bins=gc_tolerance_bins, rng=rng)
        if any(a < 0 for a in assign):
            keep = [i for i, a in enumerate(assign) if a >= 0]
            dropped = len(assign) - len(keep)
            log(f"    {chrom}: 候选耗尽，丢弃 {dropped} 条无配对的正样本")
            positives = [positives[i] for i in keep]
            pos_gc = [pos_gc[i] for i in keep]
            assign = [assign[i] for i in keep]
        negatives = [candidates[a] for a in assign]
        pair_diff = [abs(pos_gc[i] - cand_gc[a]) for i, a in enumerate(assign)]
        all_pair_diff.extend(pair_diff)
        match_info["pair_abs_gc_diff_mean"] = (round(float(np.mean(pair_diff)), 4)
                                               if pair_diff else None)
        match_info["pair_abs_gc_diff_p90"] = (round(float(np.percentile(pair_diff, 90)), 4)
                                              if pair_diff else None)
        match_info["pairs_diff_gt_bin_width"] = int(sum(x > gc_bin_width for x in pair_diff))
        gc_match_by_chrom[chrom] = match_info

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
            f"；GC 匹配：同箱 {match_info['matched_same_bin']}"
            f"、容差 {match_info['matched_with_tolerance']}"
            f"、随机回填 {match_info['filled_random']}"
            f"（未匹配率 {match_info['unmatched_rate'] * 100:.2f}%，|ΔGC| 均值 "
            f"{match_info['pair_abs_gc_diff_mean']:.4f}）"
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
    stats["gc_matching"] = aggregate_gc_match(
        gc_match_by_chrom, all_pair_diff,
        bin_width=gc_bin_width, tolerance_bins=gc_tolerance_bins,
        random_seed=d["random_seed"])
    (METRICS_DIR / "dataset_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_gc_distribution(cleaned, FIGURES_DIR / "gc_distribution.png")

    for line in json.dumps(stats, ensure_ascii=False, indent=2).splitlines():
        log("    " + line)
    gm = stats["gc_matching"]["overall"]
    log(f"[2.5] GC 匹配总览：同箱 {gm['matched_same_bin']} / 容差 {gm['matched_with_tolerance']}"
        f" / 随机回填 {gm['filled_random']}（未匹配率 {gm['unmatched_rate'] * 100:.2f}%）；"
        f"配对 |ΔGC| 均值 {gm['pair_abs_gc_diff_mean']:.4f}、P90 {gm['pair_abs_gc_diff_p90']:.4f}、"
        f">箱宽 {gm['pairs_diff_gt_bin_width']} 对（匹配在去重前统计）")
    log(f"[3] 全部完成，耗时 {time.time() - t0:.1f} s")
    log(f"    输出：{tsv_path}")
    (PROCESSED_DIR / "build_log.txt").write_text("\n".join(log_lines), encoding="utf-8")


def aggregate_gc_match(per_chrom: dict[str, dict], pair_diff: list[float],
                       bin_width: float, tolerance_bins: int,
                       random_seed: int) -> dict:
    """汇总各染色体的 GC 匹配统计，得到未匹配率、容差分布与配对 GC 差异。"""
    keys = ["n_positive", "n_candidates", "matched_same_bin",
            "matched_with_tolerance", "filled_random", "unassigned"]
    overall = {k: sum(v.get(k, 0) for v in per_chrom.values()) for k in keys}
    n_pos = overall["n_positive"]
    overall["unmatched_rate"] = round(overall["filled_random"] / n_pos, 4) if n_pos else 0.0
    overall["pair_abs_gc_diff_mean"] = (round(float(np.mean(pair_diff)), 4)
                                        if pair_diff else None)
    overall["pair_abs_gc_diff_p90"] = (round(float(np.percentile(pair_diff, 90)), 4)
                                       if pair_diff else None)
    overall["pairs_diff_gt_bin_width"] = int(sum(x > bin_width for x in pair_diff))
    hist: dict[str, int] = {}
    for v in per_chrom.values():
        for t, c in v.get("tolerance_hist", {}).items():
            hist[t] = hist.get(t, 0) + c
    overall["tolerance_hist"] = dict(sorted(hist.items(), key=lambda kv: int(kv[0])))
    return {
        "params": {"bin_width": bin_width, "tolerance_bins": tolerance_bins,
                   "random_seed": random_seed},
        "note": "匹配统计在精确去重之前计算；去重后少数样本被移除",
        "overall": overall,
        "per_chromosome": per_chrom,
    }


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

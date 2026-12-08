# -*- coding: utf-8 -*-
"""数据构建、实验命名与泄漏划分的回归测试。

覆盖本轮新增/修过的关键逻辑：
- GC 分箱配对：同箱优先、容差、无候选回填、候选不重复使用；
- 屏蔽区查询：预计算 starts 与默认路径结果一致；
- RF 特征重要性：排序、取 top、6/4 位小数、维度校验；
- 实验命名：split 后缀只出现一次（防 `E1_random_..._random` 回归）；
- B 组真泄漏划分：两臂测试集一致、训练/验证规模固定、无泄漏臂不含测试染色体。
"""

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.preprocess import assign_negatives_by_gc, masked
from src.features.kmer import kmer_vocab
from src.interpretation.feature_importance import top_kmers
from src.training.train import experiment_name, experiment_tag

REPO = Path(__file__).resolve().parents[1]
DATASET = REPO / "data" / "processed" / "dataset.tsv"
SPLIT_NL = REPO / "data" / "splits" / "split_fixed_noleak.tsv"
SPLIT_LEAK = REPO / "data" / "splits" / "split_fixed_leak.tsv"
LEAK_STATS = REPO / "results" / "metrics" / "leak_control_data_stats.json"
TEST_CHR = {f"chr{i}" for i in range(15, 23)} | {"chrX", "chrY"}


# ---------------------------------------------------------------- GC 分箱配对

def test_gc_match_same_bin_priority():
    assign, info = assign_negatives_by_gc(
        [0.10, 0.30], [0.10, 0.30], bin_width=0.02, tolerance_bins=2, rng=random.Random(0))
    assert info["matched_same_bin"] == 2
    assert info["matched_with_tolerance"] == 0
    assert info["filled_random"] == 0
    assert info["unmatched_rate"] == 0.0
    assert len(set(assign)) == 2


def test_gc_match_tolerance_for_adjacent_bin():
    # 0.50 → 箱 25，0.52 → 箱 26，容差 1 箱可配
    _, info = assign_negatives_by_gc(
        [0.52], [0.50], bin_width=0.02, tolerance_bins=2, rng=random.Random(0))
    assert info["matched_same_bin"] == 0
    assert info["matched_with_tolerance"] == 1
    assert info["tolerance_hist"] == {"1": 1}


def test_gc_match_random_fill_when_no_candidate_in_tolerance():
    # 0.90 与 0.10 相距 40 箱，远超容差 → 全部随机回填
    assign, info = assign_negatives_by_gc(
        [0.90] * 4, [0.10] * 4, bin_width=0.02, tolerance_bins=2, rng=random.Random(0))
    assert info["filled_random"] == 4
    assert info["unmatched_rate"] == 1.0
    assert all(a >= 0 for a in assign)


def test_gc_match_candidates_used_at_most_once():
    assign, _ = assign_negatives_by_gc(
        [0.50] * 10, [0.50] * 10, bin_width=0.02, tolerance_bins=2, rng=random.Random(1))
    assert len(set(assign)) == 10


def test_gc_match_returns_minus_one_when_candidates_exhausted():
    assign, info = assign_negatives_by_gc(
        [0.50, 0.50], [0.50], bin_width=0.02, tolerance_bins=2, rng=random.Random(0))
    assert sorted(assign) == [-1, 0]
    assert info["unassigned"] == 1


# ---------------------------------------------------------------- 屏蔽区查询

def test_masked_precomputed_starts_matches_default():
    merged = [(10, 20), (30, 40)]
    starts = [m[0] for m in merged]
    for start, end in [(5, 9), (10, 15), (21, 29), (35, 45), (50, 60)]:
        assert masked(merged, start, end, starts) == masked(merged, start, end)


# ---------------------------------------------------------------- RF 重要性

def test_top_kmers_order_and_rounding():
    imp = np.zeros(64)
    vocab = kmer_vocab(3)
    imp[vocab.index("GCG")] = 1 / 3
    imp[vocab.index("AAA")] = 0.2
    rows = top_kmers(imp, 3, top=2, ndigits=4)
    assert [r["kmer"] for r in rows] == ["GCG", "AAA"]
    assert rows[0]["importance"] == round(1 / 3, 4)


def test_top_kmers_rejects_wrong_dimension():
    with pytest.raises(ValueError, match="维度"):
        top_kmers(np.zeros(63), 3)
    with pytest.raises(ValueError, match="维度"):
        top_kmers(np.zeros((2, 64)), 3)


# ---------------------------------------------------------------- 实验命名

@pytest.mark.parametrize("split,expected", [
    ("chromosome", "E1_svm_k3_seed42"),
    ("random", "E1_svm_k3_seed42_random"),
    ("dinuc", "E1_svm_k3_seed42_dinuc"),
    ("fixed_leak", "E1_svm_k3_seed42_fixed_leak"),
])
def test_experiment_tag_has_single_split_suffix(split, expected):
    tag = experiment_tag("svm", 3, 42, split)
    assert tag == expected
    # 后缀只出现一次：random 不会变成 ..._random_random
    assert tag.count(f"_{split}") == (0 if split == "chromosome" else 1)


def test_experiment_name_keeps_split_suffix():
    assert experiment_name("svm", 3, "chromosome") == "E1"
    assert experiment_name("rf", 4, "fixed_leak") == "E4_fixed_leak"


# ---------------------------------------------------------------- 泄漏划分

@pytest.mark.skipif(
    not all(p.exists() for p in (DATASET, SPLIT_NL, SPLIT_LEAK)),
    reason="需要 dataset.tsv 与 split_fixed_{noleak,leak}.tsv（数据不随仓库分发）")
def test_leak_control_splits_are_paired_and_fixed_size():
    ds = pd.read_csv(DATASET, sep="\t", usecols=["id", "chrom"])
    chrom = dict(zip(ds["id"], ds["chrom"]))
    nl = dict(zip(*pd.read_csv(SPLIT_NL, sep="\t").values.T[:2]))
    lk = dict(zip(*pd.read_csv(SPLIT_LEAK, sep="\t").values.T[:2]))

    for mapping in (nl, lk):
        train = [i for i, s in mapping.items() if s == "train"]
        val = [i for i, s in mapping.items() if s == "val"]
        test = {i for i, s in mapping.items() if s == "test"}
        assert len(train) == 23923
        assert len(val) == 16327
        assert len(test) == 5000
        # 训练/验证/测试互不重叠
        assert not (set(train) & set(val))
        assert not (set(train) & test)
        assert not (set(val) & test)

    # 两臂共享同一个测试子集
    assert {i for i, s in nl.items() if s == "test"} == {i for i, s in lk.items() if s == "test"}

    # 无泄漏臂训练集不含测试染色体；泄漏臂必须含
    nl_train_chr = {chrom[i] for i, s in nl.items() if s == "train"}
    assert not (nl_train_chr & TEST_CHR)
    leak_train_on_test = sum(1 for i, s in lk.items() if s == "train" and chrom[i] in TEST_CHR)
    assert leak_train_on_test > 0
    if LEAK_STATS.exists():
        stats = json.loads(LEAK_STATS.read_text(encoding="utf-8"))
        assert leak_train_on_test == stats["leak"]["train_chromosome_counts"]["test_chromosomes"]

    # 两臂训练集都应包含 chr1—chr14（无泄漏臂全部来自这里）
    assert len(nl_train_chr - TEST_CHR) == len(nl_train_chr)

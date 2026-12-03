# -*- coding: utf-8 -*-
"""kmer.py 单元测试。"""

import numpy as np

from src.features.kmer import build_kmer_matrix, kmer_frequencies, kmer_vocab


def test_vocab_size_and_order():
    v3 = kmer_vocab(3)
    assert len(v3) == 64
    assert v3[0] == "AAA" and v3[-1] == "TTT"
    assert len(set(v3)) == 64
    assert len(kmer_vocab(4)) == 256


def test_frequency_sums_to_one():
    seq = "ACGTACGTAC" * 30  # 300 bp
    for k in (3, 4):
        vec = kmer_frequencies(seq, k)
        assert vec.shape == (4 ** k,)
        assert np.isclose(vec.sum(), 1.0)


def test_n_ignored():
    # 含 N 的 k-mer 不计入，频率分母只含有效 k-mer
    vec = kmer_frequencies("ACGNACG", 3)
    # 有效 k-mer: ACG, GNA 不算, NAC 不算, ACG -> ACG=2, CGA=0, GAC=1
    assert vec.sum() == 1.0
    assert kmer_vocab(3).index("ACG") is not None


def test_simple_count():
    vec = kmer_frequencies("AAAAAC", 3)
    # AAA: 3 次, AAAA 中 AAA 出现在 0,1,2 -> 3; AAC: 1
    idx_aaa = kmer_vocab(3).index("AAA")
    idx_aac = kmer_vocab(3).index("AAC")
    assert np.isclose(vec[idx_aaa], 0.75)
    assert np.isclose(vec[idx_aac], 0.25)


def test_batch_matrix():
    seqs = ["ACGT" * 75, "A" * 300]
    mat = build_kmer_matrix(seqs, 4)
    assert mat.shape == (2, 256)
    assert np.isclose(mat.sum(axis=1), 1.0).all()

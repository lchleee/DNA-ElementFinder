# -*- coding: utf-8 -*-
"""main.py CLI 预测工具的单元/集成测试。

覆盖：FASTA 解析、非法输入、长度校验、模型缺失提示、真实模型端到端预测。
"""

import numpy as np
import pandas as pd
import pytest

from main import CliError, infer_k, load_model, read_fasta, run_predict

SEQ300 = "ACGT" * 75  # 300 bp


def _write_fasta(tmp_path, records: list[tuple[str, str]], name="queries.fasta") -> "Path":
    path = tmp_path / name
    lines = []
    for sid, seq in records:
        lines.append(f">{sid}")
        lines.append(seq)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# ---------- FASTA 解析与校验 ----------

def test_read_fasta_multi_record(tmp_path):
    path = _write_fasta(tmp_path, [("s1", SEQ300), ("s2 has description", SEQ300)])
    records = read_fasta(path)
    assert [r[0] for r in records] == ["s1", "s2"]
    assert all(len(seq) == 300 for _, seq in records)


def test_read_fasta_missing_file(tmp_path):
    with pytest.raises(CliError, match="输入文件不存在"):
        read_fasta(tmp_path / "nope.fasta")


def test_read_fasta_empty(tmp_path):
    path = tmp_path / "empty.fasta"
    path.write_text("\n \n", encoding="utf-8")
    with pytest.raises(CliError, match="没有找到任何序列"):
        read_fasta(path)


def test_read_fasta_seq_before_header(tmp_path):
    path = tmp_path / "bad.fasta"
    path.write_text("ACGTACGT\n> s1\n", encoding="utf-8")
    with pytest.raises(CliError, match="FASTA 格式错误"):
        read_fasta(path)


def test_read_fasta_illegal_char(tmp_path):
    path = _write_fasta(tmp_path, [("s1", SEQ300), ("bad", "ACGT" * 20 + "XYZ" + "A" * 217)])
    with pytest.raises(CliError, match="非法碱基字符.*XYZ"):
        read_fasta(path)


def test_read_fasta_wrong_length(tmp_path):
    path = _write_fasta(tmp_path, [("short", "ACGT" * 10)])
    with pytest.raises(CliError, match="长度为 40 bp.*模型要求 300"):
        read_fasta(path)


def test_read_fasta_empty_sequence(tmp_path):
    path = tmp_path / "bad.fasta"
    path.write_text(">s1\n>s2\n" + SEQ300 + "\n", encoding="utf-8")
    with pytest.raises(CliError, match="s1 为空"):
        read_fasta(path)


# ---------- 模型缺失提示 ----------

def test_load_model_missing(tmp_path):
    with pytest.raises(CliError, match=r"模型文件不存在[\s\S]*python -m src\.training\.train"):
        load_model("svm", 3, models_dir=tmp_path)


# ---------- 真实模型端到端（本地已训练的 seed42 模型）----------

@pytest.fixture(scope="module")
def fasta_ok(tmp_path_factory):
    # TATA 富含序列与 GC 富含序列各一条，验证流程而非具体标签
    tmp = tmp_path_factory.mktemp("fasta")
    seqs = [("tata_rich", ("TATAAA" * 4 + "A" * 6).ljust(300, "C")[:300]),
            ("gc_rich", "GCGCCG" * 50)]
    return _write_fasta(tmp, seqs)


def test_run_predict_svm(fasta_ok, tmp_path):
    out = tmp_path / "pred_svm.csv"
    df = run_predict(fasta_ok, "svm", 3, out)
    assert list(df.columns) == ["id", "length", "score", "prediction"]
    assert len(df) == 2
    assert set(df["prediction"]).issubset({0, 1})
    assert np.isfinite(df["score"]).all()
    assert out.exists()
    pd.read_csv(out)  # CSV 可正常回读


def test_run_predict_rf_consistent_ids(fasta_ok, tmp_path):
    df = run_predict(fasta_ok, "rf", 4, tmp_path / "pred_rf.csv")
    assert df["id"].tolist() == ["tata_rich", "gc_rich"]
    assert (df["score"].between(0, 1)).all()


def test_run_predict_cnn(fasta_ok, tmp_path):
    df = run_predict(fasta_ok, "cnn", None, tmp_path / "pred_cnn.csv")
    assert (df["score"].between(0, 1)).all()
    assert df["length"].eq(300).all()


def test_run_predict_rejects_missing_k(fasta_ok, tmp_path):
    with pytest.raises(CliError, match="需要通过 --k"):
        run_predict(fasta_ok, "svm", None, tmp_path / "x.csv")


def test_infer_k_roundtrip():
    _, model = load_model("svm", 3)
    assert infer_k(model) == 3

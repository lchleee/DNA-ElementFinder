# -*- coding: utf-8 -*-
"""12/4 关键路径验证：手工核对 TSS 300bp 窗口提取的位置与方向。

验证内容：
1. 从 chr1/chr17 参考序列中按 TSS 与链方向提取 300bp 窗口（上游 250 / 下游 50）。
2. 检查窗口长度与碱基字符。
3. 生物学抽查：TSS 附近 Inr 基序（YYANWYY）、-28 附近 TATA-box（TATAAA）。
4. 独立交叉核对：对部分位点调用 UCSC API 获取同一基因组区间序列，逐碱基比对。
"""

import json
import sys
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
GENOME_DIR = REPO / "data" / "raw" / "genome"

UPSTREAM = 250
DOWNSTREAM = 50
WINDOW_LEN = UPSTREAM + DOWNSTREAM

# 待验证 TSS：来自 Hs_EPDnew_006_hg38.sga 前几行 + chr17 样本，坐标为 1-based
TSS_LIST = [
    ("chr1", "NOC2L_1",   959256,  "-"),
    ("chr1", "KLHL17_1",  960633,  "+"),
    ("chr1", "PLEKHN1_1", 966482,  "+"),
    ("chr1", "PERM1_1",   976681,  "-"),
    ("chr1", "HES4_1",    1000097, "-"),
    ("chr17", "DOC2B_2",  181531,  "-"),
]

COMP = str.maketrans("ACGTN", "TGCAN")


def read_fasta(path: Path) -> str:
    """读取单序列 FASTA，返回大写序列字符串。"""
    parts = []
    with path.open("r", encoding="ascii") as fh:
        for line in fh:
            if not line.startswith(">"):
                parts.append(line.strip())
    return "".join(parts).upper()


def revcomp(seq: str) -> str:
    return seq.translate(COMP)[::-1]


def genomic_interval(tss: int, strand: str):
    """返回窗口的 1-based 闭区间 [start, end]（基因组正链坐标）。"""
    if strand == "+":
        return tss - UPSTREAM, tss + DOWNSTREAM - 1
    return tss - DOWNSTREAM + 1, tss + UPSTREAM


def extract_window(chrom_seq: str, tss: int, strand: str) -> str:
    start, end = genomic_interval(tss, strand)
    window = chrom_seq[start - 1 : end]
    return window if strand == "+" else revcomp(window)


def fetch_ucsc_sequence(chrom: str, start1: int, end1: int) -> str:
    """调用 UCSC API 获取 [start1, end1]（1-based 闭区间）的正链序列。"""
    url = (
        "https://api.genome.ucsc.edu/getData/sequence"
        f"?genome=hg38;chrom={chrom};start={start1 - 1};end={end1}"
    )
    with urllib.request.urlopen(url, timeout=60) as resp:
        data = json.loads(resp.read().decode())
    return data["dna"].upper()


def main() -> int:
    chromosomes = {}
    for chrom, name, tss, strand in TSS_LIST:
        if chrom not in chromosomes:
            fasta = GENOME_DIR / "chroms" / f"{chrom}.fa"
            print(f"[加载] {fasta.name} ...")
            chromosomes[chrom] = read_fasta(fasta)
        chrom_seq = chromosomes[chrom]

        start, end = genomic_interval(tss, strand)
        window = extract_window(chrom_seq, tss, strand)

        # 基础校验
        problems = []
        if len(window) != WINDOW_LEN:
            problems.append(f"长度 {len(window)} != {WINDOW_LEN}")
        bad_chars = set(window) - set("ACGTN")
        if bad_chars:
            problems.append(f"非法字符 {bad_chars}")

        # 生物学抽查（在转录方向坐标上：窗口内 TSS 位于第 250 位之后）
        inr_region = window[UPSTREAM : UPSTREAM + 7]          # TSS 起始的 7bp
        tata_region = window[UPSTREAM - 31 : UPSTREAM - 22]   # 约 -31..-23
        has_inr = bool(__import__("re").search(r"[CT][CT]A.A[CT][CT]", inr_region))
        has_tata = "TATAAA" in tata_region

        status = "PASS" if not problems else "FAIL"
        print(f"\n=== {name}  {chrom}:{tss}({strand})  基因组区间 {start}-{end}  [{status}] ===")
        if problems:
            print("  问题:", "; ".join(problems))
        print(f"  Inr 区({UPSTREAM}..{UPSTREAM + 6}): {inr_region}  命中: {has_inr}")
        print(f"  TATA 区(-31..-23): {tata_region}  命中: {has_tata}")
        print(f"  窗口前60bp: {window[:60]}")
        print(f"  窗口后60bp: {window[-60:]}")

        # 独立交叉核对：仅对前两个位点调用 UCSC API（避免请求过多）
        if name in ("NOC2L_1", "KLHL17_1"):
            try:
                remote = fetch_ucsc_sequence(chrom, start, end)
                if strand == "-":
                    remote = revcomp(remote)
                match = remote == window
                print(f"  UCSC API 交叉比对: {'一致 PASS' if match else '不一致 FAIL'}")
                if not match:
                    print(f"    API 返回前60bp: {remote[:60]}")
            except Exception as exc:  # 网络失败不影响本地验证结论
                print(f"  UCSC API 交叉比对: 跳过（{exc}）")

    print("\n[完成] 请人工复核以上序列与基序命中情况。")
    return 0


if __name__ == "__main__":
    sys.exit(main())

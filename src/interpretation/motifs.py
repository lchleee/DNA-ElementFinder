# -*- coding: utf-8 -*-
"""已知启动子基序（Motif）定义与富集统计工具。

基序取常用共识（论文第二章须给出处）：
- TATA-box: TATAAA（位置约 -28 中心）
- BRE: SSRCGCC，其中 S=G/C、R=A/G，即 [GC][GC][AG]CGCC
  （BREu，TATA 上游 -35 附近）
- Inr: YYANWYY，其中 Y=C/T、N=A/C/G/T、W=A/T，即
  [CT][CT]A[ACGT][AT][CT][CT]（覆盖 TSS，-2 为共识中心）
"""

from __future__ import annotations

import re

MOTIFS: dict[str, re.Pattern] = {
    "TATAAA": re.compile("TATAAA"),
    "BRE": re.compile("[GC][GC][AG]CGCC"),
    "Inr_YYANWYY": re.compile("[CT][CT]A[ACGT][AT][CT][CT]"),
}


def motif_matches(seq: str, motif: re.Pattern) -> list[tuple[int, int]]:
    """返回全部匹配的 (start, end) 闭区间（0-based）。"""
    return [m.span() for m in motif.finditer(seq)]


def overlaps_high_contrib(span: tuple[int, int], positions: set[int]) -> bool:
    """匹配区间是否与高贡献位置集合相交。"""
    s, e = span
    return any(p in positions for p in range(s, e))


def enrichment(high_rate: float, ctrl_rate: float) -> float | None:
    """富集倍数；对照为 0 时无法计算，返回 None（如实记录）。"""
    if ctrl_rate <= 0:
        return None
    return high_rate / ctrl_rate

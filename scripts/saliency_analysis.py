# -*- coding: utf-8 -*-
"""Saliency 与 Motif 回收分析（12/10 任务，实验 E5 的可解释性）。

流程：
1. 加载 E5 CNN（按染色体划分 seed 42）与测试集，计算全部测试样本的
   预测分数与梯度显著性（importance = |grad × input| 逐位置求和）；
2. 选 4 条典型样本（TATA+ 高分正、TATA- 高分正、假阳性负、中等分正）
   绘制重要性热图，标注 TSS 与基序位置；
3. 高分正样本（top500）聚合带符号贡献 -> logomaker Logo（TSS 附近 -60..+21），
   与 TATA/Inr 共识期望位置并排对比；
4. Motif 富集：每样本重要性 top50 位置 vs 随机 50 位置（seed 42），
   统计 TATAAA / BRE / Inr 命中率与富集倍数，另附全窗口正负对照；
   并对“高贡献命中率 vs 位置匹配对照命中率”做配对符号翻转置换检验（10,000 次），
   对“正/负样本窗口内是否含基序”做 Fisher 精确检验，均给出 95% 置信区间。

输出：
    results/figures/saliency_examples.png
    results/figures/logo_saliency.png
    results/figures/motif_enrichment.png
    results/metrics/saliency_motif_summary.json

用法：python scripts/saliency_analysis.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np
import torch

from src.features.onehot import build_onehot_batch
from src.interpretation.motifs import MOTIFS, enrichment, motif_matches, overlaps_high_contrib
from src.interpretation.saliency import predict_logits, saliency_importance, signed_contributions
from src.models.cnn import PromoterCNN
from src.training.train import SPLIT_FILES, load_data

METRICS_DIR = REPO / "results" / "metrics"
FIGURES_DIR = REPO / "results" / "figures"
TSS_IDX = 250          # TSS 在 300bp 窗口中的 0-based 下标
TOP_K = 50             # 每样本高贡献位置数
TOP_SAMPLES = 500      # Logo 聚合样本数
RNG_SEED = 42


def pick_examples(y, probs, seqs, imp):
    """选 4 条典型样本：返回 [(标题, idx, 标注 motif 名或 None)]。"""
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    tata_span = (200, 250)  # rel -50..0

    def has_tata(i):
        s, e = tata_span
        return any(s0 <= e and e0 >= s for s0, e0 in motif_matches(seqs[i], MOTIFS["TATAAA"]))

    order_pos = pos_idx[np.argsort(-probs[pos_idx])]
    a = next(i for i in order_pos if has_tata(i))
    b = next(i for i in order_pos if not any(motif_matches(seqs[i], MOTIFS["TATAAA"])))
    c = int(neg_idx[np.argmax(probs[neg_idx])])
    med = np.median(probs[pos_idx])
    d = int(pos_idx[np.argsort(np.abs(probs[pos_idx] - med))[0]])
    return [
        (f"Positive, high score, TATA+ (p={probs[a]:.3f})", a, "TATAAA"),
        (f"Positive, high score, TATA- (p={probs[b]:.3f})", b, None),
        (f"Negative, highest score = false positive (p={probs[c]:.3f})", c, None),
        (f"Positive, median score (p={probs[d]:.3f})", d, None),
    ]


def plot_examples(titles, examples, imp, seqs, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(examples), 1, figsize=(10, 2.2 * len(examples)), dpi=150)
    xs = np.arange(-TSS_IDX, 300 - TSS_IDX)  # 相对 TSS 位置
    for ax, (title, idx, motif) in zip(axes, examples):
        ax.fill_between(xs, 0, imp[idx], color="tab:blue", lw=0)
        ax.axvline(0, color="red", ls="--", lw=1, label="TSS")
        if motif:
            for s0, e0 in motif_matches(seqs[idx], MOTIFS[motif]):
                ax.axvspan(s0 - TSS_IDX, e0 - 1 - TSS_IDX, color="orange", alpha=0.35)
        ax.set_title(title, fontsize=9)
        ax.set_xlim(-250, 50)
        ax.set_ylabel("|grad×input|", fontsize=8)
    axes[-1].set_xlabel("Position relative to TSS (bp)")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_logo(contrib_pos, seqs, top_idx, out_path):
    import logomaker
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 聚合带符号贡献并截为正证据
    agg = contrib_pos[top_idx].sum(axis=0)          # (4, 300)
    agg = np.clip(agg, 0, None)
    lo, hi = TSS_IDX - 60, TSS_IDX + 21             # rel -60..+21
    df = __import__("pandas").DataFrame(
        agg[:, lo:hi].T, columns=list("ACGT"),
        index=[p - TSS_IDX for p in range(lo, hi)])
    fig, ax = plt.subplots(figsize=(12, 3.2), dpi=150)
    logomaker.Logo(df, ax=ax, color_scheme="classic")
    ax.axvline(0 - 0.5, color="red", ls="--", lw=1.2, label="TSS")
    ax.axvspan(-2, 4, color="green", alpha=0.15, label="Inr expected (-2..+4)")
    ax.axvspan(-31, -26, color="orange", alpha=0.2, label="TATA expected (-31..-26)")
    ax.set_ylabel("Aggregate signed contribution")
    ax.set_xlabel("Position relative to TSS (bp)")
    ax.set_title(f"Saliency-weighted logo, top {len(top_idx)} confident positives (E5 CNN)", fontsize=11)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _paired_permutation(high: np.ndarray, ctrl: np.ndarray, n_perm: int = 10000,
                        rng: np.random.Generator | None = None) -> dict:
    """配对符号翻转置换检验 + 差值的正态近似 95% CI。

    每个样本同时有“模型高贡献位置命中”和“位置匹配对照命中”两个 0/1 结果，
    原假设为两者可交换：随机翻转每对的差值符号，统计 |均值差| ≥ 观测值的比例。
    """
    rng = rng or np.random.default_rng(RNG_SEED)
    d = (high.astype(np.float32) - ctrl.astype(np.float32))
    n = len(d)
    obs = float(d.mean())
    count = 0
    batch = 500
    for start in range(0, n_perm, batch):
        b = min(batch, n_perm - start)
        signs = 2.0 * rng.integers(0, 2, size=(b, n), dtype=np.int8) - 1.0
        perms = signs @ d / n
        count += int((np.abs(perms) >= abs(obs) - 1e-12).sum())
    se = float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return {
        "method": "paired sign-flip permutation",
        "n_permutations": n_perm,
        "observed_diff": round(obs, 4),
        "p_two_sided": round((1 + count) / (n_perm + 1), 6),
        "ci95_low": round(obs - 1.96 * se, 4),
        "ci95_high": round(obs + 1.96 * se, 4),
    }


def _fisher_presence(pos_on: int, pos_n: int, neg_on: int, neg_n: int) -> dict:
    """正/负样本窗口内是否含该基序的 Fisher 精确检验（2×2）+ Woolf 95% CI。"""
    from scipy.stats import fisher_exact

    table = [[pos_on, pos_n - pos_on], [neg_on, neg_n - neg_on]]
    odds, p_value = fisher_exact(table)
    a, b = pos_on, pos_n - pos_on
    c, d = neg_on, neg_n - neg_on
    if min(a, b, c, d) > 0:
        log_or = np.log((a * d) / (b * c))
        se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
        ci = [round(float(np.exp(log_or - 1.96 * se)), 3),
              round(float(np.exp(log_or + 1.96 * se)), 3)]
    else:
        ci = [None, None]
    return {
        "odds_ratio": round(float(odds), 3),
        "p_value": round(float(p_value), 6),
        "ci95_low": ci[0],
        "ci95_high": ci[1],
        "pos_with_motif": int(pos_on),
        "pos_total": int(pos_n),
        "neg_with_motif": int(neg_on),
        "neg_total": int(neg_n),
        "table": table,
    }


def motif_enrichment_stats(y, seqs, imp):
    rng = np.random.default_rng(RNG_SEED)
    n = len(seqs)
    stats = {name: {"high": 0, "ctrl": 0, "ctrl_matched": 0} for name in MOTIFS}
    full = {name: {"pos": 0, "neg": 0} for name in MOTIFS}
    # 逐样本 0/1 命中，供配对置换检验使用
    hits = {name: {"high": np.zeros(n, dtype=bool),
                   "ctrl_matched": np.zeros(n, dtype=bool)} for name in MOTIFS}

    # 位置匹配对照：从全部样本 top-K 位置的边缘分布抽样，保留模型的位置偏好，
    # 只检验"模型是否偏向落在基序上"这一层证据（消除 TSS 聚集导致的混淆）
    all_top = np.concatenate([np.argsort(-imp[i])[:TOP_K] for i in range(n)])
    hist = np.bincount(all_top, minlength=300).astype(float)
    pos_p = hist / hist.sum()

    for i in range(n):
        imp_i = imp[i]
        top = set(np.argsort(-imp_i)[:TOP_K].tolist())
        ctrl = set(rng.choice(300, size=TOP_K, replace=False).tolist())
        ctrl_m = set(rng.choice(300, size=TOP_K, replace=False, p=pos_p).tolist())
        for name, pat in MOTIFS.items():
            spans = motif_matches(seqs[i], pat)
            if any(overlaps_high_contrib(sp, top) for sp in spans):
                stats[name]["high"] += 1
                hits[name]["high"][i] = True
            if any(overlaps_high_contrib(sp, ctrl) for sp in spans):
                stats[name]["ctrl"] += 1
            if any(overlaps_high_contrib(sp, ctrl_m) for sp in spans):
                stats[name]["ctrl_matched"] += 1
                hits[name]["ctrl_matched"][i] = True
            if spans:
                key = "pos" if y[i] == 1 else "neg"
                full[name][key] += 1
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    result = {}
    for name in MOTIFS:
        high_rate = stats[name]["high"] / n
        ctrl_rate = stats[name]["ctrl"] / n
        ctrl_m_rate = stats[name]["ctrl_matched"] / n
        result[name] = {
            "high_contrib_hit_rate": round(high_rate, 4),
            "random_control_hit_rate": round(ctrl_rate, 4),
            "fold_enrichment_vs_random": (round(enrichment(high_rate, ctrl_rate), 3)
                                          if ctrl_rate > 0 else None),
            "position_matched_control_hit_rate": round(ctrl_m_rate, 4),
            "fold_enrichment_vs_position_matched": (round(enrichment(high_rate, ctrl_m_rate), 3)
                                                    if ctrl_m_rate > 0 else None),
            "freq_in_positives_300bp": round(full[name]["pos"] / max(1, n_pos), 4),
            "freq_in_negatives_300bp": round(full[name]["neg"] / max(1, n_neg), 4),
            "permutation_test_vs_position_matched": _paired_permutation(
                hits[name]["high"], hits[name]["ctrl_matched"]),
            "fisher_presence_pos_vs_neg": _fisher_presence(
                full[name]["pos"], n_pos, full[name]["neg"], n_neg),
        }
    return result


def plot_enrichment(result, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(result)
    folds = [result[m]["fold_enrichment_vs_position_matched"] or 0 for m in names]
    fig, ax = plt.subplots(figsize=(5.5, 3.6), dpi=150)
    bars = ax.bar(names, folds, color=["tab:orange", "tab:purple", "tab:green"])
    for bar, m in zip(bars, names):
        fe = result[m]["fold_enrichment_vs_position_matched"]
        label = f"{fe:.2f}x" if fe else "n/a"
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                label, ha="center", fontsize=9)
    ax.axhline(1.0, color="grey", ls="--", lw=1)
    ax.set_ylabel("Fold enrichment (vs position-matched control)")
    ax.set_title("Known motif recovery in CNN salient positions", fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    import yaml
    cfg = yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8"))

    df, split_map = load_data(SPLIT_FILES["chromosome"])
    df = df[df["id"].map(split_map) == "test"].reset_index(drop=True)
    y = df["label"].to_numpy()
    seqs = df["sequence"].tolist()
    print(f"[1] 测试集 {len(df)} 条（正 {int(y.sum())} / 负 {int((1 - y).sum())}）")

    print("[2] one-hot 编码与 CNN 前向...")
    X = build_onehot_batch(seqs, cfg["data"]["sequence_length"])
    net = PromoterCNN()
    ckpt = REPO / "models" / "cnn" / "cnn_seed42.pt"
    net.load_state_dict(torch.load(ckpt, weights_only=True)["state_dict"])
    net.eval()
    probs = 1 / (1 + np.exp(-predict_logits(net, X)))

    print("[3] 计算梯度显著性（全部测试样本）...")
    imp = saliency_importance(net, X)

    titles_examples = pick_examples(y, probs, seqs, imp)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_examples([t for t, _, _ in titles_examples],
                  [(t, i, m) for t, i, m in titles_examples],
                  imp, seqs, FIGURES_DIR / "saliency_examples.png")
    print("    已保存 saliency_examples.png（4 条典型样本）")

    pos_idx = np.where(y == 1)[0]
    top_idx = pos_idx[np.argsort(-probs[pos_idx])][:TOP_SAMPLES]
    contrib = signed_contributions(net, X[top_idx])
    plot_logo(contrib, [seqs[i] for i in top_idx], np.arange(len(top_idx)),
              FIGURES_DIR / "logo_saliency.png")
    print(f"    已保存 logo_saliency.png（top {TOP_SAMPLES} 高分正样本聚合）")

    print("[4] Motif 富集统计...")
    result = motif_enrichment_stats(y, seqs, imp)
    for name, r in result.items():
        print(f"    {name}: high={r['high_contrib_hit_rate']:.3f} "
              f"ctrl_rand={r['random_control_hit_rate']:.3f} "
              f"fold_rand={r['fold_enrichment_vs_random']} "
              f"ctrl_matched={r['position_matched_control_hit_rate']:.3f} "
              f"fold_matched={r['fold_enrichment_vs_position_matched']}")
    plot_enrichment(result, FIGURES_DIR / "motif_enrichment.png")

    record = {
        "model": "E5 1D CNN (cnn_seed42.pt, chromosome split)",
        "n_test": int(len(df)),
        "saliency_definition": "|d(logit)/d(input) × input| summed over 4 channels",
        "top_k_positions": TOP_K,
        "control": f"random {TOP_K} positions per sample (seed {RNG_SEED})",
        "statistics": ("paired sign-flip permutation vs position-matched control "
                       "(10,000 permutations, normal-approx 95% CI); "
                       "Fisher exact test for motif presence in positives vs negatives (Woolf 95% CI)"),
        "logo_samples": f"top {TOP_SAMPLES} positives by predicted probability",
        "motif_results": result,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    (METRICS_DIR / "saliency_motif_summary.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[5] 完成，总耗时 {record['elapsed_seconds']}s，已保存 saliency_motif_summary.json")


if __name__ == "__main__":
    main()

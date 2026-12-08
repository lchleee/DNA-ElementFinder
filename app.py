# -*- coding: utf-8 -*-
"""DNA-ElementFinder Streamlit 网页界面（genome-map 深空 HUD 版）。

设计基准：界面/genome-map.html（用户提供的 CRETA X GENOME MAP 代码版）。
- 全局 CSS token 与面板体系按原文件移植（Orbitron / Rajdhani / Share Tech Mono；
  #050a12 星空底、玻璃面板、青/橙/绿霓虹）
- canvas 动画（中央螺旋、迷你螺旋、心电/温度波形、历史条形图）经 st.components.v1.html 移植
- 功能映射：左栏 AI ANALYTICS（真实指标）+ 序列输入/模型选择；中栏螺旋主视觉 + 预测结果；
  右栏 SEQUENCE DATA（碱基组成）+ SALIENCY + CSV 下载；HISTORY 面板（会话记录）

字体：自托管在 static/fonts/（Streamlit 静态目录），不再依赖 Google Fonts。
运行：streamlit run app.py
"""

from __future__ import annotations

import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from streamlit.components.v1 import html as comp_html

from main import SEQ_LEN, CliError, load_model, parse_fasta_text, predict_scores

REPO = Path(__file__).resolve().parent

# ---------- 设计 token（genome-map.html） ----------
BG = "#050a12"
PANEL = "rgba(10,18,30,.72)"
PANEL_BORDER = "rgba(90,140,190,.28)"
LINE = "rgba(110,160,210,.22)"
TXT = "#d7e6f5"
DIM = "#7f95ab"
CYAN = "#4fd8ff"
BLUE = "#3aa0ff"
ORANGE = "#ff8a3d"
GREEN = "#3dffa0"
RED = "#ff5a5a"
MONO = "'Share Tech Mono', 'JetBrains Mono', Consolas, monospace"

METRICS_FALLBACK = {
    "E1 SVM + 3-mer": {"accuracy": 0.7368, "precision": 0.7470, "recall": 0.7143,
                       "f1": 0.7303, "roc_auc": 0.8119, "mcc": 0.4739},
    "E2 SVM + 4-mer": {"accuracy": 0.7538, "precision": 0.7686, "recall": 0.7246,
                       "f1": 0.7460, "roc_auc": 0.8303, "mcc": 0.5083},
    "E3 RF + 3-mer": {"accuracy": 0.7310, "precision": 0.7432, "recall": 0.7042,
                      "f1": 0.7232, "roc_auc": 0.8060, "mcc": 0.4626},
    "E4 RF + 4-mer": {"accuracy": 0.7311, "precision": 0.7393, "recall": 0.7121,
                      "f1": 0.7254, "roc_auc": 0.8042, "mcc": 0.4624},
    "E5 CNN": {"accuracy": 0.7923, "precision": 0.7779, "recall": 0.8171,
               "f1": 0.7970, "roc_auc": 0.8769, "mcc": 0.5855},
}
BASE_COLORS = {"A": "#4fd8ff", "C": GREEN, "G": ORANGE, "T": "#b080ff", "N": "#7f95ab"}
BASE_NAMES = {"A": "Adenine", "C": "Cytosine", "G": "Guanine", "T": "Thymine"}

DISCLAIMER = (
    "免责声明：本工具为生物信息学课程教学项目，模型基于 EPDnew v006（hg38）数据训练，"
    "仅适用于 300 bp 人类基因组窗口序列的启动子/非启动子二分类研究演示。"
    "预测结果受数据与模型局限影响，不构成任何生物学结论或实验设计依据。"
)

# 字体自托管：字体文件放在 static/fonts/，由 Streamlit 静态目录服务提供。
# 原先用 @import 拉 Google Fonts，在网络受限时会一直挂起——组件 iframe 因此停在
# loading 状态，canvas 动画不执行（螺旋/柱状图整块空白），字号回退成衬线体还会
# 让 logo 变宽、与导航相撞。改为本地 @font-face 后离线也能正常渲染。
FONT_DIR = "/app/static/fonts"
FONT_FILES = [
    ("Orbitron", 500), ("Orbitron", 700), ("Orbitron", 900),
    ("Rajdhani", 400), ("Rajdhani", 500), ("Rajdhani", 600), ("Rajdhani", 700),
    ("Share Tech Mono", 400),
]
FONTS = "".join(
    f"@font-face{{font-family:'{family}';font-weight:{weight};font-style:normal;"
    f"font-display:swap;src:url('{FONT_DIR}/{family.lower().replace(' ', '-')}-{weight}.woff2')"
    f" format('woff2');}}"
    for family, weight in FONT_FILES
)

st.set_page_config(page_title="DNA-ElementFinder", page_icon="🧬", layout="wide")

# ---------- 全局样式 ----------
st.markdown(
    f"""
    <style>
        {FONTS}
        /* 中文回退：内联 font-family:'Rajdhani' 的元素改走系统字体，避免 CJK 回退成衬线 */
        .stApp [style*="Rajdhani"] {{
            font-family:'Segoe UI','Microsoft YaHei','PingFang SC','Hiragino Sans GB',sans-serif !important;
        }}
        .stApp {{
            background: {BG};
            background-image:
                radial-gradient(1px 1px at 12% 22%, rgba(159,200,255,.30) 50%, transparent 51%),
                radial-gradient(1px 1px at 34% 68%, rgba(159,200,255,.20) 50%, transparent 51%),
                radial-gradient(1.5px 1.5px at 56% 12%, rgba(159,200,255,.28) 50%, transparent 51%),
                radial-gradient(1px 1px at 72% 44%, rgba(159,200,255,.18) 50%, transparent 51%),
                radial-gradient(1.5px 1.5px at 86% 76%, rgba(159,200,255,.26) 50%, transparent 51%),
                radial-gradient(1px 1px at 22% 88%, rgba(159,200,255,.20) 50%, transparent 51%),
                radial-gradient(1px 1px at 64% 92%, rgba(159,200,255,.16) 50%, transparent 51%),
                radial-gradient(1px 1px at 92% 18%, rgba(159,200,255,.22) 50%, transparent 51%);
            background-attachment: fixed;
        }}

        /* 面板 */
        .panel {{
            background:linear-gradient(180deg, rgba(12,22,38,.78), rgba(9,17,30,.72));
            border:1px solid rgba(90,140,190,.20); border-radius:10px;
            box-shadow:0 1px 0 rgba(255,255,255,.03) inset, 0 10px 30px rgba(0,0,0,.28);
            overflow:hidden; margin-bottom:22px;
        }}
        .ph {{
            display:flex; align-items:center; justify-content:space-between;
            padding:12px 16px; border-bottom:1px solid {LINE};
            background:rgba(9,18,32,.45);
        }}
        .ph .t {{ font-size:12px; letter-spacing:2.2px; font-weight:700; color:#bcd6ee;
            font-family:'Rajdhani','Segoe UI',sans-serif; }}
        .chip {{ font-size:10px; letter-spacing:1px; padding:3px 9px; border-radius:4px;
            font-weight:700; font-family:'Rajdhani','Segoe UI',sans-serif; }}
        .chip.ok {{ background:rgba(60,255,160,.1); color:{GREEN};
            border:1px solid rgba(60,255,160,.35); }}
        .chip.info {{ background:rgba(80,170,255,.12); color:#7fc4ff;
            border:1px solid rgba(80,170,255,.35); }}
        .chip.warn {{ background:rgba(255,140,60,.14); color:{ORANGE};
            border:1px solid rgba(255,140,60,.4); }}

        /* hero */
        .hero {{ padding:6px 2px; }}
        .badge {{
            display:inline-flex; align-items:center; gap:8px;
            background:linear-gradient(90deg, rgba(40,110,220,.5), rgba(30,80,160,.25));
            border:1px solid rgba(90,160,240,.45); color:#bfe2ff;
            font-size:11px; letter-spacing:2.5px; font-weight:700;
            padding:5px 12px; border-radius:5px; box-shadow:0 0 16px rgba(50,130,230,.3);
            font-family:'Rajdhani','Segoe UI',sans-serif;
        }}
        .badge .dot {{ width:7px; height:7px; border-radius:50%; background:{CYAN};
            box-shadow:0 0 8px {CYAN}; animation:pulse 1.6s infinite; }}
        @keyframes pulse {{ 50% {{ opacity:.3; }} }}
        .hero h1 {{
            font-family:'Orbitron','Rajdhani','Segoe UI',sans-serif;
            font-size:clamp(23px,2.05vw,34px); font-weight:900; letter-spacing:2px;
            margin:12px 0 4px; color:#f0f8ff; text-shadow:0 0 24px rgba(70,160,255,.35);
        }}
        .hero .sub {{ color:{DIM}; letter-spacing:4px; font-size:12px; font-weight:600;
            font-family:'Rajdhani','Segoe UI',sans-serif; }}
        .hero .note {{ color:{DIM}; font-size:10.5px; letter-spacing:.3px; line-height:1.7;
            margin-top:10px; max-width:300px; font-family:'Rajdhani','Segoe UI',sans-serif; }}

        /* 统计卡 */
        .stats {{ display:grid; grid-template-columns:1fr 1fr; gap:1px; background:{LINE}; }}
        .stat {{ background:rgba(8,16,28,.55); padding:14px 14px 12px; }}
        .stat .v {{ font-family:{MONO}; font-size:22px;
            font-weight:400; color:#eef7ff; letter-spacing:.5px; }}
        .stat .v small {{ font-size:12px; color:{DIM}; font-weight:500; }}
        .stat .l {{ font-size:10px; color:{DIM}; letter-spacing:1px; margin-top:4px;
            font-family:'Rajdhani','Segoe UI',sans-serif; }}
        .hstat {{ background:rgba(8,16,28,.55); border:1px solid {LINE};
            border-radius:8px; padding:12px 14px; }}
        .hstat .v {{ font-family:{MONO}; font-size:18px;
            font-weight:400; color:#eef7ff; letter-spacing:.4px; }}
        .hstat .l {{ font-size:10px; color:{DIM}; letter-spacing:1px; margin-top:3px;
            white-space:nowrap; font-family:'Rajdhani','Segoe UI',sans-serif; }}

        .ailist {{ list-style:none; margin:0; padding:0; }}
        .ailist li {{
            display:flex; align-items:flex-start; gap:10px;
            padding:11px 14px; border-bottom:1px solid rgba(110,160,210,.12);
            font-size:12px; font-weight:600; letter-spacing:.5px; color:#c9dcf0;
            font-family:'Rajdhani','Segoe UI',sans-serif;
        }}
        .ailist li:last-child {{ border-bottom:none; }}
        .ailist .ic {{
            flex:0 0 26px; height:26px; display:grid; place-items:center;
            border:1px solid {LINE}; border-radius:6px; color:{CYAN}; font-size:12px;
            background:rgba(30,70,120,.25);
        }}
        .ailist .d {{ font-size:10px; color:{DIM}; font-weight:500; margin-top:2px; }}

        /* 碱基组成 */
        .comp .crow {{ display:flex; align-items:center; gap:8px; margin-bottom:6px;
            font-size:11px; font-family:'Rajdhani','Segoe UI',sans-serif; }}
        .comp .crow .n {{ width:76px; color:{DIM}; white-space:nowrap; }}
        .comp .crow .b {{ flex:1; height:4px; border-radius:3px;
            background:rgba(90,140,190,.18); overflow:hidden; }}
        .comp .crow .b b {{ display:block; height:100%; border-radius:3px; }}
        .comp .crow .p {{ width:40px; text-align:right; font-family:{MONO};
            color:#cfe4f7; font-size:10px; white-space:nowrap; }}

        .badge2 {{
            display:inline-block; padding:4px 14px; border-radius:5px;
            font-family:'Orbitron','Rajdhani','Segoe UI',sans-serif; font-size:11px;
            letter-spacing:2px; font-weight:700; color:{BG};
        }}
        .seqv {{
            font-family:{MONO}; font-size:.78rem; line-height:1.7; word-break:break-all;
            background:rgba(8,16,28,.6); border:1px solid {LINE};
            border-radius:8px; padding:10px 12px; color:{TXT};
        }}
        .disclaimer {{
            font-size:.72rem; color:{DIM}; border-left:2px solid {RED};
            background:rgba(255,90,90,.06); padding:6px 10px;
            font-family:'Rajdhani','Segoe UI',sans-serif; letter-spacing:.5px;
        }}
        .footer-note {{ margin-top:12px; text-align:center; color:rgba(120,150,180,.4);
            font-size:10px; letter-spacing:2px;
            font-family:'Rajdhani','Segoe UI',sans-serif; }}

        /* Streamlit 控件暗色化 */
        div[data-baseweb="textarea"], div[data-baseweb="textarea"] > div,
        div[data-baseweb="select"], div[data-baseweb="select"] > div,
        div[data-baseweb="select"] > div > div {{
            background: rgba(8,16,28,.7) !important;
            border: 1px solid {LINE} !important; border-radius: 8px !important;
        }}
        textarea, input {{
            font-family:{MONO} !important; color:{TXT} !important;
            background: transparent !important;
        }}
        textarea::placeholder {{ color: {DIM} !important; }}
        div[role="progressbar"] {{
            border:1px solid rgba(120,180,240,.4) !important; border-radius:4px !important;
            background:rgba(8,16,28,.8) !important; height:12px !important;
        }}
        div[role="progressbar"] > div {{
            background: linear-gradient(90deg,{BLUE},{CYAN}) !important;
            box-shadow:0 0 10px rgba(79,216,255,.5) !important;
        }}
        [data-testid="stExpander"] {{
            border: 1px solid {PANEL_BORDER} !important; border-radius: 10px !important;
            background: {PANEL} !important;
        }}

        /* 按钮：统一用 data-testid 选择器，避免旧类名导致宽度不一致 */
        div[data-testid="stButton"] > button,
        div[data-testid="stDownloadButton"] > button {{
            width:100%; text-align:center; padding:11px; border-radius:7px; cursor:pointer;
            font-family:'Orbitron','Rajdhani','Segoe UI',sans-serif;
            font-size:10.5px; letter-spacing:1.6px; font-weight:700;
            color:#eaf6ff;
            background:linear-gradient(90deg, rgba(40,110,220,.55), rgba(30,80,160,.35));
            border:1px solid rgba(100,170,240,.5);
            box-shadow:0 0 18px rgba(50,130,230,.25);
        }}
        div[data-testid="stButton"] > button:hover,
        div[data-testid="stDownloadButton"] > button:hover {{
            box-shadow:0 0 26px rgba(60,150,240,.45); color:#fff;
            border-color:rgba(120,200,255,.7);
        }}
        div[data-testid="stDownloadButton"] > button {{
            color:{CYAN}; background:rgba(40,110,220,.15);
            border:1px solid rgba(100,170,240,.4);
        }}
        .stRadio label, [data-testid="stFileUploader"] span {{ color:{DIM} !important;
            font-family:'Rajdhani','Segoe UI',sans-serif; }}

        /* 表格：与面板同一套边框/底色，避免“裸表格”观感 */
        div[data-testid="stDataFrame"] {{
            border:1px solid {PANEL_BORDER}; border-radius:10px;
            overflow:hidden; background:{PANEL};
        }}
        div[data-testid="stDataFrame"] * {{ font-family:'Rajdhani', sans-serif; }}
        div[data-testid="stVerticalBlockBorderWrapper"] {{
            border-color:{PANEL_BORDER} !important; border-radius:10px !important;
            background:rgba(8,16,28,.35);
        }}
        [data-testid="stCaptionContainer"], .stCaption {{
            color:{DIM} !important; font-family:'Rajdhani', sans-serif; font-size:.76rem;
            letter-spacing:.3px;
        }}

        /* 长段落限宽，避免一行横跨 1500px 难以阅读 */
        .prose {{ max-width:1040px; }}

        /* 面板内表格（模型基准表） */
        .bench {{ width:100%; border-collapse:collapse;
            font-family:'Rajdhani','Segoe UI','Microsoft YaHei',sans-serif; }}
        .bench th {{ text-align:left; padding:9px 14px; font-size:11px; letter-spacing:1px;
            color:{DIM}; font-weight:700; border-bottom:1px solid {LINE}; white-space:nowrap; }}
        .bench td {{ padding:9px 14px; font-size:13px; color:{TXT};
            border-top:1px solid rgba(110,160,210,.1); }}
        .bench th.num, .bench td.num {{ text-align:right; font-family:{MONO}; font-size:12.5px;
            font-variant-numeric:tabular-nums; }}
        .bench tbody tr:hover td {{ background:rgba(40,90,150,.12); }}

        /* 语义色：正/负/警示/中性 */
        .d-pos {{ color:{GREEN}; }}
        .d-neg {{ color:{RED}; }}
        .d-warn {{ color:{ORANGE}; }}
        .d-dim {{ color:{DIM}; }}

        /* 消融面板：卡片 + 双栏紧凑表 */
        .acards {{ display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin:4px 0 16px; }}
        .acard {{ background:rgba(8,16,28,.55); border:1px solid {LINE}; border-radius:8px;
            padding:12px 14px; min-height:86px; }}
        .acard .v {{ font-family:{MONO}; font-size:21px;
            font-weight:400; color:#eef7ff; font-variant-numeric:tabular-nums;
            letter-spacing:.5px; }}
        .acard .v small {{ font-size:11px; color:{DIM}; font-weight:500; }}
        .acard .l {{ font-size:10.5px; color:{DIM}; letter-spacing:.8px; margin-top:5px; }}
        .atables {{ display:grid; grid-template-columns:1fr 1fr; gap:16px;
            border-top:1px solid {LINE}; padding-top:14px; }}
        .atables .atable {{ min-width:0; }}
        .atables .t {{ font-size:11px; letter-spacing:1.2px; color:#7fc4ff; margin-bottom:6px; }}
        .gc-line {{ margin-top:14px; padding-top:10px; border-top:1px solid {LINE};
            color:{DIM}; font-size:11.5px; letter-spacing:.2px; }}
        @media (max-width:1100px) {{
            .acards {{ grid-template-columns:repeat(2,1fr); }}
            .atables {{ grid-template-columns:1fr; }}
        }}

        /* 预生成图片：统一卡片边框，避免白底图片直接压在深色页面上 */
        div[data-testid="stImage"] img {{ border:1px solid rgba(110,160,210,.28);
            border-radius:8px; background:#fff; padding:6px; }}

        /* 隐藏 Streamlit 原生顶栏/工具条，避免与自绘顶栏冲突 */
        header[data-testid="stHeader"],
        [data-testid="stToolbar"],
        [data-testid="stDecoration"],
        #MainMenu, footer {{ display:none !important; }}
        div[data-testid="stAppViewBlockContainer"],
        .block-container {{ padding-top:1.4rem !important;
            max-width:1360px !important; margin-left:auto !important; margin-right:auto !important; }}

        /* 顶栏：logo + 导航固定两列同排（grid），窄窗口也不会换行或重叠 */
        div[data-testid="stHorizontalBlock"]:has(div[style*="Orbitron"]) {{
            display:grid !important;
            grid-template-columns:290px minmax(0,1fr) !important;
            align-items:center !important;
            gap:16px !important;
        }}
        div[data-testid="stHorizontalBlock"]:has(div[style*="Orbitron"])
            > div[data-testid="stColumn"] {{
            flex:none !important;
            width:auto !important;
            min-width:0 !important;
            max-width:none !important;
        }}

        /* 顶栏 logo 与 iframe 导航的垂直基线对齐 */
        div[data-testid="stMarkdownContainer"]:has(div[style*="Orbitron"]) {{
            margin-top:-10px;
            transform:translateY(-7px);
        }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- 会话状态 ----------
if "history" not in st.session_state:
    st.session_state.history = []
if "seq_text" not in st.session_state:
    st.session_state.seq_text = ""
if "last_run" not in st.session_state:
    st.session_state.last_run = None


# ---------- 工具函数 ----------

@st.cache_resource(show_spinner="加载模型中...")
def cached_load_model(model: str, k: int | None):
    return load_model(model, k)


@st.cache_data(show_spinner=False)
def load_metrics_table() -> pd.DataFrame:
    import json

    rows = []
    metrics_dir = REPO / "results" / "metrics"
    files = {
        "E1 SVM + 3-mer": "E1_svm_k3_seed42.json",
        "E2 SVM + 4-mer": "E2_svm_k4_seed42.json",
        "E3 RF + 3-mer": "E3_rf_k3_seed42.json",
        "E4 RF + 4-mer": "E4_rf_k4_seed42.json",
        "E5 CNN": "E5_cnn_seed42.json",
    }
    for name, fname in files.items():
        try:
            rec = json.loads((metrics_dir / fname).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            rec = {}
        m = rec.get("test_metrics") or METRICS_FALLBACK[name]
        rows.append({"model": name, "Accuracy": m["accuracy"],
                     "Precision": m.get("precision"), "Recall": m.get("recall"),
                     "F1": m.get("f1"), "ROC-AUC": m["roc_auc"], "MCC": m["mcc"]})
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def load_summary(name: str) -> dict | None:
    """读取 results/metrics 下的汇总 JSON；缺失或损坏时返回 None，界面给出降级提示。"""
    import json

    try:
        return json.loads((REPO / "results" / "metrics" / name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _num(x, digits: int = 4) -> str:
    return "—" if x is None else f"{x:.{digits}f}"


def _signed(x, digits: int = 4) -> str:
    return "—" if x is None else f"{x:+.{digits}f}"


def _acard(label: str, value: str, sub: str = "") -> str:
    sub_html = (f"<div class='l' style='letter-spacing:0;margin-top:2px'>{sub}</div>"
                if sub else "")
    return (f"<div class='acard'><div class='v'>{value}</div>"
            f"<div class='l'>{label}</div>{sub_html}</div>")


def _delta_class(x) -> str:
    if x is None:
        return "d-dim"
    if x > 1e-9:
        return "d-pos"
    if x < -1e-9:
        return "d-neg"
    return "d-dim"


def ablation_panel_html() -> str:
    """A/B 消融、真泄漏对照与 GC 分箱统计（数字全部来自 results/metrics 的汇总 JSON）。"""
    ab = load_summary("summary_ablation.json")
    leak = load_summary("summary_leak_control.json")
    stats = load_summary("dataset_stats.json")
    cards: list[str] = []
    tables: list[str] = []
    gc_line = ""

    agg = (ab or {}).get("aggregate") or {}
    agg_chrom = {r["model"]: r for r in agg.get("chromosome", [])}
    agg_dinuc = {r["model"]: r for r in agg.get("dinuc", [])}

    if ab and ab.get("A_dinuc") and ab.get("B_fixed"):
        b_map = {r["model"]: r for r in ab["B_fixed"]}
        rows = ""
        for r in ab["A_dinuc"]:
            b = b_map.get(r["model"], {})
            rows += (
                f"<tr><td>{r['model']}</td>"
                f"<td class='num'>{_num(r['mcc_chrom'])} → {_num(r['mcc_dinuc'])}</td>"
                f"<td class='num {_delta_class(r['d_mcc_mean'])}'>"
                f"{_signed(r['d_mcc_mean'])}±{_num(r['d_mcc_std'])}</td>"
                f"<td class='num {_delta_class(b.get('d_mcc_mean'))}'>"
                f"{_signed(b.get('d_mcc_mean'))}±{_num(b.get('d_mcc_std'))}</td></tr>"
            )
        e1_dinuc = agg_dinuc.get("E1 SVM+3mer", {})
        e5_dinuc = agg_dinuc.get("E5 CNN", {})
        e1_chrom = agg_chrom.get("E1 SVM+3mer", {})
        e5_chrom = agg_chrom.get("E5 CNN", {})
        cards.append(_acard("A 组 · 3-mer MCC（重排）", _num(e1_dinuc.get("mcc_mean")),
                            f"原始 {_num(e1_chrom.get('mcc_mean'))}"))
        cards.append(_acard("A 组 · CNN MCC（重排）",
                            f"{_num(e5_dinuc.get('mcc_mean'))}"
                            f"<small> ±{_num(e5_dinuc.get('mcc_std'))}</small>",
                            f"原始 {_num(e5_chrom.get('mcc_mean'))}"))
        tables.append(
            "<div class='atable'><div class='t'>A/B 消融 · 3 种子均值±std</div>"
            "<table class='bench'><thead><tr><th>模型</th>"
            "<th class='num'>原始 → 重排 MCC</th><th class='num'>A 组 ΔMCC</th>"
            "<th class='num'>B 组 ΔMCC</th></tr></thead>"
            f"<tbody>{rows}</tbody></table></div>"
        )

    if leak and leak.get("models"):
        rows = ""
        for r in leak["models"]:
            dm = r.get("d_mcc")
            da = r.get("d_auc")
            cls_m = "d-warn" if (dm or 0) > 0.01 else "d-dim"
            cls_a = "d-warn" if (da or 0) > 0.005 else "d-dim"
            rows += (
                f"<tr><td>{r['model']}</td>"
                f"<td class='num'>{_num(r['mcc_noleak'])} → {_num(r['mcc_leak'])}</td>"
                f"<td class='num {cls_m}'>{_signed(dm)}</td>"
                f"<td class='num {cls_a}'>{_signed(da)}</td></tr>"
            )
        ds = leak.get("data_stats") or {}
        n_test = (ds.get("test") or {}).get("n", "—")
        n_train = (ds.get("noleak") or {}).get("n_train", "—")
        cards.append(_acard("真泄漏 · 平均 ΔMCC", _signed(leak.get("mean_d_mcc")),
                            f"测试子集 {n_test} · 训练 {n_train}"))
        tables.append(
            "<div class='atable'><div class='t'>真泄漏对照 · 同测试集 / 同训练规模</div>"
            "<table class='bench'><thead><tr><th>模型</th>"
            "<th class='num'>无泄漏 → 泄漏 MCC</th><th class='num'>ΔMCC</th>"
            "<th class='num'>ΔAUC</th></tr></thead>"
            f"<tbody>{rows}</tbody></table></div>"
        )

    gm = (stats or {}).get("gc_matching") or {}
    ov = gm.get("overall") or {}
    if ov:
        p = gm.get("params") or {}
        pct = (ov.get("unmatched_rate") or 0) * 100
        cards.append(_acard("GC 匹配 · 未匹配率", f"{pct:.2f}<small>%</small>",
                            f"配对 |ΔGC| {_num(ov.get('pair_abs_gc_diff_mean'))}"))
        gc_line = (
            f"<div class='gc-line'>数据 · GC 分箱（箱宽 {p.get('bin_width')}、容差 "
            f"±{p.get('tolerance_bins')} 箱）：同箱 {ov.get('matched_same_bin', 0):,} · "
            f"容差 {ov.get('matched_with_tolerance', 0):,} · 随机回填 "
            f"{ov.get('filled_random', 0):,}</div>"
        )

    if not cards and not tables:
        return ""
    body = ""
    if cards:
        body += f"<div class='acards'>{''.join(cards)}</div>"
    if tables:
        body += f"<div class='atables'>{''.join(tables)}</div>"
    body += gc_line
    return (
        "<div class='panel'><div class='ph'><span class='t'>ABLATION & VALIDATION</span>"
        "<span class='chip info'>3-SEED · ABLATION · LEAKAGE</span></div>"
        f"<div style='padding:14px 16px 16px'>{body}</div></div>"
    )


def seq_stats(seq: str) -> dict:
    seq = seq.upper()
    counts = {b: seq.count(b) for b in "ACGTN"}
    acgt = sum(counts[b] for b in "ACGT")
    gc = (counts["G"] + counts["C"]) / acgt if acgt else 0.0
    return {"length": len(seq), "gc": gc, "n": counts["N"], "counts": counts}


def n_records(n: int) -> str:
    """单复数正确的记录数标签（避免 '1 RECORDS'）。"""
    return f"{n} RECORD" if n == 1 else f"{n} RECORDS"


def parse_user_input(text: str) -> list[tuple[str, str]]:
    # 统一换行；去掉 Windows 编辑器/PowerShell 常见的 UTF-8 BOM，
    # 否则首行 ">" 不在行首，整段会被当作裸序列并报“非法碱基”。
    text = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff").strip()
    if not text:
        raise CliError("请先输入序列或上传 FASTA 文件")
    if not text.startswith(">"):
        body = "".join(text.split())
        if not body:
            raise CliError("输入内容为空")
        text = f">pasted_sequence\n{body}"
    return parse_fasta_text(text)


def dark_plot(fig, height: int = 250):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Share Tech Mono, monospace", size=10, color=DIM),
        height=height, margin=dict(t=28, b=6, l=36, r=8),
        xaxis=dict(gridcolor="rgba(110,160,210,.12)", zeroline=False),
        yaxis=dict(gridcolor="rgba(110,160,210,.12)", zeroline=False),
    )
    return fig


def helix_component(height: int = 620) -> None:
    """中央动态双螺旋（移植 genome-map.html 的 canvas 动画，标注改为启动子语义）。"""
    comp_html(f"""
    <!DOCTYPE html><html><head><meta charset="utf-8"><style>{FONTS}
      html,body{{margin:0;background:transparent;overflow:hidden}}
      .wrap{{position:relative;width:100%;height:{height}px}}
      canvas{{position:absolute;inset:0;width:100%;height:100%}}
      .callout{{position:absolute;transform:translate(-50%,-50%);display:flex;
        flex-direction:column;align-items:center;gap:5px;pointer-events:none;z-index:3}}
      .callout .lbl{{font-size:11px;letter-spacing:1.5px;font-weight:700;padding:5px 12px;
        border-radius:5px;background:rgba(8,16,28,.96);
        border:1px solid rgba(120,180,240,.4);color:#d8ecff;
        font-family:'Share Tech Mono',Consolas,monospace;
        white-space:nowrap;box-shadow:0 4px 14px rgba(0,0,0,.5)}}
      .callout .desc{{font-size:10px;letter-spacing:.4px;color:#9db4cb;text-align:center;
        max-width:196px;line-height:1.5;background:rgba(8,16,28,.96);
        padding:5px 9px;border:1px solid rgba(90,140,190,.22);
        border-radius:4px;font-family:'Rajdhani','Segoe UI',sans-serif;
        box-shadow:0 4px 14px rgba(0,0,0,.45)}}
      .pill{{font-size:10px;font-weight:700;letter-spacing:1px;padding:4px 12px;
        border-radius:4px;font-family:'Rajdhani','Segoe UI',sans-serif}}
      .pill.green{{background:rgba(10,30,22,.96);color:{GREEN};
        border:1px solid rgba(60,255,160,.45)}}
      .pill.orange{{background:rgba(34,22,14,.96);color:{ORANGE};
        border:1px solid rgba(255,140,70,.5)}}
      .callout .tick{{width:1px;height:26px;
        background:linear-gradient(180deg,rgba(140,200,255,.7),transparent)}}
    </style></head><body>
    <div class="wrap"><canvas id="helix"></canvas>
      <div class="callout" style="left:60%;top:24%">
        <div class="lbl">UPSTREAM</div>
        <div class="desc">TSS 上游 -250..0 · CpG 与远端调控信号区</div>
        <div class="pill orange">-250..0</div>
        <div class="tick"></div></div>
      <div class="callout" style="left:74%;top:52%">
        <div class="tick" style="background:linear-gradient(0deg,rgba(80,255,170,.7),transparent)"></div>
        <div class="lbl">CORE PROMOTER</div>
        <div class="desc">TATA-box / Inr 富集的核心区，模型判定依据最集中</div>
        <div class="pill green">-50..+50 · TSS=0</div></div>
      <div class="callout" style="left:40%;top:82%">
        <div class="tick"></div>
        <div class="lbl">DOWNSTREAM</div>
        <div class="desc">TSS 下游 +0..+50 · 5' UTR 起始</div>
        <div class="pill orange">0..+50</div></div>
    </div>
    <script>
    (function(){{
      const cv=document.getElementById('helix'),g=cv.getContext('2d');
      let W,H,DPR=Math.min(devicePixelRatio||1,2);
      function rs(){{const r=cv.parentElement.getBoundingClientRect();
        W=r.width;H=r.height;cv.width=W*DPR;cv.height=H*DPR;g.setTransform(DPR,0,0,DPR,0,0);}}
      rs();addEventListener('resize',rs);
      const zones=[
        {{c:.22,h:.06,col:'{ORANGE}'}},   // upstream
        {{c:.48,h:.05,col:'{GREEN}'}},   // core promoter
        {{c:.78,h:.05,col:'{ORANGE}'}}    // downstream
      ];
      const N=150,pts=[];
      for(let i=0;i<N;i++)pts.push(i/(N-1));
      function zoneColor(t){{
        for(const z of zones){{if(Math.abs(t-z.c)<z.h/2)return z.col;}}
        return null;
      }}
      let rot=0;
      function draw(t){{
        g.clearRect(0,0,W,H);
        rot=t/1600;
        const cx=W*0.52, amp=Math.min(W*.26,190);
        const top=H*.08, bot=H*.94, span=bot-top;
        const s1=[],s2=[],rungs=[];
        for(let i=0;i<N;i++){{
          const p=pts[i], y=top+p*span;
          const a=rot+p*Math.PI*4;
          const x1=cx+Math.sin(a)*amp, x2=cx+Math.sin(a+Math.PI)*amp;
          const z1=Math.sin(a), z2=Math.sin(a+Math.PI);
          s1.push({{x:x1,y,d:z1,p}});s2.push({{x:x2,y,d:z2,p}});
          if(i%6===3)rungs.push({{x1,y,x2,d:(z1+z2)/2,p}});
        }}
        const gr=g.createRadialGradient(cx,H*.45,10,cx,H*.45,H*.55);
        gr.addColorStop(0,'rgba(60,120,200,.10)');gr.addColorStop(1,'rgba(0,0,0,0)');
        g.fillStyle=gr;g.fillRect(0,0,W,H);
        for(const r of rungs){{
          const col=zoneColor(r.p);
          const front=r.d>0;
          g.strokeStyle=col?col:(front?'rgba(190,215,240,.55)':'rgba(120,150,185,.22)');
          g.lineWidth=front?1.8:1;
          g.shadowBlur=front&&col?8:0;g.shadowColor=col||'transparent';
          g.beginPath();g.moveTo(r.x1,r.y);g.lineTo(r.x2,r.y);g.stroke();
          g.shadowBlur=0;
        }}
        function strand(arr){{
          for(const q of arr){{
            const front=q.d>0;
            const col=zoneColor(q.p);
            const size=(front?2.6:1.6)*(0.8+0.4*Math.abs(q.d));
            g.globalAlpha=front?0.95:0.4;
            g.fillStyle=col||(front?'#dfeafc':'#8fb0d0');
            if(col&&front){{g.shadowBlur=10;g.shadowColor=col;}}
            g.beginPath();g.arc(q.x,q.y,size,0,7);g.fill();
            g.shadowBlur=0;
          }}
          g.globalAlpha=1;
        }}
        strand(s2);strand(s1);
        for(let i=0;i<26;i++){{
          const a=(t/9000+i/N*6.28), r=amp*1.3+((i*53)%60);
          const px=cx+Math.cos(a)*r, py=top+span*((i*37%97)/97);
          g.globalAlpha=.25+.2*Math.sin(t/500+i);
          g.fillStyle='#bcd8ff';g.beginPath();g.arc(px,py,1.1,0,7);g.fill();
        }}
        g.globalAlpha=1;
        requestAnimationFrame(draw);
      }}
      requestAnimationFrame(draw);
    }})();
    </script></body></html>
    """, height=height, scrolling=False)


def mini_helix_component() -> None:
    comp_html(f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>{FONTS}
      html,body{{margin:0;background:transparent;overflow:hidden}}
      canvas{{width:100%;height:150px;display:block}}</style></head><body>
      <canvas id="mini" width="90" height="300"></canvas>
      <div style="display:flex;flex-wrap:wrap;gap:5px 8px;justify-content:center;
        padding:6px 8px;font-size:9.5px;color:{DIM};
        font-family:'Rajdhani','Segoe UI',sans-serif">
        <span><i style="display:inline-block;width:8px;height:8px;border-radius:2px;
          background:{CYAN}"></i> A</span>
        <span><i style="display:inline-block;width:8px;height:8px;border-radius:2px;
          background:{GREEN}"></i> C</span>
        <span><i style="display:inline-block;width:8px;height:8px;border-radius:2px;
          background:{ORANGE}"></i> G</span>
        <span><i style="display:inline-block;width:8px;height:8px;border-radius:2px;
          background:#b080ff"></i> T</span>
      </div>
      <script>
      (function(){{
        const cv=document.getElementById('mini'),g=cv.getContext('2d');
        const W=90,H=300;let t=0;
        const cols=['{CYAN}','{GREEN}','{ORANGE}','#b080ff'];
        (function loop(){{
          g.clearRect(0,0,W,H);t+=.045;
          for(let i=0;i<26;i++){{
            const p=i/25,y=14+p*(H-28);
            const a=t+p*Math.PI*4;
            const x1=W/2+Math.sin(a)*22,x2=W/2+Math.sin(a+Math.PI)*22;
            const col=cols[i%4];
            g.strokeStyle=Math.sin(a)>0?'rgba(200,220,245,.5)':'rgba(120,150,190,.2)';
            g.lineWidth=1.4;g.beginPath();g.moveTo(x1,y);g.lineTo(x2,y);g.stroke();
            g.fillStyle=col;
            [[x1,Math.sin(a)],[x2,Math.sin(a+Math.PI)]].forEach(([x,d])=>{{
              g.globalAlpha=d>0?1:.4;g.beginPath();g.arc(x,y,d>0?3.4:2.2,0,7);g.fill();}});
            g.globalAlpha=1;
          }}
          requestAnimationFrame(loop);
        }})();
      }})();
      </script></body></html>""", height=190, scrolling=False)


def wave_component(color: str, kind: str, height: int = 52) -> None:
    comp_html(f"""<!DOCTYPE html><html><head><meta charset="utf-8">
      <style>html,body{{margin:0;background:transparent;overflow:hidden}}
      canvas{{width:100%;height:{height - 8}px;display:block}}</style></head><body>
      <canvas id="w" width="220" height="60"></canvas>
      <script>
      (function(){{
        const c=document.getElementById('w'),g=c.getContext('2d');
        const W=c.width,H=c.height;let t=0;
        const buf=new Array(W).fill(H/2);
        (function loop(){{
          t+=.06;let v;
          if('{kind}'==='hr'){{
            const p=(t%2.4)/2.4;v=H*.55;
            if(p>.1&&p<.16)v=H*.15;
            else if(p>=.16&&p<.2)v=H*.8;
            else if(p>=.2&&p<.26)v=H*.1;
            else if(p>=.26&&p<.34)v=H*.7;
            else v=H*.55+Math.sin(t*2)*3;
          }}else{{
            v=H*.5+Math.sin(t*.7)*H*.22+Math.sin(t*1.7)*6;
          }}
          buf.push(v);buf.shift();
          g.clearRect(0,0,W,H);
          g.strokeStyle='rgba(80,130,190,.18)';
          for(let y=H/3;y<H;y+=H/3){{g.beginPath();g.moveTo(0,y);g.lineTo(W,y);g.stroke();}}
          g.strokeStyle='{color}';g.lineWidth=1.6;
          g.shadowBlur=6;g.shadowColor='{color}';
          g.beginPath();
          buf.forEach((y,i)=>{{i?g.lineTo(i,y):g.moveTo(i,y)}});
          g.stroke();g.shadowBlur=0;
          requestAnimationFrame(loop);
        }})();
      }})();
      </script></body></html>""", height=height, scrolling=False)


def bars_component() -> None:
    comp_html(f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>{FONTS}
      html,body{{margin:0;background:transparent;overflow:hidden}}
      canvas{{width:100%;height:150px;display:block}}</style></head><body>
      <canvas id="hist" width="600" height="170" style="width:100%"></canvas>
      <script>
      (function(){{
        const c=document.getElementById('hist'),g=c.getContext('2d');
        const W=600,H=170,cols=['{CYAN}','{ORANGE}','{GREEN}','#b080ff','{BLUE}'];
        const groups=8,per=7;
        function draw(){{
          g.clearRect(0,0,W,H);
          g.strokeStyle='rgba(80,130,190,.15)';
          for(let y=20;y<H-24;y+=32){{g.beginPath();g.moveTo(0,y);g.lineTo(W,y);g.stroke();}}
          const bw=W/groups;
          for(let i=0;i<groups;i++){{
            for(let j=0;j<per;j++){{
              const seed=Math.sin(i*13.7+j*7.3)*.5+.5;
              const h=12+seed*(H-64);
              const x=i*bw+6+j*(bw-14)/per, y=H-26-h;
              g.fillStyle=cols[j%cols.length];g.globalAlpha=.85;
              g.fillRect(x,y,4,h);
              g.globalAlpha=1;g.fillStyle='#eaf6ff';g.fillRect(x,y-2,4,2);
            }}
            g.globalAlpha=1;g.fillStyle='rgba(140,170,200,.8)';
            g.font='11px Rajdhani';g.textAlign='center';
            g.fillText('Day '+(i*3+1),i*bw+bw/2,H-6);
          }}
        }}
        draw();
      }})();
      </script></body></html>""", height=160, scrolling=False)


# ---------- 顶栏（品牌 + option_menu 导航：组件协议通信，点击可靠） ----------
from streamlit_option_menu import option_menu

PAGE_KEYS = {"OVERVIEW": "overview", "PROMOTER LAB": "promoter",
             "SALIENCY LAB": "saliency", "HISTORY": "history"}

bcol, ncol = st.columns([0.95, 4.05], gap="small", vertical_alignment="center")
with bcol:
    st.markdown(
        f"""<div style="display:flex;align-items:center;gap:12px;">
          <div style="width:34px;height:34px;display:grid;place-items:center;
            border:1px solid rgba(120,180,240,.4);border-radius:7px;
            background:rgba(30,60,100,.35);color:{CYAN};
            font-family:'Orbitron','Rajdhani','Segoe UI',sans-serif;
            font-weight:900;font-size:17px;">🧬</div>
          <div style="font-family:'Orbitron','Rajdhani','Segoe UI',sans-serif;
            font-weight:700;letter-spacing:2.2px;font-size:15.5px;white-space:nowrap;
            color:{TXT};">DNA-ELEMENT<span style="color:{DIM};
            font-weight:500;">FINDER</span></div>
        </div>""",
        unsafe_allow_html=True,
    )
with ncol:
    nav_sel = option_menu(
        None,
        list(PAGE_KEYS),
        icons=["·", "·", "·", "·"],
        orientation="horizontal",
        default_index=0,
        styles={
            "container": {"padding": "0", "background-color": "transparent",
                          "border": "none", "width": "fit-content",
                          "margin": "0", "max-width": "none"},
            "icon": {"display": "none"},
            "nav": {"justify-content": "flex-start", "flex-wrap": "nowrap",
                    "gap": "8px"},
            "nav-item": {"flex": "0 0 auto", "width": "auto"},
            "nav-link": {"font-size": "12.5px", "padding": "9px 16px",
                         "background-color": "rgba(12,22,36,.85)",
                         "color": DIM, "border": f"1px solid {PANEL_BORDER}",
                         "border-radius": "7px",
                         "font-family": "Rajdhani, sans-serif", "font-weight": "600",
                         "letter-spacing": "2px", "margin": "0",
                         "width": "auto", "flex": "0 0 auto",
                         "--hover-color": "rgba(40,80,130,.3)"},
            "nav-link-selected": {"color": "#eaf6ff",
                                  "background-color": "rgba(40,80,130,.45)",
                                  "border": "1px solid rgba(110,170,230,.4)",
                                  "box-shadow": "0 0 14px rgba(60,140,220,.25)"},
        },
    )
page = PAGE_KEYS[nav_sel]


def render_subpage(pg: str) -> None:
    if pg == "promoter":
        st.markdown(
            f"""<div class="panel"><div class="ph"><span class="t">PROJECT INTRO</span>
            <span class="chip ok">COURSE PROJECT</span></div>
            <div class="prose" style="padding:14px;font-family:'Rajdhani';
            color:{TXT};font-size:.92rem;line-height:1.9;">DNA-ElementFinder 是一个人类 DNA
            启动子识别系统：基于 EPDnew v006 启动子注释（hg38，29,598 个 TSS）构建
            59,074 条 300 bp 窗口样本（上游 250 / 下游 50，负链取反向互补），GC 分箱匹配
            采样构建负样本；在按染色体分组的严格划分下对比 k-mer+SVM、k-mer+RF 与 1D CNN
            三类模型，并通过多种子重复、随机划分泄漏对照（E6）与可靠性图保证评价可信。
            <br><br>
            <span style="color:{DIM};">适用范围与局限：仅适用于本项目定义的 300 bp 人类基因组
            窗口（TSS 上游 250 / 下游 50），不适用于其他物种或长度；判定结果受 EPDnew 注释
            完整性、样本组成与模型校准程度影响，输出仅为模型分数，不能替代实验验证，也不构成
            生物学结论。</span>
            </div></div>""",
            unsafe_allow_html=True,
        )
        lt, rt = st.columns([3, 2], gap="medium")
        with lt:
            st.markdown(f'<div class="panel"><div class="ph"><span class="t">DATA & METHODS'
                        f'</span><span class="chip info">PIPELINE</span></div>'
                        f'<div class="prose" style="padding:12px 14px;'
                        f"font-family:'Rajdhani';color:{TXT};font-size:.86rem;line-height:2;\">"
                        '· 数据：EPDnew v006 + UCSC hg38，清洗后 59,074 条（正 29,478 / 负 29,596）<br>'
                        '· 划分：按染色体（chr1-7 训练 / chr8-14 验证 / 其余测试），降低染色体级泄漏<br>'
                        '· 特征：3/4-mer 频率（SVM、RF）；one-hot 编码，N→0.25（CNN）<br>'
                        '· 模型：SVM-RBF、RF-500 树、轻量 1D CNN（3 卷积块，34k 参数）<br>'
                        '· 评价：Acc / Precision / Recall / F1 / ROC-AUC / MCC，3 种子重复</div>'
                        f'</div>', unsafe_allow_html=True)
        with rt:
            st.markdown(f'<div class="panel"><div class="ph"><span class="t">KEY FINDINGS'
                        f'</span></div><div class="prose" style="padding:12px 14px;'
                        f"font-family:'Rajdhani';color:{TXT};font-size:.84rem;line-height:1.9;\">"
                        '· CNN（E5）六项指标全面领先：MCC 0.5855 / AUC 0.8769<br>'
                        '· 随机划分全线虚高（ΔMCC +0.044 ~ +0.065）<br>'
                        '· RF 校准较好（ECE 0.031 ~ 0.052），CNN 略偏乐观（ECE 0.049）<br>'
                        '· k-mer 基线主要依赖 CpG/GC 组成（A 组归零），CNN 在组成对齐后仍保持判别力</div></div>',
                        unsafe_allow_html=True)

        bench = load_metrics_table()
        bench_rows = "".join(
            f"<tr><td>{r['model']}</td>"
            f"<td class='num'>{r['Accuracy']:.4f}</td>"
            f"<td class='num'>{r['Precision']:.4f}</td>"
            f"<td class='num'>{r['Recall']:.4f}</td>"
            f"<td class='num'>{r['F1']:.4f}</td>"
            f"<td class='num'>{r['ROC-AUC']:.4f}</td>"
            f"<td class='num'>{r['MCC']:.4f}</td></tr>"
            for _, r in bench.iterrows()
        )
        st.markdown(
            f'<div class="panel"><div class="ph"><span class="t">MODEL BENCHMARK</span>'
            f'<span class="chip ok">SEED 42 · CHROMOSOME · TEST 18,824</span></div>'
            f'<table class="bench"><thead><tr><th>模型</th><th class="num">Accuracy</th>'
            f'<th class="num">Precision</th><th class="num">Recall</th><th class="num">F1</th>'
            f'<th class="num">ROC-AUC</th><th class="num">MCC</th></tr></thead>'
            f'<tbody>{bench_rows}</tbody></table></div>',
            unsafe_allow_html=True)

        ablation_panel = ablation_panel_html()
        if ablation_panel:
            st.markdown(ablation_panel, unsafe_allow_html=True)
    elif pg == "saliency":
        st.markdown(
            f"""<div class="panel"><div class="ph"><span class="t">SALIENCY METHOD</span>
            <span class="chip warn">CNN ONLY</span></div>
            <div class="prose" style="padding:14px;font-family:'Rajdhani';color:{TXT};
            font-size:.92rem;line-height:1.9;">对 CNN 输出 logit 求输入 one-hot 的梯度，
            取 |∂logit/∂x × x| 对四通道求和得到逐位置重要性。在 OVERVIEW 页完成一次 CNN
            预测后，右栏 SALIENCY ANALYTICS 面板会显示当前序列的逐位置重要性图（绿色区为
            核心启动子 -50..+50）。高贡献位置只作为“模型关注位置”的线索，不等同于真实
            结合位点或已验证的调控基序。</div>
            </div>""",
            unsafe_allow_html=True,
        )
        a, b = st.columns(2, gap="medium")
        with a:
            st.markdown(f'<div class="panel"><div class="ph"><span class="t">FINDINGS · '
                        f'WHERE THE MODEL LOOKS</span></div><div style="padding:12px 14px;'
                        f"font-family:'Rajdhani';color:{TXT};font-size:.84rem;line-height:2;\">"
                        f'· 测试集 18,824 条的重要性集中于核心启动子区 -50..+50，'
                        f'上游 -250..-50 几乎无贡献<br>'
                        '· top500 高分正样本聚合 Logo：全局 G/C 主导，TATA 规范位置出现 '
                        'A 堆积峰<br>· 位置匹配对照下 TATAAA / BRE / Inr 回收均不富集'
                        '（0.59–0.92 倍，配对置换 p<1e-4）</div></div>', unsafe_allow_html=True)
        with b:
            st.markdown(f'<div class="panel"><div class="ph"><span class="t">MOTIF RECOVERY'
                        f'</span><span class="chip warn">NEGATIVE RESULT</span></div>'
                        f'<div style="padding:12px 14px;font-family:\'Rajdhani\';'
                        f'color:{TXT};font-size:.84rem;line-height:2;">'
                        '· 高贡献位置对三种已知核心启动子基序的回收不富集（诚实报告）<br>'
                        '· 与 RF 特征重要性（top5 仍以 CG 开头但权重分散）、A 组组成对齐后 '
                        '3-mer 归零、Logo 证据互洽：<br>'
                        '· 结论：k-mer 基线主要依赖 TSS 邻域的 GC/CpG 组成（A 组归零），'
                        'CNN 在组成对齐后仍保持判别力；两者都不依赖精确共识基序</div></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="panel"><div class="ph"><span class="t">PRECOMPUTED FIGURES'
                    f'</span><span class="chip info">RESULTS / FIGURES</span></div>'
                    f'<div class="prose" style="padding:12px 14px;'
                    f"font-family:'Rajdhani';color:{DIM};font-size:.82rem;line-height:2;\">"
                    '以下为预生成的分析图：典型样本梯度图、top500 高分正样本聚合 Logo、'
                    '基序富集统计（数据源 results/metrics/saliency_motif_summary.json）。'
                    '</div></div>', unsafe_allow_html=True)
        fig_dir = REPO / "results" / "figures"
        figs = [
            ("saliency_examples.png", "典型样本梯度图（核心启动子区贡献集中）"),
            ("logo_saliency.png", "top500 高分正样本聚合 Logo（G/C 主导）"),
            ("motif_enrichment.png", "TATAAA / BRE / Inr 回收倍数（阴性结果）"),
        ]
        available = [(fig_dir / name, cap) for name, cap in figs if (fig_dir / name).exists()]
        if available:
            fig_cols = st.columns(len(available), gap="medium")
            for col, (path, cap) in zip(fig_cols, available):
                with col:
                    st.image(str(path), caption=cap, width="stretch")
        else:
            st.markdown(f'<div class="panel" style="padding:12px 14px;color:{DIM};'
                        'font-family:\'Rajdhani\';">未找到预生成图片，请先运行 '
                        'scripts/saliency_analysis.py。</div>', unsafe_allow_html=True)
    elif pg == "history":
        hdf = pd.DataFrame(st.session_state.history)
        st.markdown(f'<div class="panel"><div class="ph"><span class="t">SESSION HISTORY'
                    f'</span><span class="chip ok">{n_records(len(hdf))}</span></div>'
                    f'</div>', unsafe_allow_html=True)
        if hdf.empty:
            st.markdown(f'<div class="panel" style="padding:14px;color:{DIM};'
                        'font-family:\'Rajdhani\';">本次会话还没有预测记录——回到 OVERVIEW 页'
                        '运行一次预测。</div>', unsafe_allow_html=True)
        else:
            c1, c2, c3 = st.columns(3)
            c1.markdown(f'<div class="hstat"><div class="v">{len(hdf)}</div>'
                        '<div class="l">TOTAL RUNS</div></div>', unsafe_allow_html=True)
            c2.markdown(f'<div class="hstat"><div class="v">'
                        f'{int(hdf["prediction"].sum())}</div>'
                        '<div class="l">PROMOTERS</div></div>', unsafe_allow_html=True)
            c3.markdown(f'<div class="hstat"><div class="v">'
                        f'{hdf["score"].abs().max():.2f}</div>'
                        '<div class="l">MAX |SCORE|</div></div>', unsafe_allow_html=True)
            st.dataframe(hdf.style.format({"score": "{:.4f}"}).map(
                lambda v: f"color: {GREEN}" if v == 1 else f"color: {ORANGE}",
                subset=["prediction"]), width="stretch", hide_index=True,
                height=min(280, 40 + 35 * len(hdf)))
            d1, d2 = st.columns(2)
            d1.download_button("下载历史 CSV", data=hdf.to_csv(index=False).encode("utf-8"),
                               file_name="dna_elementfinder_history.csv", mime="text/csv",
                               width="stretch")
            if d2.button("清空历史", width="stretch"):
                st.session_state.history = []
                st.session_state.last_run = None
                st.rerun()
    st.markdown(f'<div class="disclaimer">{DISCLAIMER}</div>', unsafe_allow_html=True)
    st.markdown('<div class="footer-note">DNA-ELEMENTFINDER · PROMOTER RECOGNITION SYSTEM · '
                f'EPDNEW v006 · HG38 · {datetime.date.today()}</div>', unsafe_allow_html=True)


if page != "overview":
    render_subpage(page)
    st.stop()


# ---------- 输入校验（任何栏都要用） ----------

def validate_input(text: str) -> tuple[list[tuple[str, str]] | None, str | None]:
    """解析当前输入：空输入返回 (None, None)，非法输入返回 (None, 错误信息)。"""
    if not text.strip():
        return None, None
    try:
        return parse_user_input(text), None
    except CliError as exc:
        return None, str(exc)


records, err = validate_input(st.session_state.seq_text)


# ---------- 四栏布局 ----------
c1, c2, c3, c4 = st.columns([2.05, 2.2, 3.05, 1.95], gap="medium")

# ===== 左栏 =====
with c1:
    m = load_metrics_table().iloc[-1]  # E5 CNN
    st.markdown(
        f"""<div class="hero">
          <div class="badge"><span class="dot"></span>MODEL READY · CNN / SVM / RF</div>
          <h1>PROMOTER<br>MAP</h1>
          <div class="sub">HUMAN · HG38 · WINDOW 300 BP</div>
          <div class="note">输入 300 bp 人类基因组窗口，判定是否为启动子。模型基于 EPDnew v006
            （hg38）训练，输出仅为模型分数，不能替代实验验证。</div>
        </div>""",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""<div class="panel">
          <div class="ph"><span class="t">AI ANALYTICS</span><span style="color:{CYAN}">✦</span></div>
          <div class="stats">
            <div class="stat"><div class="v">{m["MCC"]:.2f}</div>
              <div class="l">MCC (TEST, E5)</div></div>
            <div class="stat"><div class="v">{m["ROC-AUC"]:.3f}</div>
              <div class="l">ROC-AUC (TEST)</div></div>
            <div class="stat"><div class="v">59,074</div>
              <div class="l">TRAINING SAMPLES</div></div>
            <div class="stat"><div class="v">300 <small>bp</small></div>
              <div class="l">INPUT WINDOW</div></div>
          </div>
          <ul class="ailist">
            <li><span class="ic">⇄</span><div>PROMOTER PREDICTION
              <div class="d">SVM · RF · 1D CNN 二分类判定</div></div></li>
            <li><span class="ic">∿</span><div>SEQUENCE ANALYTICS
              <div class="d">GC 含量 · 碱基组成读数</div></div></li>
            <li><span class="ic">🔍</span><div>SALIENCY SCAN
              <div class="d">梯度高贡献位置定位（CNN）</div></div></li>
            <li><span class="ic">◎</span><div>LEAKAGE CONTROL
              <div class="d">按染色体划分 · E6 对照</div></div></li>
          </ul>
        </div>""",
        unsafe_allow_html=True,
    )

# ===== 序列输入 + 历史（第 2 栏） =====
with c2:
    st.markdown('<div class="panel"><div class="ph"><span class="t">SEQUENCE INPUT'
                '</span><span class="chip info">FASTA · 300 BP</span></div>'
                '</div>', unsafe_allow_html=True)
    input_mode = st.radio("输入方式", ["粘贴序列 / FASTA", "上传 FASTA 文件"],
                          horizontal=True, label_visibility="collapsed")
    if input_mode == "粘贴序列 / FASTA":
        st.session_state.seq_text = st.text_area(
            "每条 300 bp", value=st.session_state.seq_text, height=150,
            placeholder=">seq1\nATCG...", label_visibility="collapsed")
    else:
        up = st.file_uploader("上传 FASTA", type=["fasta", "fa", "fna", "txt"])
        if up is not None:
            # utf-8-sig 会吞掉 Windows 记事本/PowerShell 常见的 BOM，
            # 否则首行 ">" 不在行首，整段会被当成裸序列而报“非法碱基”。
            st.session_state.seq_text = up.getvalue().decode("utf-8-sig", errors="replace")
    b1, b2 = st.columns(2)
    if b1.button("示例序列", width="stretch"):
        st.session_state.seq_text = ">example_promoter_like\n" + "TATAAA" * 10 + "GCGCCG" * 40
        st.rerun()
    model_name = st.selectbox("模型", ["CNN（推荐，E5）", "SVM", "Random Forest"],
                              label_visibility="collapsed")
    k = None
    if model_name != "CNN（推荐，E5）":
        k = st.selectbox("k-mer", [3, 4], label_visibility="collapsed")
    run = st.button("▶ RUN PREDICTION")

# ===== 执行预测（在 HISTORY 面板渲染之前，保证计数同重跑刷新） =====
if run:
    # 关键：文本框/上传控件的值在 c2 渲染时才写回 session_state，顶层校验读到的是
    # 上一轮的值。这里重新读一次，否则“粘贴后第一次点 RUN”会被误判成空输入而丢失。
    records, err = validate_input(st.session_state.seq_text)
    if err:
        st.session_state.last_run = None
        st.toast(f"输入校验失败：{err}", icon="🚫")
    elif records is None:
        st.toast("请先输入序列或上传 FASTA 文件", icon="⚠️")
    else:
        short = "cnn" if model_name.startswith("CNN") else (
            "rf" if model_name.startswith("Random") else "svm")
        try:
            with st.spinner("MODEL INFERENCE..."):
                kind, model = cached_load_model(short, k)
                scores = predict_scores(records, kind, model)
            preds = (scores >= (0.0 if kind == "svm" else 0.5)).astype(int)
            st.session_state.last_run = {
                "records": records, "scores": scores, "preds": preds,
                "kind": kind, "model": short, "k": k,
                "time": datetime.datetime.now().strftime("%H:%M:%S"),
            }
            now = st.session_state.last_run["time"]
            for (sid, _), score, pred in zip(records, scores, preds):
                st.session_state.history.append(
                    {"time": now, "model": short + (f" k{k}" if k else ""),
                     "id": sid, "score": round(float(score), 4), "prediction": int(pred)})
            st.toast("预测完成", icon="✅")
        except CliError as exc:
            st.toast(f"[错误] {exc}", icon="🚫")

# ===== HISTORY 面板（回到第 2 栏继续渲染） =====
with c2:
    st.markdown('<div class="panel"><div class="ph"><span class="t">HISTORY</span>'
                f'<span class="chip ok">{n_records(len(st.session_state.history))}</span></div>'
                '</div>', unsafe_allow_html=True)
    if st.session_state.history:
        hdf = pd.DataFrame(st.session_state.history)
        h1, h2, h3 = st.columns(3)
        h1.markdown(f'<div class="hstat"><div class="v">{len(hdf)}</div>'
                    '<div class="l">RUNS</div></div>', unsafe_allow_html=True)
        h2.markdown(f'<div class="hstat"><div class="v">{int(hdf["prediction"].sum())}</div>'
                    '<div class="l">PROMOTERS</div></div>', unsafe_allow_html=True)
        h3.markdown(f'<div class="hstat"><div class="v">{hdf["score"].abs().max():.2f}</div>'
                    '<div class="l">MAX |SCORE|</div></div>', unsafe_allow_html=True)
        with st.expander("历史明细 / 下载 / 清空"):
            st.dataframe(hdf.style.format({"score": "{:.4f}"}).map(
                lambda v: f"color: {GREEN}" if v == 1 else f"color: {ORANGE}",
                subset=["prediction"]), width="stretch", hide_index=True,
                height=min(220, 40 + 35 * len(hdf)))
            st.download_button("下载历史 CSV", data=hdf.to_csv(index=False).encode("utf-8"),
                               file_name="dna_elementfinder_history.csv", mime="text/csv",
                               width="stretch")
            if st.button("清空历史", width="stretch"):
                st.session_state.history = []
                st.session_state.last_run = None
                st.rerun()
    else:
        bars_component()
        st.markdown(f'<div class="panel" style="padding:10px 14px;color:{DIM};'
                    'font-size:.8rem;font-family:\'Rajdhani\';">完成一次预测后此处显示'
                    '会话统计。</div>', unsafe_allow_html=True)

# ===== 中栏：螺旋主视觉 + 预测结果 =====
with c3:
    helix_component(height=600)
    if err:
        st.markdown(f'<div class="disclaimer">输入校验失败：{err}</div>',
                    unsafe_allow_html=True)
    last = st.session_state.last_run
    if last:
        recs, scores, preds = last["records"], last["scores"], last["preds"]
        kind, short, k2 = last["kind"], last["model"], last["k"]
        prob_like = kind != "svm"
        st.markdown(f'<div class="panel"><div class="ph"><span class="t">PREDICTION RESULTS'
                    f'</span><span class="chip info">{short.upper()}'
                    f'{f" K{k2}" if k2 else ""} · {last["time"]}</span></div>'
                    '</div>', unsafe_allow_html=True)
        for (sid, seq), score, pred in zip(recs, scores, preds):
            color = GREEN if pred == 1 else ORANGE
            badge = "PROMOTER" if pred == 1 else "NON-PROMOTER"
            stat = seq_stats(seq)
            with st.container(border=True):
                ca, cb = st.columns([2, 3])
                with ca:
                    st.markdown(f'<span class="badge2" style="background:{color};'
                                f'box-shadow:0 0 16px {color}66;">{badge}</span>',
                                unsafe_allow_html=True)
                    st.markdown(f"**{sid}**")
                    st.markdown(f'<span style="font-family:{MONO};color:{CYAN};">'
                                + (f"模型分数 = {score:.4f}</span>" if prob_like
                                   else f"margin = {score:.4f}</span>"),
                                unsafe_allow_html=True)
                    st.caption(f"GC {stat['gc']:.1%} · N {stat['n']} · len {stat['length']}"
                               + ("" if prob_like else " · SVM 决策值，阈值 0"))
                with cb:
                    if prob_like:
                        st.progress(float(score), text=f"模型置信度 {score:.1%}")
                    else:
                        sig = 1 / (1 + np.exp(-score))
                        st.progress(float(sig), text=f"sigmoid(margin) = {sig:.3f}（仅可视化）")
                    spans = "".join(
                        f'<span style="color:{BASE_COLORS.get(b, BASE_COLORS["N"])}">{b}</span>'
                        for b in seq.upper())
                    st.markdown(f'<div class="seqv">{spans}</div>', unsafe_allow_html=True)
        st.caption("说明：CNN / RF 的分数为模型输出的正类概率，SVM 为决策函数 margin（阈值 0），"
                   "均未做生物学校准，不代表真实启动子概率；结果仅供计算分析参考。")
        df = pd.DataFrame({"id": [i for i, _ in recs],
                           "length": [len(s) for _, s in recs],
                           "score": np.round(scores, 4), "prediction": preds})
        st.download_button("⬇ 下载预测结果 CSV",
                           data=df.to_csv(index=False).encode("utf-8"),
                           file_name="dna_elementfinder_predictions.csv", mime="text/csv",
                           width="stretch")

# ===== 右栏 =====
with c4:
    seq_head = ('<div class="ph"><span class="t">SEQUENCE DATA</span>'
                '<span class="chip info">INPUT PREVIEW</span></div>')
    if records:
        st.markdown(f'<div class="panel">{seq_head}</div>', unsafe_allow_html=True)
        stat0 = seq_stats(records[0][1])
        rows = ""
        for b in "ACGT":
            pct = stat0["counts"][b] / stat0["length"] * 100
            grad = (f"linear-gradient(90deg,{BLUE},{CYAN})" if b in "AC"
                    else f"{BASE_COLORS[b]}")
            rows += (f'<div class="crow"><span class="n">{BASE_NAMES[b]}</span>'
                     f'<div class="b"><b style="width:{pct:.0f}%;background:{grad};"></b></div>'
                     f'<span class="p">{pct:.0f}%</span></div>')
        st.markdown(f'<div class="panel"><div class="ph"><span class="t">COMPOSITION'
                    f'</span><span class="chip info">{records[0][0][:16]}</span></div>'
                    f'<div style="padding:10px 14px;" class="comp">{rows}'
                    f'<div class="crow"><span class="n">GC content</span>'
                    f'<div class="b"><b style="width:{stat0["gc"] * 100:.0f}%;'
                    f'background:linear-gradient(90deg,{GREEN},{CYAN});"></b></div>'
                    f'<span class="p">{stat0["gc"] * 100:.0f}%</span></div>'
                    f'<div class="crow"><span class="n">Ambiguous N</span>'
                    f'<div class="b"><b style="width:{stat0["n"] / stat0["length"] * 100:.0f}%;'
                    f'background:{RED};"></b></div>'
                    f'<span class="p">{stat0["n"]}</span></div>'
                    f'</div></div>', unsafe_allow_html=True)

        win = 30
        seq0 = records[0][1].upper()
        if len(seq0) >= win:
            arr = np.frombuffer(seq0.encode("ascii"), dtype=np.uint8)
            flags = ((arr == ord("G")) | (arr == ord("C"))).astype(float)
            gc_win = np.convolve(flags, np.ones(win) / win, mode="valid")
            import plotly.express as px

            fig2 = px.area(x=np.arange(len(gc_win)), y=gc_win,
                           labels={"x": "position (bp)", "y": "GC (30bp)"})
            fig2.update_traces(line_color=CYAN, fillcolor="rgba(79,216,255,.12)")
            st.plotly_chart(dark_plot(fig2, height=180), width="stretch")

        # 迷你螺旋 + 波形
        mh1, mh2 = st.columns(2)
        with mh1:
            mini_helix_component()
        with mh2:
            st.markdown(f'<div style="font-size:10px;letter-spacing:1px;color:{DIM};'
                        'font-family:\'Rajdhani\';">GC OSCILLOSCOPE</div>',
                        unsafe_allow_html=True)
            wave_component(CYAN, "temp")
            wave_component("#ff6a8a", "hr")
    else:
        st.markdown(f'<div class="panel">{seq_head}<div style="padding:12px 14px;color:{DIM};'
                    'font-size:.8rem;font-family:\'Rajdhani\';">输入序列后此处显示碱基'
                    '组成与波形读数。</div></div>', unsafe_allow_html=True)

    sal_head = ('<div class="ph"><span class="t">SALIENCY ANALYTICS</span>'
                '<span class="chip warn">CNN ONLY</span></div>')
    last = st.session_state.last_run
    if last and last["kind"] == "cnn":
        st.markdown(f'<div class="panel">{sal_head}</div>', unsafe_allow_html=True)
        from src.features.onehot import build_onehot_batch
        from src.interpretation.saliency import saliency_importance

        _, model = cached_load_model("cnn", None)
        seq_show = last["records"][0][1]
        imp = saliency_importance(model, build_onehot_batch([seq_show], length=SEQ_LEN))[0]
        import plotly.express as px

        pos = np.arange(SEQ_LEN) - 250
        fig3 = px.bar(x=pos, y=imp, color_discrete_sequence=[CYAN],
                      labels={"x": "position (bp, TSS=0)", "y": "|grad×input|"})
        fig3.add_vrect(x0=-50, x1=50, fillcolor=GREEN, opacity=0.15,
                       annotation_text="core promoter", annotation_font_size=10,
                       annotation_font_color=GREEN)
        st.plotly_chart(dark_plot(fig3, height=230), width="stretch")
        st.markdown(f'<div class="panel" style="padding:8px 14px;color:{DIM};'
                    'font-size:.74rem;font-family:\'Rajdhani\';">首条序列 '
                    f'{last["records"][0][0]} 的逐位置重要性；绿色区为核心启动子。</div>',
                    unsafe_allow_html=True)
    elif last:
        st.markdown(f'<div class="panel">{sal_head}<div style="padding:12px 14px;color:{DIM};'
                    'font-size:.8rem;font-family:\'Rajdhani\';">Saliency 仅支持 CNN'
                    '（SVM/RF 为全局 k-mer 特征）。</div></div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="panel">{sal_head}<div style="padding:12px 14px;color:{DIM};'
                    'font-size:.8rem;font-family:\'Rajdhani\';">运行 CNN 预测后此处显示'
                    'Saliency 扫描图。</div></div>', unsafe_allow_html=True)

st.markdown(f'<div class="disclaimer">{DISCLAIMER}</div>', unsafe_allow_html=True)
st.markdown('<div class="footer-note">DNA-ELEMENTFINDER · PROMOTER RECOGNITION SYSTEM · '
            f'EPDNEW v006 · HG38 · {datetime.date.today()}</div>', unsafe_allow_html=True)

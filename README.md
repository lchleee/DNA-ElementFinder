# DNA-ElementFinder

基于机器学习与深度学习的人类启动子（promoter）序列识别工具：以 EPDnew v006 实验验证 TSS 与 UCSC hg38 参考基因组构建数据集，系统对比 k-mer + SVM / Random Forest 与轻量级 1D CNN 三类模型，并提供 CLI 与 Web 两种预测入口及 Saliency 可解释性分析。

![DNA-ElementFinder Web 界面演示](docs/assets/demo.gif)

## 项目解决的问题

启动子是基因转录起始的核心调控区域，其序列识别是功能基因组学的基础任务。本项目回答三个问题：

1. 在同一起始数据上，传统机器学习（k-mer 频率 + SVM/RF）与轻量级 1D CNN 的性能差距有多大；
2. 评价协议（按染色体划分 vs 随机划分）对结论的影响有多大——即数据泄漏会系统性高估多少；
3. 模型实际依据什么做判断——是 CpG/GC 组成，还是 TATA、Inr 等精确共识基序（Saliency 与 Motif 回收给出可解释性证据，含阴性结果）。

## 核心功能

- **一键复现**：`scripts/run_all_experiments.py` 主实验 34 步；加 `--with-ablation` 追加 A/B 消融 12 步（共 46 步）
- **三种预测模型**：SVM（RBF）、Random Forest（k-mer 频率特征）、PromoterCNN（3 卷积块，34,017 参数，CPU 约 147s 完成训练）
- **CLI 预测工具**：FASTA 输入、六类非法输入校验、CSV 结果输出、模型缺失友好提示
- **Web 工作台**：Streamlit 四栏界面，集成预测、逐碱基 Saliency 着色、碱基组成统计、会话历史与结果下载；PROMOTER LAB 底部含 ABLATION & VALIDATION 面板（A/B 三种子、真泄漏对照、GC 分箱统计，均从汇总 JSON 动态读取）
- **可解释性分析**：梯度 Saliency 图、聚合序列 Logo、Motif 富集统计（含位置匹配对照）
- **完整的评价体系**：六项指标（Acc/Prec/Rec/F1/AUC/MCC）、多种子稳定性、数据泄漏对照（E6）、可靠性图与 ECE 校准分析
- **自动化测试**：32 个 pytest 用例覆盖 CLI 校验、k-mer 特征、GC 分箱配对、实验命名与真泄漏划分（其中 4 个依赖 `models/`，泄漏划分用例在缺少数据文件时自动跳过）

## 技术栈

| 类别 | 组件 |
| ---- | ---- |
| 语言与环境 | Python 3.11（CPU 训练，无需 GPU） |
| 传统机器学习 | scikit-learn（SVM、Random Forest）、joblib |
| 深度学习 | PyTorch（CPU 版） |
| 数据处理 | Biopython、pandas、NumPy |
| 可视化 | Matplotlib、logomaker、plotly |
| Web 界面 | Streamlit 1.68.0、streamlit-option-menu |
| 测试 | pytest |

完整版本锁定见 [requirements.txt](requirements.txt)。

## 环境要求与安装

- Windows / Linux / macOS，Python 3.11
- 无 GPU 要求，全部实验在 CPU 上完成

```bash
# 1. 创建虚拟环境（以 conda 为例）
conda create -n dna-ef python=3.11
conda activate dna-ef

# 2. 安装依赖（PyTorch 使用 CPU 版索引）
pip install -r requirements.txt
# 若 CPU 版 torch 未被上面命令正确安装，请单独执行：
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## 数据获取与预处理

原始数据体积大且需核对再分发许可，**不入仓库**，按以下方式获取后放入 `data/raw/`：

```bash
mkdir -p data/raw/genome/chroms

# 1. EPDnew 人类启动子注释（1.1 MB，CC BY 4.0）
curl -o data/raw/Hs_EPDnew_006_hg38.sga \
  https://epd.expasy.org/ftp/epdnew/H_sapiens/006/Hs_EPDnew_006_hg38.sga

# 2. UCSC hg38 参考基因组（938 MB，支持断点续传）
curl -C - -o hg38.chromFa.tar.gz \
  https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.chromFa.tar.gz
tar -xzf hg38.chromFa.tar.gz && mv chroms/*.fa data/raw/genome/chroms/
```

预处理（正样本 -250/+50 共 300 bp 窗口，负链取反向互补；负样本按 GC 分箱配对：箱宽 0.02、同箱不足时向两侧容差 ±2 箱借，仍无候选者随机回填并记录未匹配率；去重清洗；chr1-7 训练 / chr8-14 验证 / 其余测试）：

```bash
python -m src.data.preprocess
```

产出 `data/processed/dataset.tsv`（59,074 条：正 29,478 / 负 29,596）、划分清单、GC 分布图与构建日志。仓库中已附带按染色体划分的 train/val/test FASTA，可跳过数据构建直接训练。

## 模型训练

```bash
# 传统 ML（E1-E4）：--model svm|rf，--k 3|4
python -m src.training.train --model svm --k 4 --seed 42
python -m src.training.train --model rf  --k 3 --seed 42

# 1D CNN（E5）
python -m src.training.train_cnn --seed 42

# 主实验 34 步（数据构建 + 30 次训练 + 3 项分析；可解释性一步含 RF 特征重要性）
python scripts/run_all_experiments.py
# 再追加 seed 42 的 A/B 消融 12 步，共 46 步
python scripts/run_all_experiments.py --with-ablation
# 已有 dataset.tsv 时：python scripts/run_all_experiments.py --skip-data

# 论文 5.6 的 RF 特征重要性（已含在 run_all 的可解释性步骤内；也可单独重跑，只读 E3/E4 模型）
python scripts/rf_feature_importance.py

# 也可以手动跑论文 5.8 节的 A/B 消融实验
python scripts/build_ablation_data.py          # 二核苷酸重排数据集 + 固定训练规模划分
python -m src.training.train --model svm --k 3 --seed 42 --split dinuc --dataset data/processed/dataset_dinuc.tsv
python -m src.training.train_cnn --seed 42 --split dinuc --dataset data/processed/dataset_dinuc.tsv
python -m src.training.train --model svm --k 3 --seed 42 --split fixed
python scripts/summarize_ablation.py

# A/B 多种子（在 seed 42 之外补 7/2026，然后重新汇总）
foreach ($s in 7,2026) {
  foreach ($m in "svm","rf") { foreach ($k in 3,4) {
    python -m src.training.train --model $m --k $k --seed $s --split dinuc --dataset data/processed/dataset_dinuc.tsv
    python -m src.training.train --model $m --k $k --seed $s --split fixed
  }}
  python -m src.training.train_cnn --seed $s --split dinuc --dataset data/processed/dataset_dinuc.tsv
  python -m src.training.train_cnn --seed $s --split fixed
}
python scripts/summarize_ablation.py

# L 组真泄漏对照（固定测试子集与训练规模，只改变训练池是否含测试染色体；E1—E5）
python scripts/build_leak_control.py
python -m src.training.train --model svm --k 3 --seed 42 --split fixed_noleak
python -m src.training.train --model svm --k 3 --seed 42 --split fixed_leak
python -m src.training.train --model svm --k 4 --seed 42 --split fixed_noleak
python -m src.training.train --model svm --k 4 --seed 42 --split fixed_leak
python -m src.training.train --model rf --k 3 --seed 42 --split fixed_noleak
python -m src.training.train --model rf --k 3 --seed 42 --split fixed_leak
python -m src.training.train --model rf --k 4 --seed 42 --split fixed_noleak
python -m src.training.train --model rf --k 4 --seed 42 --split fixed_leak
python -m src.training.train_cnn --seed 42 --split fixed_noleak
python -m src.training.train_cnn --seed 42 --split fixed_leak
python scripts/summarize_leak_control.py
```

训练产物：模型文件在 `models/`（已被 .gitignore 排除，需自行训练生成），指标 JSON 在 `results/metrics/`，曲线与 ROC 图在 `results/figures/`。random/dinuc/fixed 运行的模型与指标文件名带对应 split 后缀，例如 `svm_k3_seed42_random.joblib` 与 `E1_svm_k3_seed42_random.json`。`results/metrics/rf_feature_importance.json` 由 `scripts/rf_feature_importance.py` 从 E3/E4 模型直接导出（3-mer/4-mer 各 top20，论文 5.6 的 RF 证据），重跑数值不变。

## FASTA 预测示例

输入 FASTA 中每条序列必须为 300 bp（对应 TSS 上游 250 / 下游 50 的预测窗口）：

```bash
# 使用 CNN 模型预测并输出 CSV
python main.py predict --input queries.fasta --model cnn --output result.csv

# 使用 SVM 4-mer 模型（SVM 输出 margin 分数，阈值 0；RF/CNN 输出概率，阈值 0.5）
python main.py predict --input queries.fasta --model svm --k 4
```

输出 CSV 包含 `id,length,score,prediction` 四列。程序对文件不存在、空文件、非法碱基、长度不等于 300 等场景给出明确错误提示；模型文件缺失时会附上对应训练命令。

## Web 页面启动方式

```bash
streamlit run app.py --server.port 8601
```

浏览器访问 `http://localhost:8601`。页面包含工作台（序列输入、三模型预测、逐碱基着色、历史记录）、PROMOTER LAB（数据与方法说明）、SALIENCY LAB（可解释性方法与结论）等区域，每页附使用免责声明。**完整操作说明（输入规范、分数解读、常见提示）见 [docs/界面使用说明.md](docs/界面使用说明.md)。**

## 实验结果

测试集（按染色体划分，seed 42，18,824 条样本）：

| 实验 | 模型 | Accuracy | F1 | ROC-AUC | MCC |
| ---- | ---- | ---- | ---- | ---- | ---- |
| E1 | SVM + 3-mer | 0.7368 | 0.7303 | 0.8119 | 0.4739 |
| E2 | SVM + 4-mer | 0.7538 | 0.7460 | 0.8303 | 0.5083 |
| E3 | RF + 3-mer | 0.7310 | 0.7232 | 0.8060 | 0.4626 |
| E4 | RF + 4-mer | 0.7311 | 0.7254 | 0.8042 | 0.4624 |
| **E5** | **1D CNN** | **0.7923** | **0.7970** | **0.8769** | **0.5855** |

主要结论：

- **CNN 六项指标全面领先**：E5 的 Accuracy 0.7923、Precision 0.7779、Recall 0.8171、F1 0.7970、ROC-AUC 0.8769、MCC 0.5855 均高于最佳传统基线 E2（0.7538 / 0.7686 / 0.7246 / 0.7460 / 0.8303 / 0.5083）；多种子（42/7/2026）下 E5 MCC 0.5992±0.0164，下界仍高于全部传统基线均值
- **评价协议分解（E6 + B 组）**：随机划分相对按染色体划分全线虚高，同种子配对下 ΔMCC 在 +0.044 ~ +0.065 之间（E1 最小、E5 最大）；B 组固定测试集与训练规模（`--split fixed`），但训练池只来自 chr1–14、不含测试染色体位点，三种子 ΔMCC 均值降到 |ΔMCC| ≤ 0.0061，说明差值不由训练池构成解释；泄漏与数据量仍未分离
- **组成匹配消融（A 组，3 种子）**：负样本改为二核苷酸重排（组成与 GC 完全相同）后，3-mer 模型 MCC 归零，4-mer 降至 0.4620 / 0.3603（多种子均值），CNN 反而升至 **0.6860±0.0083**（ΔMCC +0.0868±0.0159）——k-mer 模型主要依赖组成，CNN 依赖序列组织与位置结构（`results/metrics/summary_ablation.json`）
- **L 组真泄漏对照**：固定 5,000 条测试子集与 23,923/16,327 的训练/验证规模，仅让训练池加入测试染色体上的 6,126 条非测试窗口，五组 ΔMCC 为 −0.004 ~ +0.020（均值 +0.010）——染色体级泄漏本身只值约 1 个 MCC 点，E6 的 +0.044~+0.065 虚高主要来自训练数据量与测试集构成（`results/metrics/summary_leak_control.json`）
- **校准差异**：RF 概率校准较好（ECE 0.031—0.052），CNN 0.0485，整体仍偏乐观，直接当概率使用会高估置信度
- **可解释性（含阴性结果）**：GC 分箱配对后 RF 特征重要性 top5 仍以 CG 二核苷酸开头（3-mer GCG 0.0455、CGC 0.0415，4-mer CGCG 0.0222），但重要性明显分散；Saliency 重要性集中于 TSS 邻域 -50..+50；位置匹配对照下 TATAAA/BRE/Inr 三种已知基序均不富集（0.59—0.92 倍；配对置换检验 p<1e-4，方向为负），而 Fisher 检验显示三者在正样本窗口中确实更常见（OR 1.09—1.79，p≤0.006）——基序存在，但模型不依赖它们。A 组进一步表明，依赖 CpG/GC 组成的主要是 k-mer 基线，CNN 在组成对齐后仍保持判别力

完整图表见 `results/figures/`（合并 ROC、训练曲线、可靠性图、Saliency 示例、Logo、Motif 富集），指标数据见 `results/metrics/`，实验过程详情见 [docs/devlog.md](docs/devlog.md)。

## 已知限制

1. **模型文件不入仓库**（RF 单个约 240 MB），使用 CLI 或 Web 前需先执行训练
2. **GC 残差大幅缩小（0.081 → 0.011）**：负样本按 GC 分箱配对（箱宽 0.02、容差 ±2 箱、候选池 120 倍），同箱匹配 28,434、容差匹配 395、随机回填 769/29,598（2.60%）；负样本 GC 均值 0.6006 vs 正样本 0.6119，中位数 0.6133 vs 0.6233，配对 |ΔGC| 均值 0.017。仍有 2.60% 高 GC 启动子找不到同 GC 背景序列，这部分残差如实保留并记录（见 `results/metrics/dataset_stats.json` 的 `gc_matching`）
3. **CNN 校准偏差**：输出概率整体偏高（ECE 0.0485），实际部署建议提高判定阈值或做温度缩放
4. **E6 膨胀量混合因素**：随机划分同时使训练集翻倍并引入同染色体近邻；B 组固定训练规模且训练池不含测试染色体（ΔMCC≈0），新增的真泄漏两臂对照把同染色体近邻的贡献量化到均值 +0.010 MCC——因此 E6 的 +0.044~+0.065 主要来自训练数据量与测试集构成，染色体级泄漏不是主因，但“泄漏与数据量”仍未在单一实验中完全分离
5. **界面技术债**：5 处 canvas 组件依赖 Streamlit 已标记弃用的 `st.components.v1.html` API，requirements.txt 锁定 streamlit==1.68.0，迁移方案见 devlog 待办
6. 仅支持人类 hg38 的 300 bp 窗口输入，未做多物种或可变窗口泛化

## 参考文献与数据来源

- **EPDnew 数据库**：Dreos R, et al. Eukaryotic promoter database. *Nucleic Acids Research*（hsEPDnew v006，29,598 个启动子，GRCh38/hg38，CC BY 4.0 许可）。下载：<https://epd.expasy.org/ftp/epdnew/H_sapiens/006/>
- **参考基因组**：UCSC hg38（GRCh38，GCA_000001405.15）。下载：<https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/>
- **对比工具**：iPromoter-2L（多物种启动子识别工具，用于论文讨论对比）
- **工具链**：scikit-learn、PyTorch、Streamlit、Biopython、logomaker 等版本信息见 requirements.txt

## 许可证

本项目代码以 [MIT License](LICENSE) 发布。所引用的 EPDnew 数据遵循 CC BY 4.0 许可，使用时须注明出处；UCSC 基因组数据的许可说明见其官方页面。

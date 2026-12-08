# DNA-ElementFinder 开发日志

## 2026-12-08：界面排版优化（层次 / 语义色 / 字号）

- `app.py` 全局样式：面板改为渐变底 + 柔和描边 + 阴影，面板间距 16→22px；面板头 padding 10/14→12/16，
  标题 11.5→12px；正文中文字体回退到 `Segoe UI / Microsoft YaHei`（原来内联 `Rajdhani` 无 CJK 字形，
  会回退成衬线）；表格字号 12.5→13px、数字列 12.5px + `tabular-nums`。
- 新增语义色类 `.d-pos/.d-neg/.d-warn/.d-dim`：性能提升绿、下降红、泄漏/警示橙、中性灰。
- ABLATION & VALIDATION 面板重构为“4 张指标卡 + 双栏紧凑表”：
  卡片（A 组 3-mer 归零 / A 组 CNN 0.6860±0.0083 / 真泄漏平均 ΔMCC +0.0099 / GC 未匹配率 2.60%），
  下方左右各一张 4 列表（A/B 与真泄漏），GC 分箱统计收成底部一行；窄屏 1100px 以下卡片 2 列、表格单列。
- 验证：`AppTest` 四页 0 异常、渲染 CSS 括号 88/88 平衡、`pytest` 32 passed；端口 8601 已重启。
- **按截图返工**：①页面内容限宽 1360px 居中（原来宽屏下拉满整屏，行太长、卡片空荡）；
  ②PROMOTER LAB 重排为“简介 → 数据/结论两栏 → 全宽基准表 → 消融面板”，
  消除左栏下方大片空白；③基准表补全六项指标（Acc/Prec/Rec/F1/AUC/MCC）填满整宽；
  ④数字字体从 Orbitron 换成 Share Tech Mono（Orbitron 的几何数字在小字号下像方框）。
- 新增 `docs/界面使用说明.md`：启动方式、四页导航、输入规范（300 bp / ACGTN / 多条 / BOM）、
  分数解读（CNN/RF 概率阈值 0.5、SVM margin 阈值 0）、结果与历史 CSV、消融面板口径、
  常见错误提示与模型训练命令；README 的 Web 章节加链接。

## 2026-12-08：补测试与清路径

- 新增 `tests/test_pipeline.py`（14 个用例，总数 18→32）：
  - GC 分箱配对：同箱优先、相邻箱容差、无候选随机回填、候选不重复、候选耗尽返回 −1；
  - 屏蔽区查询：预计算 `starts` 与默认路径结果一致；
  - RF 特征重要性：排序、top 截断、小数位、维度校验；
  - 实验命名：`experiment_tag()` 只带一次 split 后缀（防 `E1_random_..._random` 回归）；
  - 泄漏划分：两臂共享 5,000 条测试子集、训练/验证固定 23,923/16,327、无泄漏臂训练集不含测试染色体、
    泄漏臂测试染色体窗口数与 `leak_control_data_stats.json` 一致（缺数据时自动跳过）。
- `src/training/train.py`：把文件名拼接抽成 `split_suffix()` / `experiment_name()` / `experiment_tag()`，
  主流程调用同一函数，测试直接覆盖命名规则。
- `scripts/run_ablation_rest.cmd`：去掉写死的 `D:\学习\...` 与 `D:\conda_envs\...`；改为按脚本位置
  推导仓库根（`%~dp0..`），解释器用 `%PYTHON%` 或 PATH 里的 `python`，并在开跑前用
  `import sklearn, torch` 做依赖检查（缺依赖/命中商店版占位符时给出中文提示并 exit 1）。
  文件改为 ASCII + CRLF，避免 cmd 在 UTF-8/GBK 下解析中文注释出错。
- `app.py` 数字审计：测试集 18,826→18,824；基序 fold 0.76–1.10→0.59–0.92（补“配对置换 p<1e-4”）；
  “GC 残差”与“模型依赖 GC/CpG 组成”改为“GC 分箱后残差 0.011；k-mer 基线依赖组成（A 组归零），
  CNN 在组成对齐后仍保持判别力”；“杜绝同源泄漏”→“降低染色体级泄漏”；“CNN 偏乐观”→“略偏乐观”。
  用 Streamlit `AppTest` 跑通 OVERVIEW / PROMOTER LAB / SALIENCY LAB / HISTORY 四个页面（0 异常）。
- `app.py` 新增 **ABLATION & VALIDATION** 面板（PROMOTER LAB 页底部）：三个区块全部从
  `summary_ablation.json` / `summary_leak_control.json` / `dataset_stats.json` 读取——
  A/B 三种子均值±std、真泄漏两臂对照、GC 分箱配对统计；任一文件缺失时自动隐藏对应区块，
  不写死任何数字。`AppTest` 验证面板内容（含 0.4739 / 0.6860 / +0.0099 / 2.60%）正常渲染。

## 2026-12-08：定稿三项——基序统计检验、A/B 多种子、B 组真泄漏对照

- **基序富集加统计检验**（`scripts/saliency_analysis.py`）：对“模型高贡献位置命中率 vs 位置匹配对照命中率”
  做配对符号翻转置换检验（10,000 次，正态近似 95% CI），对“正/负样本窗口内是否含基序”做 Fisher 精确检验
  （Woolf 95% CI），结果写入 `saliency_motif_summary.json`。结论：三种基序 fold 0.588 / 0.916 / 0.842
  （均 < 1，置换 p < 1e-4，方向为负），而 Fisher OR 分别为 1.79 / 1.63 / 1.09（p ≤ 0.006）——
  基序在正样本中确实更常见，但模型的高贡献位置并不优先落在它们上面，阴性结论有了统计支撑。
- **A/B 多种子**：补跑 seeds 7/2026 的 dinuc 与 fixed（20 次训练）；`summarize_ablation.py` 改为
  3 种子均值±std（保留逐种子明细与 raw）。A 组：3-mer 归零、4-mer 0.4620 / 0.3603、CNN 0.6860±0.0083；
  B 组三种子 |ΔMCC| ≤ 0.0061。
- **B 组真泄漏对照**：新增 `scripts/build_leak_control.py`——从标准测试集随机抽 5,000 条固定为测试集，
  训练/验证固定 23,923/16,327；无泄漏臂训练池只含 chr1—14，泄漏臂训练池含测试染色体
  （chr15+）上的 6,126 条非测试窗口。`train.py` / `train_cnn.py` 新增 `fixed_noleak` / `fixed_leak`
  两个 split，新增 `scripts/summarize_leak_control.py` 输出 `summary_leak_control.json`。
  结果：ΔMCC 从 −0.0043（E1）到 +0.0197（E4），均值 **+0.0099**——染色体级近邻泄漏只值约 1 个 MCC 点，
  E6 的 +0.044~+0.065 虚高主要不是它。
- 文档：README 补“A/B 多种子”“真泄漏对照”命令块与三条结论；论文 docx/PDF 未改。

## 2026-12-07：GC 分箱配对重做（负样本重建 + 全量重跑）

- **动机**：旧实现是“按 GC 升序贪心 + 高 GC 尾部随机回填”，23.75%（7,031/29,598）正样本走回填，
  负样本 GC 均值 0.531 vs 正样本 0.612（差 0.081），“模型依赖 GC 组成”无法排除。
- **实现**（`src/data/preprocess.py` 新增 `assign_negatives_by_gc`）：
  - 正负样本按 GC 分箱（箱宽 0.02，50 箱），箱内随机一一配对；
  - 同箱候选不足时按距离向两侧逐箱扩展，容差 ±2 箱；
  - 仍无候选者从未用候选随机回填，逐染色体记录未匹配率；
  - 候选池 = 正样本数 × 120（`config.yaml` 新增 `negative_candidate_multiplier`）；`masked()`
    的区间起点改为每染色体预计算一次，避免每个候选重建列表（同一构建从数分钟降到 88 s）；
  - `dataset_stats.json` 新增 `gc_matching`（params / overall / per_chromosome），记录同箱、容差、
    回填数量、未匹配率、配对 |ΔGC| 均值/P90 与容差分布。
- **结果**：59,074 条（正 29,478 / 负 29,596）；同箱 28,434 / 容差 395 / 随机回填 769（**2.60%**，
  旧 23.75%）；负样本 GC 均值 **0.6006** vs 正样本 **0.6119**（差 **0.011**，旧 0.081）；
  配对 |ΔGC| 均值 0.017、P90 0.013。
- **全量重跑**：`run_all_experiments.py --skip-data --with-ablation`（45 步：33 步主实验 + 12 步 A/B），
  耗时 77 min，模型、指标 JSON、ROC/可靠性/Saliency 图、基序富集与 RF 特征重要性全部按新数据集重算。
- **结果变化**（旧 → 新）：E1 MCC 0.5330→0.4739、E2 0.5560→0.5083、E3 0.5210→0.4626、
  E4 0.5143→0.4624、E5 0.6022→0.5855（多种子 0.6280±0.0230→0.5992±0.0164）；E6 的 ΔMCC
  由 +0.048~+0.107（seed42 配对）收窄到 +0.044~+0.065（JSON 三种子均值口径为 +0.044~+0.056）；
  A 组不变（正样本未动，3-mer 仍归零、CNN 0.6776）；
  基序富集 TATAAA 0.873→0.588、BRE 1.102→0.916、Inr 0.834→0.842；E5 的 ECE 0.0884→0.0485。
  即 GC 残差消除后任务变难、k-mer 模型掉得最多（约 −0.05 MCC），CNN 掉得最少（−0.017）。
- **未做**：论文 docx/PDF 未改（本机 Word 的 PDF 导出不可用）；新旧指标对照与论文待改数字见
  `工作记录_20261207_GC分箱重做.md`。

## 2026-12-07：补齐 rf_feature_importance.json 生成脚本

- 新增 `src/interpretation/feature_importance.py`：把 `RandomForestClassifier.feature_importances_`
  （长度 4^k，顺序同 `kmer_vocab`）映射回 k-mer 字符串，按重要性降序取 top-N；并列时按词表顺序稳定排序。
- 新增 `scripts/rf_feature_importance.py`：读取 E3/E4 已训练的 seed 42 RF 模型，导出
  `results/metrics/rf_feature_importance.json`（键 `k3`/`k4`，各 top20，重要性保留 6 位小数）。
  支持 `--seed` / `--split` / `--k` / `--top` / `--output`；模型缺失时打印对应训练命令。
- 重跑结果与仓库中已提交的 JSON **逐字节一致**（SHA256 `08413248…`，`git diff` 为空），
  即论文 5.6 的 top-5（3-mer GCG 0.075244…，4-mer CGCG 0.032182…）可由仓库模型复现。
- `scripts/run_all_experiments.py`：把 RF 特征重要性并入“可解释性”步骤（与 `saliency_analysis.py`
  串行），一个步骤允许包含多条命令。**主实验仍为 34 步、`--with-ablation` 仍为 46 步**，
  与论文 §6.4 和附录 1 的 34 步口径保持一致；`--dry-run` 会标注该步“含 2 条命令”。
- 未改论文：论文 §6.4 的 34 步表述无需变动；论文 5.6 的数值本来就来自该 JSON，重跑不改变数值。
- 实现细节：加载模型后强制 `n_jobs=1` 再取 `feature_importances_`——`n_jobs=-1` 会走
  joblib/multiprocessing 管道，在无命名管道权限的受限环境下报 `PermissionError`；单进程求和顺序与
  并行版一致，数值不变。该脚本只读模型、不重新训练，秒级完成。

## 2026-12-07：随机命名、模型路径、34 步口径与训练耗时统一

- `src/training/train.py`：`tag` 只保留一个 split 后缀（随机划分生成 `E1_svm_k3_seed42_random.json`，不再生成
  `E1_random_svm_k3_seed42_random.json`）；`experiment` 字段仍保留 `E1_random` 以便区分；模型路径继续带 `_random`。
- `src/training/train_cnn.py`：`--subset` 试跑写到 `cnn_seed42_trialN.pt`，不再覆盖正式 `cnn_seed42.pt`；
  `dataset_file` 按 `--dataset` 实际记录；`experiment` 对 dinuc/fixed 分别记为 `E5_dinuc`/`E5_fixed`。
- `scripts/summarize_ablation.py`：优先读单后缀文件名，兼容旧的 `E1_dinuc_svm_k3_seed42_dinuc.json` 双后缀文件。
- `scripts/run_all_experiments.py`：新增 `--with-ablation`，在 34 步主实验后追加 12 步 A/B（数据构建 + 10 次训练 + 汇总），
  共 46 步；默认行为不变。
- 8 个 random/A-B JSON 的元数据已修正：random 的 `model_path` 改为带 `_random` 的期望路径；CNN dinuc/fixed 的
  `experiment`/`dataset_file` 改正；trial2000 的 `model_path` 改为 `cnn_seed42_trial2000.pt`。
  random 模型文件本身未随仓库分发，需要时按修复后的命名重跑生成。
- 论文表 5-2 的训练耗时统一为仓库 JSON 实测值：14.4 / 165.3 / 7.4 / 8.0 / 146.8 s；§5.2 的
  “15.8→47.1”“5.1/7.1”及比例句同步改写，并注明训练耗时为单次实测、受后台负载影响。

## 2026-12-07：三处硬伤修复（B 组表述 / GC 匹配 / 基序正则）

### 1. B 组“固定训练规模”对照
- 事实：`build_ablation_data.py` 的 `pool` 先排除全部 test id；按染色体划分的 test 是 chr15—chr22/X/Y 的全部 18 826 条，
  因此 pool 只剩 chr1—chr14 的 40 249 条，train/val 不含任何测试染色体位点。
- 处理：不改数据与指标；改写论文 5.8.2、5.4、7.1、7.2(3)、摘要、表 5-9 题注/表头与 README，
  明确 B 组是“非测试染色体内部的 train/val 重排”，只能说明 E6 差值不由训练池构成解释，泄漏与数据量仍未分离。

### 2. 负样本 GC 匹配
- 事实：`preprocess.py` 实现的是“按 GC 升序的贪心匹配”，候选耗尽时 break，剩余高 GC 正样本随机回填；
  全部 29 598 条正样本中 7 031 条（23.75%）走回填，chr1 为 582/2 923（19.9%）。原论文“分位数配对”表述不实。
- 处理：不改数据集与模型；改写论文 3.3、3.4、7.1、7.2(1)、摘要，报告真实算法与回填比例；
  README、`config.yaml`（删除未使用的 `gc_match_tolerance`）与 `preprocess.py` 注释同步。

### 3. 基序正则
- 修正：Inr 第 5 位 `A` → `[AT]`（W）；BRE 第 3 位 `[GC]` → `[AG]`（R）。
- 重跑 `scripts/saliency_analysis.py`：TATAAA 0.873 不变，BRE 1.103→1.102，Inr 0.762→0.834，
  阴性结论仍成立（0.83—1.10）。Inr 正/负频率 0.430/0.536 → 0.713/0.774；BRE 0.498/0.221 → 0.374/0.177。
- 同步更新表 5-6、图 5-6、§5.6、摘要与 README。

### 论文排版
- docx 定点修订后用 Word 重新导出 PDF；静态目录页码按 Word 实测页号回填。现 38 页（正文 33 页），页码与目录一致。
- 表 4-1 重排：9 行单元格统一为 15 pt 固定行距、段前/段后 0、水平/垂直居中、0.72 cm 行高；
  列宽 3.2/8.8/4.0 cm，表宽 16.0 cm；表头重复、三线表边框统一。重排前后均为 38 页，目录页码不变。

## 待办 / 已知技术债（答辩后处理）

- [ ] **`st.components.v1.html` 弃用迁移**：界面共 5 处 canvas 组件（主螺旋、迷你螺旋、双波形、历史柱状图）依赖该 API。Streamlit 日志持续提示 `will be removed after 2026-06-01`；当前 1.68.0 仍可用、功能正常，仅日志告警，故**答辩期间不迁移**。
  - 迁移时需改用 `st.html(..., unsafe_allow_javascript=True)`，并把组件内 `html,body{...}`、`canvas{...}`、`.callout`/`.pill` 等全局选择器改为唯一前缀的作用域样式（否则会污染主页面），随后回归 OVERVIEW / PROMOTER LAB / SALIENCY LAB / HISTORY 四页。
  - 现状兜底：`requirements.txt` 已锁定 `streamlit==1.68.0`（本项目实测版本），避免重装环境时拉到移除该 API 的版本。

## 2026-12-07：论文补充 A/B 两组消融实验

### A 组：负样本二核苷酸重排（组成完全匹配）
- 生成方式：对每条正样本做 Altschul-Erickson 二核苷酸重排作为其负样本（scripts/build_ablation_data.py），
  正负样本 GC 均值/中位数/90 分位完全一致（0.6119/0.6233/0.7633），同一正负对划入同一子集。
- 结果（seed 42）：E1 0.5330→0.0000、E2 0.5560→0.4620、E3 0.5210→0.0000、E4 0.5143→0.3646、E5 0.6022→0.6776。
  即 3-mer 模型在组成对齐后完全失效，4-mer 保留部分能力，CNN 不降反升。
- 论文对应：新增 5.8.1 节与表 5-8；修正 5.6 节“模型依赖 GC 组成”的适用范围（限定于 k-mer 基线）。

### B 组：固定训练规模的划分对照
- 划分方式：测试集与按染色体划分一致（18 826 条），训练集从 40 249 条非测试序列中随机取 23 923 条
  （与染色体划分训练规模相同，且包含测试染色体其余位点），验证集 16 326 条（split_fixed.tsv）。
- 结果：ΔMCC 分别为 +0.0009 / −0.0001 / +0.0023 / −0.0001 / −0.0124，ΔAUC ≤ 0.005。
- 结论：E6 的 0.048—0.107 虚高主要来自训练集翻倍，染色体级泄漏影响 ≤ 0.013 MCC。
- 论文对应：新增 5.8.2 节与表 5-9；改写 5.4、7.1、7.2(3) 的解释，摘要同步更新。

### 代码改动
- src/training/train.py、train_cnn.py 增加 --dataset 与 dinuc/fixed 两种 --split；
- 新增 scripts/build_ablation_data.py、scripts/summarize_ablation.py、scripts/run_ablation_rest.cmd。

## 课程论文排版决策记录（2026-12-07）

- **页眉：已按规范启用奇偶页不同**——奇数页为论文题目、偶数页为“福州大学本科生毕业设计（论文）”，宋体五号居中、下加横线、从前置部分之后（第 1 章）起生效。实现时实测到 Word 的两条排版特性并据此设计：其一，开启 `evenAndOddHeaders` 后，页码“重启为 1”的节若从奇数物理页开始，Word 会在其前插入一页空白；故封面页码置 0、前置部分顺延为 I—IV（中文摘要、Abstract、目录两页，共 4 页），使正文从物理第 6 页（偶数页）重启为 1，全篇 36 页、无空白页。其二，目录若继续使用 TOC 域，Word 更新域时会在域尾额外产生空页，故改为静态目录，页码由 Word 首次排版后回填（`论文/toc_pages.json`），域更新不再影响分页。
- **表格编号按章重排**：原“表4-2 实验设计”实体位于第 5 章，已改为表 5-1，其后各表顺延至表 5-7。
- **E6 对照采用同种子 42 配对口径**（表 5-4），并在正文与表注同时给出三种子均值口径（ΔMCC 0.048—0.081），两种口径结论一致。
- **参考文献 [6] 页码以 OUP 与 PubMed 记录为准（33-40）**；[16] 为 ICLR 2015 会议论文，无正式页码，仅著录会议名、地点与年份。
- **附录编号用“附录1”**（规范三.12 理工类体例），致谢置于附录之后并进入目录。

## 附：论文写作素材索引（持续更新）

> 本区块集中记录写论文时需要引用、核对和检索的内容，按用途分类，写作时直接从这里查。

### A. 必引文献与数据来源（引用时须再次核对官方页面）

| 素材 | 需要的信息 | 状态 |
| ---- | ---------- | ---- |
| EPDnew 数据库 | 作者、期刊、年份、卷期页（EPDnew 原始方法学论文，Dreos 等，Nucleic Acids Research） | 待补全条目 |
| EPDnew 版本信息 | hsEPDnew v006，29598 个启动子，GRCh38/hg38（2013-12 组装），官方更新 2019-10 | 已确认 |
| EPDnew 流水线文档 | https://epd.expasy.org/epd/epdnew/documents/Hs_epdnew_006_pipeline.php （Gencode v28 TSS + CAGE/RAMPAGE 验证流程） | 已存档 |
| EPDnew 许可证 | CC BY 4.0，https://epd.expasy.org/ftp/epdnew/EPDnew_Copyright | 已确认 |
| 参考基因组 | UCSC hg38（GRCh38，NCBI 登记 GCA_000001405.15），下载自 hgdownload.soe.ucsc.edu goldenPath/hg38/bigZips（2014-01 版 chromFa） | 已确认 |
| promoter benchmark | DOI: 10.1093/bib/bbab551（若使用外部测试集则必引） | 已记录 |
| iPromoter-2L | 第五章对比讨论用，需查原文与公开指标 | 待检索 |
| 工具类引用 | scikit-learn 1.9.1、PyTorch 2.15.0、Biopython 1.88、pandas 3.1.2、NumPy 2.4.6、Streamlit 1.68.0、Matplotlib 3.11.2、logomaker 0.8.7（版本号即论文实验环境表内容） | 版本已定，标准引用条目待补 |

### B. 已固定的实验事实（论文中直接引用，不得改动）

- 坐标体系：EPDnew SGA 第 3 列为 TSS 的 1-based 坐标，经 BED 交叉验证与 UCSC API 逐碱基比对（2/2 一致）确认
- 窗口定义：TSS 上游 250 bp、下游 50 bp，共 300 bp；负链取反向互补
- 坐标验证证据：chr1 全部 2923 个 TSS 偏移扫描，Inr 共识（YYANWYY）在规范位置 offset -2 富集约 13 倍（2.6% vs 背景 0.2%）；TATA-box（TATAAA）在起点 -33..-31 处命中 3.3%—3.6%（背景约 0.2%）——可作为"数据构建正确性验证"写入第三章
- 数据集规模：59075 条（正 29478 / 负 29597），按染色体划分 train 23923 / val 16326 / test 18826；随机种子 42（构建）与 43（随机划分）
- GC 匹配残差：负样本均值 0.531 vs 正样本 0.612（中位数 0.540 vs 0.623，P90 0.680 vs 0.763），原因是基因组高 GC 区域稀少——第五章讨论 GC 混淆因素时使用
- 清洗统计：全局精确去重 121 条，残留标签不平衡 119 条（0.4%）
- 运行环境：Windows、Python 3.11.18、CPU 训练（torch 2.15.0+cpu）
- SVM 基线测试集结果（seed 42，按染色体划分）：E1 3-mer Acc 0.7650 / F1 0.7508 / AUC 0.8355 / MCC 0.5330；E2 4-mer Acc 0.7769 / F1 0.7653 / AUC 0.8492 / MCC 0.5560；4-mer 全面占优
- RF 基线测试集结果（seed 42，按染色体划分）：E3 3-mer Acc 0.7583 / AUC 0.8237 / MCC 0.5210；E4 4-mer Acc 0.7544 / AUC 0.8254 / MCC 0.5143；RF 全面低于同特征 SVM
- RF 特征重要性 top5（3-mer）：GCG/CGC/CGG/CCG/TCG，全部含 CG 二核苷酸，前 5 合计约 24%——第五章讨论 CpG 密度 vs 调控基序的关键证据
- E5 1D CNN 测试集结果（seed 42，按染色体划分）：Acc 0.7988 / Prec 0.7662 / Rec 0.8588 / F1 0.8099 / AUC 0.8868 / MCC 0.6022，全面超越 E1—E4；模型 3 卷积块 34017 参数，CPU 训练 97s；最佳 val AUC 0.9108（epoch 14），其后轻度过拟合
- 多种子稳定性（E1—E5 × seeds 42/7/2026）：E5 MCC 0.6280±0.0230、AUC 0.8948±0.0070，下界仍高于全部传统基线均值；SVM 三种子完全一致（确定性），RF std < 0.001
- E6 泄漏量化（random − chromosome）：全部模型正膨胀，ΔMCC 从 E1 的 +0.048 递增到 E5 的 +0.081——模型越强，随机划分高估越严重；注意随机划分训练集同时翻倍，膨胀混合泄漏与数据量两因素（论文须注明）
- 校准结论（ECE）：RF+3mer 最佳 0.0223；CNN 最差 0.0884 且平均预测概率 0.563 偏乐观，直接当概率使用会高估置信度；SVM 经 Platt 校准后 0.034—0.037 接近 RF
- Saliency/Motif 回收（12/10）：模型判定依据集中于 -50..+50 核心启动子区；Logo 全局 GC 主导 + TATA 位置 A 堆积峰；位置匹配对照下三种已知基序回收均不富集（0.76—1.10 倍）——"模型依赖 CpG 组成而非精确共识基序"的证据链由 RF 重要性、GC 残差、Logo、富集统计四方面构成，第五章核心讨论素材

### C. 可直接入论文的图表（已生成）

| 文件 | 论文用途 |
| ---- | -------- |
| results/figures/gc_distribution.png | 第三章：正负样本 GC 分布对比 |
| results/metrics/dataset_stats.json | 第三章：数据集统计表数据源 |
| data/processed/build_log.txt | 第三章：构建过程可追溯记录 |
| scripts/validate_window_extraction.py | 第三/四章：验证方法描述素材 |
| results/figures/roc_E1_svm_k3_seed42.png | 第四章：E1 SVM+3-mer 测试集 ROC |
| results/figures/roc_E2_svm_k4_seed42.png | 第四章：E2 SVM+4-mer 测试集 ROC |
| results/metrics/E1_svm_k3_seed42.json、E2_svm_k4_seed42.json | 第四章：E1/E2 指标表数据源（含参数、耗时、环境） |
| results/figures/roc_E3_rf_k3_seed42.png、roc_E4_rf_k4_seed42.png | 第四章：E3/E4 RF 测试集 ROC |
| results/metrics/E3_rf_k3_seed42.json、E4_rf_k4_seed42.json | 第四章：E3/E4 指标表数据源 |
| results/metrics/rf_feature_importance.json | 第五章：RF 特征重要性 top k-mer 分析素材 |
| results/figures/curves_E5_cnn_seed42.png | 第四章：E5 训练损失与验证 AUC 曲线 |
| results/figures/roc_E5_cnn_seed42.png | 第四章：E5 测试集 ROC |
| results/metrics/E5_cnn_seed42.json、E5_cnn_seed42_history.json | 第四章：E5 指标与逐 epoch 曲线数据源 |
| results/figures/roc_combined_E1_E5.png | 第四章：E1—E5 合并 ROC 图（按染色体划分 seed 42） |
| results/metrics/summary_multiseed.json | 第四章：多种子均值±标准差表数据源 |
| results/metrics/summary_e6_leakage.json | 第五章：E6 数据泄漏量化表数据源 |
| results/figures/reliability_E1_E5.png、results/metrics/reliability.json | 第五章：可靠性图与 ECE 分析素材 |
| results/figures/saliency_examples.png | 第五章：典型样本梯度显著性图（含假阳性形态对比） |
| results/figures/logo_saliency.png | 第五章：高置信正样本聚合 Logo（与 TATA/Inr 期望位置对比） |
| results/figures/motif_enrichment.png、results/metrics/saliency_motif_summary.json | 第五章：Motif 回收富集统计（阴性结果，含位置匹配对照口径） |
| main.py、tests/test_cli.py | 第四章：软件实现（CLI 接口设计、输入校验策略、错误处理与测试覆盖描述素材） |
| scripts/run_all_experiments.py | 第四章：一键复现（可复现性声明素材） |
| app.py、docs/assets/demo.gif | 第四章：Web 界面与操作演示（界面设计依据 genome-map.html） |

### D. 写作前待检索清单

1. EPDnew 与 EPD 数据库的规范引用条目（Nucleic Acids Res 数据库专刊）
2. iPromoter-2L 原文及其报告的人类启动子指标（第五章对比）
3. K-mer + SVM 识别启动子的代表性文献 1—2 篇（绪论相关工作）
4. CNN 用于启动子识别的代表性文献 1—2 篇（绪论相关工作）
5. 数据泄漏对基因组分类任务影响的文献（支撑 E6 实验的动机，建议搜 "chromosome-wise split" 或 "leakage genomic deep learning"）
6. TATA-box / Inr 共识序列的权威出处（第二章理论基础）
7. 福州大学本科毕业论文格式：图表编号、参考文献著录格式（GB/T 7714）细则

## 2026-12-13：测试与仓库整理

### 全量测试记录

- 环境：`D:\conda_envs\dna-ef\python.exe -m pytest tests -v`（pytest 9.2.0，Python 3.11.18）
- 结果：**18 passed in 9.10s**，0 失败 0 跳过
  - tests/test_cli.py：13 项（FASTA 解析 7 类错误场景、模型缺失提示、svm/rf/cnn 真实模型端到端、缺 --k 校验、infer_k 回环）
  - tests/test_kmer.py：5 项（词表顺序与规模、频率归一、N 忽略、简单计数、批量矩阵）

### 仓库整理产出

- README.md：覆盖需求说明书 11.2 节全部 14 项内容，顶部为 docs/assets/demo.gif；实验结果表与结论引自素材索引 B 区块已固定事实
- LICENSE：MIT
- 推送前检查结论：已跟踪最大文件为 data/processed/train.fasta（7.8MB），远低于 GitHub 100MB 限制；模型大文件（RF 单个约 240MB）已由 .gitignore 排除；对已跟踪与待提交文件扫描 api key/token/secret/密码/本机绝对路径等敏感串，无命中

## 2026-12-12：Web 界面重做完成 + 一键复现脚本（提前开始并完成）

### Web 界面（genome-map 深空 HUD 版）

- 设计基准：用户提供的 `界面/genome-map.html`（CRETA X GENOME MAP 代码版，744 行），配色/字体/面板 token 与 canvas 动画（主螺旋/迷你螺旋/双波形/历史条形图）经 st.components.v1.html 原样移植；三处螺旋标注改为启动子语义（UPSTREAM -250..0 / CORE PROMOTER -50..+50 / DOWNSTREAM 0..+50）
- 单页四栏工作台 + 三个子页：PROMOTER LAB（项目介绍/数据与方法/基准表/关键发现）、SALIENCY LAB（方法与 Motif 结论）、HISTORY（会话记录）
- **导航实现踩坑**：首版在顶栏组件 iframe 内用 JS 改父页 query params——沙箱 srcdoc iframe 无父页导航权限（`Failed to set the 'search' property on 'Location'`，点击静默失败）。改用 streamlit-option_menu（组件协议 postMessage 通信）+ 暗色主题样式对齐顶栏后可靠；教训：Streamlit 组件内与宿主页交互必须走组件协议，不能直接操作 parent DOM
- 功能全接真数据：AI ANALYTICS 读真实指标；输入→预测（CNN/SVM/RF）→结果卡片（徽章/置信度/逐碱基着色）→CSV 下载；COMPOSITION 碱基组成条；HISTORY 实时统计；每页免责声明
- 预测执行块置于 HISTORY 面板渲染之前（同一次重跑内计数即时刷新）
- **四栏底对齐的排查记录**：Streamlit 在用户面板外套 3–4 层内部容器且内联 `flex:0 1 auto` 掐断弹性链。最终解法：行容器 `align-items:stretch` + 每栏最后一个元素容器及其内部所有"含 .panel 的祖先"强制 `flex:1 1 auto !important; display:flex !important`（选择器 `div:has(.panel)` 后代匹配）。排查用 Playwright 逐层导出节点树定位断点，共 4 轮迭代
- 其他修复：输入框/selectbox 白底（baseweb CSS + .streamlit/config.toml 暗色主题）、RUN 点击被 textarea rerun 吞掉（点击前延时重试）
- demo.gif 重录：docs/assets/demo.gif（5 帧 237KB，Playwright + Edge，覆盖工作台/预测结果/历史/实验室页）
- 验证：pytest 13 项通过；浏览器实测四页渲染 + 端到端预测（p=0.9923 与 CLI 一致）

### 一键复现

- scripts/run_all_experiments.py：34 步（数据构建 + E1-E5×3种子×2划分共 30 次训练 + 3 个分析脚本），支持 --skip-data 与 --dry-run，dry-run 验证通过
- 保留的可复用资产：main.parse_fasta_text（CLI/页面共用校验）、requirements.txt 含 streamlit-option-menu 与 plotly

## 2026-12-11：CLI 预测工具完成（提前开始并完成）

### 产出

- main.py：argparse 子命令 `predict`，--input FASTA / --model {svm,rf,cnn} / --k {3,4} / --output CSV
  - FASTA 校验：文件不存在、空文件、序列在首头之前、空序列、非法碱基字符（仅允许 ACGTN，报错列出具体字符）、长度≠300 bp 拒绝（提示窗口约定上游 250/下游 50）
  - 模型加载：seed42 染色体划分版本；文件缺失时报友好错误并附训练命令提示（如 svm/rf 提示 `python -m src.training.train --model svm --k {k} --seed 42`）
  - 分数口径：SVM 输出 margin（阈值 0），RF/CNN 输出概率（阈值 0.5）；k 从模型特征数反推（4^k），避免与文件名约定脱节
  - CSV 列：id,length,score,prediction
- tests/test_cli.py：13 个用例（FASTA 解析 7 类错误场景 + 模型缺失提示 + svm/rf/cnn 真实模型端到端 + 缺 --k 校验 + infer_k 回环），全部通过（9.7s）
- 错误处理统一走 CliError → main 捕获后 stderr 输出并返回退出码 2

### 冒烟验证（真实命令行）

- CNN：TATA+GC 富集 300 bp 序列 → score 0.9923，判定启动子
- SVM 4-mer：同序列 → margin -0.649，判定非启动子（两模型分歧属正常，分数口径不同）
- 非法字符/长度 322/301 bp 场景均正确拦截并提示，退出码 2

### 12/12 UI 模板决策

- **已定稿**：以用户提供的 `界面/genome-map.html`（深空 HUD / 全息基因组风）为设计基准实现，详见上方 12/12 记录

## 2026-12-10：Saliency 与 Motif 回收分析完成（提前开始并完成）

### 产出

- src/interpretation/saliency.py：梯度显著性（importance = |∂logit/∂x × x| 对 4 通道求和）、带符号贡献（Logo 用）
- src/interpretation/motifs.py：TATAAA / BRE（[GC]{3}CGCC）/ Inr（YYANWYY）正则与富集计算
- scripts/saliency_analysis.py：一键分析，全部 18826 条测试样本，总耗时 10.2s
- 图：results/figures/saliency_examples.png（4 条典型样本）、logo_saliency.png（top500 高分正样本聚合）、motif_enrichment.png
- 数据：results/metrics/saliency_motif_summary.json

### 典型样本 Saliency 形态（saliency_examples.png）

- 四条样本（TATA+ 高分正 p=1.000、TATA- 高分正 p=1.000、假阳性负 p=0.999、中位正 p=0.960）重要性均集中在核心启动子区 -50..+50，上游 -250..-50 几乎无贡献
- TATA+ 样本在 -31..-26（TATA 期望区）出现明确局部峰；假阳性负样本的重要性分布形态与正样本高度相似——解释了其被误判（TSS 邻域 GC 信号相似）

### Saliency 聚合 Logo（logo_saliency.png，top500 高分正样本）

- 全局由 G/C 主导，尤其 -20..-10 与 +8..+20 出现成串 C/G 堆积——与 RF 特征重要性（CpG k-mer）互相印证
- 在 TATA 规范位置 -31..-26 出现明显的 A 堆积峰（.soft TATA 样信号）；TSS -1/0 处有 C 峰，但 Inr 共识（YYANWYY）模式不清晰

### Motif 富集统计（每样本重要性 top50 位置 vs 两种对照）

| 基序 | 高贡献命中率 | 随机对照 | 倍数(随机) | 位置匹配对照 | 倍数(位置匹配) |
| ---- | ---- | ---- | ---- | ---- | ---- |
| TATAAA | 0.021 | 0.035 | 0.604 | 0.025 | 0.873 |
| BRE | 0.253 | 0.301 | 0.842 | 0.230 | 1.103 |
| Inr(YYANWYY) | 0.199 | 0.388 | 0.513 | 0.261 | 0.762 |

- **核心结论（阴性结果，如实报告）**：即使消除位置偏好混淆（位置匹配对照从 top50 位置的总体边缘分布抽样），CNN 高贡献位置对三种已知核心启动子基序的回收仍不富集（BRE 1.10 接近 1，TATAAA 0.87、Inr 0.76 均小于 1）
- 与 Logo/RF 证据链拼合后的解释：模型主要依赖 GC/CpG 组成与 TSS 邻域的碱基偏好（含 TATA 位点的 A 堆积这类"软化"信号），而非精确匹配共识基序。精确 TATAAA 在正样本 300bp 内频率本身仅 4.8%（负样本 5.4%），模型不可能靠它做主要判据
- 方法论素材：首版仅用均匀随机对照得到 0.5—0.8 的倍数，经排查属位置偏好混淆（显著性集中于 TSS 邻域而对照铺满全窗），补充位置匹配对照后才可下结论——该排查过程本身可写入论文，体现评价严谨性

### 开发过程中发现并修复的缺陷

1. saliency_analysis.py 首版 docstring 有乱码字符；已修正
2. Motif 富集首版对照存在位置偏好混淆（见上），补充位置匹配对照为最终口径

## 2026-12-09：对比评价与增强实验完成（提前开始并完成）

### 产出

- scripts/summarize_experiments.py：多种子汇总 + E6 泄漏对照 + 合并 ROC 一键生成
- scripts/plot_reliability.py：可靠性图与 ECE 分析（SVM 经 Platt 校准）
- 汇总数据：results/metrics/summary_multiseed.json、summary_e6_leakage.json、reliability.json
- 图：results/figures/roc_combined_E1_E5.png、reliability_E1_E5.png
- 模型命名修复：随机划分模型不再覆盖染色体划分同名文件（cnn_seed42_random.pt 等）

### 多种子结果（E1—E5 各 3 种子 42/7/2026，测试集 MCC）

| 实验 | MCC mean±std | ROC-AUC mean±std | 备注 |
| ---- | ---- | ---- | ---- |
| E1 SVM+3mer | 0.5330±0.0000 | 0.8355±0.0000 | SVC 确定性，三种子完全一致 |
| E2 SVM+4mer | 0.5560±0.0000 | 0.8492±0.0000 | 同上 |
| E3 RF+3mer | 0.5218±0.0008 | 0.8237±0.0002 | 波动极小 |
| E4 RF+4mer | 0.5139±0.0004 | 0.8249±0.0005 | 同上 |
| E5 1D CNN | 0.6280±0.0230 | 0.8948±0.0070 | 波动最大但均值仍全面领先 |

- 结论（第五章素材）：传统 ML 对种子不敏感（结论稳定）；CNN 虽有 ±0.02 级 MCC 波动，但其下界（0.602）仍高于全部传统基线的均值，"CNN 优于 k-mer 基线"的结论在种子扰动下稳健

### E6 数据泄漏对照（random − chromosome，测试集）

| 实验 | ΔAcc | ΔF1 | ΔAUC | ΔMCC |
| ---- | ---- | ---- | ---- | ---- |
| E1 | — | +0.0196 | +0.0302 | +0.0475 |
| E2 | — | +0.0225 | +0.0306 | +0.0481 |
| E3 | — | +0.0265 | +0.0340 | +0.0592 |
| E4 | — | +0.0275 | +0.0352 | +0.0656 |
| E5 | — | +0.0381 | +0.0353 | **+0.0809** |

- 随机划分全线虚高；表达能力越强的模型膨胀越大（CNN MCC 虚高 0.081），符合泄漏放大模型容量效应的预期
- 诚实性说明（论文须写）：随机划分同时把训练集从 23923 扩到 47260，膨胀量混合了"同染色体序列泄漏"与"训练数据翻倍"两个因素；按染色体划分的保守结果才是泛化性能的诚实估计。E6 的价值在于证明：若只报告随机划分，会系统性高估模型（尤其 CNN）的泛化能力

### 可靠性图与校准（测试集，seed 42）

| 模型 | ECE | 平均预测概率 | 备注 |
| ---- | ---- | ---- | ---- |
| E1 SVM+3mer(Platt) | 0.0372 | 0.5074 | 验证集拟合 Platt 缩放 |
| E2 SVM+4mer(Platt) | 0.0343 | 0.5052 | 同上 |
| E3 RF+3mer | **0.0223** | 0.5105 | 全场最佳校准 |
| E4 RF+4mer | 0.0389 | 0.5143 | |
| E5 1D CNN | 0.0884 | 0.5633 | 最差校准，整体偏乐观 |

- 分析（第五章素材）：CNN 分数整体向正类偏移（与 E5 召回 0.859 > 精确率 0.766 的现象一致），直接把 CNN 输出当概率会高估启动子置信度；实际部署阈值应高于 0.5 或做温度缩放。RF 概率校准最好，SVM 经 Platt 后接近 RF

### 开发过程中发现并修复的缺陷

1. **模型文件覆盖事故**：E6 随机划分训练沿用了与染色体划分相同的模型文件名（如 cnn_seed42.pt），5 个 seed42 染色体模型被覆盖。已修复命名逻辑（随机划分加 _random 后缀）并全部重跑恢复；SVM/RF/CNN 恢复后指标与原始记录逐位一致，同时证明三类训练在固定数据+种子下完全确定、可复现
2. 批处理生成文件名含双重 _random（E1_random_..._random），与汇总脚本预期不符——重命名 8 个文件后重跑汇总
3. scripts/ 直接运行时 src 不在 sys.path——脚本头部统一加 REPO 路径引导
4. 首版批处理中 3 个 CNN 任务误用 train.py 入口（--model 缺失报错），停止后修正为 train_cnn 重发

## 2026-12-08：1D CNN 训练完成（提前开始并完成）

### 产出

- src/features/onehot.py：one-hot 编码，N 等模糊碱基统一填 0.25（四通道），输入固定 (n, 4, 300)
- src/models/cnn.py：PromoterCNN——3 个 Conv1d 块（4→32→64→64，kernel 8/8/4，MaxPool4×2 + 自适应全局池化）+ Dropout(0.3) + 全连接，参数量 34,017
- src/training/train_cnn.py：训练入口，逐 epoch 记录 train loss 与 val AUC，按最佳 val AUC 保存状态；支持 --subset 小样本试跑与 --split random（E6）
- 模型：models/cnn/cnn_seed42.pt；指标 results/metrics/E5_cnn_seed42.json；曲线 results/metrics/E5_cnn_seed42_history.json + results/figures/curves_E5_cnn_seed42.png；ROC results/figures/roc_E5_cnn_seed42.png

### 执行过程（按计划先小样本试跑再全量）

- 试跑（2000 样本 × 3 epochs）：loss 0.692→0.617、val AUC 0.72→0.75，单 epoch 0.3s，流程验证通过
- 试跑曾暴露缺陷（见下），修复后全量训练 30 epochs 共 97s（约 3.2s/epoch；12/9 模型文件覆盖事故后重跑，实测 146.8 s，以 results/metrics/E5_cnn_seed42.json 为准，97 s 为事故前首次训练值）

### 实验结果 E5（测试集，按染色体划分，seed 42）

| 指标 | Acc | Prec | Rec | F1 | ROC-AUC | MCC |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| E5 CNN | 0.7988 | 0.7662 | 0.8588 | 0.8099 | 0.8868 | 0.6022 |

### E1—E5 汇总对比（第五章核心表格数据）

| 实验 | 模型 | Acc | F1 | ROC-AUC | MCC |
| ---- | ---- | ---- | ---- | ---- | ---- |
| E1 SVM+3mer | 0.7650 | 0.7508 | 0.8355 | 0.5330 |
| E2 SVM+4mer | 0.7769 | 0.7653 | 0.8492 | 0.5560 |
| E3 RF+3mer | 0.7583 | 0.7406 | 0.8237 | 0.5210 |
| E4 RF+4mer | 0.7544 | 0.7343 | 0.8254 | 0.5143 |
| **E5 CNN** | **0.7988** | **0.8099** | **0.8868** | **0.6022** |

### 初步分析（论文第五章素材）

- CNN 在全部六项指标上超过最佳传统基线（E2）：MCC +0.046、AUC +0.038、F1 +0.045
- CNN 召回率（0.859）显著高于精确率（0.766），与 SVM 相反（E2：0.805/0.729）——CNN 分数分布整体偏正，阈值 0.5（logit 0）下更激进；可靠性图与阈值分析时值得展开
- 训练曲线：val AUC 在 epoch 14 达峰值 0.911 后缓慢过拟合（train loss 一路降到 0.099），最佳状态选择机制有效；后续可考虑早停或权重衰减，但当前结果已达标，不追加调参
- 训练耗时 97 s（CPU；事故后重跑为 146.8 s，归档 JSON 以此为准），符合"轻量级、CPU 可训练"设计目标

### 开发过程中发现并修复的缺陷

1. 小样本试跑直接切片 tr/val/test 前 N 条，而 dataset.tsv 按染色体分块、正负样本成段存储，取到单一类别导致 loss 崩 0、AUC=nan——修复为 subset 模式下先随机打乱再切片。教训：对有序存储的数据做子集抽样必须先打乱
2. train_cnn.py 从 metrics.py 导入不存在的 METRICS_DIR/FIGURES_DIR——改为本地定义

## 2026-12-07：Random Forest 训练完成（提前开始并完成）

### 产出

- 模型：models/random_forest/rf_k{3,4}_seed42.joblib（n_estimators=500，n_jobs=-1）
- 指标：results/metrics/E3_rf_k3_seed42.json、E4_rf_k4_seed42.json
- ROC 图：results/figures/roc_E3_rf_k3_seed42.png、roc_E4_rf_k4_seed42.png
- 特征重要性：results/metrics/rf_feature_importance.json（各 k 取 top20）

### 实验结果（测试集，按染色体划分，seed 42）

| 实验 | 模型 | 特征 | Acc | Prec | Rec | F1 | ROC-AUC | MCC | 训练耗时 |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| E3 | RF(500 树) | 3-mer 64 维 | 0.7583 | 0.7970 | 0.6917 | 0.7406 | 0.8237 | 0.5210 | 5.1s |
| E4 | RF(500 树) | 4-mer 256 维 | 0.7544 | 0.7976 | 0.6803 | 0.7343 | 0.8254 | 0.5143 | 7.1s |

### RF 特征重要性分析（论文第五章核心素材）

- 3-mer top5：GCG(0.0752)、CGC(0.0615)、CGG(0.0450)、CCG(0.0351)、TCG(0.0242)——前 5 名合计约 24%，且全部含 CG 二核苷酸
- 4-mer top5：CGCG(0.0322)、GCGG(0.0267)、CCGC(0.0242)、GCGC(0.0232)、GGCG(0.0225)——同样以 CpG 相关 k-mer 为主
- 解读须谨慎：CpG 相关 k-mer 区分力强，一方面符合启动子富含 CpG（尤其 CpG island 相关启动子）的生物学先验；另一方面与 GC 匹配残差（负样本 GC 均值 0.531 vs 正样本 0.612）方向一致，模型可能部分依赖 GC 组成本身。论文第五章应结合 Motif 回收结果（E5 saliency 是否回收 TATA/Inr 等具体基序）讨论"模型学到的是 CpG 密度还是调控基序"

### 四组传统 ML 对比结论

- SVM 略优于 RF（4-mer：SVM MCC 0.5560 vs RF 0.5143）；RF 对 k 不敏感甚至 4-mer 略降，可能是高维稀疏频率下树模型分裂增益被稀释
- 训练成本极低（RF 5—7s），适合作为课程论文的快速基线与消融对象

## 2026-12-06：K-mer 特征与 SVM 训练完成（提前开始并完成）

### 产出

- src/features/kmer.py：3-mer（64 维）/4-mer（256 维）频率向量，向量化实现；含 N 的 k-mer 不计入分母；配套 tests/test_kmer.py（5 项单测通过）
- src/evaluation/metrics.py：六项指标 + 混淆矩阵 + ROC 曲线统一口径，所有模型共用
- src/training/train.py：训练入口，支持 svm/rf × k=3/4 × 任意 seed × chromosome/random 划分（random 留给 E6）
- 模型：models/svm/svm_k{3,4}_seed42.joblib
- 指标：results/metrics/E1_svm_k3_seed42.json、E2_svm_k4_seed42.json
- ROC 图：results/figures/roc_E1_svm_k3_seed42.png、roc_E2_svm_k4_seed42.png

### 实验结果（测试集，按染色体划分，seed 42）

| 实验 | 模型 | 特征 | Acc | Prec | Rec | F1 | ROC-AUC | MCC | 训练耗时 |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| E1 | SVM(rbf,C=1) | 3-mer 64 维 | 0.7650 | 0.7968 | 0.7098 | 0.7508 | 0.8355 | 0.5330 | 15.8s |
| E2 | SVM(rbf,C=1) | 4-mer 256 维 | 0.7769 | 0.8049 | 0.7294 | 0.7653 | 0.8492 | 0.5560 | 47.1s |

### 初步分析（论文第五章素材）

- 4-mer 全面优于 3-mer（MCC +0.023，AUC +0.014），符合预期：二核苷酸级上下文（如 CpG）信息更丰富，代价是训练时间约 3 倍
- 传统 ML 基线（MCC 约 0.53—0.56）为 E5 的 1D CNN 提供了明确超越目标
- SVM 使用 decision_function 分数计算 AUC（无概率输出），可靠性图阶段需注意分数非概率

### 开发过程中发现并修复的缺陷

1. train.py 划分文件名写错（split_chromosome.tsv），实际为 split_by_chromosome.tsv——首次运行即暴露，改为显式文件名映射表 SPLIT_FILES

## 2026-12-05：数据集构建完成（提前完成）

### 产出

- data/processed/dataset.tsv：59075 条样本（正 29478 / 负 29597），全库序列长度均为 300 bp
- data/splits/split_by_chromosome.tsv 与 split_random.tsv（train 23923 / val 16326 / test 18826，随机种子 42 与 43）
- data/processed/train|val|test.fasta（按染色体划分）
- results/figures/gc_distribution.png、results/metrics/dataset_stats.json、data/processed/build_log.txt

### 构建规则摘要

- 正样本：EPDnew v006 全部 29598 个 TSS，窗口 -250/+50，负链取反向互补，无越界或 N 超限丢弃
- 负样本：同基因组随机采样，位于启动子屏蔽区（TSS ±250bp 合并区间）之外，GC 分位数配对（候选池 24 倍），1:1 配额
- 清洗：全局精确去重（含跨标签）去除 121 条；残留标签不平衡 119 条（0.4%），不做强制平衡
- 划分：chr1-7 训练、chr8-14 验证、chr15-22/X/Y 测试

### 数据质量与已知局限

- 随机抽检 12 条（正负各 6，跨 9 条染色体）按坐标重新提取比对，12/12 一致
- GC 匹配残差：负样本均值 0.531 vs 正样本 0.612（中位数 0.540 vs 0.623）。原因：随机基因组中高 GC 区域稀少，分位数配对无法覆盖最高 GC 的正样本尾部。该残差将如实写入论文；模型可能部分依赖 GC 组成，第五章结果分析需结合 Motif 回收结果讨论

### 开发过程中发现并修复的缺陷

1. NCBI 登录号映射错误：23/24 号写成了 chr23/chr24，丢失 chrX/chrY 全部 1113 个 TSS（首版构建即暴露，输出中"跳过 chr23/chr24"提示定位）
2. 正样本记录循环误用外层循环变量 name，会导致全部正样本名称相同（代码审查发现）
3. GC 分箱匹配策略在高 GC 箱位无候选，回退随机补齐导致均值 0.417 与目标 0.612 严重偏离；改为分位数配对并将候选池从 3 倍扩至 24 倍
4. 临时脚本中 + 链窗口切片 off-by-one（详见 12/4 记录），正式模块统一使用 genomic_interval() 保证 1-based 闭区间一致

## 2026-12-04：数据关键路径验证（提前开始并完成）

### 已完成

1. hg38.chromFa.tar.gz（938 MB）下载完成，tar 完整性验证通过（456 个染色体文件无截断；官方未提供该文件 md5，以 tar 全量读取作为完整性依据）。下载中断过两次，均通过断点续传恢复。
2. 解压 chr1.fa（242 MB）、chr17.fa（81 MB）至 data/raw/genome/chroms/；压缩包内成员带 ./chroms/ 前缀。
3. 编写 scripts/validate_window_extraction.py，对 6 个 TSS（chr1 五个 + chr17 一个，含 + 链与 - 链）提取 -250/+50 窗口：长度与字符校验全部 PASS；其中 2 个位点与 UCSC API 返回序列逐碱基比对完全一致。
4. 统计级验证（chr1 全部 2923 个 TSS，偏移扫描）：
   - Inr 共识（YYANWYY）在 offset -2 处命中 2.6%，背景约 0.2%，峰值恰为共识序列的规范位置（-2..+4）。
   - TATA-box（TATAAA）在起点 -33..-31 处命中 3.3%—3.6%，背景约 0.2%，符合经典 -28 中心位置。
   - 结论：坐标体系、链方向处理、窗口位置全部验证正确，-250/+50 窗口参数确认，写入 config.yaml 的默认值成立。
5. 经验教训：临时脚本 + 链窗口切片曾出现 off-by-one（写成 tss+50 导致窗口 301bp），核对验证脚本 genomic_interval 后修正；窗口计算一律以 1-based 闭区间 [tss-up, tss+down-1] 为准。

### 12/4 收尾状态

数据关键路径验证全部通过，可进入 12/5 批量样本构建。批量提取脚本将复用 validate 脚本中的切片与链处理逻辑。

## 2026-12-03：项目初始化与数据方案确认

### 已完成

1. 项目骨架创建完毕：src 六个子模块目录、data、models、results、tests、docs、scripts，含 .gitignore、requirements.txt、config.yaml（参数为占位默认值，待数据验证后确定）。
2. 核实 EPDnew 人类数据库（hsEPDnew v006）：基于 GRCh38/hg38（2013 年 12 月版），共 29598 个实验验证启动子，来自 Gencode v28 TSS + CAGE/RAMPAGE 数据验证，官方更新时间 2019 年 10 月。
3. 定位官方下载地址并完成下载：
   - 注释文件：https://epd.expasy.org/ftp/epdnew/H_sapiens/006/Hs_EPDnew_006_hg38.sga （SGA 格式，1.1 MB）
   - BED 格式：Hs_EPDnew_006_hg38.bed（1.6 MB），用于交叉验证
4. SGA 数据核验：共 29598 行，与官方数量完全一致；染色体分布正常（chr1：2923 条；chrY：2 条）。
5. 确认 EPDnew 许可证为 CC BY 4.0，项目使用时注明出处即可。
6. 坐标体系结论：SGA 格式第 3 列为 TSS 的 1-based 坐标，第 4 列为链方向；与 BED 文件交叉验证一致（+ 链 TSS 对应 BED 区间高端、- 链对应低端的锚点位置）。构建样本窗口以 SGA 为准。
7. 染色体命名映射已确认：SGA 使用 NCBI 登录号（NC_000001.11 至 NC_000024.10 对应 chr1 至 chrY，注意 NC_000023.11 为 chrX、NC_000024.10 为 chrY），后续脚本需内置该映射表。

### 遇到的问题与处理

| 问题 | 原因 | 处理 |
| ---- | ---- | ---- |
| conda create 两次失败 | 第一次被沙箱拦截（需写 AppData\Local\conda-anaconda-tos）；第二次从 repo.anaconda.com 下载 Python 包时连接中断 | 改非沙箱执行 + 换清华 TUNA 镜像重试，已成功创建环境 dna-ef（Python 3.11.18，位于 D:\conda_envs\dna-ef） |
| UCSC 欧洲镜像 SSL 失败、Ensembl 域名无法解析 | 国际网络受限 | 放弃镜像，改用已验证连通的 UCSC 主站 |
| UCSC 主站下载速度仅约 100 KB/s，938 MB 预计 2.7 小时 | 国际链路带宽低 | 已挂后台断点续传（含自动重试），不阻塞其他任务 |
| 默认 Python 为 3.13（miniconda base），与说明书 3.11 不符 | base 环境版本较新 | 按说明书新建独立 conda 环境 dna-ef（Python 3.11.18） |

### 数据源结论（12/4 任务已部分提前完成）

- 正样本来源锁定：Hs_EPDnew_006_hg38.sga，许可证 CC BY 4.0。
- 参考基因组锁定：UCSC hg38.chromFa.tar.gz（938 MB，2014-01 版，与 EPDnew 2013 版 GRCh38 同一组装，坐标一致），下载中。
- 后续 pip 安装一律走清华 PyPI 镜像（-i https://pypi.tuna.tsinghua.edu.cn/simple），避免国际链路超时。

### 依赖安装结果

- 首次 pip 安装被沙箱拦截（环境目录 D:\conda_envs 不在沙箱可写范围），改非沙箱执行后成功。
- 全部依赖安装完毕并验证导入：biopython 1.88、numpy 2.4.6、pandas 3.1.2、scikit-learn 1.9.1、torch 2.15.0+cpu（无 CUDA，符合 CPU 方案）、streamlit 1.68.0、logomaker 0.8.7、pytest 9.2.0。
- 注意：pandas 安装到了 3.x 版本，API 与 2.x 有差异，编写数据处理代码时以 3.x 文档为准。
- Scripts 目录不在 PATH 的警告无影响，统一用 `D:\conda_envs\dna-ef\python.exe -m xxx` 方式调用。

### 明日（12/4）待办

1. 确认基因组下载完整性与 md5。
2. 挑 3—5 个 TSS（含 + 链与 - 链）做 300 bp 窗口提取人工验证，确定窗口参数并更新 config.yaml。
3. 编写批量提取脚本。

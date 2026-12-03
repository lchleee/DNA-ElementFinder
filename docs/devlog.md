# DNA-ElementFinder 开发日志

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

### 明日（12/4）待办

1. 确认基因组下载完整性与 md5。
2. 挑 3—5 个 TSS（含 + 链与 - 链）做 300 bp 窗口提取人工验证，确定窗口参数并更新 config.yaml。
3. 编写批量提取脚本。

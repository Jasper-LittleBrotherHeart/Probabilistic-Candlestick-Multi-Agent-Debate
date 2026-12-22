# 《金融科技与人工智能》期末项目提交包（第 23 组）

**项目题目**：Probabilistic Candlestick Forecasting with Conflict-Gated Multi-Agent Debate for Stock Selection（基于 K 线概率分布预测与冲突门控多智能体辩论的量化选股系统）  
**课程名称**：《金融科技与人工智能》 (*FinTech & Artificial Intelligence*)  
**小组组号**：第 23 组（**Group 23**）  
**小组成员**：宋昱君（Yujun Song）、邓淞译（Songyi Deng）、张云帆（Yunfan Zhang）、吴浩宇（Haoyu Wu）、章毓（Yu Zhang）

---

## 一、核心提交材料速览（`deliverables/` 目录）

打开 `deliverables/` 文件夹即可直接查看本项目全部汇报与报告终稿：

| 文件路径 | 内容说明 |
| :--- | :--- |
| `deliverables/Group23_Presentation_Slides.pptx` | **13 页全英文汇报 PPT**（严格遵循 NeurIPS 2026 Talk 模板排版，包含相关研究示意图、重绘的顶会方法架构图、第 23 组分工页；**每页幻灯片备注栏均内嵌口语化中英双语讲稿**） |
| `deliverables/Group23_NeurIPS_Paper_Report.pdf` | **9 页 NeurIPS 官方模板英文项目报告 PDF**（包含第 23 组署名、8 张矢量图、5 张三线表及 19 篇规范编号参考文献） |
| `deliverables/Group23_Speaker_Notes_and_Defense_QA.md` | **13 页逐页口语讲稿 + 答辩高频问答准备**（中英双语，包含针对每页图表的自然口语讲解与 7 道老师最可能追问的问题及回答） |
| `deliverables/Group23_Presentation_Beamer.pdf` | LaTeX Beamer 编译版幻灯片 PDF（与 PPTX 内容同步，方便跨平台查阅） |
| `deliverables/paper_latex_source/` | 论文报告完整 LaTeX 源码（`main.tex`、`neurips_2025.sty` 及全套矢量 `.pdf` 插图） |
| `deliverables/figures/` | 论文与 PPT 全部高分辨率（300 DPI `.png` + 矢量 `.pdf`）无冗余文字顶会风格图表 |

---

## 二、模型权重云端托管与一键下载说明

为保持提交压缩包轻量易交（全目录仅 **37.5 MB**），本项目训练的 **4 套防泄露微调模型权重**与 **5 套官方预训练底座权重**（解压后合计约 1.1 GB）已全部上传托管至公开 **GitHub Release**，并在源码中内置了带 SHA-256 哈希校验与国内加速镜像自动回退的下载脚本 `download_weights.py`（对应模块 `src/download_weights.py`）：

- **模型权重公开托管地址**：https://github.com/Jasper-LittleBrotherHeart/fintech-ai-progress/releases/tag/v1.0.0-weights
- **校验清单文件**：`checkpoints/weights_manifest.json`

### 方式 A：直接运行业务脚本（全自动按需拉取，无需手动提前下载）
无需手动下载权重，直接运行下方的 `python quickstart.py`（或双击 `run_quickstart.bat`），程序会自动检测 `checkpoints/` 目录并从 GitHub Release 拉取、校验并解压所需核心微调权重，随后立即执行推理与回测。

### 方式 B：使用 `download_weights.py` 主动管理与下载权重
```bash
# 1. 查看所有远程权重清单与本地是否已下载就绪
python download_weights.py --list

# 2. 仅下载 quickstart.py 现场推理所需的 2 套轻量核心微调权重（压缩包约 99 MB，秒级完成）
python download_weights.py --quickstart

# 3. 下载本组训练的全部 4 套防泄露微调权重（默认行为：含 Tech-20、标普 50 股与 102.3M Base 微调权重）
python download_weights.py

# 4. 下载全部 4 套微调权重 + 5 套官方预训练底座权重（用于从头复现 Zero-Shot 对照与重新微调训练）
python download_weights.py --all

# 5. （可选）额外下载 50 只美股原始 SEC EDGAR XBRL 离线 JSON 缓存包，并对已下载文件强制做 SHA-256 校验
python download_weights.py --all --with-sec-cache --verify-sha256
```

---

## 三、即时运行指南（开箱即跑）

本提交包已内置按 SEC 实际披露日对齐的本地脱敏数据集（`data/`、`outputs/*.parquet`）以及多智能体辩论 SQLite 确定性审计数据库（`outputs/*.sqlite`）。**无需配置任何 API Key**，在有 NVIDIA GPU 或纯 CPU 的电脑上均可即时运行：

### 1. 环境准备
如果本机已有常见深度学习 Python 环境（Python 3.10 ~ 3.12 + PyTorch），可直接运行；若是全新环境，先安装依赖：
```bash
pip install -r requirements.txt
```

### 2. 一键运行即时验证与现场模型推理（推荐首先运行）
- **命令行方式**（Windows / macOS / Linux 通用）：
  ```bash
  python quickstart.py
  ```
- **Windows 双击方式**：直接双击根目录下的 `run_quickstart.bat`。

运行 `python quickstart.py` 后，程序会自动完成以下流程并在终端输出结果：
1. **权重自动就绪与设备自检**：若本地 `checkpoints/` 为空，自动从 GitHub Release 拉取并校验 `kronos_tokenizer_ft` 与 `kronos_small_ft` 核心权重；自动识别并启用 CUDA 显卡（无独显时自动切换至 CPU）；
2. **现场前向神经网络推理**：加载微调权重，对 2026 年样本外盲测窗口（如 `2026-10-27` 匿名标的 `TECH_ASSET_15`）现场编码 120 日历史 K 线并并行自回归采样 **32 条未来 5 日价格路径**，实时输出预测均值、上涨胜率、路径分歧度以及 `5% VaR` / `5% CVaR` 极端亏损指标；
3. **辩论日志与全量组合回测复现**：从本地 SQLite 数据库读取多头、空头与风控裁判的真实辩论记录，复现并打印 **Tech-20（20 只科技股 6 组消融策略）** 与 **标普 10 大行业 50 股全市场扩展实验** 的完整净值绩效与统计显著性结果。

若希望现场重新渲染全部 NeurIPS 图表并重新生成 PPT 与报告，可加上参数：
```bash
python quickstart.py --rebuild-deliverables
```

---

## 四、小组成员与代码模块对应关系

整个项目基于 **Kronos** (AAAI 2026)、**TradingAgents** (AAAI 2025 MARW) 与 **DeepFund** (NeurIPS 2025 Datasets & Benchmarks) 展开改进，按流水线拆分为五个相互衔接的代码模块：

| 组员姓名 | 负责核心模块 | 关键技术实现与对应代码文件 |
| :--- | :--- | :--- |
| **宋昱君** (Yujun Song) | 整体系统架构设计、冲突门控多智能体辩论与 CVaR 仓位优化 | 端到端四阶段系统设计、基于信号分歧与不确定性的 Flash/Pro 动态路由门控、方差与 5% CVaR 惩罚连续配权优化器及 Tech-20 六组消融回测（`src/stage4_gemini_debate_and_backtest.py`、`run_all.py`） |
| **邓淞译** (Songyi Deng) | Kronos 防泄露两阶段微调与 32 路径蒙特卡洛采样 | 修复原仓库全窗口归一化前视泄露、补齐分层分词 Teacher Forcing、修补 `eval()` 模式交叉注意力因果掩码漏洞，完成两阶段微调与单次编码 32 路径并行采样（`src/stage2_kronos_finetune_mc32.py`、`src/download_weights.py`） |
| **张云帆** (Yunfan Zhang) | SEC 披露时点数据对齐、单季 Q4 还原与零泄露脱敏 | 拉取美股日频行情与官方 SEC EDGAR 10-K/10-Q/8-K 原始时间戳数据，还原 10-K 缺失的独立第四季度单季流量，严格执行正则全实体脱敏与 `T+1` 开盘收益核算（`src/stage1_data_and_sec_pit.py`） |
| **吴浩宇** (Haoyu Wu) | 多参数规模扩展对比、胜率概率校准与记忆偏见审计 | 在同一盲测集评测 `4.1M / 24.7M / 102.3M` 微调前后 RankIC 与耗时，绘制 32 路径胜率 ECE 校准可靠性曲线，并设计实名 vs. 匿名配对实验量化品牌记忆偏见（`src/stage3_scaling_and_calibration.py`） |
| **章毓** (Yu Zhang) | 标普 10 大行业 50 股全市场扩展、计量检验与材料打包 | 将标的池扩展 2.5 倍至覆盖标普全部 10 个一级行业的 50 只龙头股（4 万根日 K 线、单股 `<=15%` 与单行业 `<=30%` 限仓），完成 Newey-West HAC 与自助法显著性检验及报告/PPT 编译（`src/stage4b_multisector_expansion.py`、`src/stage5_generate_pptx_and_deliverables.py`） |

---

## 五、目录结构与远程权重清单

```text
Group23_FinTech_AI_Final_Submission/
├── README.md                                     # 项目说明与运行手册（本文档）
├── download_weights.py                           # 模型权重一键下载与校验入口（支持官方源 + 国内镜像自动回退）
├── quickstart.py                                 # 即时推理与回测核验脚本（缺失权重时自动拉取，离线免 API Key）
├── run_quickstart.bat                            # Windows 双击运行入口
├── run_all.py                                    # 全流程 6 阶段自动化调度总控脚本
├── requirements.txt                              # Python 依赖包列表
├── .env.example                                  # 可选 Gemini API Key 模板文件
├── deliverables/                                 # 【直接用于提交的 13 页 PPT、9 页论文 PDF、口语讲稿与矢量图】
├── checkpoints/                                  # 权重存放目录（初始仅含 weights_manifest.json 清单，按需自动下载）
│   ├── weights_manifest.json                     # 全部远程权重的 GitHub Release URL 与 SHA-256 哈希清单
│   └── README.md                                 # 权重说明（下载后生成 kronos_tokenizer_ft / kronos_small_ft 等子目录）
├── src/                                          # 核心模块化 Python 源码 (stage1 ~ stage5, download_weights, 绘图与编译)
├── notebooks/                                    # 5 个按阶段组织的 Jupyter Notebooks (01 ~ 05.ipynb)
├── vendor/Kronos/                                # 上游 Kronos (AAAI 2026) 核心模型网络结构定义 (model/)
├── data/                                         # 本地行情 (raw/) 与匿名映射表 (anonymized/)
├── outputs/                                      # 各阶段产出数据表、图表及 SQLite 多智能体辩论缓存库
├── templates/                                    # NeurIPS 论文样式宏包与 NeurIPS 2026 幻灯片模板
└── dashboard/                                    # 本地实时进度与图表监控网页服务
```

---

## 六、分阶段独立运行与从零复现说明

### 1. 运行全流程总控脚本（自动复用已有缓存并重编全部图表与 PPT）
```bash
python run_all.py
```

### 2. 按阶段单独运行任意模块（或打开 `notebooks/01..05.ipynb` 逐格运行）
```bash
# 阶段 1：行情与 SEC 按披露日对齐、单季 Q4 还原与正则匿名脱敏
python src/stage1_data_and_sec_pit.py

# 阶段 2：Kronos 两阶段防泄露微调与 32 路径蒙特卡洛采样（自动拉取缺失权重）
python src/stage2_kronos_finetune_mc32.py

# 阶段 3：4.1M / 24.7M / 102.3M 多规模评测与 32 路径胜率校准曲线（自动拉取全规模权重）
python src/stage3_scaling_and_calibration.py

# 阶段 4：Tech-20 冲突门控多空辩论、6 组消融回测与实名记忆偏见审计（默认读取本地 SQLite 确定性缓存）
python src/stage4_gemini_debate_and_backtest.py

# 阶段 4B：标普 10 大行业 50 股全市场扩展实验与行业归因
python src/stage4b_multisector_expansion.py

# 阶段 5：一键重绘全部 NeurIPS 图表、生成 13 页英文 PPT 与双语讲稿
python src/stage5_generate_pptx_and_deliverables.py
```

### 3. 启动本地可视化看板（可选）
```bash
python dashboard/server.py
```
启动后在浏览器访问 `http://127.0.0.1:8765` 即可查看各阶段进度、实验指标与全套图表预览。

### 4. 关于重新发起在线大模型 API 请求（可选）
`outputs/agent_decisions_cache.sqlite`（2,060 条）与 `outputs/multisector50_decisions_cache.sqlite`（3,300 条）已完整保存了盲测期每一次多空辩论的结构化 JSON 输出，因此**默认离线即可 100% 精确复现论文中的每一行数字**。  
如果评测时希望清空缓存、重新向在线 Gemini 模型发起实时请求，只需将根目录 `.env.example` 复制为 `.env.local` 并填入有效的 `GEMINI_API_KEY`，再运行阶段 4 / 4B 即可。

---

## 七、核心实验结论速览（盲测区间：`2026-04-01` ~ `2026-11-30`，`T+1` 开盘成交，扣单边 `15 bps`）

1. **上游防泄露修复与 32 路径概率预测**：修补全窗口归一化穿越、分层子词 Teacher Forcing 缺失及 `eval()` 交叉注意力因果掩码漏洞后，未来 5 日验证集交叉熵从 `3.0255` 降至 `2.4807`（下降 `18.0%`）；扩展至 `102.3M` 参数微调后样本外日度 `RankIC` 达 `+0.0535`，同时校准曲线揭示纯 K 线胜率存在明显高估（`ECE = 0.3009`），验证了引入基本面空头审视的必要性。
2. **Tech-20 六组策略消融实验**：本系统取得 `+15.34%` 累计收益、夏普 `0.77`、卡玛 `1.39`，**最大回撤压降至全场最低的 `-17.56%`**（较原版 TradingAgents 的 `-33.85%` 和纯动量的 `-32.60%` 缩减近一半），周胜率达最高的 `57.58%`，冲突门控节省 `29.7%` API 调用；实名 vs. 匿名对照证实公开真实代码会使 8 只明星股中的 7 只出现看多虚高（如 `NVDA` 打分偏移 `+0.049`，导致 `30.0%` 的周度立场翻转）。
3. **标普 10 大行业 50 股全市场扩展验证**：在覆盖标普全部 10 个一级行业（40,000 根日 K 线、1,650 次周度决策、单股 `<=15%` 与单行业 `<=30%` 限仓）的跨行业轮动测试中，纯动量（`-6.29%`）、纯微调 Kronos（`-4.25%`）与原版 TradingAgents（`-3.34%`）扣费后均出现净亏损；**本系统以 `+6.43%` 累计收益、夏普 `0.94`、索提诺 `2.01`、卡玛 `2.32`、最大回撤 `-4.30%` 及周胜率 `63.64%` 位列全部五组策略第一**，在 10 个行业中的 6 个实现正向收益贡献，且相对纯微调 Kronos 的周度超额收益通过统计显著性检验（Newey-West $p = 0.0474$，Block-Bootstrap $p = 0.0410$）。

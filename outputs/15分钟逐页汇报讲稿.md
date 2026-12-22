# 《金融科技与人工智能》期末汇报 — 第 23 组 15 分钟口语讲稿与答辩 Q&A 手册 (13 Slides)

- **课程名称**：《金融科技与人工智能》 (*FinTech & Artificial Intelligence*)
- **小组组号**：第 23 组 (**Group 23**)
- **小组成员**：宋昱君 (Yujun Song)、邓淞译 (Songyi Deng)、张云帆 (Yunfan Zhang)、吴浩宇 (Haoyu Wu)、章毓 (Yu Zhang)
- **配套幻灯片**：`NeurIPS26_Talk_Slides_v2.pptx`（共 13 页全英文 NeurIPS 2026 模板排版，每页备注栏均已内嵌下方中英双语口语讲稿）

## Slide 1 / 13: Title Slide
### 中文口语讲稿
各位老师、同学大家好，我们是第 23 组，成员有宋昱君、邓淞译、张云帆、吴浩宇和章毓。这次《金融科技与人工智能》的期末项目，我们做了一套美股周度选股与仓位管理系统。核心思路是把专门预测 K 线走势的时序基础模型 Kronos，和做基本面讨论的多智能体框架 TradingAgents 结合起来，并且严格按照 DeepFund 的防数据泄露标准，在预训练截止之后的全新市场行情上做盲测验证。

### English Spoken Script
Hi everyone, welcome to our presentation. We're Group 23—Yujun Song, Songyi Deng, Yunfan Zhang, Haoyu Wu, and Yu Zhang—presenting our final project for FinTech and Artificial Intelligence. We built a weekly US stock selection and position-sizing system that combines Kronos, a candlestick time-series foundation model, with TradingAgents, an LLM multi-agent debate framework, and evaluates the entire pipeline on post-cutoff market data under DeepFund's strict anti-leakage protocol.

## Slide 2 / 13: Motivation & problem
### 中文口语讲稿
先说我们为什么要把这两类方法结合起来。大家看左边的 (a) 图，如果只用 Kronos 这类 K 线模型，它的输入只有价格和成交量，完全看不到公司财报；而且它默认把采样出来的多条未来走势直接取平均，一旦里面潜伏着极端暴跌的路径，一平均就被掩盖掉了。再看右边的 (b) 图，如果只用 TradingAgents 让多个大模型角色讨论新闻和指标，它们手里又缺乏客观的收益风险分布做支撑，很容易停留在定性的文字争论；同时不管信号明不明朗，对每只股票每次调仓都跑完整的多轮对话，算力开销很大，还会因为认出知名公司而带有先入为主的偏见。所以底下这个问题就是我们整个工作的论证主线：在不偷看任何未来信息的前提下，能不能用 K 线模型生成的风险分布去约束有选择的大模型辩论，把选股和回撤控制做得更稳。

### English Spoken Script
Let's start with why neither existing paradigm works well on its own. Panel (a) on the left shows a standalone candlestick model like Kronos: it only reads price and volume bars, remains completely blind to corporate financial filings, and collapses its sampled trajectories into a single mean forecast—wiping out extreme crash scenarios. Panel (b) on the right shows a standalone multi-agent LLM debate like TradingAgents: agents argue over text and indicators without an objective return distribution to ground risk, run full multi-round debates indiscriminately on every stock regardless of difficulty, and carry pretraining brand bias whenever they recognize famous tickers. That leads directly to our core research question at the bottom: under strict zero look-ahead rules, can price-derived risk distributions guide selective LLM debate to improve portfolio drawdown control?

## Slide 3 / 13: Related work I: Kronos candlestick model
### 中文口语讲稿
第 3 页先简要介绍我们采用的第一个基础工作 Kronos。顺着示意图从左往右看：它先把过去一段时间的日 K 线喂给一个分层量化分词器，把每一根 K 线拆成两个离散词——粗粒度的词负责抓主趋势，细粒度的词负责补残差细节；接着就像语言模型预测下文一样，用自回归 Transformer 往后推演未来走势。最右边两个框对比了原版做法和我们的改造：我们在读原仓库代码时发现它在窗口归一化等环节混入了未来步的信息，而且推理端默认只保留一个均值；所以我们先把这些前视泄露全部堵上，改成严格只用历史窗口做微调，并且在推理时并行采样出一组多路径轨迹，把完整的左尾下跌分布保留下来。

### English Spoken Script
Slide 3 reviews our first building block, Kronos. Following the diagram from left to right: historical candlestick bars are fed into a hierarchical Binary Spherical Quantization tokenizer, which decomposes each bar into a coarse subtoken capturing the primary trend and a fine subtoken capturing residual detail; a causal Transformer then predicts future subtokens autoregressively like a language model. The two boxes on the right contrast the upstream default with our adaptation: auditing the upstream fine-tuning code, we found it normalized across the full window—leaking future volatility—and collapsed rollouts into a scalar average. We patched those leaks so normalization uses historical lookback bars only, and we sample parallel multi-path trajectories at inference time to preserve the full left-tail downside distribution.

## Slide 4 / 13: Related work II: TradingAgents & DeepFund
### 中文口语讲稿
第 4 页是另外两项相关工作。左边 (a) 图是 TradingAgents 的流程：不同维度的分析师先整理材料，再交给多头和空头角色辩论，最后拍板买卖；它的短板是缺少定量的极端亏损指标做约束，而且对所有标的做无差别的多轮调用。右边 (b) 图展示的是 DeepFund 提出的回测防泄露准则：上面那条橙色时间线是过去很多回测容易犯的错，比如按财报所属的会计季度末去对齐数据，而不是按真正向监管机构公开披露的日期对齐，或者直接把股票真名喂给大模型，这本质上都是提前偷看了答案。我们严格执行下面那条绿色时间线：决策时只准读取前一天已经正式公开披露的财报，把公司名、代码和标志性产品名全部抹掉，信号生成后一律按下一个交易日开盘价扣除交易摩擦成交。

### English Spoken Script
Slide 4 introduces our other two foundational references. Panel (a) on the left shows TradingAgents, where technical, fundamental, and news analysts synthesize reports into a Bull-versus-Bear debate before a trader issues discrete decisions; its limitations are lacking quantitative tail-risk inputs and running full multi-call debates uniformly across every asset. Panel (b) on the right illustrates DeepFund's anti-leakage benchmark rules: the top orange timeline shows how common historical backtests cheat—either by aligning financial ratios by fiscal quarter-end before the official SEC filing date, or by passing unmasked tickers that trigger pretraining hindsight. We enforce the bottom green timeline throughout our study: querying only SEC filings officially disclosed before decision day, scrubbing all corporate and product names, and executing trades at next-day open net of transaction costs.

## Slide 5 / 13: Proposed framework
### 中文口语讲稿
有了前面的铺垫，第 5 页就是我们设计的四阶段整体架构。最左边 (a) 是输入层，一边是只用历史统计量标准化的日 K 线序列，另一边是按披露日严格对齐、补全了独立第四季度单季数据并彻底抹去实体名称的财报与重大事件公告。往右进入 (b)，微调后的 Kronos 对历史序列只编码一次，随后并行解码出多条未来走势，从中提取预期收益、路径分歧度以及最极端情况下的尾部亏损。再往右进入 (c) 的黄色菱形门控，这是我们衔接快慢推理的核心设计：当基本面打分和 K 线预测方向一致、而且路径分歧很小时，没有必要反复争论，直接走上方绿色快速通道做一次轻量汇总；只有当两边信号方向打架、路径不确定性很高、或者刚发布财报事件时，才触发下方橙色通道，依次执行多头建构、空头挑刺和风控裁判裁决。最后在最右边 (d)，综合裁判把握度与下跌风险算出连续仓位，并卡住单股与单行业的集中度上限。

### English Spoken Script
Slide 5 puts our end-to-end architecture together across four stages, (a) through (d). Stage (a) on the left prepares strictly point-in-time inputs: historical candlesticks normalized solely on lookback statistics, paired with disclosed, entity-masked SEC filings whose standalone fourth-quarter cash flows have been restored. Stage (b) encodes the price history once through our fine-tuned Kronos backbone and rolls out parallel trajectories to measure expected return, path dispersion, and worst-case left-tail loss. Stage (c) introduces our conflict-and-uncertainty gate: whenever fundamentals and price trajectories point the same way with low uncertainty, we route to the upper green fast path for a single lightweight summary; we escalate to the lower orange three-step Bull, Bear, and Risk Judge debate only when signals clash, trajectory uncertainty spikes, or a fresh earnings filing arrives. Finally, Stage (d) maps conviction and tail risk into stock- and sector-capped portfolio weights executed at next-day open.

## Slide 6 / 13: Point-in-time SEC filings & risk-penalized sizing
### 中文口语讲稿
第 6 页主要论证两件事：一是脱敏后的基本面数据依然具备足够的区分度，二是仓位公式怎么把下行风险真正管住。看左边两张分布图，展示的是隐去公司身份后、在决策时点已经公开的营收增长、利润率与研发投入结构。可以看到，哪怕完全不告诉模型股票名字，高增长企业和收缩企业、高利润现金牛和高研发投入企业在截面上的画像依然拉开了非常清晰的层次，足够支撑后续的基本面分析。再看右上角的仓位分配公式：分子用风控裁判的把握度乘以综合预期收益，分母则同时放入路径方差和极端尾部亏损的惩罚项。它的作用很直接——哪怕某只股票平均预期再好看，只要它左边的暴跌尾巴拉得太长，分母就会迅速放大，自动把仓位压低甚至清零。

### English Spoken Script
Slide 6 establishes two methodological points: first, that anonymized filings retain rich cross-sectional signal, and second, how our sizing rule enforces downside discipline. On the left, plotting point-in-time revenue growth in Panel (a) and operating margin against R&D intensity in Panel (b) shows that even with every ticker and company name stripped away, fundamental profiles remain sharply differentiated—cleanly separating rapid growers from contracting firms and high-margin cash generators from R&D-intensive businesses. On the upper right is our continuous position-sizing formula: the numerator rewards Judge conviction times blended expected upside, while the denominator penalizes both path variance and excess left-tail CVaR. Mechanistically, even if a stock looks attractive on average, an elongated crash tail inflates the denominator and automatically shrinks or vetoes the position.

## Slide 7 / 13: Probabilistic candlestick forecasting (Kronos-FT)
### 中文口语讲稿
进入实验部分，第 7 页我们先不接大模型，单独验证改进后的 K 线预测模块本身是否有效。左图 (a) 展示了防泄露微调过程中的验证集误差变化，可以看到相比未微调的起点，领域微调让未来预测误差稳步收敛。中间图 (b) 直观画出了单只匿名标的在样本外采样出的多路径价格扇形带，真实收盘落在了预测区间内部。右边表格构成了一个三步递进的消融论证：直接用未微调的原版模型在盲测期选股，基本没有获利能力；加上我们的防泄露微调之后，模型找出了有效的截面排序信号，收益显著改善；在此基础上再把多路径采样算出的波动与尾部亏损惩罚加进去，组合回撤又得到进一步压降。这证明 K 线概率分布本身是扎实的，但纯看价格依然没法预判突发的财报基本面恶化。

### English Spoken Script
Entering the experiments, Slide 7 first isolates the candlestick module on its own before adding any LLM agents, so we can verify each component step by step. Panel (a) on the left tracks multi-day validation loss across fine-tuning epochs relative to the untuned checkpoint, confirming steady out-of-sample convergence once causal patches are applied. Panel (b) visualizes the sampled price trajectory fan and prediction intervals around an actual realized close. The right-hand table forms a clean three-step ablation: untuned zero-shot Kronos fails to make money out of sample; leak-free causal fine-tuning restores strong cross-sectional ranking power; and penalizing positions by multi-path dispersion and tail loss noticeably cushions drawdowns—though pure price dynamics still cannot anticipate sudden fundamental earnings shocks.

## Slide 8 / 13: Model scaling & win-rate calibration
### 中文口语讲稿
第 8 页接着验证两个承上启下的问题：模型规模放大有没有帮助，以及纯 K 线模型报出来的上涨胜率能不能直接轻信。左图 (a) 对比了从小到大不同参数量级在微调前后的样本外排序能力：过小的模型明显欠拟合，扩大模型规模并配合防泄露微调能持续提升截面预测表现，而中等规模微调版在推理速度和区间覆盖上取得了很好的实用平衡。更关键的论证在右图 (b) 的胜率校准曲线：横轴是模型根据多条采样路径算出的预测上涨概率，纵轴是样本外真实上涨的频率，虚线代表理想对角线。可以看到实测蓝线明显比对角线平缓得多——也就是说，当纯 K 线模型给出很高的上涨把握时，真实市场里并没有那么高的胜率，存在系统性的盲目乐观。这一现象直接构成了我们引入基本面空头角色去做交叉把关的实证依据。

### English Spoken Script
Slide 8 tests two bridging questions that directly motivate adding multi-agent debate: how backbone scale affects ranking quality, and whether raw price-based win probabilities are well calibrated. Panel (a) compares small, medium, and large Kronos backbones before and after fine-tuning: tiny capacity clearly underfits, scaling up with causal fine-tuning steadily improves cross-sectional ranking, and the medium fine-tuned model offers a practical latency-versus-coverage trade-off for rolling backtests. More importantly, look at the reliability curve in Panel (b), which plots predicted win probability on the x-axis against actual empirical win frequency on the y-axis relative to the diagonal. The empirical curve stays noticeably flatter than the ideal diagonal at the upper end—meaning whenever a pure candlestick model claims a very high chance of rising, actual outcomes are far closer to a coin toss. That systematic overconfidence proves why raw price win-rates need adversarial fundamental Bear scrutiny.

## Slide 9 / 13: Main result: Tech-20 out-of-sample portfolio
### 中文口语讲稿
第 9 页来到美股科技股池的六组策略盲测对比，用来检验整套融合系统在实盘成交规则下的表现。左边上图是累计净值，下图是水下回撤深度。顺着曲线形态看，各组基线的特征非常分明：黄色点线代表传统量价动量，在板块顺风上涨时冲得很猛，但自身波动极大，一旦遇到秋季板块急跌就会出现深幅回撤；橙色虚线是原版 TradingAgents，由于缺乏定量风险锚点，在盲测期表现低迷且回撤最深；还有一个很关键的消融对照是单轮简单拼接基线，也就是把预测均值直接塞进一段提示词里让大模型打分，它同样没能挡住大跌，因为单一均值掩盖了尾部风险，而且单轮大模型倾向于给出折中的温和判断。相比之下，蓝色实线代表我们的完整方案，在保持稳健正收益的同时，把波动率和最大回撤压到了全部方案的最低水平，将极端回撤砍掉了将近一半。

### English Spoken Script
Slide 9 presents our six-strategy blind backtest on US tech leaders, plotting cumulative wealth on top and underwater drawdowns below. Comparing the trajectory shapes highlights what each design piece contributes: unconstrained Momentum in dotted yellow surges during summer rallies but carries extreme volatility and suffers a deep autumn crash; vanilla TradingAgents in dashed orange struggles throughout with the deepest drawdown because its debates lack quantitative risk bounds; and crucially, Naive-Concat—which simply pastes a scalar mean forecast into a single LLM prompt—still fails to prevent heavy drawdowns because a point mean hides left-tail asymmetry and single-prompt LLMs tend to hedge toward mild bullishness. Our full system in solid blue participates steadily in upside while keeping portfolio volatility lowest and cutting peak-to-trough drawdown roughly in half relative to unconstrained baselines.

## Slide 10 / 13: Entity memorization bias, API cost & debate trace
### 中文口语讲稿
为了搞清楚前面对回撤的控制优势到底是怎么来的，第 10 页从三个角度做机制验证。左图 (a) 检验大模型是否存在品牌记忆偏见：我们把完全相同的财务与预测输入喂给模型两次，一次隐去身份，一次亮出真实股票代码。结果显示绝大多数知名科技巨头只要一亮出真名，模型就会凭空多给看多溢价，在代表性热门股上甚至直接扭转了不少周度的买卖立场，证明蒙眼匿名测试对公平评估不可或缺。中间图 (b) 验证冲突门控的效率，把方向一致的低分歧样本分流给轻量通道后，省下了约三成调用开销。最右边给出了一次典型的避险辩论实录：面对一只短期营收有反弹迹象的匿名标的，多头主张博弈超跌修复，但空头紧盯住财报里的深度亏损以及 K 线分布里极深的左尾风险，风控裁判最终采纳空头意见果断否决建仓，成功避开了随后的一轮急跌。

### English Spoken Script
To verify why our design choices work under the hood, Slide 10 inspects three mechanisms. Panel (a) tests pretraining brand bias by feeding identical financial and forecast inputs twice—once anonymized, once revealing real tickers: nearly every famous tech icon receives an automatic bullish boost just from showing its name, flipping a substantial share of weekly trading decisions on flagship names like NVIDIA and proving why strict entity masking is indispensable. Panel (b) confirms that routing aligned, low-uncertainty states to a fast single pass eliminates roughly three-tenths of total LLM calls without compromising risk protection. The card on the right illustrates how structured debate prevents losses on a real earnings trap (later unmasked as Intel): while the Bull argued for an oversold revenue bounce, the Bear highlighted severe net losses alongside a deep left-tail crash warning from the candlestick distribution, leading the Risk Judge to veto the trade right before a sharp drop.

## Slide 11 / 13: Full-market generalization: S&P 10-sector 50 stocks
### 中文口语讲稿
光在科技股上测试还不够严密，因为大家自然会追问：这套方法是不是只沾了单一高弹性板块的光？为了把论证闭环，第 11 页我们把测试范围扩大到了覆盖标普全部十个一级行业的龙头股池——涵盖金融、医疗、消费、工业、能源、公用事业等不同周期属性的板块，并加上了单股和单一行业的持仓上限约束。看左图 (a) 的净值走势和右侧对比：一旦进入行业轮动明显、风格切换频繁的全市场环境，纯动量、单独用微调 Kronos、以及原版 TradingAgents 这三类单一视角基线在扣除交易摩擦后全部转为亏损；而我们的蓝色实线不仅跑赢了全市场等权基准、在所有对比组里排第一，同时依然保持着最浅的回撤，相对纯价格模型的超额表现也通过了统计显著性检验。中间图 (b) 的行业归因进一步印证，正收益广泛来自金融、科技、必选消费、医疗等多个板块，说明系统具备稳健的跨行业泛化能力。

### English Spoken Script
Evaluating solely on technology stocks leaves an obvious open question: do these gains merely reflect single-sector tailwinds? To close that gap, Slide 11 expands the universe across leading large-caps spanning all ten S&P primary sectors—finance, healthcare, consumer goods, industrials, energy, utilities, and more—under strict single-stock and sector concentration caps. Looking at Panel (a) and the right-hand comparison, once we move into a sector-rotating market where leadership shifts across industries, pure Momentum, standalone fine-tuned Kronos, and vanilla TradingAgents all turn net negative after transaction fees. By contrast, our solid blue portfolio ranks first across every return and risk metric—outperforming the equal-weight market benchmark with shallow drawdowns and statistically significant gains over the standalone price model. Panel (b)'s sector attribution confirms positive contributions across a majority of diverse industries rather than a narrow bet on tech.

## Slide 12 / 13: Team contributions · Group 23
### 中文口语讲稿
第 12 页简要汇报我们第 23 组五位成员的分工协作情况。我们顺着系统的数据流向把工程实现与实验验证拆成了五个紧密衔接的模块：宋昱君负责整体系统架构设计、冲突门控多智能体辩论路由、尾部风险惩罚仓位优化器以及主消融实验；邓淞译负责排查并修补原版 Kronos 的前视归一化与掩码漏洞，完成两阶段领域微调与多路径并行采样；张云帆负责搭建按监管实际披露时点对齐的财报与公告管道、独立第四季度单季流量还原以及全实体正则脱敏；吴浩宇负责不同参数规模模型的扩展性评测、胜率校准可靠性分析与品牌记忆偏见审计；章毓负责全市场十大行业扩展实验、计量经济学显著性检验以及提交代码包与报告文档整合。每个模块都已封装为可独立复现的脚本。

### English Spoken Script
Slide 12 summarizes how the five members of Group 23 collaborated across our modular pipeline. Yujun Song designed the end-to-end architecture, implemented the conflict-gated multi-agent debate router and tail-risk-penalized portfolio optimizer, and conducted the main portfolio ablation study. Songyi Deng diagnosed and patched the upstream Kronos normalization and causal-mask defects, and led the two-stage domain fine-tuning and parallel multi-path sampling. Yunfan Zhang built the point-in-time SEC filing and event pipeline, standalone fourth-quarter cash-flow restoration, and regex entity masking. Haoyu Wu carried out the multi-scale backbone evaluation, win-rate calibration audit, and ticker memorization bias experiments. Finally, Yu Zhang led the ten-sector full-market generalization study, econometric significance testing, and submission packaging. Every module is packaged as an independently runnable script.

## Slide 13 / 13: Conclusion & Limitations
### 中文口语讲稿
最后一页做个总结。回顾整条论证链条，我们先修复了 K 线基础模型微调中的前视泄露并提取出多路径尾部风险分布，接着通过校准实验指出纯价格胜率存在高估倾向，进而设计了按信号冲突触发的多空辩论与尾部风险惩罚配权机制；在严格按披露日对齐、抹除实体名称、次日开盘扣费成交的盲测标准下，既大幅节约了大模型推理开销，又在科技股和全市场跨行业两个实验池里显著改善了下行回撤控制。目前工作也存在三方面客观局限：一是实验标的集中在高流动性美股大盘股，尚未覆盖交易摩擦更大的中小盘股；二是采用固定比例交易成本，还未引入针对大资金的非线性盘中冲击成本模型；三是基本面信息基于定期财报和重大事项公告，尚未接入盘中实时新闻流。我们的代码、云端权重自动拉取脚本和审计日志已全部整理完毕，谢谢各位老师和同学，欢迎大家提问！

【答辩逻辑速查：1. 科技股池里为何累计收益不如纯动量？单边行情下纯动量高波动满仓追涨、回调时深幅暴跌，且一旦放到十大行业轮动市场，纯动量与纯价格模型扣费后全部转负，只有我们的融合系统保持正收益排第一；2. 为何不只做统计概率校准？仅对价格概率做单调数学缩放依然看不到财报里的亏损暴雷；3. 修了原版哪三个漏洞？全窗口归一化混入未来波动、细粒度子词缺 Teacher Forcing、验证模式下交叉注意力因果掩码失效。】

### English Spoken Script
To wrap up our argument: we first fixed upstream look-ahead leaks in the candlestick foundation model and extracted multi-path tail-risk distributions; next, our calibration audit revealed that raw price win probabilities tend to be overconfident, motivating selective fundamental Bear scrutiny; finally, gating multi-agent debate on signal conflict and sizing positions against left-tail risk saved substantial LLM compute while consistently protecting against deep drawdowns across both tech and ten-sector full-market universes under strict point-in-time, entity-masked next-day execution. Three honest scope boundaries remain: our universe focuses on liquid US large-caps rather than illiquid small-caps, transaction costs are modeled via a flat proportional fee rather than nonlinear block-order impact, and fundamental inputs rely on periodic SEC filings rather than streaming intraday news. Our runnable code, auto-downloader for cloud-hosted weights, and audit logs are all packaged and ready. Thank you, and we welcome your questions!

[Quick Q&A Logic Cues: 1) Why did Momentum look higher on Tech-20? Unconstrained single-sector beta chasing brings huge volatility and deep crash drawdowns, and once tested across rotating S&P sectors, all single-view baselines turn net negative while Ours ranks first. 2) Why not just statistically recalibrate win rates? Monotonic price rescaling still has zero visibility into corporate filing red flags. 3) Three upstream Kronos bugs fixed: full-window normalization leak, missing teacher forcing on fine subtoken, and disabled causal mask during validation.]

---

# 答辩高频追问与口语化回答准备 (Defense Q&A Preparation — 聚焦机制与论证逻辑)

### Q1：在科技股实验里（第 9 页），你们方法的累计收益不如纯动量和纯微调 Kronos 高，为什么论证你们的系统更优？
- **中文口语回答**：主要从风险代价和跨市场泛化两层逻辑来看。第一，在单一高景气板块的顺风期，不加风险约束的动量策略靠高仓位追逐高弹性标的虽然短期冲得高，但伴随极高的波动率，遇到板块回调就会出现实盘资金难以承受的深幅回撤；我们的系统核心目标是风险调整后的稳健性，把极端回撤砍掉了将近一半。第二也是更有说服力的证据，在第 11 页把标的池扩展到覆盖标普全部十个一级行业的轮动市场之后，纯动量和纯微调 Kronos 在扣除交易摩擦后全都变成了净亏损，而我们的融合系统拿到了全场第一且跑赢市场基准，证明多模态辩论加尾部风控在真实多行业环境里才真正站得住脚。
- **English Answer**: Two main arguments: risk-adjusted survivability and cross-sector generalization. In a single rallying sector, unconstrained momentum chases high-beta winners at the cost of massive volatility and severe crash drawdowns, whereas our system cuts peak-to-trough drawdown roughly in half. More decisively, once we move to a rotating ten-sector market (Slide 11), both pure momentum and standalone Kronos turn net negative after transaction fees, while our full framework ranks first overall.

### Q2：第 8 页既然测出纯 K 线模型的上涨胜率存在高估，为什么不直接做统计概率校准（比如温度缩放或保序回归），而非要引入大模型多空辩论？
- **中文口语回答**：单纯的事后统计校准我们也分析过，它的局限在于只能在历史量价内部做单调的数值压缩，模型依然完全看不到公司财报基本面的变化。比如遇到一家公司账面出现巨额亏损或经营恶化，对 K 线胜率做任何数学缩放都识别不出这种基本面地雷。所以我们没有停留在数值缩放上，而是把价格路径算出的左尾极端亏损指标连同当期披露的财报一起交给空头角色和风控裁判，靠跨模态的信息互补去筛掉假突破；当然，未来把统计校准和基本面辩论叠加上去，效果还能进一步细化。
- **English Answer**: Statistical post-processing like Platt or isotonic scaling only rescales price-derived probabilities monotonically—it still has zero visibility into corporate financial disclosures. When a firm's balance sheet or earnings deteriorate sharply, rescaling price probabilities alone cannot detect fundamental distress. Pairing left-tail price risk with point-in-time filings inside an adversarial Bear-and-Judge debate resolves cross-modal blind spots that univariate calibration cannot.

### Q3：你们在实验设计上具体做了哪些动作，来保证大模型没有偷看未来信息、也没靠认出热门股票作弊？
- **中文口语回答**：我们在工程上卡了三道关。第一是严格卡死时间线：盲测区间完全放在预训练截止之后，所有财报一律按监管官网的实际公开披露日期过滤，绝不用会计期末倒推，并且信号产生后统一按下一个交易日开盘价成交，杜绝盘后发财报却按当天收盘价买入的穿越。第二是彻底抹除身份线索：除了删掉代码和公司名，连高管姓名、代表性产品词也全部用正则清洗干净，同时把绝对股价统一重定基，防止模型靠股价高低猜出公司。第三是用第 10 页的实名与匿名对照实验做了反证：同样的数据一旦亮出真实名字，大模型对热门股就会明显拔高看多打分甚至改判，反过来证实了我们做匿名盲测确实挡住了品牌记忆的干扰。
- **English Answer**: Three concrete safeguards: first, strict temporal causality—evaluating exclusively post-cutoff, aligning filings by official SEC disclosure dates rather than fiscal period ends, and executing at next-day open; second, thorough entity scrubbing—stripping tickers, company names, executives, and product aliases while re-indexing prices so price levels cannot reveal identity; and third, empirical verification via our paired real-versus-masked audit on Slide 10, which proves unmasking names actively inflates conviction on famous icons.

### Q4：报告里提到你们排查并修补了原版 Kronos 微调代码的三个漏洞，具体是什么问题？
- **中文口语回答**：这三个都是我们在复现原仓库微调脚本时定位到的代码级缺陷。第一个是窗口归一化穿越：原代码把历史回看窗口和未来待预测的那几天拼在一起算均值和标准差，一旦未来几天发生暴跌把标准差拉大，历史输入特征就提前感知到了波动变化，我们改成了严格只用历史窗口算统计量。第二个是分层预测缺了教师强制引导：原版每根 K 线先预测粗词再预测细词，但微调时直接拿带噪声的采样粗词去训细词，导致收敛不稳，我们补上了用真实粗词引导细词训练。第三个是验证模式掩码失效：原版交叉注意力层把因果掩码开关直接绑在了训练状态变量上，结果一切换到验证模式算整段损失时，因果遮罩反而被关掉了。把这三处修干净之后，验证集误差才真正实现了合理的收敛。
- **English Answer**: First, full-window normalization leakage: upstream computed mean and standard deviation across history and future target bars together, leaking future volatility into inputs; we restricted statistics strictly to historical bars. Second, missing teacher forcing: during fine-tuning, the fine subtoken head was conditioned on noisy sampled coarse tokens rather than ground-truth coarse tokens. Third, disabled validation causal masking: cross-attention tied its causal mask flag directly to `self.training`, accidentally turning off causal masking during `.eval()` validation.

### Q5：把预测结果直接拼进单轮提示词（Naive-Concat）和你们的多空辩论机制，核心论证差异在哪？
- **中文口语回答**：第 9 页之所以专门设了单轮简单拼接这个消融组，就是为了回答这个问题。实验里单轮拼接依然出现了很深的回撤，原因有两点：第一，只往提示词里塞一个均值预测，等于把左尾极端大跌的不对称风险给丢掉了；第二，让同一个大模型在同一段话里既看利好又看利空，大模型非常容易“和稀泥”，倾向于给出温和偏多的折中分数。而我们把角色拆开，强制空头角色专门围绕左尾极端亏损指标和财报短板去挑刺，再赋予独立风控裁判一票否决权，遇到高危标的时才能果断砍仓避险。
- **English Answer**: Our Naive-Concat ablation isolates exactly this question and still suffers deep drawdowns for two reasons. First, passing only a point mean conceals asymmetric left-tail crash risk. Second, asking a single prompt to weigh mixed pros and cons induces LLM hedging toward mild bullishness. Separating an explicit Bear role tasked with arguing from left-tail CVaR and weak financial ratios gives the independent Risk Judge concrete grounds to issue hard vetoes.

### Q6：第 5 页冲突门控的路由规则是怎么定的？把一部分股票交给轻量模型快速处理会不会漏掉潜在风险？
- **中文口语回答**：门控规则完全是在盲测之前的验证集阶段固定的，进入盲测期后不做任何调参。在机制设计上我们采取了宁严勿松的“或”逻辑：只要基本面打分与 K 线预测方向相反、或者多路径分歧度偏高、又或者近期刚发布过财报重大公告，三条里满足任何一条都会自动升级到完整的三步多空辩论；只有两边信号方向一致且路径不确定性很低的明朗标的才走轻量汇总。更关键的是，哪怕走了快速通道的股票，最后进组合时照样要经过仓位公式分母上的路径方差和尾部亏损双重惩罚，风控底线并不会放松。
- **English Answer**: All routing criteria were locked on the validation split prior to blind testing using a conservative OR rule: any directional clash between fundamentals and price forecasts, elevated trajectory dispersion, or recent earnings event escalates to full three-step debate. Moreover, even fast-routed stocks still pass through the exact same variance and left-tail risk denominator penalty during portfolio sizing.

### Q7：周频调仓带来的换手摩擦怎么考虑？交易成本会不会侵蚀掉策略优势？
- **中文口语回答**：我们在回测核算时专门按组合持有期内的真实价格漂移修正了换手率，统一按次日开盘价撮合，并且设定了比美股大盘龙头实际机构交易佣金加价差高出数倍的保守双边摩擦标准。因为我们的实验标的都是流动性极高的标普大盘蓝筹股，在这个偏严苛的扣费标准下，全市场多行业组合依然稳健跑赢了几乎不换手的等权买入持有基准，说明策略赚取的是真实的风险规避与跨行业配置收益，而不是纸面高频价差。
- **English Answer**: We account for price-drift-adjusted turnover executed at next-day open and deduct a conservative transaction fee several times wider than typical institutional spread-plus-commission on liquid S&P large-caps. Even net of this strict friction penalty, our multi-sector portfolio outperforms low-turnover equal-weight buy-and-hold, showing the gains come from genuine risk avoidance and cross-sector allocation.

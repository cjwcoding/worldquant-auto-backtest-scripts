# WorldQuant BRAIN Simulate 功能与参数速查（中文总结）

## 1. Simulate 的核心结构
Simulate 可以分为两大部分：

- 回测输入设置：你在运行 alpha 之前配置的参数（市场、股票池、风控、缺失值处理等）。
- 回测输出结果：运行后用于评估 alpha 的指标（IS/Semi-OS/OS、Sharpe、Fitness、Turnover、Self-correlation 等）。

---

## 2. 输入参数区（Settings）字段级说明

下面按“字段名 -> 含义 -> 常见影响”写详细版。

### 2.1 基础范围字段
- `Language`
  - 含义：表达式语言类型，常见 `Fast Expression`。
  - 影响：决定你可用的操作符语法和函数族。
- `Instrument Type`
  - 含义：资产类别，常见 `Equity`。
  - 影响：决定可用数据字段和交易规则口径。
- `Region`
  - 含义：市场区域（USA/CHN/JPN 等）。
  - 影响：直接改变样本股票、行业结构、流动性环境。
- `Universe`
  - 含义：股票池大小与筛选规则（如 TOP3000/TOP1000）。
  - 影响：池子越大，覆盖更广但噪声更高；池子更小，流动性通常更好但容量较小。
- `Delay`
  - 含义：信号生效的时间延迟（常见 Delay 1）。
  - 影响：Delay 越小通常越“快”，但约束与可实现性检查更严格。

### 2.2 风险与执行字段
- `Neutralization`
  - 含义：中性化层级（None/Market/Sector/Industry/Subindustry）。
  - 影响：层级越细，去公共暴露越强，通常更不容易“押行业方向”。
- `Decay`
  - 含义：仓位平滑参数，决定持仓“记忆长度”。
  - 影响：Decay 增大常降低 Turnover，但可能削弱信号灵敏度。
- `Truncation`
  - 含义：单票权重截断上限（如 0.01/0.03/0.05）。
  - 影响：防集中度；截断过紧会损失 alpha 强度，过松会增集中风险。
- `Pasteurization`
  - 含义：是否严格按当前 universe 进行计算与处理。
  - 影响：会改变 universe 外样本在运算链中的行为，进而影响稳定性。
- `Unit Handling`
  - 含义：量纲检查策略（常见 `Verify`）。
  - 影响：减少“单位不一致”导致的伪信号。
- `NaN Handling`
  - 含义：缺失值处理方式（On/Off）。
  - 影响：对稀疏字段很关键，开关变化可能显著改变换手和稳定性。
- `Max Trade`
  - 含义：单日最大交易约束开关。
  - 影响：打开后可抑制换手和冲击，但可能牺牲收益响应速度。
- `Max Position`
  - 含义：单票/单方向最大持仓约束开关。
  - 影响：控制集中度与尾部风险。

### 2.3 回测区间字段
- `Test Period`
  - 含义：在 IS 内部切出验证段（train/test 思路）。
  - 影响：用于检验是否过拟合，不等于 OS。
- `startDate / endDate`（API/脚本常见）
  - 含义：回测时间窗口。
  - 影响：不同市场周期会显著影响 Sharpe/Fitness。
- `visualization`（API/脚本常见）
  - 含义：是否启用可视化输出开关。
  - 影响：通常不改策略结果，仅影响展示行为。

---

## 3. 结果区（Results）字段级说明

### 3.1 Aggregate Data（结果页总览）
- `Sharpe`
  - 含义：风险调整收益能力。
  - 解读：越高越好，但要结合 Turnover、Sub-universe 和 Self-correlation 一起看。
- `Fitness`
  - 含义：平台综合质量分（收益、稳定性、换手等综合）。
  - 解读：常用于初筛是否“可用”。
- `Returns`
  - 含义：收益表现（按平台口径统计）。
  - 解读：不能单看高低，需要配合 Drawdown 和 Margin。
- `Turnover`
  - 含义：换手率。
  - 解读：过高通常不稳且更容易被成本侵蚀；过低有时说明信号钝化。
- `Margin`
  - 含义：单位成交效率指标。
  - 解读：可帮助识别“赚得多但效率差”的策略。
- `Drawdown`
  - 含义：回撤水平。
  - 解读：和 Sharpe 一起衡量稳定性。

### 3.2 Yearly Table（年度分解）
- `Year`：年份。
- `Sharpe`：该年 Sharpe。
- `Turnover`：该年换手。
- `Fitness`：该年综合得分。
- `Returns`：该年收益。
- `Drawdown`：该年最大回撤。
- `Margin`：该年效率。
- `Long Count / Short Count`：多头/空头持仓数量。

用途：判断策略是否只靠某一年“运气好”，或是否长期稳定。

### 3.3 Correlation / Testing Status
- `Self-Correlation`
  - 含义：与已提交或历史 alpha 的相关性检查。
  - 常见失败：`SELF_CORRELATION value > cutoff`。
- `IS Testing Status`
  - 含义：平台的规则检查结果（PASS/FAIL/PENDING）。
  - 常见检查项：`LOW_SHARPE`、`LOW_FITNESS`、`LOW_SUB_UNIVERSE_SHARPE`、`CONCENTRATED_WEIGHT`、`SELF_CORRELATION`。

### 3.4 脚本结果文件（你本地 `simulated_alphas_*.csv`）字段
- `id`：alpha 唯一标识。
- `name`：alpha 名称（可能为空或自动命名）。
- `status`：状态（如 `UNSUBMITTED`）。
- `grade`：平台分级（`INFERIOR`/`AVERAGE`/`GOOD`/`EXCELLENT`/`SPECTACULAR`）。
- `fitness` / `sharpe` / `returns` / `turnover` / `margin`：核心绩效字段。
- `self_correlation_result`：自相关检查状态（PASS/FAIL/PENDING）。
- `self_correlation_value`：对应自相关数值。
- `check_fail_count`：失败检查项数量。
- `settings`：该 alpha 的完整回测设置快照（JSON）。
- `regular`：alpha 表达式正文。
- `date`：结果落盘日期（脚本时间戳口径）。

---

## 4. IS / Semi-OS / OS 一次讲清

- `IS (In-Sample)`：你主要可见并用于研究开发的样本区间。
- `IS 内 Test Period`：你在 IS 内再切出的验证段，不等于 OS。
- `Semi-OS`：平台隐藏的近段数据用于额外评估（具体口径以平台为准）。
- `OS (Out-of-Sample)`：提交后进入样本外阶段，平台会按 OS 资格/规则继续评估。

---

## 5. 实战最该优先吃透的 8 个点

下面不是“名词列表”，而是你每天都要用到的 8 条实战规则。

### 5.1 Region（市场）
- 你在什么市场做 alpha，数据分布就完全不同。
- 同一表达式在 USA 能跑通，不代表在 CHN/JPN 也成立。
- 建议：先固定一个主战场（如 USA），不要频繁跨市场比较。

### 5.2 Universe（股票池）
- Universe 决定容量、流动性和噪声水平。
- TOP3000 更广但噪声更高；TOP500 更稳但容量更小。
- 建议：先在 TOP3000 找到可用信号，再尝试向更小池子迁移验证稳健性。

### 5.3 Delay（时点可得性）
- Delay 控制“你何时可以使用该信号”。
- Delay 改变后，很多 alpha 表现会明显变化。
- 建议：默认先做 Delay 1，避免因为时点假设过激导致后续不可提交。

### 5.4 Neutralization（中性化）
- Neutralization 本质是在去公共风险暴露。
- 不中性化时，alpha 可能只是行业轮动；中性化后更像组内选股能力。
- 建议：先用 Industry/Subindustry 测试，比较中性化前后的 Sharpe 与稳定性。

### 5.5 Decay（持仓平滑）
- Decay 决定信号“反应快慢”。
- Decay 小：反应快、换手高；Decay 大：更平滑、换手低。
- 建议：出现 `LOW_FITNESS` 且换手高时，优先尝试提高 Decay。

### 5.6 Truncation（单票约束）
- Truncation 控制单股票权重上限，解决集中度问题。
- 太松容易触发集中度风险，太紧会削弱 alpha 强信号。
- 建议：常从 0.03~0.05 开始扫，再按集中度/收益做微调。

### 5.7 Test Period（IS 内验证）
- Test Period 是在 IS 内再切一段做验证，不是 OS。
- 用它看“没参与调参”的区间是否还能保持表现。
- 建议：有可用 alpha 后，必须开 Test Period 再看是否掉得太多。

### 5.8 IS/OS + Self-correlation（提交前最后两关）
- IS 好不代表可提交，最终还要过相关性与样本外约束。
- Self-correlation 过高是最常见拦截项之一。
- 建议：提交前先做本地去相似，再在平台看 check 明确失败项（尤其 SELF_CORRELATION / LOW_SUB_UNIVERSE_SHARPE）。

这 8 条共同决定三件事：

- 你的 alpha 是不是真的在“选股”，还是在吃公共暴露。
- 你的收益是否可交易、可延续，而不是只在某段历史有效。
- 你的候选是否能通过平台提交规则，而不是停在回测好看。

---

## 6. 一句话工作流（推荐）

1. 先定市场与股票池（Region/Universe/Delay）。
2. 再做风险控制（Neutralization/Decay/Truncation）。
3. 跑 IS + Test Period 看稳健性。
4. 看 Results（Sharpe/Fitness/Turnover/Margin/Drawdown）。
5. 看 Self-correlation，避免提交冲突。
6. 再进入提交前检查与 OS 阶段观察。

---

## 7. 你现在可以直接用的理解模板

“我先定义交易范围和可用信息时点，再用中性化与仓位约束管理风险，随后通过 IS 与验证段检查稳健性，最后结合 Sharpe/Fitness/Turnover/Self-correlation 判断该 alpha 是否值得提交。”

---

## 8. 参考链接（你给出的来源）

- IQC Guidelines: https://www.worldquant.com/brain/iqc-guidelines/
- Tymen Wiki（Settings）: https://wiki.untymen.com/%E7%BB%8F%E6%B5%8E%E5%AD%A6/WorldQuant/%E2%9A%99%EF%B8%8FSettings/
- Tymen Wiki（Note in ONE）: https://wiki.untymen.com/%E7%BB%8F%E6%B5%8E%E5%AD%A6/WorldQuant/a/
- Simulation Results 参数资料: https://www.scribd.com/document/930689609/Parameters-in-the-Simulation-Results

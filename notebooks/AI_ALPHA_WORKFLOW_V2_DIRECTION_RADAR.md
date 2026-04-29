# AI Alpha 工作流 V2（Direction Radar 版）

## 1. 这版改了什么

本次新增了一个批次级评估脚本：

- `code/scripts/direction_radar.py`

它的目标不是判断“单条 alpha 好不好”，而是判断“这一批 alpha 的方向值不值得继续挖”。

输出：

- `data/csv/shortlist/<YY_M_D>/direction_radar_YYYY-MM-DD_HHMMSS.csv`
- `data/csv/shortlist/<YY_M_D>/direction_radar_YYYY-MM-DD_HHMMSS.json`

---

## 2. 为什么要加 Direction Radar

之前流程主要是：

1. 生成表达式
2. 跑回测
3. 看单条结果（Sharpe/Fitness/Check Submission）

问题是容易出现两种误判：

- 单条分高但方向无持续性
- 单条分低但方向其实有潜力（表达式结构没挖到）

Direction Radar 通过“批次统计”减少这种误判。

---

## 3. Direction Radar 评估维度

对每个结果文件（可视为一轮方向）计算：

- `n`：样本数
- `mean_sharpe / std_sharpe / max_sharpe`
- `mean_fitness`
- `strict_pass_rate`：`check_fail_count==0` 且 `self_correlation_result==PASS`
- `soft_pass_rate`：`check_fail_count==0`
- `p_value`：均值是否显著高于 1.0（小样本优先 bootstrap）
- `bimodality_coeff`：是否有双峰子群迹象
- `op_family_count`：算子族覆盖数（时间序列、分组、数学、条件、全局排名、滞后）
- `DSI`：方向强度指数（综合统计显著性、天花板、通过率、稳定性）

并给出信号灯：

- `GREEN`：方向明显可继续
- `YELLOW`：证据混合，继续但要控风险
- `RED`：方向偏弱，建议结构性改动
- `DEAD`：高置信弱方向，建议止损换向

---

## 4. 命令用法

### 4.1 分析最近结果（默认）

```powershell
python code/scripts/direction_radar.py
```

默认会从：

- `data/csv/results/*/simulated_alphas_*.csv`

中取最近文件做分析。

### 4.2 指定某一批或多批结果

```powershell
python code/scripts/direction_radar.py `
  --input-csv data/csv/results/26_4_29/simulated_alphas_2026-04-29_224550.csv `
  --input-csv data/csv/results/26_4_29/simulated_alphas_2026-04-29_203405.csv `
  --limit-files 8
```

### 4.3 自定义输出

```powershell
python code/scripts/direction_radar.py `
  --limit-files 12 `
  --output-csv data/csv/shortlist/26_4_29/radar_custom.csv `
  --output-json data/csv/shortlist/26_4_29/radar_custom.json
```

---

## 5. 推荐的日常循环（V2）

1. `sync-submitted`
2. 生成并回测一小批（例如 8~20 条）
3. 跑 `direction_radar.py`
4. 根据信号灯做决策：
   - `GREEN`：在同方向做细化（窗口、权重、风控）
   - `YELLOW`：继续 1~2 轮，但扩大算子族
   - `RED`：换结构，不只改参数
   - `DEAD`：写入 anti-pattern，切新方向
5. 再做 `before-after` + `check submission`

---

## 6. 关于 GP（遗传规划）在本流程中的角色

GP 的意义不是“自动出高分”，而是“自动做结构搜索”。

在 V2 里建议：

- `diverse` 负责稳定覆盖
- `gp` 负责结构突变和新组合探索

推荐配比：

- `diverse : gp = 7 : 3`

如果 Radar 连续多轮 `RED/DEAD`，优先加 GP 比例去做结构性探索；  
如果连续 `GREEN`，降低 GP 比例，转向细化优化。

---

## 7. 当前已知限制

1. `strict_pass_rate` 依赖 `self_correlation_result`，若很多是 `PENDING`，会偏保守。
2. `p_value` 在极小样本下稳定性有限，不能替代人工判断。
3. Radar 是“方向导航器”，不是最终提交器；提交前仍要走平台 `Check Submission`。

---

## 8. 下一步建议

若要再升级，可做三件事：

1. 把 Radar 接到 `factor_miner.py` 子命令里，做到一条命令闭环。
2. 增加 `anti_patterns.csv`，自动避开重复失败结构。
3. 把 `before-and-after score_change` 纳入 DSI，形成 IQC 目标导向评分。


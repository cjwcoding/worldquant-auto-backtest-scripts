# Factor Mining Steps

## 0. 准备凭证

在用户目录放置 `brain_credentials.txt`，格式：

```json
["your_username", "your_password"]
```

Windows 通常是 `C:\Users\<你用户名>\brain_credentials.txt`。

## 1. 只生成待模拟因子

```powershell
python code/scripts/factor_miner.py generate --dataset-id fundamental6 --field-type MATRIX --max-fields 40 --generation-mode diverse --max-alphas 300 --pairwise-max 120
```

说明：`generate/mine/autopilot` 产出的 pending 文件默认都会自动追加时间戳，避免覆盖。
时间戳与按日分桶目录统一使用本地时区（Asia/Shanghai）。

## 2. 只跑模拟队列

```powershell
python code/scripts/factor_miner.py simulate --max-concurrent 3 --batch-size 20
```

结果默认写入：
- `data/csv/results/<YY_M_D>/simulated_alphas_YYYY-MM-DD_HHMMSS.csv`
- `data/jsonl/results/<YY_M_D>/simulated_alphas_YYYY-MM-DD_HHMMSS.jsonl`
- `data/csv/failed/<YY_M_D>/failed_alphas_YYYY-MM-DD_HHMMSS.csv`
- `data/logs/simulation.log`

说明（新）：
- `results` 文件按“每行 key=value”格式写入，例如：`id=xxxx | fitness=1.12 | sharpe=1.35 | turnover=0.08 ...`，无表头。
- `pending` 不再被读完即删，脚本通过 `*.state.json` 记录读取进度；原始 `pending` 会完整保留（含 `settings`）。
- 如果要从头重跑同一个 pending：加 `--reset-pending-state`。

## 3. 一键生成 + 模拟

```powershell
python code/scripts/factor_miner.py mine --dataset-id fundamental6 --field-type MATRIX --max-fields 40 --generation-mode diverse --max-alphas 300 --pairwise-max 120 --max-concurrent 2 --batch-size 10 --poll-interval 8
```

建议先做小规模冒烟（更稳）：

```powershell
python code/scripts/factor_miner.py mine --dataset-id fundamental6 --field-type MATRIX --max-fields 15 --generation-mode diverse --max-alphas 120 --pairwise-max 40 --max-concurrent 1 --batch-size 8 --poll-interval 10
```

## 3.5 每日同步已提交因子（强烈建议）

每天先同步一次已提交/活跃因子缓存，这样生成器会把这些表达式也计入历史，减少撞相似度。

```powershell
python code/scripts/factor_miner.py sync-submitted --max-scan 1200
```

输出文件：
- `data/csv/submitted/submitted_alphas.csv`
- `data/meta/submitted_cache_state.json`

说明：
- 默认一天只更新一次（按本地时区）；同一天重复执行会提示已更新。
- 如果当天想强制刷新：加 `--force`。

## 3.6 新默认门槛：先看 IQC Before/After，再做 Check Submission

每个 alpha 在生成并完成模拟后，先看 IQC `before-and-after-performance`：

- 第一优先：`score_change > 0`（提升 IQC IS 分）
- 次优先：`score_change >= -100`（可继续观察）
- 否则：先不做 `check submission`，直接回炉优化

命令（对一整份结果批量拉 IQC before/after）：

```powershell
python code/scripts/factor_miner.py before-after --competition-id IQC2026S1 --input-csv data/csv/results/<YY_M_D>/simulated_alphas_YYYY-MM-DD_HHMMSS.csv
```

输出文件：`data/csv/shortlist/<YY_M_D>/before_after_performance_YYYY-MM-DD_HHMMSS.csv`

快速筛出继续做 `check submission` 的候选（`score_change >= -100`）：

```powershell
Import-Csv data/csv/shortlist/<YY_M_D>/before_after_performance_YYYY-MM-DD_HHMMSS.csv `
| Where-Object { [double]$_.score_change -ge -100 } `
| Sort-Object { [double]$_.score_change } -Descending `
| Select-Object alpha_id,before_score,after_score,score_change,before_sharpe,after_sharpe,before_fitness,after_fitness
```

说明：
- 这里的 `score_change` 是 `after_score - before_score`。
- `before-after` 通过后，再到平台做 `Check Submission`。

## 4. 自动筛选候选因子

```powershell
python code/scripts/factor_miner.py select --min-fitness 1.0 --min-sharpe 1.0 --max-turnover 0.7
```

如果不传 `--input`，默认递归选 `data/csv/results` 下最新的 `simulated_alphas_*.csv`。

## 5. 生成模式说明

- `--generation-mode diverse`：默认，优先生成多样化表达式并随机打散队列，适合先挖质量。
- `--generation-mode cartesian`：旧版全排列，数量大、同质化高，通常只用于大规模扫参。
- `--generation-mode gp`：遗传规划（GP）扩展模式。先随机初始化表达式种群，再做选择/交叉/变异迭代，输出更“进化式”的候选。

GP 模式常用参数（`generate` 和 `mine` 都支持）：

```powershell
python code/scripts/factor_miner.py mine `
  --dataset-id fundamental6 --field-type MATRIX `
  --generation-mode gp --max-fields 40 --max-alphas 120 `
  --gp-pop-size 120 --gp-generations 8 --gp-elite-size 16 `
  --gp-tournament-size 5 --gp-mutation-rate 0.35 `
  --gp-crossover-rate 0.50 --gp-random-rate 0.15 `
  --gp-max-branches 2 --gp-history-limit 4000 `
  --max-concurrent 2 --batch-size 10
```

如果你想让 GP 明确避开 `group_rank`：

```powershell
python code/scripts/factor_miner.py generate --generation-mode gp --gp-no-group-rank
```

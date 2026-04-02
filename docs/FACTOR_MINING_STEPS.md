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
- `results` 文件按“每行 key=value”格式写入，例如：`fitness=1.12 | sharpe=1.35 | turnover=0.08 ...`，无表头、无 `id/name`。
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

## 4. 自动筛选候选因子

```powershell
python code/scripts/factor_miner.py select --min-fitness 1.0 --min-sharpe 1.0 --max-turnover 0.7
```

如果不传 `--input`，默认递归选 `data/csv/results` 下最新的 `simulated_alphas_*.csv`。

## 5. 生成模式说明

- `--generation-mode diverse`：默认，优先生成多样化表达式并随机打散队列，适合先挖质量。
- `--generation-mode cartesian`：旧版全排列，数量大、同质化高，通常只用于大规模扫参。

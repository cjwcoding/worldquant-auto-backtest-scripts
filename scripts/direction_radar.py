import argparse
import csv
import json
import math
import random
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean, median
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from pytz import timezone


RESULT_KV_DELIM = " | "
LOCAL_TIMEZONE_NAME = "Asia/Shanghai"
DEFAULT_BOOTSTRAP_ROUNDS = 1200

OP_TOKEN_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(")

MATH_OPS = {
    "abs",
    "log",
    "sqrt",
    "exp",
    "power",
    "signed_power",
    "inverse",
    "round",
    "floor",
    "ceil",
}
COND_OPS = {
    "if_else",
    "trade_when",
    "is_nan",
    "is_finite",
    "and",
    "or",
    "not",
}
GLOBAL_RANK_OPS = {
    "rank",
    "zscore",
    "scale",
    "normalize",
    "percentile",
    "quantile",
}
LAG_OPS = {
    "ts_delay",
    "delay",
    "kth_element",
}


@dataclass
class BatchMetrics:
    batch: str
    file_path: str
    n: int
    mean_sharpe: float
    median_sharpe: float
    std_sharpe: float
    min_sharpe: float
    max_sharpe: float
    mean_fitness: float
    strict_pass_rate: float
    soft_pass_rate: float
    p_value: float
    test_used: str
    bimodality_coeff: float
    op_family_count: int
    op_family_coverage: str
    dsi: float
    signal: str
    action: str
    sample_hint: str


def local_now_str(fmt: str = "%Y-%m-%d_%H%M%S") -> str:
    return datetime.now(timezone(LOCAL_TIMEZONE_NAME)).strftime(fmt)


def current_bucket() -> str:
    now = datetime.now(timezone(LOCAL_TIMEZONE_NAME))
    return f"{now.year % 100}_{now.month}_{now.day}"


def parse_result_kv_line(line: str) -> Dict[str, str]:
    row: Dict[str, str] = {}
    for part in line.strip().split(RESULT_KV_DELIM):
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        row[key.strip()] = value.strip()
    return row


def read_result_rows(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8", errors="ignore")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return []
    first = lines[0]
    is_kv = ("=" in first) and (RESULT_KV_DELIM in first) and ("," not in first.split("=", 1)[0])
    if is_kv:
        rows: List[Dict[str, str]] = []
        for line in lines:
            parsed = parse_result_kv_line(line)
            if parsed:
                rows.append(parsed)
        return rows
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def as_float(value: object) -> Optional[float]:
    if value is None:
        return None
    text = str(value).strip()
    if text == "":
        return None
    try:
        return float(text)
    except ValueError:
        return None


def pop_std(values: Sequence[float]) -> float:
    n = len(values)
    if n <= 1:
        return 0.0
    mu = mean(values)
    var = sum((x - mu) ** 2 for x in values) / (n - 1)
    return math.sqrt(max(var, 0.0))


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def one_sided_t_pvalue(samples: Sequence[float], mu0: float = 1.0) -> Optional[float]:
    n = len(samples)
    if n < 3:
        return None
    s = pop_std(samples)
    if s <= 1e-12:
        return 0.0 if mean(samples) > mu0 else 1.0
    t_stat = (mean(samples) - mu0) / (s / math.sqrt(n))
    # Normal approximation for one-sided p-value.
    return max(0.0, min(1.0, 1.0 - norm_cdf(t_stat)))


def bootstrap_one_sided_pvalue(
    samples: Sequence[float],
    mu0: float = 1.0,
    rounds: int = DEFAULT_BOOTSTRAP_ROUNDS,
    seed: int = 20260429,
) -> float:
    n = len(samples)
    if n == 0:
        return 1.0
    rng = random.Random(seed + n)
    le_count = 0
    for _ in range(max(50, rounds)):
        m = mean(rng.choices(samples, k=n))
        if m <= mu0:
            le_count += 1
    return le_count / max(50, rounds)


def skew_kurtosis(values: Sequence[float]) -> Tuple[float, float]:
    n = len(values)
    if n < 4:
        return 0.0, 0.0
    mu = mean(values)
    centered = [x - mu for x in values]
    m2 = sum(x * x for x in centered) / n
    if m2 <= 1e-12:
        return 0.0, 0.0
    m3 = sum(x ** 3 for x in centered) / n
    m4 = sum(x ** 4 for x in centered) / n
    skew = m3 / (m2 ** 1.5)
    kurt_excess = (m4 / (m2 * m2)) - 3.0
    return skew, kurt_excess


def bimodality_coefficient(values: Sequence[float]) -> float:
    n = len(values)
    if n < 4:
        return 0.0
    g, k = skew_kurtosis(values)
    denom = k + (3.0 * ((n - 1) ** 2) / ((n - 2) * (n - 3)))
    if abs(denom) < 1e-12:
        return 0.0
    return (g * g + 1.0) / denom


def operator_families(expression: str) -> List[str]:
    expr = str(expression or "")
    ops = [m.group(1).lower() for m in OP_TOKEN_RE.finditer(expr)]
    families = set()
    for op in ops:
        if op.startswith("ts_"):
            families.add("time_series")
        if op.startswith("group_"):
            families.add("group")
        if op in MATH_OPS:
            families.add("math")
        if op in COND_OPS:
            families.add("condition")
        if op in GLOBAL_RANK_OPS:
            families.add("global_rank")
        if op in LAG_OPS:
            families.add("lag_shift")
    return sorted(families)


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, value))


def compute_dsi(
    p_value: float,
    max_sharpe: float,
    strict_pass_rate: float,
    mean_sharpe: float,
    std_sharpe: float,
) -> float:
    s_ttest = _clip01(1.0 - p_value)
    s_ceiling = _clip01(max_sharpe / 2.0)
    s_passrate = _clip01(strict_pass_rate)
    if abs(mean_sharpe) <= 1e-9:
        cv = 999.0
    else:
        cv = std_sharpe / abs(mean_sharpe)
    s_consist = 1.0 / (1.0 + max(0.0, cv))
    return 0.30 * s_ttest + 0.25 * s_ceiling + 0.25 * s_passrate + 0.20 * s_consist


def classify_signal(
    *,
    n: int,
    mean_sharpe: float,
    max_sharpe: float,
    p_value: float,
    dsi: float,
    op_family_count: int,
    bc: float,
) -> Tuple[str, str, str]:
    # Guardrails: small samples are never RED/DEAD.
    if n < 5:
        return "YELLOW", "sample too small", "继续探索，优先扩样本到 >=10"
    if n < 10:
        if max_sharpe >= 1.7:
            return "YELLOW", "ceiling protected", "有天花板，继续做结构变体1-2轮"
        return "YELLOW", "small-sample guard", "先扩样本，不做强判断"

    # GREEN: significant + decent level.
    if p_value < 0.05 and mean_sharpe >= 1.20 and dsi >= 0.62:
        return "GREEN", "significant signal", "加码预算，做参数细化和风控微调"

    # DEAD: high confidence weak direction.
    if (
        n >= 12
        and mean_sharpe < 0.90
        and max_sharpe < 1.20
        and dsi < 0.35
        and op_family_count >= 4
    ):
        return "DEAD", "triple evidence dead-end", "记录anti-pattern并换方向"

    # RED: weak batch but not dead.
    if dsi < 0.45 and mean_sharpe < 1.05 and max_sharpe < 1.45:
        if bc > 0.556:
            return "YELLOW", "bimodal protected", "疑似双峰，拆子群继续验证"
        return "RED", "weak direction", "做结构性改动：换字段组合或算子族"

    return "YELLOW", "mixed evidence", "谨慎继续，优先扩展算子族和结构多样性"


def rankdata(values: Sequence[float]) -> List[float]:
    indexed = sorted(enumerate(values), key=lambda t: t[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j + 2) / 2.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_rho(values: Sequence[float]) -> Optional[float]:
    n = len(values)
    if n < 3:
        return None
    x = list(range(1, n + 1))
    rx = rankdata(x)
    ry = rankdata(values)
    mx = mean(rx)
    my = mean(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    sy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if sx <= 1e-12 or sy <= 1e-12:
        return None
    return cov / (sx * sy)


def mann_whitney_effect_r(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return None
    all_vals = list(x) + list(y)
    ranks = rankdata(all_vals)
    r1 = sum(ranks[:n1])
    u1 = r1 - n1 * (n1 + 1) / 2.0
    return (2.0 * u1) / (n1 * n2) - 1.0


def collect_input_files(
    *,
    input_csv: Sequence[str],
    input_glob: str,
    limit_files: int,
) -> List[Path]:
    files: List[Path] = []
    for raw in input_csv:
        p = Path(raw).expanduser()
        if p.exists() and p.is_file():
            files.append(p.resolve())
    if not files:
        files.extend(sorted(Path(".").glob(input_glob), key=lambda p: p.stat().st_mtime, reverse=True))
    dedup: List[Path] = []
    seen = set()
    for p in files:
        rp = p.resolve()
        if rp in seen:
            continue
        seen.add(rp)
        dedup.append(rp)
    return dedup[: max(1, limit_files)]


def analyze_file(path: Path, bootstrap_rounds: int, seed: int) -> Optional[Tuple[BatchMetrics, List[float]]]:
    rows = read_result_rows(path)
    if not rows:
        return None

    sharpe_vals: List[float] = []
    fitness_vals: List[float] = []
    strict_pass = 0
    soft_pass = 0
    fam_union = set()
    for row in rows:
        sharpe = as_float(row.get("sharpe"))
        if sharpe is None:
            continue
        sharpe_vals.append(sharpe)
        fitness = as_float(row.get("fitness"))
        if fitness is not None:
            fitness_vals.append(fitness)

        fail_count = as_float(row.get("check_fail_count"))
        fail_is_zero = (fail_count == 0.0)
        sc_result = str(row.get("self_correlation_result", "")).strip().upper()
        if fail_is_zero:
            soft_pass += 1
        if fail_is_zero and sc_result == "PASS":
            strict_pass += 1

        expr = str(row.get("regular", ""))
        fam_union.update(operator_families(expr))

    n = len(sharpe_vals)
    if n == 0:
        return None

    mean_sh = mean(sharpe_vals)
    std_sh = pop_std(sharpe_vals)
    median_sh = median(sharpe_vals)
    min_sh = min(sharpe_vals)
    max_sh = max(sharpe_vals)
    mean_fit = mean(fitness_vals) if fitness_vals else float("nan")
    strict_rate = strict_pass / n
    soft_rate = soft_pass / n

    if n < 8:
        p_value = bootstrap_one_sided_pvalue(
            sharpe_vals,
            mu0=1.0,
            rounds=bootstrap_rounds,
            seed=seed,
        )
        test_used = "bootstrap"
    else:
        p_approx = one_sided_t_pvalue(sharpe_vals, mu0=1.0)
        if p_approx is None:
            p_approx = bootstrap_one_sided_pvalue(
                sharpe_vals,
                mu0=1.0,
                rounds=bootstrap_rounds,
                seed=seed,
            )
            test_used = "bootstrap"
        else:
            test_used = "t-approx"
        p_value = p_approx

    bc = bimodality_coefficient(sharpe_vals)
    dsi = compute_dsi(
        p_value=p_value,
        max_sharpe=max_sh,
        strict_pass_rate=strict_rate,
        mean_sharpe=mean_sh,
        std_sharpe=std_sh,
    )
    signal, sample_hint, action = classify_signal(
        n=n,
        mean_sharpe=mean_sh,
        max_sharpe=max_sh,
        p_value=p_value,
        dsi=dsi,
        op_family_count=len(fam_union),
        bc=bc,
    )

    metrics = BatchMetrics(
        batch=path.stem,
        file_path=str(path),
        n=n,
        mean_sharpe=mean_sh,
        median_sharpe=median_sh,
        std_sharpe=std_sh,
        min_sharpe=min_sh,
        max_sharpe=max_sh,
        mean_fitness=mean_fit,
        strict_pass_rate=strict_rate,
        soft_pass_rate=soft_rate,
        p_value=p_value,
        test_used=test_used,
        bimodality_coeff=bc,
        op_family_count=len(fam_union),
        op_family_coverage=",".join(sorted(fam_union)),
        dsi=dsi,
        signal=signal,
        action=action,
        sample_hint=sample_hint,
    )
    return metrics, sharpe_vals


def save_csv(path: Path, rows: Iterable[BatchMetrics]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "batch",
        "file_path",
        "n",
        "mean_sharpe",
        "median_sharpe",
        "std_sharpe",
        "min_sharpe",
        "max_sharpe",
        "mean_fitness",
        "strict_pass_rate",
        "soft_pass_rate",
        "p_value",
        "test_used",
        "bimodality_coeff",
        "op_family_count",
        "op_family_coverage",
        "dsi",
        "signal",
        "sample_hint",
        "action",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)


def save_json(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Direction radar for alpha mining batches.")
    parser.add_argument(
        "--input-csv",
        action="append",
        default=[],
        help="Specific result csv path. Repeat this argument for multiple files.",
    )
    parser.add_argument(
        "--input-glob",
        default="data/csv/results/*/simulated_alphas_*.csv",
        help="Glob for result csv files if --input-csv is not provided.",
    )
    parser.add_argument("--limit-files", type=int, default=12)
    parser.add_argument("--bootstrap-rounds", type=int, default=DEFAULT_BOOTSTRAP_ROUNDS)
    parser.add_argument("--seed", type=int, default=20260429)
    parser.add_argument("--output-csv", default="")
    parser.add_argument("--output-json", default="")
    args = parser.parse_args()

    files = collect_input_files(
        input_csv=args.input_csv,
        input_glob=args.input_glob,
        limit_files=args.limit_files,
    )
    if not files:
        print("[direction-radar] no input result csv found.")
        return 1

    analyzed: List[BatchMetrics] = []
    sharpe_series: List[List[float]] = []
    for path in files:
        result = analyze_file(path, bootstrap_rounds=args.bootstrap_rounds, seed=args.seed)
        if result is None:
            continue
        metrics, sharpe_vals = result
        analyzed.append(metrics)
        sharpe_series.append(sharpe_vals)

    if not analyzed:
        print("[direction-radar] no valid rows with sharpe found.")
        return 1

    # Keep chronological order for trend metrics.
    analyzed_sorted = sorted(analyzed, key=lambda r: Path(r.file_path).stat().st_mtime)
    series_sorted = [
        sharpe_series[[m.batch for m in analyzed].index(row.batch)]
        for row in analyzed_sorted
    ]

    mean_series = [row.mean_sharpe for row in analyzed_sorted]
    rho = spearman_rho(mean_series)
    mw_effect = None
    if len(series_sorted) >= 2:
        mw_effect = mann_whitney_effect_r(series_sorted[-2], series_sorted[-1])

    bucket = current_bucket()
    stamp = local_now_str()
    output_csv = Path(args.output_csv) if args.output_csv else Path(
        f"data/csv/shortlist/{bucket}/direction_radar_{stamp}.csv"
    )
    output_json = Path(args.output_json) if args.output_json else Path(
        f"data/csv/shortlist/{bucket}/direction_radar_{stamp}.json"
    )
    save_csv(output_csv, analyzed_sorted)

    payload = {
        "generated_at": local_now_str("%Y-%m-%d %H:%M:%S"),
        "timezone": LOCAL_TIMEZONE_NAME,
        "input_files": [str(p) for p in files],
        "batches": [row.__dict__ for row in analyzed_sorted],
        "trend": {
            "spearman_rho_mean_sharpe": rho,
            "mann_whitney_effect_last2": mw_effect,
            "mean_sharpe_series": mean_series,
        },
    }
    save_json(output_json, payload)

    print(f"[direction-radar] analyzed_batches={len(analyzed_sorted)}")
    print(f"[direction-radar] csv={output_csv.resolve()}")
    print(f"[direction-radar] json={output_json.resolve()}")
    if rho is not None:
        print(f"[direction-radar] trend_spearman_rho={rho:.4f}")
    if mw_effect is not None:
        print(f"[direction-radar] last2_mw_effect_r={mw_effect:.4f}")
    top = sorted(analyzed_sorted, key=lambda r: r.dsi, reverse=True)[:3]
    for item in top:
        print(
            f"[direction-radar] top batch={item.batch} "
            f"DSI={item.dsi:.3f} signal={item.signal} "
            f"mean_sharpe={item.mean_sharpe:.3f} n={item.n}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

import argparse
import csv
import json
import random
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple


RESULT_KV_DELIM = " | "


def date_bucket_now() -> str:
    now = datetime.now()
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
    if ("=" in first) and (RESULT_KV_DELIM in first) and ("," not in first.split("=", 1)[0]):
        out: List[Dict[str, str]] = []
        for line in lines:
            parsed = parse_result_kv_line(line)
            if parsed:
                out.append(parsed)
        return out
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def count_completed_backtests(result_csv: Path) -> int:
    rows = read_result_rows(result_csv)
    count = 0
    for row in rows:
        status = str(row.get("status", "")).strip().upper()
        if not status or status == "ERROR":
            continue
        count += 1
    return count


def run_cmd(cmd: List[str], cwd: Path) -> Tuple[int, str]:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="ignore",
    )
    return proc.returncode, proc.stdout


def extract_result_csv(stdout: str, root: Path) -> Optional[Path]:
    m = re.search(r"result_csv=([^\s]+)", stdout)
    if not m:
        return None
    p = Path(m.group(1).strip().strip(","))
    return p if p.is_absolute() else (root / p).resolve()


def extract_localgate_output(stdout: str, root: Path) -> Optional[Path]:
    m = re.search(r"output=([^\r\n]+)", stdout)
    if not m:
        return None
    p = Path(m.group(1).strip())
    return p if p.is_absolute() else (root / p).resolve()


def save_state(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")


BASE_SETTINGS = {
    "instrumentType": "EQUITY",
    "region": "USA",
    "universe": "TOP3000",
    "delay": 1,
    "pasteurization": "ON",
    "unitHandling": "VERIFY",
    "nanHandling": "ON",
    "maxTrade": "OFF",
    "maxPosition": "OFF",
    "language": "FASTEXPR",
    "visualization": False,
    "startDate": "2019-01-01",
    "endDate": "2023-12-31",
}

GROUPS = ["industry", "subindustry", "sector"]
TS_WIN = [20, 33, 44, 66, 88, 120, 160, 200, 220]
BF_WIN = [120, 160, 180, 200, 220]
FIELDS_A = [
    "cashflow_op",
    "income",
    "operating_income",
    "interest_expense",
    "assets",
    "liabilities_curr",
    "debt",
    "return_assets",
    "return_equity",
    "sales_ps",
    "bookvalue_ps",
    "capex",
    "cashflow_dividends",
    "fnd6_txndbr",
    "fnd6_txdba",
    "inventory_turnover",
    "fnd6_newqv1300_rectrq",
    "fnd6_rectr",
]
FIELDS_B = [
    "pcr_oi_20",
    "pcr_oi_360",
    "implied_volatility_mean_skew_20",
    "implied_volatility_mean_skew_60",
    "implied_volatility_call_20",
    "implied_volatility_put_20",
    "implied_volatility_mean_20",
    "implied_volatility_call_60",
    "implied_volatility_put_60",
    "implied_volatility_mean_60",
    "beta_last_60_days_spy",
    "beta_last_360_days_spy",
]
PRICE_FIELDS = ["open", "high", "low", "close", "vwap", "volume", "cap"]


def _ratio(a: str, b: str) -> str:
    return f"({a}/({b}+1))"


def _ts_rank(expr: str, bf: int, tw: int) -> str:
    return f"ts_rank(winsorize(ts_backfill({expr},{bf}),std=4),{tw})"


def _group_wrap(signal: str, group: str, mode: str) -> str:
    if mode == "group_rank":
        return f"group_rank({signal},{group})"
    if mode == "group_zscore":
        return f"group_zscore({signal},{group})"
    return f"group_neutralize({signal},densify({group}))"


def make_expr(rng: random.Random) -> str:
    group = rng.choice(GROUPS)
    bf1 = rng.choice(BF_WIN)
    bf2 = rng.choice(BF_WIN)
    w1 = rng.choice(TS_WIN)
    w2 = rng.choice(TS_WIN)
    w3 = rng.choice(TS_WIN)
    mode = rng.choice(["group_rank", "group_zscore", "group_neutralize"])

    f1 = rng.choice(FIELDS_A)
    f2 = rng.choice(FIELDS_A)
    f3 = rng.choice(FIELDS_B)
    f4 = rng.choice(FIELDS_B)
    coeff1 = rng.uniform(0.15, 0.65)
    coeff2 = rng.uniform(0.10, 0.50)

    pattern = rng.randint(0, 5)
    if pattern == 0:
        s1 = _ts_rank(_ratio(f1, "assets"), bf1, w1)
        s2 = _ts_rank(_ratio(f2, "assets"), bf2, w2)
        return _group_wrap(f"{s1}-{coeff1:.2f}*{s2}", group, mode)
    if pattern == 1:
        s1 = _ts_rank(f"({f3}-{f4})", bf1, w1)
        s2 = _ts_rank(_ratio("debt", "assets"), bf2, w2)
        return _group_wrap(f"{s1}-{coeff1:.2f}*{s2}", group, mode)
    if pattern == 2:
        s1 = _ts_rank("((close-vwap)/(high-low+0.01*vwap))", bf1, w1)
        s2 = _ts_rank("((high-low)/(vwap+1))", bf2, w2)
        return f"rank({s1}-{coeff1:.2f}*{s2})"
    if pattern == 3:
        core = _group_wrap(
            f"{_ts_rank(_ratio(f1,'assets'),bf1,w1)}-{coeff1:.2f}*{_ts_rank(_ratio(f2,'assets'),bf2,w2)}",
            group,
            "group_neutralize",
        )
        return f"({core})*(0.70+0.30*rank(-ts_delta(cap,5)))"
    if pattern == 4:
        s1 = _ts_rank(f"({rng.choice(PRICE_FIELDS)}/{rng.choice(PRICE_FIELDS)} )", bf1, w1)
        s2 = _ts_rank(_ratio(rng.choice(FIELDS_A), "assets"), bf2, w2)
        return _group_wrap(f"{s1}+{coeff1:.2f}*{s2}", group, mode)
    s1 = _ts_rank(_ratio("cashflow_op", "assets"), bf1, w1)
    s2 = _ts_rank(_ratio("liabilities_curr", "assets"), bf2, w2)
    s3 = _ts_rank(f"({f3}-{f4})", bf1, w3)
    return _group_wrap(f"{s1}-{coeff1:.2f}*{s2}+{coeff2:.2f}*{s3}", group, mode)


def make_settings(rng: random.Random) -> Dict[str, object]:
    s = dict(BASE_SETTINGS)
    s["decay"] = rng.choice([6, 8, 10, 12, 14, 16, 18, 20, 22])
    s["truncation"] = rng.choice([0.02, 0.03, 0.04, 0.05, 0.06])
    s["neutralization"] = rng.choice(["INDUSTRY", "SUBINDUSTRY", "SECTOR"])
    return s


def write_pending(path: Path, rows: List[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["type", "regular", "settings"])
        w.writeheader()
        w.writerows(rows)


def generate_pending(path: Path, count: int, seed: int) -> int:
    rng = random.Random(seed)
    seen = set()
    rows: List[Dict[str, str]] = []
    tries = 0
    max_tries = max(count * 20, 200)
    while len(rows) < count and tries < max_tries:
        tries += 1
        expr = make_expr(rng)
        key = re.sub(r"\s+", "", expr.lower())
        if key in seen:
            continue
        seen.add(key)
        rows.append(
            {
                "type": "REGULAR",
                "regular": expr,
                "settings": json.dumps(make_settings(rng), ensure_ascii=True),
            }
        )
    write_pending(path, rows)
    return len(rows)


def campaign(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    script = root / "code" / "scripts" / "factor_miner.py"
    gate_script = root / "code" / "scripts" / "local_corr_gate.py"
    submitted_csv = (root / args.submitted_csv).resolve()
    results_dir = (root / args.results_dir).resolve()
    pending_dir = (root / args.pending_dir).resolve() / date_bucket_now()
    pending_dir.mkdir(parents=True, exist_ok=True)
    log_path = (root / args.log_file).resolve()
    state_path = (root / args.state_file).resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    round_idx = 0
    rounds: List[Dict[str, object]] = []

    sync_cmd = [
        sys.executable,
        str(script),
        "sync-submitted",
        "--output",
        str(submitted_csv),
        "--force",
    ]
    rc, out = run_cmd(sync_cmd, root)
    with log_path.open("a", encoding="utf-8") as f:
        f.write("\n===== sync-submitted =====\n")
        f.write(out + "\n")
    print(out.strip())
    if rc != 0:
        print("[campaign-static] warning: sync-submitted failed, continue.")

    while total < args.target and round_idx < args.max_rounds:
        round_idx += 1
        save_state(
            state_path,
            {
                "target": args.target,
                "total_completed_backtests": total,
                "last_round": round_idx,
                "phase": "round_start",
                "rounds": rounds[-50:],
            },
        )
        seed = args.seed + round_idx * 131
        ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        pending_raw = pending_dir / f"static_round_{round_idx:03d}_{ts}.csv"
        generated = generate_pending(pending_raw, args.round_generate, seed)

        gate_cmd = [
            sys.executable,
            str(gate_script),
            "--pending",
            str(pending_raw),
            "--submitted",
            str(submitted_csv),
            "--results-dir",
            str(results_dir),
            "--cutoff",
            str(args.local_corr_cutoff),
            "--max-result-files",
            str(args.local_corr_max_result_files),
            "--result-min-fitness",
            str(args.local_corr_result_min_fitness),
            "--result-min-sharpe",
            str(args.local_corr_result_min_sharpe),
        ]
        rc_gate, out_gate = run_cmd(gate_cmd, root)
        pending_sim = extract_localgate_output(out_gate, root) or pending_raw
        if pending_sim is None or not pending_sim.exists():
            pending_sim = pending_raw

        sim_cmd = [
            sys.executable,
            str(script),
            "simulate",
            "--credentials",
            args.credentials,
            "--pending",
            str(pending_sim),
            "--max-concurrent",
            str(args.max_concurrent),
            "--batch-size",
            str(args.batch_size),
            "--poll-interval",
            str(args.poll_interval),
            "--submit-retries",
            str(args.submit_retries),
            "--disable-submission-check",
            "--disable-local-corr-gate",
        ]
        rc_sim, out_sim = run_cmd(sim_cmd, root)
        result_csv = extract_result_csv(out_sim, root)
        completed = 0
        if result_csv is not None and result_csv.exists():
            completed = count_completed_backtests(result_csv)
            total += completed

        round_info = {
            "round": round_idx,
            "seed": seed,
            "generated": generated,
            "gate_rc": rc_gate,
            "sim_rc": rc_sim,
            "pending_raw": str(pending_raw),
            "pending_sim": str(pending_sim),
            "result_csv": str(result_csv) if result_csv else "",
            "completed_backtests": completed,
            "total_completed_backtests": total,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        rounds.append(round_info)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(f"\n===== round {round_idx} seed={seed} =====\n")
            f.write(out_gate + "\n")
            f.write(out_sim + "\n")

        save_state(
            state_path,
            {
                "target": args.target,
                "total_completed_backtests": total,
                "last_round": round_idx,
                "phase": "round_done",
                "rounds": rounds[-50:],
            },
        )

        print(
            f"[campaign-static] round={round_idx} generated={generated} "
            f"completed={completed} total={total}/{args.target}"
        )

        if args.sync_every > 0 and round_idx % args.sync_every == 0:
            rc, out = run_cmd(sync_cmd, root)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(f"\n===== sync-submitted round={round_idx} =====\n")
                f.write(out + "\n")
            print(f"[campaign-static] sync round={round_idx} rc={rc}")

    print(f"[campaign-static] finished total={total} target={args.target}")
    return 0 if total >= args.target else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Daily static-expression campaign until target backtest count.")
    p.add_argument("--root", default=".")
    p.add_argument("--credentials", default="brain_credentials.txt")
    p.add_argument("--target", type=int, default=500)
    p.add_argument("--max-rounds", type=int, default=120)
    p.add_argument("--round-generate", type=int, default=28)
    p.add_argument("--seed", type=int, default=20260421)
    p.add_argument("--max-concurrent", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=20)
    p.add_argument("--poll-interval", type=int, default=3)
    p.add_argument("--submit-retries", type=int, default=20)
    p.add_argument("--sync-every", type=int, default=10)
    p.add_argument("--local-corr-cutoff", type=float, default=0.56)
    p.add_argument("--local-corr-max-result-files", type=int, default=320)
    p.add_argument("--local-corr-result-min-fitness", type=float, default=1.0)
    p.add_argument("--local-corr-result-min-sharpe", type=float, default=1.1)
    p.add_argument("--pending-dir", default="data/csv/pending")
    p.add_argument("--results-dir", default="data/csv/results")
    p.add_argument("--submitted-csv", default="data/csv/submitted/submitted_alphas.csv")
    p.add_argument("--state-file", default="data/meta/daily_backtest_campaign_static_state.json")
    p.add_argument("--log-file", default="data/logs/daily_backtest_campaign_static.log")
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    raise SystemExit(campaign(args))

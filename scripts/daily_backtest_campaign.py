import argparse
import json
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
    import csv

    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def count_completed_backtests(result_csv: Path) -> int:
    rows = read_result_rows(result_csv)
    count = 0
    for row in rows:
        status = str(row.get("status", "")).strip().upper()
        if not status:
            continue
        if status == "ERROR":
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


def latest_result_after(results_root: Path, started_at: datetime) -> Optional[Path]:
    candidates = sorted(results_root.rglob("simulated_alphas_*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    for path in candidates:
        mtime = datetime.fromtimestamp(path.stat().st_mtime)
        if mtime >= started_at:
            return path
    return None


def extract_result_csv(stdout: str) -> Optional[Path]:
    m = re.search(r"result_csv=([^\s]+)", stdout)
    if not m:
        return None
    raw = m.group(1).strip().strip(",")
    return Path(raw)


def save_state(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")


def campaign(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    script = root / "code" / "scripts" / "factor_miner.py"
    results_root = (root / args.results_dir).resolve()
    pending_root = (root / args.pending_dir).resolve()
    submitted_csv = (root / args.submitted_csv).resolve()
    bucket = date_bucket_now()
    pending_bucket = pending_root / bucket
    pending_bucket.mkdir(parents=True, exist_ok=True)
    state_path = (root / args.state_file).resolve()
    log_path = (root / args.log_file).resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    rounds: List[Dict[str, object]] = []
    mode_cycle = ["diverse", "gp", "diverse", "gp", "diverse"]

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
        print("[campaign] warning: sync-submitted failed, continue anyway.")

    for round_idx in range(1, args.max_rounds + 1):
        if total >= args.target:
            break
        save_state(
            state_path,
            {
                "target": args.target,
                "total_completed_backtests": total,
                "running_bucket": bucket,
                "last_round": round_idx,
                "phase": "round_start",
                "rounds": rounds[-50:],
            },
        )
        if args.sync_every > 0 and round_idx > 1 and (round_idx - 1) % args.sync_every == 0:
            rc, out = run_cmd(sync_cmd, root)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(f"\n===== sync-submitted round={round_idx} =====\n")
                f.write(out + "\n")
            print(f"[campaign] sync round={round_idx} rc={rc}")

        mode = mode_cycle[(round_idx - 1) % len(mode_cycle)]
        seed = args.seed + round_idx * 97
        round_goal = min(args.round_size, args.target - total)
        max_alphas = max(round_goal * args.expand_factor, round_goal)
        max_fields = args.max_fields_gp if mode == "gp" else args.max_fields_diverse
        pairwise = args.pairwise_max_gp if mode == "gp" else args.pairwise_max_diverse
        pending_name = f"daily500_round_{round_idx:03d}_{datetime.now().strftime('%Y-%m-%d_%H%M%S')}.csv"
        pending_path = pending_bucket / pending_name
        started = datetime.now()

        cmd = [
            sys.executable,
            str(script),
            "mine",
            "--credentials",
            args.credentials,
            "--dataset-id",
            args.dataset_id,
            "--field-type",
            args.field_type,
            "--search",
            args.search,
            "--pending",
            str(pending_path),
            "--seed",
            str(seed),
            "--generation-mode",
            mode,
            "--max-fields",
            str(max_fields),
            "--max-alphas",
            str(max_alphas),
            "--pairwise-max",
            str(pairwise),
            "--gp-pop-size",
            str(args.gp_pop_size),
            "--gp-generations",
            str(args.gp_generations),
            "--gp-elite-size",
            str(args.gp_elite_size),
            "--gp-tournament-size",
            str(args.gp_tournament_size),
            "--gp-mutation-rate",
            str(args.gp_mutation_rate),
            "--gp-crossover-rate",
            str(args.gp_crossover_rate),
            "--gp-random-rate",
            str(args.gp_random_rate),
            "--gp-max-branches",
            str(args.gp_max_branches),
            "--max-concurrent",
            str(args.max_concurrent),
            "--batch-size",
            str(args.batch_size),
            "--poll-interval",
            str(args.poll_interval),
            "--submit-retries",
            str(args.submit_retries),
            "--disable-submission-check",
            "--local-corr-cutoff",
            str(args.local_corr_cutoff),
            "--local-corr-submitted",
            str(submitted_csv),
            "--local-corr-results-dir",
            str(results_root),
        ]

        rc, out = run_cmd(cmd, root)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(f"\n===== round {round_idx} mode={mode} seed={seed} =====\n")
            f.write(out + "\n")

        result_csv = extract_result_csv(out)
        if result_csv is not None:
            if not result_csv.is_absolute():
                result_csv = (root / result_csv).resolve()
        else:
            result_csv = latest_result_after(results_root, started)

        completed = 0
        if result_csv is not None and result_csv.exists():
            completed = count_completed_backtests(result_csv)
            total += completed

        info = {
            "round": round_idx,
            "mode": mode,
            "seed": seed,
            "max_alphas": max_alphas,
            "return_code": rc,
            "result_csv": str(result_csv) if result_csv else "",
            "completed_backtests": completed,
            "total_completed_backtests": total,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        rounds.append(info)
        save_state(
            state_path,
            {
                "target": args.target,
                "total_completed_backtests": total,
                "running_bucket": bucket,
                "last_round": round_idx,
                "rounds": rounds[-50:],
            },
        )
        print(
            f"[campaign] round={round_idx} mode={mode} completed={completed} "
            f"total={total}/{args.target} rc={rc}"
        )

    print(f"[campaign] finished total_completed_backtests={total} target={args.target}")
    return 0 if total >= args.target else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run daily alpha mining rounds until backtest count target is reached.")
    p.add_argument("--root", default=".")
    p.add_argument("--credentials", default="brain_credentials.txt")
    p.add_argument("--dataset-id", default="fundamental6")
    p.add_argument("--field-type", default="MATRIX")
    p.add_argument("--search", default="")
    p.add_argument("--target", type=int, default=500)
    p.add_argument("--round-size", type=int, default=18)
    p.add_argument("--expand-factor", type=int, default=3)
    p.add_argument("--max-rounds", type=int, default=80)
    p.add_argument("--seed", type=int, default=20260421)
    p.add_argument("--max-concurrent", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=18)
    p.add_argument("--poll-interval", type=int, default=3)
    p.add_argument("--submit-retries", type=int, default=20)
    p.add_argument("--max-fields-diverse", type=int, default=120)
    p.add_argument("--max-fields-gp", type=int, default=90)
    p.add_argument("--pairwise-max-diverse", type=int, default=140)
    p.add_argument("--pairwise-max-gp", type=int, default=100)
    p.add_argument("--gp-pop-size", type=int, default=64)
    p.add_argument("--gp-generations", type=int, default=8)
    p.add_argument("--gp-elite-size", type=int, default=8)
    p.add_argument("--gp-tournament-size", type=int, default=4)
    p.add_argument("--gp-mutation-rate", type=float, default=0.35)
    p.add_argument("--gp-crossover-rate", type=float, default=0.45)
    p.add_argument("--gp-random-rate", type=float, default=0.20)
    p.add_argument("--gp-max-branches", type=int, default=4)
    p.add_argument("--local-corr-cutoff", type=float, default=0.58)
    p.add_argument("--sync-every", type=int, default=8)
    p.add_argument("--pending-dir", default="data/csv/pending")
    p.add_argument("--results-dir", default="data/csv/results")
    p.add_argument("--submitted-csv", default="data/csv/submitted/submitted_alphas.csv")
    p.add_argument("--state-file", default="data/meta/daily_backtest_campaign_state.json")
    p.add_argument("--log-file", default="data/logs/daily_backtest_campaign.log")
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    raise SystemExit(campaign(args))

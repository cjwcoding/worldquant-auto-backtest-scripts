import argparse
import csv
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


RESULT_KV_DELIM = " | "
TOKEN_RE = re.compile(r"[a-z_][a-z0-9_]*|\d+\.\d+|\d+", re.IGNORECASE)
FIELD_RE = re.compile(r"\b[a-z]+[a-z0-9]*\d+_[A-Za-z0-9_]+\b")
SPACE_RE = re.compile(r"\s+")
FUNC_RE = re.compile(r"\b([a-z_][a-z0-9_]*)\s*\(", re.IGNORECASE)
NUMERIC_TOKEN_RE = re.compile(r"^\d+(?:\.\d+)?$")
NOVELTY_STOPWORDS = {
    "rank",
    "zscore",
    "winsorize",
    "ts_backfill",
    "ts_rank",
    "ts_zscore",
    "ts_mean",
    "ts_av_diff",
    "ts_delta",
    "ts_corr",
    "group_rank",
    "group_zscore",
    "group_neutralize",
    "densify",
}
GROUP_KEYWORDS = {
    "market",
    "sector",
    "industry",
    "subindustry",
    "country",
    "exchange",
    "bucket",
}
PARAM_KEYWORDS = {
    "std",
    "lag",
    "rettype",
    "dense",
    "factor",
    "hump",
    "driver",
    "constant",
    "target_tvr",
    "lambda_min",
    "lambda_max",
    "on",
    "off",
    "true",
    "false",
}
# Common bare fields in BRAIN expressions that don't follow dataset-style ids.
BARE_FIELD_WHITELIST = {
    "open",
    "high",
    "low",
    "close",
    "vwap",
    "volume",
    "returns",
    "cap",
    "income",
    "debt",
    "equity",
    "assets",
    "liabilities",
    "liabilities_curr",
    "current_liabilities",
    "cashflow_op",
    "book_leverage_ratio",
    "book_leverage_ratio_3",
    "debt_equity",
    "inventory_turnover",
    "current_ratio",
    "current_ratio_2",
}
FIELD_FAMILY_PATTERNS = {
    "leverage_liability": re.compile(r"(debt|liab|leverage|book_leverage|interest_coverage|liabilities_curr)"),
    "profitability_quality": re.compile(r"(income|netincome|profit|margin|roe|roa|eps|earning|dividend|gross_profit|oibdp)"),
    "cashflow_liquidity": re.compile(r"(cashflow|cash_burn|current_ratio|quick_ratio|working_cap|cash_earnings)"),
    "efficiency_operations": re.compile(r"(inventory|turnover|receiv|payable|capex|depreciation|asset_turnover|efficiency)"),
    "analyst_estimate": re.compile(r"(anl|analyst|estimate|revision|consensus|target|recpercent|fscore)"),
    "sentiment_news": re.compile(r"(news|sent|buzz|social|nws|rp_css|snt)"),
    "option_vol": re.compile(r"(option|volatility|breakeven|put_|call_|pcr|skew|(?:^|_)iv(?:_|$))"),
    "price_volume_micro": re.compile(r"(open|high|low|close|vwap|volume|returns|spread|gap|pre_vwap|mov_vol)"),
    "risk_systematic": re.compile(r"(beta|correlation|systematic_risk|unsystematic_risk|distress|credit_risk)"),
}
SIMILARITY_WEIGHTS = {
    "token": 0.30,
    "ngram": 0.15,
    "field": 0.25,
    "operator": 0.10,
    "family": 0.20,
}


@dataclass
class ExprFeat:
    expr: str
    tokens: set
    ngrams: set
    fields: set
    operators: set
    families: set


def now_ts() -> str:
    return datetime.now().strftime("%Y-%m-%d_%H%M%S")


def normalize_expr(expr: str) -> str:
    lowered = expr.lower()
    return SPACE_RE.sub("", lowered)


def ngrams(expr: str, n: int = 4) -> set:
    s = normalize_expr(expr)
    if not s:
        return set()
    if len(s) < n:
        return {s}
    return {s[i : i + n] for i in range(len(s) - n + 1)}


def tokenize(expr: str) -> set:
    out = set()
    for tok in TOKEN_RE.findall(normalize_expr(expr)):
        if tok in NOVELTY_STOPWORDS:
            continue
        if NUMERIC_TOKEN_RE.fullmatch(tok):
            # Ignore pure numeric tokens so changing windows/weights doesn't
            # trivially bypass similarity checks.
            continue
        out.add(tok)
    return out


def extract_operators(expr: str) -> set:
    return {op.lower() for op in FUNC_RE.findall(normalize_expr(expr))}


def field_tokens(expr: str) -> set:
    normalized = normalize_expr(expr)
    fields = {tok.lower() for tok in FIELD_RE.findall(normalized)}

    operators = extract_operators(normalized)
    for tok in TOKEN_RE.findall(normalized):
        t = tok.lower()
        if NUMERIC_TOKEN_RE.fullmatch(t):
            continue
        if t in operators:
            continue
        if t in NOVELTY_STOPWORDS or t in GROUP_KEYWORDS or t in PARAM_KEYWORDS:
            continue
        if t in BARE_FIELD_WHITELIST or "_" in t:
            fields.add(t)
    return fields


def family_tokens(expr: str, fields: set) -> set:
    families = set()
    haystack = " ".join(sorted(fields)) + " " + normalize_expr(expr)
    for fam, pattern in FIELD_FAMILY_PATTERNS.items():
        if pattern.search(haystack):
            families.add(fam)
    return families


def jaccard(lhs: set, rhs: set) -> float:
    if not lhs and not rhs:
        return 1.0
    if not lhs or not rhs:
        return 0.0
    inter = len(lhs & rhs)
    union = len(lhs | rhs)
    return inter / union if union else 0.0


def similarity(a: ExprFeat, b: ExprFeat) -> float:
    tok = jaccard(a.tokens, b.tokens)
    ng = jaccard(a.ngrams, b.ngrams)
    fld = jaccard(a.fields, b.fields)
    op = jaccard(a.operators, b.operators)
    fam = jaccard(a.families, b.families)
    score = (
        SIMILARITY_WEIGHTS["token"] * tok
        + SIMILARITY_WEIGHTS["ngram"] * ng
        + SIMILARITY_WEIGHTS["field"] * fld
        + SIMILARITY_WEIGHTS["operator"] * op
        + SIMILARITY_WEIGHTS["family"] * fam
    )

    # Penalize cases where two formulas are from the same information family
    # even if field names differ.
    if fam >= 0.66 and fld >= 0.30:
        score += 0.10
    elif fam >= 0.50 and tok >= 0.70:
        score += 0.05
    elif fam >= 0.75 and fld == 0.0:
        score += 0.06
    return min(1.0, score)


def make_feat(expr: str) -> ExprFeat:
    fields = field_tokens(expr)
    return ExprFeat(
        expr=expr,
        tokens=tokenize(expr),
        ngrams=ngrams(expr),
        fields=fields,
        operators=extract_operators(expr),
        families=family_tokens(expr, fields),
    )


def parse_kv_line(line: str) -> Dict[str, str]:
    row: Dict[str, str] = {}
    for part in line.strip().split(RESULT_KV_DELIM):
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        row[k.strip()] = v.strip()
    return row


def read_rows(path: Path) -> List[Dict[str, str]]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    if not text.strip():
        return []
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return []
    first = lines[0]
    if ("=" in first) and (RESULT_KV_DELIM in first) and ("," not in first.split("=", 1)[0]):
        rows: List[Dict[str, str]] = []
        for line in lines:
            parsed = parse_kv_line(line)
            if parsed:
                rows.append(parsed)
        return rows
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def extract_exprs(rows: Iterable[Dict[str, str]]) -> List[str]:
    out: List[str] = []
    for row in rows:
        raw = row.get("regular")
        if not raw:
            continue
        expr = str(raw).strip()
        if not expr:
            continue
        out.append(expr)
    return out


def safe_float(value: object) -> Optional[float]:
    if value in (None, ""):
        return None
    try:
        return float(str(value))
    except ValueError:
        return None


def collect_history_exprs(
    submitted_csv: Path,
    result_dir: Path,
    max_result_files: int = 200,
    min_result_fitness: float = 0.0,
    min_result_sharpe: float = 0.0,
) -> List[str]:
    exprs: List[str] = []
    if submitted_csv.exists():
        try:
            exprs.extend(extract_exprs(read_rows(submitted_csv)))
        except Exception:
            pass

    if result_dir.exists():
        files = sorted(result_dir.rglob("simulated_alphas_*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
        for path in files[: max_result_files]:
            try:
                rows = read_rows(path)
            except Exception:
                continue
            if not rows:
                continue
            qualified_rows: List[Dict[str, str]] = []
            for row in rows:
                fitness = safe_float(row.get("fitness"))
                sharpe = safe_float(row.get("sharpe"))
                checks_ok = safe_float(row.get("check_fail_count"))
                self_corr_result = str(row.get("self_correlation_result", "")).upper()
                include = False
                if fitness is not None and sharpe is not None:
                    include = fitness >= min_result_fitness and sharpe >= min_result_sharpe
                # If platform checks have completed, keep expression in history even if
                # performance is weak; this helps catch repeated styles.
                if checks_ok is not None and int(checks_ok) == 0:
                    include = True
                if self_corr_result in {"PASS", "FAIL"}:
                    include = True
                if not include:
                    continue
                qualified_rows.append(row)
            exprs.extend(extract_exprs(qualified_rows))
    # Deduplicate preserve order
    seen = set()
    deduped: List[str] = []
    for expr in exprs:
        key = normalize_expr(expr)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(expr)
    return deduped


def filter_pending(
    pending_rows: List[Dict[str, str]],
    history_feats: Sequence[ExprFeat],
    cutoff: float,
) -> Tuple[List[Dict[str, str]], List[Tuple[str, float, str]]]:
    kept: List[Dict[str, str]] = []
    kept_feats: List[ExprFeat] = []
    dropped: List[Tuple[str, float, str]] = []

    for row in pending_rows:
        expr = str(row.get("regular", "")).strip()
        if not expr:
            dropped.append(("", 1.0, "empty_expression"))
            continue
        feat = make_feat(expr)

        best_sim = 0.0
        best_src = "none"
        best_match: Optional[ExprFeat] = None

        for h in history_feats:
            sim = similarity(feat, h)
            if sim > best_sim:
                best_sim = sim
                best_src = "history"
                best_match = h
        for k in kept_feats:
            sim = similarity(feat, k)
            if sim > best_sim:
                best_sim = sim
                best_src = "in_batch"
                best_match = k

        if best_sim >= cutoff:
            src_detail = best_src
            if best_match is not None:
                fam_overlap = sorted(feat.families & best_match.families)
                fld_overlap = sorted(feat.fields & best_match.fields)
                if fam_overlap:
                    src_detail = f"{src_detail}:fam={'/'.join(fam_overlap[:3])}"
                elif fld_overlap:
                    src_detail = f"{src_detail}:fld={'/'.join(fld_overlap[:3])}"
            dropped.append((expr, best_sim, src_detail))
            continue
        kept.append(row)
        kept_feats.append(feat)
    return kept, dropped


def write_pending(path: Path, rows: Sequence[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["type", "regular", "settings"])
        writer.writeheader()
        writer.writerows(rows)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Local correlation/similarity gate for pending alpha CSV.")
    p.add_argument("--pending", required=True, help="Path to pending csv.")
    p.add_argument("--output", default="", help="Output filtered pending csv path.")
    p.add_argument("--submitted", default="data/csv/submitted/submitted_alphas.csv")
    p.add_argument("--results-dir", default="data/csv/results")
    p.add_argument("--cutoff", type=float, default=0.58, help="Similarity cutoff [0,1].")
    p.add_argument("--max-result-files", type=int, default=200)
    p.add_argument("--result-min-fitness", type=float, default=0.0)
    p.add_argument("--result-min-sharpe", type=float, default=0.0)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    pending_path = Path(args.pending).resolve()
    if not pending_path.exists():
        raise FileNotFoundError(f"pending not found: {pending_path}")

    rows = read_rows(pending_path)
    if not rows:
        raise RuntimeError(f"pending csv is empty: {pending_path}")

    history_exprs = collect_history_exprs(
        submitted_csv=Path(args.submitted).resolve(),
        result_dir=Path(args.results_dir).resolve(),
        max_result_files=max(0, int(args.max_result_files)),
        min_result_fitness=float(args.result_min_fitness),
        min_result_sharpe=float(args.result_min_sharpe),
    )
    history_feats = [make_feat(expr) for expr in history_exprs]
    kept, dropped = filter_pending(rows, history_feats, cutoff=max(0.0, min(1.0, float(args.cutoff))))

    if args.output:
        out_path = Path(args.output).resolve()
    else:
        out_path = pending_path.with_name(f"{pending_path.stem}_localgate_{now_ts()}{pending_path.suffix}")
    write_pending(out_path, kept)

    print(f"pending_in={pending_path}")
    print(f"history_exprs={len(history_exprs)}")
    print(f"kept={len(kept)} dropped={len(dropped)} cutoff={args.cutoff}")
    print(f"output={out_path}")
    if dropped:
        print("dropped_samples:")
        for expr, sim, src in dropped[:20]:
            snippet = expr[:140].replace("\n", " ")
            print(f"  sim={sim:.4f} src={src} expr={snippet}")


if __name__ == "__main__":
    main()

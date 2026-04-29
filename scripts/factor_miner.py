import argparse
import ast
import csv
import json
import logging
import os
import random
import re
import time
from dataclasses import dataclass
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import requests
from pytz import timezone
from requests import Session
from requests.auth import HTTPBasicAuth

try:
    from local_corr_gate import collect_history_exprs as lc_collect_history_exprs
    from local_corr_gate import filter_pending as lc_filter_pending
    from local_corr_gate import make_feat as lc_make_feat
    from local_corr_gate import read_rows as lc_read_rows
    from local_corr_gate import write_pending as lc_write_pending

    LOCAL_CORR_GATE_AVAILABLE = True
except Exception:
    LOCAL_CORR_GATE_AVAILABLE = False


API_BASE = "https://api.worldquantbrain.com"
RETRYABLE_STATUS = {429, 500, 502, 503, 504}
DEFAULT_PENDING_CSV = Path("data/csv/pending/alpha_list_pending_simulated.csv")
DEFAULT_RESULT_CSV_DIR = Path("data/csv/results")
DEFAULT_RESULT_JSONL_DIR = Path("data/jsonl/results")
DEFAULT_FAILED_CSV_DIR = Path("data/csv/failed")
DEFAULT_SHORTLIST_CSV = Path("data/csv/shortlist/shortlisted_alphas.csv")
DEFAULT_SUBMITTED_CSV = Path("data/csv/submitted/submitted_alphas.csv")
DEFAULT_LOG_FILE = Path("data/logs/simulation.log")
DEFAULT_AUTO_NAME_STATE_FILE = Path("data/meta/auto_alpha_name_state.json")
DEFAULT_SUBMITTED_STATE_FILE = Path("data/meta/submitted_cache_state.json")

TIMESTAMP_NAME_RE = re.compile(r".*_\d{4}-\d{2}-\d{2}_\d{6}$")
DATE_IN_NAME_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")
DATE_BUCKET_RE = re.compile(r"^(?:\d{1,2}_\d{1,2}|\d{2}_\d{1,2}_\d{1,2})$")
RESULT_KV_DELIM = " | "
RESULT_FIELDS = [
    "id",
    "fitness",
    "sharpe",
    "returns",
    "turnover",
    "margin",
    "self_correlation_result",
    "self_correlation_value",
    "check_fail_count",
    "grade",
    "status",
    "date",
    "settings",
    "regular",
]
QUALIFIED_GRADE_PREFIX = {
    "AVERAGE": "A",
    "GOOD": "G",
    "EXCELLENT": "EX",
    "SPECTACULAR": "S",
}
GRADE_ORDER = {
    "INFERIOR": 0,
    "AVERAGE": 1,
    "GOOD": 2,
    "EXCELLENT": 3,
    "SPECTACULAR": 4,
}
AUTO_NAME_VERSION_RE = re.compile(r"^(A|G|EX|S)\d{3,4}-\d+\.\d+$")
DEFAULT_SUBMISSION_CHECK_POLLS = 20
DEFAULT_SUBMISSION_CHECK_INTERVAL_SECONDS = 3.0
DEFAULT_GP_POP_SIZE = 120
DEFAULT_GP_GENERATIONS = 8
DEFAULT_GP_ELITE_SIZE = 16
DEFAULT_GP_TOURNAMENT_SIZE = 5
DEFAULT_GP_MUTATION_RATE = 0.35
DEFAULT_GP_CROSSOVER_RATE = 0.50
DEFAULT_GP_RANDOM_RATE = 0.15
DEFAULT_GP_MAX_BRANCHES = 2
DEFAULT_GP_HISTORY_LIMIT = 4000
DEFAULT_LOCAL_CORR_CUTOFF = 0.58
DEFAULT_LOCAL_CORR_MAX_RESULT_FILES = 300
DEFAULT_LOCAL_CORR_RESULT_MIN_FITNESS = 0.0
DEFAULT_LOCAL_CORR_RESULT_MIN_SHARPE = 0.0
LOCAL_TIMEZONE_NAME = "Asia/Shanghai"


@dataclass
class SearchScope:
    instrument_type: str = "EQUITY"
    region: str = "USA"
    delay: int = 1
    universe: str = "TOP3000"


@dataclass
class GPConfig:
    population_size: int = DEFAULT_GP_POP_SIZE
    generations: int = DEFAULT_GP_GENERATIONS
    elite_size: int = DEFAULT_GP_ELITE_SIZE
    tournament_size: int = DEFAULT_GP_TOURNAMENT_SIZE
    mutation_rate: float = DEFAULT_GP_MUTATION_RATE
    crossover_rate: float = DEFAULT_GP_CROSSOVER_RATE
    random_injection_rate: float = DEFAULT_GP_RANDOM_RATE
    max_branches: int = DEFAULT_GP_MAX_BRANCHES
    history_limit: int = DEFAULT_GP_HISTORY_LIMIT
    forbid_group_rank: bool = False


DEFAULT_SETTINGS: Dict[str, object] = {
    "instrumentType": "EQUITY",
    "region": "USA",
    "universe": "TOP3000",
    "delay": 1,
    "decay": 16,
    "neutralization": "INDUSTRY",
    "truncation": 0.03,
    "pasteurization": "ON",
    "unitHandling": "VERIFY",
    "nanHandling": "ON",
    "language": "FASTEXPR",
    "visualization": False,
}


def eastern_now_str(fmt: str = "%Y-%m-%d_%H%M%S") -> str:
    local_tz = timezone(LOCAL_TIMEZONE_NAME)
    return datetime.now(local_tz).strftime(fmt)


def timestamped_csv_path(path: Path, ts: Optional[str] = None) -> Path:
    ts = ts or eastern_now_str()
    suffix = path.suffix if path.suffix else ".csv"
    stem = path.stem
    if TIMESTAMP_NAME_RE.fullmatch(stem):
        return path
    return path.with_name(f"{stem}_{ts}{suffix}")


def _date_bucket(year: int, month: int, day: int) -> str:
    return f"{year % 100}_{month}_{day}"


def _bucket_from_text(text: str) -> Optional[str]:
    m = DATE_IN_NAME_RE.search(text)
    if not m:
        return None
    year = int(m.group(1))
    month = int(m.group(2))
    day = int(m.group(3))
    return _date_bucket(year, month, day)


def current_eastern_bucket() -> str:
    local_tz = timezone(LOCAL_TIMEZONE_NAME)
    now = datetime.now(local_tz)
    return _date_bucket(now.year, now.month, now.day)


def dated_dir(base_dir: Path, source_text: Optional[str] = None, fallback_bucket: Optional[str] = None) -> Path:
    if DATE_BUCKET_RE.fullmatch(base_dir.name):
        return base_dir
    bucket = None
    if source_text:
        bucket = _bucket_from_text(source_text)
    if not bucket:
        bucket = fallback_bucket or current_eastern_bucket()
    return base_dir / bucket


def dated_file_path(path: Path, source_text: Optional[str] = None, fallback_bucket: Optional[str] = None) -> Path:
    parent = dated_dir(path.parent, source_text=source_text or path.name, fallback_bucket=fallback_bucket)
    return parent / path.name


def load_credentials(path: Path) -> Tuple[str, str]:
    with path.open("r", encoding="utf-8") as f:
        credentials = json.load(f)
    if not isinstance(credentials, list) or len(credentials) < 2:
        raise ValueError(f"credential file format invalid: {path}")
    return credentials[0], credentials[1]


def resolve_credentials_path(raw: str) -> Path:
    direct = Path(raw).expanduser()
    if direct.exists():
        return direct.resolve()
    cwd_candidate = Path.cwd() / raw
    if cwd_candidate.exists():
        return cwd_candidate.resolve()
    home_candidate = Path.home() / raw
    if home_candidate.exists():
        return home_candidate.resolve()
    return direct.resolve()


def sign_in(username: str, password: str, retries: int = 30, sleep_seconds: int = 15) -> Session:
    s = requests.Session()
    s.auth = HTTPBasicAuth(username, password)
    for attempt in range(1, retries + 1):
        try:
            resp = s.post(f"{API_BASE}/authentication", timeout=30)
            resp.raise_for_status()
            logging.info("Login succeeded.")
            return s
        except requests.RequestException as err:
            logging.warning("Login failed (attempt %s/%s): %s", attempt, retries, err)
            if attempt == retries:
                raise
            time.sleep(sleep_seconds)
    raise RuntimeError("unreachable")


def _retry_delay_seconds(response: requests.Response, attempt: int, base_sleep: float, max_sleep: float) -> float:
    retry_after = response.headers.get("Retry-After")
    if retry_after:
        try:
            parsed = float(retry_after)
            if parsed > 0:
                return min(max_sleep, parsed)
        except ValueError:
            pass
    backoff = base_sleep * (2 ** (attempt - 1))
    jitter = random.uniform(0, 0.5 * base_sleep)
    return min(max_sleep, backoff + jitter)


def request_with_retry(
    session: Session,
    method: str,
    url: str,
    *,
    max_attempts: int = 8,
    timeout: int = 30,
    base_sleep: float = 1.5,
    max_sleep: float = 60.0,
    retryable_status: Optional[set] = None,
    **kwargs,
) -> requests.Response:
    method = method.upper()
    statuses = retryable_status or RETRYABLE_STATUS
    last_error: Optional[Exception] = None

    for attempt in range(1, max_attempts + 1):
        try:
            response = session.request(method, url, timeout=timeout, **kwargs)
        except requests.RequestException as err:
            last_error = err
            if attempt == max_attempts:
                raise
            wait = min(max_sleep, base_sleep * (2 ** (attempt - 1)) + random.uniform(0, 0.8))
            logging.warning(
                "Request failed: %s %s (attempt %s/%s), retry in %.1fs",
                method,
                url,
                attempt,
                max_attempts,
                wait,
            )
            time.sleep(wait)
            continue

        if response.status_code in statuses:
            if attempt == max_attempts:
                response.raise_for_status()
            wait = _retry_delay_seconds(response, attempt, base_sleep=base_sleep, max_sleep=max_sleep)
            logging.warning(
                "HTTP %s on %s %s (attempt %s/%s), retry in %.1fs",
                response.status_code,
                method,
                url,
                attempt,
                max_attempts,
                wait,
            )
            time.sleep(wait)
            continue

        response.raise_for_status()
        return response

    if last_error:
        raise last_error
    raise RuntimeError("request_with_retry exhausted unexpectedly")


def get_datafields(
    session: Session,
    scope: SearchScope,
    dataset_id: str = "",
    search: str = "",
    limit: int = 50,
) -> List[Dict[str, object]]:
    params = {
        "instrumentType": scope.instrument_type,
        "region": scope.region,
        "delay": str(scope.delay),
        "universe": scope.universe,
        "limit": str(limit),
    }
    if dataset_id:
        params["dataset.id"] = dataset_id
    if search:
        params["search"] = search

    first = request_with_retry(
        session,
        "GET",
        f"{API_BASE}/data-fields",
        params={**params, "offset": 0},
        max_attempts=12,
        base_sleep=2,
        max_sleep=90,
    )
    first_json = first.json()
    count = int(first_json.get("count", 0))
    results = list(first_json.get("results", []))

    for offset in range(limit, count, limit):
        resp = request_with_retry(
            session,
            "GET",
            f"{API_BASE}/data-fields",
            params={**params, "offset": offset},
            max_attempts=12,
            base_sleep=2,
            max_sleep=90,
        )
        results.extend(resp.json().get("results", []))

    return results


def extract_field_ids(fields: Iterable[Dict[str, object]], field_type: Optional[str]) -> List[str]:
    out = []
    for item in fields:
        if field_type and item.get("type") != field_type:
            continue
        fid = item.get("id")
        if isinstance(fid, str) and fid:
            out.append(fid)
    return out


def generate_expressions(
    field_ids: Iterable[str],
    group_ops: Iterable[str],
    ts_ops: Iterable[str],
    windows: Iterable[int],
    groups: Iterable[str],
) -> List[str]:
    exprs: List[str] = []
    for gco in group_ops:
        for tco in ts_ops:
            for fid in field_ids:
                for win in windows:
                    for grp in groups:
                        exprs.append(f"{gco}({tco}({fid}, {win}), {grp})")
    return exprs


def _dedupe_preserve_order(items: Iterable[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


NOVELTY_FIELD_RE = re.compile(r"\b[a-z]+[a-z0-9]*\d+_[a-z0-9_]+\b", re.IGNORECASE)
NOVELTY_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
NOVELTY_TOKEN_RE = re.compile(r"[a-z_][a-z0-9_]*", re.IGNORECASE)
NOVELTY_STOPWORDS = {
    "group_rank",
    "group_zscore",
    "group_neutralize",
    "ts_rank",
    "ts_zscore",
    "ts_av_diff",
    "ts_corr",
    "ts_delta",
    "ts_std_dev",
    "ts_mean",
    "ts_backfill",
    "winsorize",
    "densify",
    "rank",
    "zscore",
    "mean",
    "corr",
    "delta",
    "std",
}


def _normalize_expr_for_novelty(expression: str) -> str:
    s = expression.lower().strip()
    s = NOVELTY_FIELD_RE.sub("field", s)
    s = NOVELTY_NUMBER_RE.sub("n", s)
    s = re.sub(r"\s+", "", s)
    return s


def _expr_structure_tokens(expression: str) -> set:
    norm = _normalize_expr_for_novelty(expression)
    tokens = set()
    for token in NOVELTY_TOKEN_RE.findall(norm):
        if token in NOVELTY_STOPWORDS:
            continue
        tokens.add(token)
    return tokens


def _token_jaccard(lhs: set, rhs: set) -> float:
    if not lhs and not rhs:
        return 1.0
    if not lhs or not rhs:
        return 0.0
    inter = len(lhs & rhs)
    union = len(lhs | rhs)
    return inter / union if union else 0.0


def _is_similar_to_history(
    expression: str,
    history_norm: Dict[str, set],
    similarity_cutoff: float,
) -> bool:
    norm = _normalize_expr_for_novelty(expression)
    if norm in history_norm:
        return True
    tokens = _expr_structure_tokens(expression)
    for other_tokens in history_norm.values():
        if _token_jaccard(tokens, other_tokens) >= similarity_cutoff:
            return True
    return False


def _collect_expression_history(limit: int = 8000) -> List[str]:
    candidates: List[Path] = []
    result_dir = DEFAULT_RESULT_CSV_DIR.resolve()
    pending_dir = DEFAULT_PENDING_CSV.parent.resolve()
    submitted_csv = DEFAULT_SUBMITTED_CSV.resolve()
    if result_dir.exists():
        candidates.extend(result_dir.rglob("simulated_alphas_*.csv"))
    if pending_dir.exists():
        candidates.extend(pending_dir.rglob("*.csv"))
    if submitted_csv.exists():
        candidates.append(submitted_csv)

    files = sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True)
    history: List[str] = []
    for path in files:
        # Skip non-alpha csv content.
        name = path.name.lower()
        if "failed_alphas_" in name or "shortlisted" in name:
            continue
        try:
            with path.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
        except Exception:
            continue
        if not rows:
            continue
        for row in rows:
            raw = row.get("regular")
            if not raw:
                continue
            history.append(_extract_expression_code(str(raw)))
            if len(history) >= limit:
                return _dedupe_preserve_order(history)
    return _dedupe_preserve_order(history)


def filter_novel_expressions(
    expressions: Sequence[str],
    history_expressions: Sequence[str],
    similarity_cutoff: float,
) -> List[str]:
    history_norm: Dict[str, set] = {}
    for expr in history_expressions:
        norm = _normalize_expr_for_novelty(expr)
        if norm in history_norm:
            continue
        history_norm[norm] = _expr_structure_tokens(expr)

    selected: List[str] = []
    selected_norm: Dict[str, set] = {}
    for expr in expressions:
        if _is_similar_to_history(expr, history_norm, similarity_cutoff=similarity_cutoff):
            continue
        if _is_similar_to_history(expr, selected_norm, similarity_cutoff=similarity_cutoff):
            continue
        selected.append(expr)
        norm = _normalize_expr_for_novelty(expr)
        selected_norm[norm] = _expr_structure_tokens(expr)
    return selected


def generate_diverse_expressions(
    field_ids: Iterable[str],
    windows: Iterable[int],
    groups: Iterable[str],
    seed: int,
    pairwise_max: int,
) -> List[str]:
    rng = random.Random(seed)
    fields = _dedupe_preserve_order(field_ids)
    w_list = list(windows)
    g_list = list(groups)
    if not fields:
        return []

    core_templates = [
        ("group_rank", "ts_rank"),
        ("group_zscore", "ts_zscore"),
        ("group_rank", "ts_zscore"),
        ("group_zscore", "ts_rank"),
    ]
    explore_templates = [
        ("group_neutralize", "ts_rank"),
        ("group_neutralize", "ts_zscore"),
        ("group_rank", "ts_av_diff"),
    ]

    expressions: List[str] = []

    # Per field: sample a small set of core combinations to reduce formula homogeneity.
    for fid in fields:
        candidates: List[str] = []
        for gco, tco in core_templates:
            for win in w_list:
                for grp in g_list:
                    candidates.append(f"{gco}({tco}({fid}, {win}), {grp})")
        rng.shuffle(candidates)
        expressions.extend(candidates[: min(8, len(candidates))])

        gco, tco = rng.choice(explore_templates)
        win = rng.choice(w_list)
        grp = rng.choice(g_list)
        expressions.append(f"{gco}({tco}({fid}, {win}), {grp})")

    # Pairwise spread signals to improve diversity across fields.
    pairs = list(combinations(fields, 2))
    rng.shuffle(pairs)
    target_pairs = min(pairwise_max, len(pairs))
    pair_templates = [
        ("group_rank", "ts_rank"),
        ("group_zscore", "ts_zscore"),
    ]
    for f1, f2 in pairs[:target_pairs]:
        gco, tco = rng.choice(pair_templates)
        win = rng.choice(w_list)
        grp = rng.choice(g_list)
        spread = f"(({f1})-({f2}))"
        expressions.append(f"{gco}({tco}({spread}, {win}), {grp})")

    return _dedupe_preserve_order(expressions)


GP_BASE_MODES = ("field", "spread", "ratio", "product", "price_vwap_gap", "high_low_spread")
GP_TS_OPS = ("ts_rank", "ts_zscore", "ts_av_diff", "ts_delta", "ts_mean", "ts_std_dev")
GP_GROUP_OPS = ("group_rank", "group_zscore", "group_neutralize")
GP_GROUPS = ("subindustry", "industry", "sector")
GP_WINDOWS = (44, 66, 88, 100, 120, 140, 160, 180, 200, 220, 240)
GP_BACKFILL_WINDOWS = (90, 120, 160, 200, 240)
GP_OPERATOR_RE = re.compile(r"[a-z_][a-z0-9_]*\(", re.IGNORECASE)


def _gp_collect_recent_result_csvs(limit_files: int = 50) -> List[Path]:
    result_dir = DEFAULT_RESULT_CSV_DIR.resolve()
    if not result_dir.exists():
        return []
    files = sorted(result_dir.rglob("simulated_alphas_*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    return files[: max(0, int(limit_files))]


def _gp_preferred_fields(field_pool: Sequence[str], max_rows: int = 80) -> List[str]:
    csvs = _gp_collect_recent_result_csvs(limit_files=60)
    top_fields = _top_fields_from_history(history_csvs=csvs, max_rows=max_rows, max_turnover=0.75)
    field_set = set(field_pool)
    preferred = [f for f in top_fields if f in field_set]
    return _dedupe_preserve_order(preferred)


def _gp_pick_field(field_pool: Sequence[str], preferred_fields: Sequence[str], rng: random.Random) -> str:
    if preferred_fields and rng.random() < 0.60:
        return rng.choice(list(preferred_fields))
    return rng.choice(list(field_pool))


def _gp_pick_distinct_field(
    field_pool: Sequence[str],
    preferred_fields: Sequence[str],
    rng: random.Random,
    avoid: str,
) -> str:
    if len(field_pool) <= 1:
        return avoid
    for _ in range(8):
        candidate = _gp_pick_field(field_pool, preferred_fields, rng)
        if candidate != avoid:
            return candidate
    fallback = [f for f in field_pool if f != avoid]
    return rng.choice(fallback) if fallback else avoid


def _gp_random_branch(
    field_pool: Sequence[str],
    preferred_fields: Sequence[str],
    cfg: GPConfig,
    rng: random.Random,
) -> Dict[str, object]:
    f1 = _gp_pick_field(field_pool, preferred_fields, rng)
    f2 = _gp_pick_distinct_field(field_pool, preferred_fields, rng, avoid=f1)
    branch = {
        "base_mode": rng.choice(GP_BASE_MODES),
        "f1": f1,
        "f2": f2,
        "use_wb": rng.random() < 0.85,
        "backfill": rng.choice(GP_BACKFILL_WINDOWS),
        "ts_op": rng.choice(GP_TS_OPS),
        "window": rng.choice(GP_WINDOWS),
        "wrapper": rng.choice(("group", "rank", "zscore", "none")),
        "group_op": rng.choice([op for op in GP_GROUP_OPS if (not cfg.forbid_group_rank) or (op != "group_rank")]),
        "group": rng.choice(GP_GROUPS),
    }
    return branch


def _gp_random_genome(
    field_pool: Sequence[str],
    preferred_fields: Sequence[str],
    cfg: GPConfig,
    rng: random.Random,
) -> Dict[str, object]:
    branch_count = 1 if cfg.max_branches <= 1 else (2 if rng.random() < 0.55 else 1)
    branches = [_gp_random_branch(field_pool, preferred_fields, cfg, rng) for _ in range(branch_count)]
    genome = {
        "branches": branches,
        "combine_op": rng.choice(("+", "-", "*")),
        "combine_weight": round(rng.uniform(0.15, 0.60), 2),
    }
    return genome


def _gp_base_expr(branch: Dict[str, object]) -> str:
    mode = str(branch.get("base_mode", "field"))
    f1 = str(branch.get("f1", "close"))
    f2 = str(branch.get("f2", "volume"))
    if mode == "spread":
        return f"(({f1})-({f2}))"
    if mode == "ratio":
        return f"(({f1})/(({f2})+1))"
    if mode == "product":
        return f"(({f1})*({f2}))"
    if mode == "price_vwap_gap":
        return "((close-vwap)/(high-low+0.01*vwap))"
    if mode == "high_low_spread":
        return "((high-low)/(close+1))"
    return f1


def _gp_branch_expr(branch: Dict[str, object]) -> str:
    core = _gp_base_expr(branch)
    if bool(branch.get("use_wb", True)):
        backfill = int(branch.get("backfill", 120))
        core = f"winsorize(ts_backfill(({core}), {backfill}), std=4)"
    ts_op = str(branch.get("ts_op", "ts_rank"))
    window = int(branch.get("window", 120))
    signal = f"{ts_op}({core}, {window})"

    wrapper = str(branch.get("wrapper", "group"))
    if wrapper == "group":
        group_op = str(branch.get("group_op", "group_zscore"))
        group = str(branch.get("group", "industry"))
        return f"{group_op}({signal}, {group})"
    if wrapper == "rank":
        return f"rank({signal})"
    if wrapper == "zscore":
        return f"zscore({signal})"
    return signal


def _gp_genome_expr(genome: Dict[str, object]) -> str:
    raw_branches = genome.get("branches")
    if not isinstance(raw_branches, list) or not raw_branches:
        return ""
    expr_1 = _gp_branch_expr(raw_branches[0])
    if len(raw_branches) == 1:
        return expr_1

    expr_2 = _gp_branch_expr(raw_branches[1])
    op = str(genome.get("combine_op", "+"))
    weight = float(genome.get("combine_weight", 0.30))
    if op == "*":
        return f"({expr_1})*({expr_2})"
    if op == "-":
        return f"({expr_1})-({weight:.2f}*({expr_2}))"
    return f"({expr_1})+({weight:.2f}*({expr_2}))"


def _gp_clone(genome: Dict[str, object]) -> Dict[str, object]:
    return json.loads(json.dumps(genome))


def _gp_mutate(
    genome: Dict[str, object],
    field_pool: Sequence[str],
    preferred_fields: Sequence[str],
    cfg: GPConfig,
    rng: random.Random,
) -> Dict[str, object]:
    child = _gp_clone(genome)
    branches = child.get("branches")
    if not isinstance(branches, list) or not branches:
        child["branches"] = [_gp_random_branch(field_pool, preferred_fields, cfg, rng)]
        return child

    if len(branches) < cfg.max_branches and rng.random() < 0.10:
        branches.append(_gp_random_branch(field_pool, preferred_fields, cfg, rng))
    if len(branches) > 1 and rng.random() < 0.08:
        branches.pop(rng.randrange(len(branches)))

    idx = rng.randrange(len(branches))
    branch = branches[idx]
    if not isinstance(branch, dict):
        branch = _gp_random_branch(field_pool, preferred_fields, cfg, rng)
        branches[idx] = branch

    mutation_kind = rng.choice(
        [
            "base_mode",
            "field_1",
            "field_2",
            "use_wb",
            "backfill",
            "ts_op",
            "window",
            "wrapper",
            "group_op",
            "group",
            "combine_op",
            "combine_weight",
        ]
    )
    if mutation_kind == "base_mode":
        branch["base_mode"] = rng.choice(GP_BASE_MODES)
    elif mutation_kind == "field_1":
        branch["f1"] = _gp_pick_field(field_pool, preferred_fields, rng)
    elif mutation_kind == "field_2":
        branch["f2"] = _gp_pick_distinct_field(
            field_pool,
            preferred_fields,
            rng,
            avoid=str(branch.get("f1", "")),
        )
    elif mutation_kind == "use_wb":
        branch["use_wb"] = not bool(branch.get("use_wb", True))
    elif mutation_kind == "backfill":
        branch["backfill"] = rng.choice(GP_BACKFILL_WINDOWS)
    elif mutation_kind == "ts_op":
        branch["ts_op"] = rng.choice(GP_TS_OPS)
    elif mutation_kind == "window":
        branch["window"] = rng.choice(GP_WINDOWS)
    elif mutation_kind == "wrapper":
        branch["wrapper"] = rng.choice(("group", "rank", "zscore", "none"))
    elif mutation_kind == "group_op":
        allowed_group_ops = [op for op in GP_GROUP_OPS if (not cfg.forbid_group_rank) or (op != "group_rank")]
        branch["group_op"] = rng.choice(allowed_group_ops)
    elif mutation_kind == "group":
        branch["group"] = rng.choice(GP_GROUPS)
    elif mutation_kind == "combine_op":
        child["combine_op"] = rng.choice(("+", "-", "*"))
    elif mutation_kind == "combine_weight":
        child["combine_weight"] = round(rng.uniform(0.10, 0.70), 2)

    return child


def _gp_crossover(
    parent_a: Dict[str, object],
    parent_b: Dict[str, object],
    rng: random.Random,
) -> Dict[str, object]:
    child = _gp_clone(parent_a)
    child_branches = child.get("branches")
    other_branches = parent_b.get("branches")
    if not isinstance(child_branches, list) or not child_branches:
        return _gp_clone(parent_b)
    if not isinstance(other_branches, list) or not other_branches:
        return child

    target_idx = rng.randrange(len(child_branches))
    source_idx = rng.randrange(len(other_branches))
    source_branch = other_branches[source_idx]
    if isinstance(source_branch, dict):
        child_branches[target_idx] = _gp_clone(source_branch)
    if rng.random() < 0.35:
        child["combine_op"] = parent_b.get("combine_op", child.get("combine_op", "+"))
    if rng.random() < 0.35:
        child["combine_weight"] = parent_b.get("combine_weight", child.get("combine_weight", 0.30))
    child["branches"] = child_branches
    return child


def _gp_operator_count(expression: str) -> int:
    return len(GP_OPERATOR_RE.findall(expression))


def _gp_max_similarity(expression: str, history_norm: Dict[str, set], history_tokens: Sequence[set]) -> float:
    norm = _normalize_expr_for_novelty(expression)
    if norm in history_norm:
        return 1.0
    tokens = _expr_structure_tokens(expression)
    best = 0.0
    for token_set in history_tokens:
        sim = _token_jaccard(tokens, token_set)
        if sim > best:
            best = sim
    return best


def _gp_surrogate_score(
    expression: str,
    history_norm: Dict[str, set],
    history_tokens: Sequence[set],
    preferred_field_set: set,
    cfg: GPConfig,
) -> float:
    if not expression:
        return -999.0
    lower = expression.lower()
    if cfg.forbid_group_rank and "group_rank(" in lower:
        return -999.0

    max_similarity = _gp_max_similarity(expression, history_norm, history_tokens)
    novelty_score = 1.0 - max_similarity

    op_count = _gp_operator_count(expression)
    complexity_score = max(0.0, 1.0 - abs(op_count - 10) / 10.0)

    fields = _extract_field_ids_from_expression(expression)
    if fields:
        hits = sum(1 for f in fields if f in preferred_field_set)
        preferred_score = hits / len(fields)
        field_diversity = min(1.0, len(set(fields)) / 3.0)
    else:
        preferred_score = 0.0
        field_diversity = 0.0

    structure_score = 0.0
    if "ts_corr(" in lower:
        structure_score += 0.4
    if "winsorize(" in lower:
        structure_score += 0.3
    if "ts_backfill(" in lower:
        structure_score += 0.3

    score = (
        2.4 * novelty_score
        + 0.9 * complexity_score
        + 0.8 * preferred_score
        + 0.6 * field_diversity
        + 0.5 * structure_score
    )
    return score


def _gp_tournament_select(
    scored_population: Sequence[Tuple[float, Dict[str, object], str]],
    tournament_size: int,
    rng: random.Random,
) -> Dict[str, object]:
    k = min(max(2, int(tournament_size)), len(scored_population))
    sampled = rng.sample(list(scored_population), k=k)
    sampled.sort(key=lambda item: item[0], reverse=True)
    return _gp_clone(sampled[0][1])


def generate_gp_expressions(
    field_ids: Sequence[str],
    history_expressions: Sequence[str],
    seed: int,
    max_alphas: int,
    cfg: GPConfig,
) -> List[str]:
    field_pool = _dedupe_preserve_order(field_ids)
    if not field_pool:
        return []
    rng = random.Random(seed)
    preferred_fields = _gp_preferred_fields(field_pool)
    preferred_field_set = set(preferred_fields)

    history_norm: Dict[str, set] = {}
    for expr in history_expressions[: cfg.history_limit]:
        norm = _normalize_expr_for_novelty(expr)
        if norm in history_norm:
            continue
        history_norm[norm] = _expr_structure_tokens(expr)
    history_tokens = list(history_norm.values())

    population: List[Dict[str, object]] = [
        _gp_random_genome(field_pool, preferred_fields, cfg, rng) for _ in range(max(8, cfg.population_size))
    ]
    hall_of_fame: Dict[str, float] = {}

    for generation_idx in range(max(1, cfg.generations)):
        scored: List[Tuple[float, Dict[str, object], str]] = []
        for genome in population:
            expr = _gp_genome_expr(genome)
            score = _gp_surrogate_score(
                expression=expr,
                history_norm=history_norm,
                history_tokens=history_tokens,
                preferred_field_set=preferred_field_set,
                cfg=cfg,
            )
            scored.append((score, genome, expr))
            if expr:
                previous = hall_of_fame.get(expr)
                if previous is None or score > previous:
                    hall_of_fame[expr] = score

        scored.sort(key=lambda item: item[0], reverse=True)
        if scored:
            print(f"[gp] generation={generation_idx + 1}/{cfg.generations} best_score={scored[0][0]:.4f}")

        elite_n = min(len(scored), max(1, cfg.elite_size))
        next_population: List[Dict[str, object]] = [_gp_clone(item[1]) for item in scored[:elite_n]]

        target_pop = max(8, cfg.population_size)
        while len(next_population) < target_pop:
            r = rng.random()
            if r < cfg.random_injection_rate:
                child = _gp_random_genome(field_pool, preferred_fields, cfg, rng)
            elif r < cfg.random_injection_rate + cfg.crossover_rate and len(scored) >= 2:
                p1 = _gp_tournament_select(scored, cfg.tournament_size, rng)
                p2 = _gp_tournament_select(scored, cfg.tournament_size, rng)
                child = _gp_crossover(p1, p2, rng)
            else:
                child = _gp_tournament_select(scored, cfg.tournament_size, rng)

            if rng.random() < cfg.mutation_rate:
                child = _gp_mutate(child, field_pool, preferred_fields, cfg, rng)
            next_population.append(child)

        population = next_population

    ranked = sorted(hall_of_fame.items(), key=lambda kv: kv[1], reverse=True)
    expressions = [expr for expr, _ in ranked]
    expressions = finalize_expressions(expressions, seed=seed, max_alphas=max_alphas)
    return expressions


def finalize_expressions(expressions: Iterable[str], seed: int, max_alphas: int) -> List[str]:
    deduped = _dedupe_preserve_order(expressions)
    rng = random.Random(seed + 999)
    rng.shuffle(deduped)
    if max_alphas > 0:
        return deduped[:max_alphas]
    return deduped


def _extract_expression_code(raw_regular: str) -> str:
    if not raw_regular:
        return ""
    stripped = raw_regular.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            payload = ast.literal_eval(stripped)
            if isinstance(payload, dict):
                code = payload.get("code")
                if isinstance(code, str):
                    return code
        except (SyntaxError, ValueError):
            pass
    return raw_regular


def _extract_field_ids_from_expression(expression: str) -> List[str]:
    # Datafield ids usually contain dataset prefix and an underscore, e.g. fnd6_xxx.
    pattern = re.compile(r"\b[a-z]+[a-z0-9]*\d+_[A-Za-z0-9_]+\b")
    return _dedupe_preserve_order(pattern.findall(expression))


def _safe_float_from_row(row: Dict[str, str], key: str) -> Optional[float]:
    value = row.get(key)
    if value in (None, ""):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _extract_check_entry(checks: object, check_name: str) -> Optional[Dict[str, object]]:
    if not isinstance(checks, list):
        return None
    target = check_name.upper()
    for item in checks:
        if not isinstance(item, dict):
            continue
        raw_name = item.get("name")
        if isinstance(raw_name, str) and raw_name.upper() == target:
            return item
    return None


def _count_failed_checks(checks: object) -> int:
    if not isinstance(checks, list):
        return 0
    return sum(1 for item in checks if isinstance(item, dict) and str(item.get("result", "")).upper() == "FAIL")


def _top_fields_from_history(
    history_csvs: Sequence[Path],
    max_rows: int,
    max_turnover: float,
) -> List[str]:
    scored_rows: List[Tuple[float, str]] = []
    for csv_path in history_csvs:
        if not csv_path.exists():
            continue
        rows = _read_result_rows(csv_path)
        for row in rows:
            sharpe = _safe_float_from_row(row, "sharpe")
            fitness = _safe_float_from_row(row, "fitness")
            turnover = _safe_float_from_row(row, "turnover")
            if sharpe is None:
                continue
            if turnover is not None and turnover > max_turnover:
                continue
            fit = fitness if fitness is not None else 0.0
            # Weighted score to balance sharpe and fitness.
            score = sharpe + 0.8 * fit
            code = _extract_expression_code(str(row.get("regular", "")))
            scored_rows.append((score, code))

    scored_rows.sort(key=lambda x: x[0], reverse=True)
    top_rows = scored_rows[:max_rows]
    fields: List[str] = []
    for _, code in top_rows:
        fields.extend(_extract_field_ids_from_expression(code))
    return _dedupe_preserve_order(fields)


def _build_focus_expressions(
    fields: Sequence[str],
    seed: int,
    pairwise_max: int,
) -> List[str]:
    if not fields:
        return []

    windows = [20, 40, 60, 120, 200, 252]
    groups = ["subindustry", "industry", "sector", "market"]
    base = generate_diverse_expressions(
        field_ids=fields,
        windows=windows,
        groups=groups,
        seed=seed,
        pairwise_max=pairwise_max,
    )

    focused: List[str] = []
    for fid in fields[:12]:
        for win in (60, 120, 200, 252):
            for grp in ("subindustry", "industry", "sector"):
                focused.append(f"group_rank(ts_rank({fid}, {win}), {grp})")
                focused.append(f"group_zscore(ts_zscore({fid}, {win}), {grp})")
                focused.append(f"group_rank(ts_av_diff({fid}, {win}), {grp})")

    return _dedupe_preserve_order(base + focused)


def _build_setting_profiles() -> List[Dict[str, object]]:
    profiles: List[Dict[str, object]] = []

    p1 = dict(DEFAULT_SETTINGS)
    profiles.append(p1)

    p2 = dict(DEFAULT_SETTINGS)
    p2["decay"] = 12
    p2["neutralization"] = "SUBINDUSTRY"
    p2["truncation"] = 0.03
    profiles.append(p2)

    p3 = dict(DEFAULT_SETTINGS)
    p3["neutralization"] = "SECTOR"
    p3["decay"] = 8
    p3["truncation"] = 0.04
    profiles.append(p3)

    p4 = dict(DEFAULT_SETTINGS)
    p4["decay"] = 22
    p4["neutralization"] = "INDUSTRY"
    p4["truncation"] = 0.02
    profiles.append(p4)

    p5 = dict(DEFAULT_SETTINGS)
    p5["decay"] = 24
    p5["neutralization"] = "INDUSTRY"
    p5["truncation"] = 0.015
    profiles.append(p5)

    p6 = dict(DEFAULT_SETTINGS)
    p6["decay"] = 6
    p6["neutralization"] = "SUBINDUSTRY"
    p6["truncation"] = 0.05
    profiles.append(p6)

    return profiles


def payloads_with_profiles(expressions: Sequence[str], seed: int) -> List[Dict[str, object]]:
    rng = random.Random(seed)
    profiles = _build_setting_profiles()
    payloads: List[Dict[str, object]] = []
    for expr in expressions:
        settings = dict(rng.choice(profiles))
        payloads.append({"type": "REGULAR", "settings": settings, "regular": expr})
    return payloads


def to_alpha_payloads(expressions: Iterable[str], settings: Dict[str, object]) -> List[Dict[str, object]]:
    alphas = []
    for expr in expressions:
        alphas.append({"type": "REGULAR", "settings": dict(settings), "regular": expr})
    return alphas


def write_alphas_csv(path: Path, alphas: Iterable[Dict[str, object]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for alpha in alphas:
        row = {
            "type": alpha.get("type", "REGULAR"),
            "regular": alpha["regular"],
            "settings": json.dumps(alpha["settings"], ensure_ascii=True),
        }
        rows.append(row)

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["type", "regular", "settings"])
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def parse_alpha_row(row: Dict[str, str]) -> Dict[str, object]:
    settings_raw = row.get("settings", "{}")
    settings: Dict[str, object]
    try:
        settings = json.loads(settings_raw)
    except json.JSONDecodeError:
        settings = ast.literal_eval(settings_raw)
    return {
        "type": row.get("type", "REGULAR"),
        "regular": row["regular"],
        "settings": settings,
    }


def load_pending_offset(state_path: Path) -> int:
    if not state_path.exists():
        return 0
    try:
        with state_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
    except (OSError, json.JSONDecodeError):
        return 0
    raw = payload.get("offset") if isinstance(payload, dict) else None
    try:
        return max(0, int(raw))
    except (TypeError, ValueError):
        return 0


def save_pending_offset(state_path: Path, offset: int) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"offset": max(0, int(offset))}
    with state_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=True)


def current_local_name_date_code() -> str:
    now = datetime.now()
    return f"{now.month}{now.day:02d}"


def load_json_state(path: Path) -> Dict[str, object]:
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def save_json_state(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=True, indent=2)


def _is_default_alpha_name(name: object) -> bool:
    if name is None:
        return True
    if not isinstance(name, str):
        return False
    stripped = name.strip()
    if not stripped:
        return True
    lower = stripped.lower()
    if lower in {"anonymous", "unnamed"}:
        return True
    if AUTO_NAME_VERSION_RE.fullmatch(stripped):
        return True
    return False


def _alpha_series_signature(expression: str) -> str:
    if not expression:
        return ""
    normalized = expression.lower()
    normalized = NOVELTY_NUMBER_RE.sub("n", normalized)
    normalized = re.sub(r"\s+", "", normalized)
    return normalized


def _grade_prefix_from_grade(grade: object) -> Optional[str]:
    if not isinstance(grade, str):
        return None
    return QUALIFIED_GRADE_PREFIX.get(grade.strip().upper())


def _grade_at_least(grade: object, min_grade: str) -> bool:
    if not isinstance(grade, str):
        return False
    g = GRADE_ORDER.get(grade.strip().upper())
    m = GRADE_ORDER.get(str(min_grade).strip().upper())
    if g is None or m is None:
        return False
    return g >= m


def _checks_from_payload(payload: object) -> List[Dict[str, object]]:
    if not isinstance(payload, dict):
        return []
    insample = payload.get("is")
    if isinstance(insample, dict):
        checks = insample.get("checks")
        if isinstance(checks, list):
            return checks
    checks = payload.get("checks")
    if isinstance(checks, list):
        return checks
    return []


def read_batch_from_offset(
    csv_path: Path,
    batch_size: int,
    offset: int,
) -> Tuple[List[Dict[str, object]], int, int]:
    if not csv_path.exists():
        return [], offset, 0

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = list(csv.DictReader(f))

    if not reader:
        return [], offset, 0

    total = len(reader)
    safe_offset = max(0, offset)
    if safe_offset >= total:
        return [], safe_offset, total

    batch_rows = reader[safe_offset : safe_offset + batch_size]
    next_offset = safe_offset + len(batch_rows)
    return [parse_alpha_row(r) for r in batch_rows], next_offset, total


def append_csv_row(path: Path, row: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def _format_result_value(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=True, separators=(",", ":"))
    return str(value).replace("\n", " ").replace("\r", " ").strip()


def _summary_to_kv_line(summary: Dict[str, object]) -> str:
    parts = []
    for key in RESULT_FIELDS:
        if key not in summary:
            continue
        parts.append(f"{key}={_format_result_value(summary.get(key))}")
    return RESULT_KV_DELIM.join(parts)


def append_result_line(path: Path, summary: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = _summary_to_kv_line(summary)
    with path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def append_jsonl(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=True) + "\n")


class AlphaSimulator:
    def __init__(
        self,
        username: str,
        password: str,
        pending_csv: Path,
        max_concurrent: int = 3,
        batch_size: int = 20,
        poll_interval: int = 3,
        retries_each_submit: int = 15,
        pending_state_file: Optional[Path] = None,
        reset_pending_state: bool = False,
        log_file: Optional[Path] = None,
        result_csv_dir: Optional[Path] = None,
        result_jsonl_dir: Optional[Path] = None,
        fail_csv_dir: Optional[Path] = None,
        enable_auto_name: bool = True,
        auto_name_state_file: Optional[Path] = None,
        enable_submission_check: bool = True,
        submission_check_polls: int = DEFAULT_SUBMISSION_CHECK_POLLS,
        submission_check_interval: float = DEFAULT_SUBMISSION_CHECK_INTERVAL_SECONDS,
    ):
        self.username = username
        self.password = password
        self.pending_csv = pending_csv
        self.max_concurrent = max_concurrent
        self.batch_size = batch_size
        self.poll_interval = poll_interval
        self.retries_each_submit = retries_each_submit
        if pending_state_file is None:
            pending_state_file = pending_csv.with_name(f"{pending_csv.name}.state.json")
        self.pending_state_file = pending_state_file

        self.pending_csv.parent.mkdir(parents=True, exist_ok=True)
        self.pending_state_file.parent.mkdir(parents=True, exist_ok=True)
        if reset_pending_state and self.pending_state_file.exists():
            self.pending_state_file.unlink()
        self.enable_auto_name = enable_auto_name
        self.auto_name_state_file = (auto_name_state_file or DEFAULT_AUTO_NAME_STATE_FILE).resolve()
        self.auto_name_state = load_json_state(self.auto_name_state_file)
        self.enable_submission_check = enable_submission_check
        self.submission_check_polls = max(1, int(submission_check_polls))
        self.submission_check_interval = max(0.0, float(submission_check_interval))

        self.session = sign_in(username, password)
        self.sim_queue: List[Dict[str, object]] = []
        self.active: Dict[str, Dict[str, object]] = {}
        self.completed_results: List[Dict[str, object]] = []
        self.pending_exhausted = False
        self.submitted_count = 0
        self.completed_count = 0
        self.pending_offset = load_pending_offset(self.pending_state_file)

        ts = eastern_now_str()
        csv_dir = dated_dir((result_csv_dir or pending_csv.parent).resolve(), source_text=ts)
        jsonl_dir = dated_dir((result_jsonl_dir or pending_csv.parent).resolve(), source_text=ts)
        failed_dir = dated_dir((fail_csv_dir or pending_csv.parent).resolve(), source_text=ts)
        csv_dir.mkdir(parents=True, exist_ok=True)
        jsonl_dir.mkdir(parents=True, exist_ok=True)
        failed_dir.mkdir(parents=True, exist_ok=True)
        self.result_csv = csv_dir / f"simulated_alphas_{ts}.csv"
        self.result_jsonl = jsonl_dir / f"simulated_alphas_{ts}.jsonl"
        self.fail_csv = failed_dir / f"failed_alphas_{ts}.csv"

        if log_file is not None:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            logging.getLogger().handlers.clear()
            logging.basicConfig(
                level=logging.INFO,
                format="%(asctime)s - %(levelname)s - %(message)s",
                filename=str(log_file),
                filemode="a",
            )

    def _ensure_queue(self) -> None:
        if self.sim_queue or self.pending_exhausted:
            return
        batch, next_offset, total_rows = read_batch_from_offset(
            self.pending_csv,
            self.batch_size,
            self.pending_offset,
        )
        self.sim_queue = batch
        if not self.sim_queue:
            self.pending_exhausted = True
            logging.info("No more alphas in pending csv.")
            return
        self.pending_offset = next_offset
        save_pending_offset(self.pending_state_file, self.pending_offset)
        logging.info(
            "Loaded %s alphas from pending csv. progress=%s/%s",
            len(self.sim_queue),
            self.pending_offset,
            total_rows,
        )

    def _relogin(self) -> None:
        logging.info("Relogin requested.")
        self.session = sign_in(self.username, self.password)

    def _submit_alpha(self, alpha: Dict[str, object]) -> Optional[str]:
        for attempt in range(1, 3):
            try:
                resp = request_with_retry(
                    self.session,
                    "POST",
                    f"{API_BASE}/simulations",
                    json=alpha,
                    max_attempts=self.retries_each_submit,
                    base_sleep=2,
                    max_sleep=60,
                )
                location = resp.headers.get("Location")
                if not location:
                    raise RuntimeError("Location header missing")
                return location
            except requests.HTTPError as err:
                status = err.response.status_code if err.response is not None else None
                if status in (401, 403) and attempt == 1:
                    logging.warning("Auth expired while submitting alpha, relogin and retry.")
                    self._relogin()
                    continue
                logging.warning("Submit failed with HTTP error: %s", err)
                break
            except Exception as err:
                logging.warning("Submit failed with non-HTTP error: %s", err)
                break

        logging.error("Skip alpha after retries: %s", alpha.get("regular"))
        append_csv_row(
            self.fail_csv,
            {"regular": alpha.get("regular"), "settings": json.dumps(alpha.get("settings", {}), ensure_ascii=True)},
        )
        return None

    def _poll_one(self, location: str) -> Optional[Dict[str, object]]:
        try:
            progress = request_with_retry(
                self.session,
                "GET",
                location,
                max_attempts=8,
                base_sleep=1.5,
                max_sleep=30,
            )
            retry_after = float(progress.headers.get("Retry-After", 0))
            if retry_after > 0:
                return None

            payload = progress.json()
            alpha_id = payload.get("alpha")
            if not alpha_id:
                return payload

            alpha_resp = request_with_retry(
                self.session,
                "GET",
                f"{API_BASE}/alphas/{alpha_id}",
                max_attempts=8,
                base_sleep=1.5,
                max_sleep=30,
            )
            return alpha_resp.json()
        except requests.RequestException as err:
            logging.warning("Poll failed for %s: %s", location, err)
            self._relogin()
            return None

    def _fetch_submission_check(
        self,
        alpha_id: str,
        *,
        polls: Optional[int] = None,
        interval: Optional[float] = None,
    ) -> Optional[Dict[str, object]]:
        target_polls = self.submission_check_polls if polls is None else max(1, int(polls))
        target_interval = self.submission_check_interval if interval is None else max(0.0, float(interval))
        last_payload: Optional[Dict[str, object]] = None
        for poll_idx in range(target_polls):
            try:
                resp = request_with_retry(
                    self.session,
                    "GET",
                    f"{API_BASE}/alphas/{alpha_id}/check",
                    max_attempts=8,
                    base_sleep=1.5,
                    max_sleep=30,
                )
                payload = resp.json()
                if not isinstance(payload, dict):
                    return last_payload
                last_payload = payload

                checks = ((payload.get("is") or {}).get("checks") or [])
                self_corr = _extract_check_entry(checks, "SELF_CORRELATION")
                if self_corr and str(self_corr.get("result", "")).upper() != "PENDING":
                    return payload

                if poll_idx < target_polls - 1 and target_interval > 0:
                    time.sleep(target_interval)
            except requests.RequestException as err:
                logging.warning("Submission-check fetch failed for alpha %s: %s", alpha_id, err)
                self._relogin()
                return last_payload
        return last_payload

    @staticmethod
    def _merge_check_payload(result: Dict[str, object], check_payload: Optional[Dict[str, object]]) -> None:
        if not isinstance(check_payload, dict):
            return
        checked_is = check_payload.get("is")
        if not isinstance(checked_is, dict):
            return
        checks = checked_is.get("checks")
        if not isinstance(checks, list):
            return

        insample = result.get("is")
        if not isinstance(insample, dict):
            insample = {}
        insample["checks"] = checks
        result["is"] = insample

    @staticmethod
    def _grade_prefix(grade: object) -> Optional[str]:
        return _grade_prefix_from_grade(grade)

    @staticmethod
    def _regular_code_from_result(result: Dict[str, object]) -> str:
        regular = result.get("regular")
        if isinstance(regular, dict):
            code = regular.get("code")
            if isinstance(code, str):
                return code
            return ""
        if isinstance(regular, str):
            return regular
        return ""

    def _preview_name_version(self, family_key: str, signature: str) -> Tuple[int, int]:
        families = self.auto_name_state.get("families")
        family: Dict[str, object] = {}
        if isinstance(families, dict):
            raw_family = families.get(family_key)
            if isinstance(raw_family, dict):
                family = raw_family

        next_major = 1
        try:
            next_major = max(1, int(family.get("next_major", 1)))
        except (TypeError, ValueError):
            next_major = 1

        signatures = family.get("signatures")
        if isinstance(signatures, dict):
            raw_sig = signatures.get(signature)
            if isinstance(raw_sig, dict):
                try:
                    major = max(1, int(raw_sig.get("major", next_major)))
                    minor = max(1, int(raw_sig.get("next_minor", 1)))
                    return major, minor
                except (TypeError, ValueError):
                    pass
        return next_major, 1

    def _commit_name_version(self, family_key: str, signature: str, major: int, minor: int) -> None:
        state = self.auto_name_state
        families = state.get("families")
        if not isinstance(families, dict):
            families = {}

        family = families.get(family_key)
        if not isinstance(family, dict):
            family = {"next_major": 1, "signatures": {}}

        signatures = family.get("signatures")
        if not isinstance(signatures, dict):
            signatures = {}

        signatures[signature] = {
            "major": max(1, int(major)),
            "next_minor": max(1, int(minor)) + 1,
        }
        family["signatures"] = signatures

        try:
            current_next_major = max(1, int(family.get("next_major", 1)))
        except (TypeError, ValueError):
            current_next_major = 1
        family["next_major"] = max(current_next_major, int(major) + 1)

        families[family_key] = family
        state["families"] = families
        self.auto_name_state = state
        save_json_state(self.auto_name_state_file, self.auto_name_state)

    def _rename_alpha(self, alpha_id: str, new_name: str) -> bool:
        for attempt in range(1, 3):
            try:
                request_with_retry(
                    self.session,
                    "PATCH",
                    f"{API_BASE}/alphas/{alpha_id}",
                    json={"name": new_name},
                    max_attempts=6,
                    base_sleep=1.2,
                    max_sleep=20,
                )
                return True
            except requests.HTTPError as err:
                status = err.response.status_code if err.response is not None else None
                if status in (401, 403) and attempt == 1:
                    self._relogin()
                    continue
                logging.warning("Rename alpha failed: id=%s name=%s err=%s", alpha_id, new_name, err)
                return False
            except requests.RequestException as err:
                if attempt == 1:
                    self._relogin()
                    continue
                logging.warning("Rename alpha request error: id=%s name=%s err=%s", alpha_id, new_name, err)
                return False
        return False

    def _auto_name_if_qualified(self, result: Dict[str, object]) -> Optional[str]:
        if not self.enable_auto_name:
            return None
        alpha_id = result.get("id")
        if not isinstance(alpha_id, str) or not alpha_id:
            return None
        if not _is_default_alpha_name(result.get("name")):
            return None

        checks = {}
        insample = result.get("is")
        if isinstance(insample, dict):
            checks = insample.get("checks")
        self_corr_entry = _extract_check_entry(checks, "SELF_CORRELATION")
        if not self_corr_entry or str(self_corr_entry.get("result", "")).upper() != "PASS":
            return None
        if _count_failed_checks(checks) > 0:
            return None

        prefix = self._grade_prefix(result.get("grade"))
        if not prefix:
            return None

        code = self._regular_code_from_result(result)
        signature = _alpha_series_signature(code) or alpha_id
        family_key = f"{prefix}{current_local_name_date_code()}"
        major, minor = self._preview_name_version(family_key, signature)
        alpha_name = f"{family_key}-{major}.{minor}"

        if not self._rename_alpha(alpha_id, alpha_name):
            return None

        self._commit_name_version(family_key, signature, major=major, minor=minor)
        result["name"] = alpha_name
        print(f"[simulate] renamed alpha id={alpha_id} name={alpha_name}")
        logging.info("Alpha renamed: id=%s name=%s", alpha_id, alpha_name)
        return alpha_name

    @staticmethod
    def _to_summary(result: Dict[str, object]) -> Dict[str, object]:
        insample = result.get("is", {})
        if not isinstance(insample, dict):
            insample = {}
        regular = result.get("regular")
        regular_code: object = regular
        if isinstance(regular, dict):
            regular_code = regular.get("code")

        checks = insample.get("checks")
        self_corr = _extract_check_entry(checks, "SELF_CORRELATION") or {}
        self_corr_result = self_corr.get("result")
        self_corr_value = self_corr.get("value")
        check_fail_count = _count_failed_checks(checks)

        summary = {
            "id": result.get("id"),
            "fitness": insample.get("fitness"),
            "sharpe": insample.get("sharpe"),
            "returns": insample.get("returns"),
            "turnover": insample.get("turnover"),
            "margin": insample.get("margin"),
            "self_correlation_result": self_corr_result,
            "self_correlation_value": self_corr_value,
            "check_fail_count": check_fail_count,
            "grade": result.get("grade"),
            "status": result.get("status"),
            "date": eastern_now_str("%Y-%m-%d"),
            "settings": result.get("settings"),
            "regular": regular_code,
        }
        return summary

    def _fill_active(self) -> None:
        self._ensure_queue()
        while len(self.active) < self.max_concurrent and self.sim_queue:
            alpha = self.sim_queue.pop(0)
            location = self._submit_alpha(alpha)
            if not location:
                continue
            self.active[location] = alpha
            self.submitted_count += 1
            logging.info("Submitted alpha. active=%s expr=%s", len(self.active), alpha.get("regular"))
            print(
                f"[simulate] submitted={self.submitted_count} active={len(self.active)} "
                f"expr={str(alpha.get('regular'))[:110]}"
            )

    def _poll_active(self) -> None:
        done_locations: List[str] = []
        for location in list(self.active.keys()):
            result = self._poll_one(location)
            if result is None:
                continue
            alpha_id = result.get("id")
            if self.enable_submission_check and isinstance(alpha_id, str) and alpha_id:
                check_payload = self._fetch_submission_check(alpha_id)
                self._merge_check_payload(result, check_payload)
            self._auto_name_if_qualified(result)
            self.completed_results.append(result)
            summary = self._to_summary(result)
            append_result_line(self.result_csv, summary)
            append_jsonl(self.result_jsonl, result)
            done_locations.append(location)
            self.completed_count += 1
            logging.info("Simulation complete: status=%s", summary.get("status"))
            print(
                f"[simulate] completed={self.completed_count} active={len(self.active)-1} "
                f"sharpe={summary.get('sharpe')} fitness={summary.get('fitness')} "
                f"self_corr={summary.get('self_correlation_result')}"
            )

        for loc in done_locations:
            self.active.pop(loc, None)

    def _backfill_pending_auto_names(self, rounds: int = 8, interval_seconds: float = 10.0) -> None:
        if not self.enable_auto_name or not self.enable_submission_check:
            return

        pending_candidates: List[Dict[str, object]] = []
        for result in self.completed_results:
            alpha_id = result.get("id")
            if not isinstance(alpha_id, str) or not alpha_id:
                continue
            if not _is_default_alpha_name(result.get("name")):
                continue
            if not self._grade_prefix(result.get("grade")):
                continue

            checks = _checks_from_payload(result)
            self_corr_entry = _extract_check_entry(checks, "SELF_CORRELATION")
            self_corr_result = str((self_corr_entry or {}).get("result", "")).upper()
            if self_corr_result == "PASS" and _count_failed_checks(checks) == 0:
                self._auto_name_if_qualified(result)
                continue
            if self_corr_result in {"", "PENDING"}:
                pending_candidates.append(result)

        if not pending_candidates:
            return

        for round_idx in range(rounds):
            remaining: List[Dict[str, object]] = []
            renamed_this_round = 0
            for result in pending_candidates:
                alpha_id = result.get("id")
                if not isinstance(alpha_id, str) or not alpha_id:
                    continue
                check_payload = self._fetch_submission_check(alpha_id, polls=1, interval=0.0)
                self._merge_check_payload(result, check_payload)
                renamed = self._auto_name_if_qualified(result)
                if renamed:
                    renamed_this_round += 1
                    continue

                checks = _checks_from_payload(result)
                self_corr_entry = _extract_check_entry(checks, "SELF_CORRELATION")
                self_corr_result = str((self_corr_entry or {}).get("result", "")).upper()
                if self_corr_result in {"", "PENDING"}:
                    remaining.append(result)

            if not remaining:
                break
            pending_candidates = remaining
            if round_idx < rounds - 1 and interval_seconds > 0:
                time.sleep(interval_seconds)

    def run(self) -> None:
        while True:
            self._fill_active()
            self._poll_active()
            if self.pending_exhausted and not self.sim_queue and not self.active:
                self._backfill_pending_auto_names()
                logging.info("All done.")
                break
            time.sleep(self.poll_interval)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="WorldQuant factor mining automation helper")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="Generate alpha expressions to pending csv")
    gen.add_argument("--credentials", default="brain_credentials.txt")
    gen.add_argument("--dataset-id", default="fundamental6")
    gen.add_argument("--field-type", default="MATRIX")
    gen.add_argument("--search", default="")
    gen.add_argument("--output", default=str(DEFAULT_PENDING_CSV))
    gen.add_argument("--max-fields", type=int, default=120)
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--generation-mode", choices=["diverse", "cartesian", "gp"], default="diverse")
    gen.add_argument("--max-alphas", type=int, default=300)
    gen.add_argument("--pairwise-max", type=int, default=120)
    gen.add_argument("--gp-pop-size", type=int, default=DEFAULT_GP_POP_SIZE)
    gen.add_argument("--gp-generations", type=int, default=DEFAULT_GP_GENERATIONS)
    gen.add_argument("--gp-elite-size", type=int, default=DEFAULT_GP_ELITE_SIZE)
    gen.add_argument("--gp-tournament-size", type=int, default=DEFAULT_GP_TOURNAMENT_SIZE)
    gen.add_argument("--gp-mutation-rate", type=float, default=DEFAULT_GP_MUTATION_RATE)
    gen.add_argument("--gp-crossover-rate", type=float, default=DEFAULT_GP_CROSSOVER_RATE)
    gen.add_argument("--gp-random-rate", type=float, default=DEFAULT_GP_RANDOM_RATE)
    gen.add_argument("--gp-max-branches", type=int, default=DEFAULT_GP_MAX_BRANCHES)
    gen.add_argument("--gp-history-limit", type=int, default=DEFAULT_GP_HISTORY_LIMIT)
    gen.add_argument("--gp-no-group-rank", action="store_true")

    sim = sub.add_parser("simulate", help="Submit and poll alphas from pending csv")
    sim.add_argument("--credentials", default="brain_credentials.txt")
    sim.add_argument("--pending", default=str(DEFAULT_PENDING_CSV))
    sim.add_argument("--max-concurrent", type=int, default=3)
    sim.add_argument("--batch-size", type=int, default=20)
    sim.add_argument("--poll-interval", type=int, default=3)
    sim.add_argument("--submit-retries", type=int, default=15)
    sim.add_argument("--pending-state-file", default="")
    sim.add_argument("--reset-pending-state", action="store_true")
    sim.add_argument("--log-file", default=str(DEFAULT_LOG_FILE))
    sim.add_argument("--result-csv-dir", default=str(DEFAULT_RESULT_CSV_DIR))
    sim.add_argument("--result-jsonl-dir", default=str(DEFAULT_RESULT_JSONL_DIR))
    sim.add_argument("--failed-csv-dir", default=str(DEFAULT_FAILED_CSV_DIR))
    sim.add_argument("--disable-auto-name", action="store_true")
    sim.add_argument("--auto-name-state-file", default=str(DEFAULT_AUTO_NAME_STATE_FILE))
    sim.add_argument("--disable-submission-check", action="store_true")
    sim.add_argument("--disable-local-corr-gate", action="store_true")
    sim.add_argument("--local-corr-cutoff", type=float, default=DEFAULT_LOCAL_CORR_CUTOFF)
    sim.add_argument("--local-corr-submitted", default=str(DEFAULT_SUBMITTED_CSV))
    sim.add_argument("--local-corr-results-dir", default=str(DEFAULT_RESULT_CSV_DIR))
    sim.add_argument("--local-corr-max-result-files", type=int, default=DEFAULT_LOCAL_CORR_MAX_RESULT_FILES)
    sim.add_argument("--local-corr-result-min-fitness", type=float, default=DEFAULT_LOCAL_CORR_RESULT_MIN_FITNESS)
    sim.add_argument("--local-corr-result-min-sharpe", type=float, default=DEFAULT_LOCAL_CORR_RESULT_MIN_SHARPE)

    mine = sub.add_parser("mine", help="Generate then simulate")
    mine.add_argument("--credentials", default="brain_credentials.txt")
    mine.add_argument("--dataset-id", default="fundamental6")
    mine.add_argument("--field-type", default="MATRIX")
    mine.add_argument("--search", default="")
    mine.add_argument("--pending", default=str(DEFAULT_PENDING_CSV))
    mine.add_argument("--max-fields", type=int, default=120)
    mine.add_argument("--seed", type=int, default=42)
    mine.add_argument("--generation-mode", choices=["diverse", "cartesian", "gp"], default="diverse")
    mine.add_argument("--max-alphas", type=int, default=300)
    mine.add_argument("--pairwise-max", type=int, default=120)
    mine.add_argument("--gp-pop-size", type=int, default=DEFAULT_GP_POP_SIZE)
    mine.add_argument("--gp-generations", type=int, default=DEFAULT_GP_GENERATIONS)
    mine.add_argument("--gp-elite-size", type=int, default=DEFAULT_GP_ELITE_SIZE)
    mine.add_argument("--gp-tournament-size", type=int, default=DEFAULT_GP_TOURNAMENT_SIZE)
    mine.add_argument("--gp-mutation-rate", type=float, default=DEFAULT_GP_MUTATION_RATE)
    mine.add_argument("--gp-crossover-rate", type=float, default=DEFAULT_GP_CROSSOVER_RATE)
    mine.add_argument("--gp-random-rate", type=float, default=DEFAULT_GP_RANDOM_RATE)
    mine.add_argument("--gp-max-branches", type=int, default=DEFAULT_GP_MAX_BRANCHES)
    mine.add_argument("--gp-history-limit", type=int, default=DEFAULT_GP_HISTORY_LIMIT)
    mine.add_argument("--gp-no-group-rank", action="store_true")
    mine.add_argument("--max-concurrent", type=int, default=3)
    mine.add_argument("--batch-size", type=int, default=20)
    mine.add_argument("--poll-interval", type=int, default=3)
    mine.add_argument("--submit-retries", type=int, default=15)
    mine.add_argument("--pending-state-file", default="")
    mine.add_argument("--reset-pending-state", action="store_true")
    mine.add_argument("--log-file", default=str(DEFAULT_LOG_FILE))
    mine.add_argument("--result-csv-dir", default=str(DEFAULT_RESULT_CSV_DIR))
    mine.add_argument("--result-jsonl-dir", default=str(DEFAULT_RESULT_JSONL_DIR))
    mine.add_argument("--failed-csv-dir", default=str(DEFAULT_FAILED_CSV_DIR))
    mine.add_argument("--disable-auto-name", action="store_true")
    mine.add_argument("--auto-name-state-file", default=str(DEFAULT_AUTO_NAME_STATE_FILE))
    mine.add_argument("--disable-submission-check", action="store_true")
    mine.add_argument("--disable-local-corr-gate", action="store_true")
    mine.add_argument("--local-corr-cutoff", type=float, default=DEFAULT_LOCAL_CORR_CUTOFF)
    mine.add_argument("--local-corr-submitted", default=str(DEFAULT_SUBMITTED_CSV))
    mine.add_argument("--local-corr-results-dir", default=str(DEFAULT_RESULT_CSV_DIR))
    mine.add_argument("--local-corr-max-result-files", type=int, default=DEFAULT_LOCAL_CORR_MAX_RESULT_FILES)
    mine.add_argument("--local-corr-result-min-fitness", type=float, default=DEFAULT_LOCAL_CORR_RESULT_MIN_FITNESS)
    mine.add_argument("--local-corr-result-min-sharpe", type=float, default=DEFAULT_LOCAL_CORR_RESULT_MIN_SHARPE)

    auto = sub.add_parser("autopilot", help="Iterative search until qualified alpha appears or rounds exhausted")
    auto.add_argument("--credentials", default="brain_credentials.txt")
    auto.add_argument("--dataset-id", default="fundamental6")
    auto.add_argument("--field-type", default="MATRIX")
    auto.add_argument("--search", default="")
    auto.add_argument("--max-rounds", type=int, default=8)
    auto.add_argument("--round-max-fields", type=int, default=24)
    auto.add_argument("--round-max-alphas", type=int, default=120)
    auto.add_argument("--round-pairwise-max", type=int, default=40)
    auto.add_argument("--qualified-sharpe", type=float, default=1.0)
    auto.add_argument("--qualified-fitness", type=float, default=1.0)
    auto.add_argument("--max-turnover", type=float, default=0.7)
    auto.add_argument("--min-margin", type=float, default=0.0)
    auto.add_argument("--seed", type=int, default=42)
    auto.add_argument("--max-concurrent", type=int, default=1)
    auto.add_argument("--batch-size", type=int, default=8)
    auto.add_argument("--poll-interval", type=int, default=10)
    auto.add_argument("--submit-retries", type=int, default=15)
    auto.add_argument("--log-file", default=str(DEFAULT_LOG_FILE))
    auto.add_argument("--result-csv-dir", default=str(DEFAULT_RESULT_CSV_DIR))
    auto.add_argument("--result-jsonl-dir", default=str(DEFAULT_RESULT_JSONL_DIR))
    auto.add_argument("--failed-csv-dir", default=str(DEFAULT_FAILED_CSV_DIR))
    auto.add_argument("--disable-auto-name", action="store_true")
    auto.add_argument("--auto-name-state-file", default=str(DEFAULT_AUTO_NAME_STATE_FILE))
    auto.add_argument("--disable-submission-check", action="store_true")
    auto.add_argument("--disable-local-corr-gate", action="store_true")
    auto.add_argument("--local-corr-cutoff", type=float, default=DEFAULT_LOCAL_CORR_CUTOFF)
    auto.add_argument("--local-corr-submitted", default=str(DEFAULT_SUBMITTED_CSV))
    auto.add_argument("--local-corr-results-dir", default=str(DEFAULT_RESULT_CSV_DIR))
    auto.add_argument("--local-corr-max-result-files", type=int, default=DEFAULT_LOCAL_CORR_MAX_RESULT_FILES)
    auto.add_argument("--local-corr-result-min-fitness", type=float, default=DEFAULT_LOCAL_CORR_RESULT_MIN_FITNESS)
    auto.add_argument("--local-corr-result-min-sharpe", type=float, default=DEFAULT_LOCAL_CORR_RESULT_MIN_SHARPE)

    sel = sub.add_parser("select", help="Filter simulated result csv to shortlist candidates")
    sel.add_argument("--input", default="")
    sel.add_argument("--output", default=str(DEFAULT_SHORTLIST_CSV))
    sel.add_argument("--min-fitness", type=float, default=1.0)
    sel.add_argument("--min-sharpe", type=float, default=1.0)
    sel.add_argument("--max-turnover", type=float, default=0.7)
    sel.add_argument("--min-margin", type=float, default=0.0)
    sel.add_argument("--allow-self-corr-fail", action="store_true")

    ren = sub.add_parser("rename-qualified", help="Backfill auto naming for qualified alphas")
    ren.add_argument("--credentials", default="brain_credentials.txt")
    ren.add_argument("--status", default="UNSUBMITTED")
    ren.add_argument("--max-scan", type=int, default=300)
    ren.add_argument("--include-non-default-name", action="store_true")
    ren.add_argument("--disable-submission-check", action="store_true")
    ren.add_argument("--submission-check-polls", type=int, default=8)
    ren.add_argument("--submission-check-interval", type=float, default=2.0)
    ren.add_argument("--auto-name-state-file", default=str(DEFAULT_AUTO_NAME_STATE_FILE))

    scan = sub.add_parser("scan-usable", help="Scan account alphas and export submit-ready candidates")
    scan.add_argument("--credentials", default="brain_credentials.txt")
    scan.add_argument("--status", default="UNSUBMITTED")
    scan.add_argument("--min-grade", default="GOOD")
    scan.add_argument("--max-scan", type=int, default=500)
    scan.add_argument("--max-check", type=int, default=120)
    scan.add_argument("--min-fitness", type=float, default=0.0)
    scan.add_argument("--min-sharpe", type=float, default=0.0)
    scan.add_argument("--max-turnover", type=float, default=0.7)
    scan.add_argument("--allow-self-corr-fail", action="store_true")
    scan.add_argument("--allow-failed-checks", action="store_true")
    scan.add_argument("--submission-check-polls", type=int, default=2)
    scan.add_argument("--submission-check-interval", type=float, default=0.5)
    scan.add_argument("--output", default="data/csv/shortlist/usable_candidates.csv")

    bap = sub.add_parser("before-after", help="Fetch IQC before/after performance for alpha ids")
    bap.add_argument("--credentials", default="brain_credentials.txt")
    bap.add_argument("--competition-id", default="IQC2026S1")
    bap.add_argument("--alpha-id", action="append", default=[])
    bap.add_argument("--input-csv", default="")
    bap.add_argument("--output", default="data/csv/shortlist/before_after_performance.csv")

    subm = sub.add_parser("sync-submitted", help="Sync submitted alpha history to local csv cache")
    subm.add_argument("--credentials", default="brain_credentials.txt")
    subm.add_argument("--output", default=str(DEFAULT_SUBMITTED_CSV))
    subm.add_argument("--state-file", default=str(DEFAULT_SUBMITTED_STATE_FILE))
    subm.add_argument("--max-scan", type=int, default=2000)
    subm.add_argument("--force", action="store_true")

    return parser


def generate_pending_csv(
    username: str,
    password: str,
    dataset_id: str,
    field_type: str,
    search: str,
    output: Path,
    max_fields: int,
    seed: int,
    generation_mode: str,
    max_alphas: int,
    pairwise_max: int,
    gp_pop_size: int = DEFAULT_GP_POP_SIZE,
    gp_generations: int = DEFAULT_GP_GENERATIONS,
    gp_elite_size: int = DEFAULT_GP_ELITE_SIZE,
    gp_tournament_size: int = DEFAULT_GP_TOURNAMENT_SIZE,
    gp_mutation_rate: float = DEFAULT_GP_MUTATION_RATE,
    gp_crossover_rate: float = DEFAULT_GP_CROSSOVER_RATE,
    gp_random_rate: float = DEFAULT_GP_RANDOM_RATE,
    gp_max_branches: int = DEFAULT_GP_MAX_BRANCHES,
    gp_history_limit: int = DEFAULT_GP_HISTORY_LIMIT,
    gp_no_group_rank: bool = False,
) -> int:
    session = sign_in(username, password)
    scope = SearchScope()
    fields = get_datafields(session, scope, dataset_id=dataset_id, search=search)
    field_ids = extract_field_ids(fields, field_type=field_type)
    if not field_ids:
        raise RuntimeError("No datafields found. Check dataset-id/search/field-type.")

    random.seed(seed)
    random.shuffle(field_ids)
    selected_fields = field_ids[:max_fields]

    group_ops = ["group_rank", "group_zscore", "group_neutralize"]
    ts_ops = ["ts_rank", "ts_zscore", "ts_av_diff"]
    windows = [20, 60, 120, 200]
    groups = ["industry", "subindustry", "sector", "market"]

    history_exprs = _collect_expression_history(limit=max(100, gp_history_limit if generation_mode == "gp" else 8000))

    if generation_mode == "cartesian":
        expressions = generate_expressions(
            field_ids=selected_fields,
            group_ops=group_ops,
            ts_ops=ts_ops,
            windows=windows,
            groups=groups,
        )
    elif generation_mode == "diverse":
        expressions = generate_diverse_expressions(
            field_ids=selected_fields,
            windows=windows,
            groups=groups,
            seed=seed,
            pairwise_max=pairwise_max,
        )
    elif generation_mode == "gp":
        gp_cfg = GPConfig(
            population_size=max(8, gp_pop_size),
            generations=max(1, gp_generations),
            elite_size=max(1, gp_elite_size),
            tournament_size=max(2, gp_tournament_size),
            mutation_rate=min(1.0, max(0.0, gp_mutation_rate)),
            crossover_rate=min(1.0, max(0.0, gp_crossover_rate)),
            random_injection_rate=min(1.0, max(0.0, gp_random_rate)),
            max_branches=max(1, gp_max_branches),
            history_limit=max(100, gp_history_limit),
            forbid_group_rank=gp_no_group_rank,
        )
        expressions = generate_gp_expressions(
            field_ids=selected_fields,
            history_expressions=history_exprs,
            seed=seed,
            max_alphas=max_alphas,
            cfg=gp_cfg,
        )
    else:
        raise ValueError(f"unknown generation mode: {generation_mode}")

    novelty_cutoff = 0.88 if generation_mode == "gp" else 0.82
    expressions = filter_novel_expressions(
        expressions=expressions,
        history_expressions=history_exprs,
        similarity_cutoff=novelty_cutoff,
    )
    expressions = finalize_expressions(expressions, seed=seed, max_alphas=max_alphas)
    alphas = to_alpha_payloads(expressions, settings=DEFAULT_SETTINGS)
    count = write_alphas_csv(output, alphas)
    return count


def apply_local_corr_gate(
    pending_csv: Path,
    *,
    cutoff: float,
    submitted_csv: Path,
    results_dir: Path,
    max_result_files: int,
    min_result_fitness: float,
    min_result_sharpe: float,
) -> Tuple[Path, int, int, int]:
    if not LOCAL_CORR_GATE_AVAILABLE:
        print("[local-gate] skipped: local_corr_gate module unavailable.")
        return pending_csv, 0, 0, 0
    if not pending_csv.exists():
        raise FileNotFoundError(f"pending csv not found: {pending_csv}")

    rows = lc_read_rows(pending_csv)
    if not rows:
        print(f"[local-gate] skipped: pending is empty ({pending_csv})")
        return pending_csv, 0, 0, 0

    clipped_cutoff = max(0.0, min(1.0, float(cutoff)))
    history_exprs = lc_collect_history_exprs(
        submitted_csv=submitted_csv,
        result_dir=results_dir,
        max_result_files=max(0, int(max_result_files)),
        min_result_fitness=float(min_result_fitness),
        min_result_sharpe=float(min_result_sharpe),
    )
    history_feats = [lc_make_feat(expr) for expr in history_exprs]
    kept, dropped = lc_filter_pending(rows, history_feats, cutoff=clipped_cutoff)
    total = len(rows)

    if len(kept) == total:
        print(
            f"[local-gate] keep all: total={total} dropped=0 cutoff={clipped_cutoff:.2f} "
            f"history={len(history_exprs)}"
        )
        return pending_csv, total, total, 0

    out_path = pending_csv.with_name(
        f"{pending_csv.stem}_localgate_{eastern_now_str('%Y-%m-%d_%H%M%S')}{pending_csv.suffix}"
    )
    lc_write_pending(out_path, kept)
    print(
        f"[local-gate] filtered: input={total} kept={len(kept)} dropped={len(dropped)} "
        f"cutoff={clipped_cutoff:.2f} output={out_path}"
    )
    return out_path, total, len(kept), len(dropped)


def run_simulation(
    username: str,
    password: str,
    pending_csv: Path,
    max_concurrent: int,
    batch_size: int,
    poll_interval: int,
    submit_retries: int,
    pending_state_file: Optional[Path],
    reset_pending_state: bool,
    log_file: Path,
    result_csv_dir: Optional[Path] = None,
    result_jsonl_dir: Optional[Path] = None,
    failed_csv_dir: Optional[Path] = None,
    enable_auto_name: bool = True,
    auto_name_state_file: Optional[Path] = None,
    enable_submission_check: bool = True,
) -> Tuple[Path, Path, Path]:
    simulator = AlphaSimulator(
        username=username,
        password=password,
        pending_csv=pending_csv,
        max_concurrent=max_concurrent,
        batch_size=batch_size,
        poll_interval=poll_interval,
        retries_each_submit=submit_retries,
        pending_state_file=pending_state_file,
        reset_pending_state=reset_pending_state,
        log_file=log_file,
        result_csv_dir=result_csv_dir,
        result_jsonl_dir=result_jsonl_dir,
        fail_csv_dir=failed_csv_dir,
        enable_auto_name=enable_auto_name,
        auto_name_state_file=auto_name_state_file,
        enable_submission_check=enable_submission_check,
    )
    simulator.run()
    return simulator.result_csv, simulator.result_jsonl, simulator.fail_csv


def run_autopilot(
    username: str,
    password: str,
    dataset_id: str,
    field_type: str,
    search: str,
    max_rounds: int,
    round_max_fields: int,
    round_max_alphas: int,
    round_pairwise_max: int,
    qualified_sharpe: float,
    qualified_fitness: float,
    max_turnover: float,
    min_margin: float,
    seed: int,
    max_concurrent: int,
    batch_size: int,
    poll_interval: int,
    submit_retries: int,
    log_file: Path,
    result_csv_dir: Optional[Path] = None,
    result_jsonl_dir: Optional[Path] = None,
    failed_csv_dir: Optional[Path] = None,
    enable_auto_name: bool = True,
    auto_name_state_file: Optional[Path] = None,
    enable_submission_check: bool = True,
    enable_local_corr_gate: bool = True,
    local_corr_cutoff: float = DEFAULT_LOCAL_CORR_CUTOFF,
    local_corr_submitted_csv: Path = DEFAULT_SUBMITTED_CSV,
    local_corr_results_dir: Path = DEFAULT_RESULT_CSV_DIR,
    local_corr_max_result_files: int = DEFAULT_LOCAL_CORR_MAX_RESULT_FILES,
    local_corr_result_min_fitness: float = DEFAULT_LOCAL_CORR_RESULT_MIN_FITNESS,
    local_corr_result_min_sharpe: float = DEFAULT_LOCAL_CORR_RESULT_MIN_SHARPE,
) -> Tuple[bool, Optional[Path], Optional[Path]]:
    session = sign_in(username, password)
    scope = SearchScope()
    fields = get_datafields(session, scope, dataset_id=dataset_id, search=search)
    all_field_ids = extract_field_ids(fields, field_type=field_type)
    if not all_field_ids:
        raise RuntimeError("No datafields found for autopilot.")

    history_relaxed_turnover = max(0.15, max_turnover * 1.5)
    print(f"[autopilot] field universe loaded: {len(all_field_ids)} ids")

    last_result_csv: Optional[Path] = None
    last_shortlist_csv: Optional[Path] = None

    run_ts = eastern_now_str()
    pending_dir = dated_dir(DEFAULT_PENDING_CSV.parent.resolve(), source_text=run_ts)
    pending_dir.mkdir(parents=True, exist_ok=True)

    for round_idx in range(1, max_rounds + 1):
        round_seed = seed + round_idx * 37
        rng = random.Random(round_seed)

        history_csvs = sorted(Path.cwd().glob("simulated_alphas_*.csv"), key=lambda p: p.stat().st_mtime)
        history_fields = _top_fields_from_history(
            history_csvs=history_csvs,
            max_rows=50,
            max_turnover=history_relaxed_turnover,
        )

        focus_quota = min(len(history_fields), max(0, round_max_fields // 2))
        selected_fields: List[str] = list(history_fields[:focus_quota])

        exploration_pool = [fid for fid in all_field_ids if fid not in set(selected_fields)]
        rng.shuffle(exploration_pool)
        need = max(0, round_max_fields - len(selected_fields))
        selected_fields.extend(exploration_pool[:need])
        selected_fields = _dedupe_preserve_order(selected_fields)

        if not selected_fields:
            selected_fields = all_field_ids[: min(round_max_fields, len(all_field_ids))]

        expressions = _build_focus_expressions(
            fields=selected_fields,
            seed=round_seed,
            pairwise_max=round_pairwise_max,
        )
        history_exprs = _collect_expression_history(limit=8000)
        expressions = filter_novel_expressions(
            expressions=expressions,
            history_expressions=history_exprs,
            similarity_cutoff=0.82,
        )
        expressions = finalize_expressions(
            expressions=expressions,
            seed=round_seed,
            max_alphas=round_max_alphas,
        )
        payloads = payloads_with_profiles(expressions, seed=round_seed)
        pending_path = pending_dir / f"autopilot_pending_{run_ts}_round_{round_idx:02d}.csv"
        generated = write_alphas_csv(pending_path, payloads)

        print(
            f"[autopilot] round {round_idx}/{max_rounds} "
            f"history_fields={len(history_fields)} selected_fields={len(selected_fields)} generated={generated}"
        )
        if generated == 0:
            continue

        sim_pending_path = pending_path
        if enable_local_corr_gate:
            sim_pending_path, total_count, kept_count, _ = apply_local_corr_gate(
                pending_path,
                cutoff=local_corr_cutoff,
                submitted_csv=local_corr_submitted_csv,
                results_dir=local_corr_results_dir,
                max_result_files=local_corr_max_result_files,
                min_result_fitness=local_corr_result_min_fitness,
                min_result_sharpe=local_corr_result_min_sharpe,
            )
            if total_count > 0 and kept_count == 0:
                print(f"[autopilot] round {round_idx} skipped after local gate: no candidates kept.")
                continue

        result_csv, _, _ = run_simulation(
            username=username,
            password=password,
            pending_csv=sim_pending_path,
            max_concurrent=max_concurrent,
            batch_size=batch_size,
            poll_interval=poll_interval,
            submit_retries=submit_retries,
            pending_state_file=None,
            reset_pending_state=False,
            log_file=log_file,
            result_csv_dir=result_csv_dir,
            result_jsonl_dir=result_jsonl_dir,
            failed_csv_dir=failed_csv_dir,
            enable_auto_name=enable_auto_name,
            auto_name_state_file=auto_name_state_file,
            enable_submission_check=enable_submission_check,
        )
        shortlist_dir = dated_dir(DEFAULT_SHORTLIST_CSV.parent.resolve(), source_text=run_ts)
        shortlist_dir.mkdir(parents=True, exist_ok=True)
        shortlist_csv = shortlist_dir / f"autopilot_shortlisted_{run_ts}_round_{round_idx:02d}.csv"
        shortlisted = select_candidates(
            input_csv=result_csv,
            output_csv=shortlist_csv,
            min_fitness=qualified_fitness,
            min_sharpe=qualified_sharpe,
            max_turnover=max_turnover,
            min_margin=min_margin,
            require_self_corr_pass=True,
        )

        print(
            f"[autopilot] round {round_idx} completed: "
            f"result={result_csv.name} shortlisted={shortlisted}"
        )
        last_result_csv = result_csv
        last_shortlist_csv = shortlist_csv

        if shortlisted > 0:
            print(f"[autopilot] qualified alpha found in round {round_idx}.")
            return True, result_csv, shortlist_csv

    print("[autopilot] no qualified alpha found within max rounds.")
    return False, last_result_csv, last_shortlist_csv


def _safe_float(v: object) -> Optional[float]:
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _latest_simulated_csv(base_dir: Path) -> Optional[Path]:
    preferred = DEFAULT_RESULT_CSV_DIR.resolve()
    candidates: List[Path] = []
    if preferred.exists():
        candidates.extend(preferred.rglob("simulated_alphas_*.csv"))
    candidates.extend(base_dir.rglob("simulated_alphas_*.csv"))
    files = sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True)
    return files[0] if files else None


def _parse_result_kv_line(line: str) -> Dict[str, str]:
    row: Dict[str, str] = {}
    for part in line.strip().split(RESULT_KV_DELIM):
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        row[key.strip()] = value.strip()
    return row


def _read_result_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        text = f.read()
    if not text.strip():
        return []

    lines = [line for line in text.splitlines() if line.strip()]
    first = lines[0]
    # New format: key=value pairs joined by RESULT_KV_DELIM.
    if ("=" in first) and (RESULT_KV_DELIM in first) and ("," not in first.split("=", 1)[0]):
        rows: List[Dict[str, str]] = []
        for line in lines:
            parsed = _parse_result_kv_line(line)
            if parsed:
                rows.append(parsed)
        return rows

    # Legacy csv format.
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def select_candidates(
    input_csv: Path,
    output_csv: Path,
    min_fitness: float,
    min_sharpe: float,
    max_turnover: float,
    min_margin: float,
    require_self_corr_pass: bool = True,
) -> int:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    rows = _read_result_rows(input_csv)

    selected: List[Dict[str, object]] = []
    for row in rows:
        fitness = _safe_float(row.get("fitness"))
        sharpe = _safe_float(row.get("sharpe"))
        turnover = _safe_float(row.get("turnover"))
        margin = _safe_float(row.get("margin"))

        if fitness is None or sharpe is None or turnover is None:
            continue
        if fitness < min_fitness:
            continue
        if sharpe < min_sharpe:
            continue
        if turnover > max_turnover:
            continue
        if margin is not None and margin < min_margin:
            continue
        if require_self_corr_pass:
            self_corr_result = str(row.get("self_correlation_result", "")).strip().upper()
            if self_corr_result != "PASS":
                continue
        check_fail_count = _safe_float(row.get("check_fail_count"))
        if check_fail_count is not None and int(check_fail_count) > 0:
            continue
        selected.append(row)

    with output_csv.open("w", encoding="utf-8", newline="") as f:
        if selected:
            writer = csv.DictWriter(f, fieldnames=list(selected[0].keys()))
            writer.writeheader()
            writer.writerows(selected)
        else:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "id",
                    "fitness",
                    "sharpe",
                    "returns",
                    "turnover",
                    "margin",
                    "self_correlation_result",
                    "self_correlation_value",
                    "check_fail_count",
                    "grade",
                    "status",
                    "date",
                    "settings",
                    "regular",
                ]
            )
    return len(selected)


def _iter_user_alphas(
    session: Session,
    *,
    status: Optional[str],
    max_scan: int,
    page_limit: int = 100,
) -> Iterable[Dict[str, object]]:
    offset = 0
    scanned = 0
    while scanned < max_scan:
        step = min(page_limit, max_scan - scanned)
        params: Dict[str, object] = {"limit": step, "offset": offset}
        if status:
            params["status"] = status
        resp = request_with_retry(
            session,
            "GET",
            f"{API_BASE}/users/self/alphas",
            params=params,
            max_attempts=8,
            base_sleep=1.2,
            max_sleep=20,
        )
        payload = resp.json()
        results = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(results, list) or not results:
            break
        for item in results:
            if isinstance(item, dict):
                yield item
        fetched = len(results)
        scanned += fetched
        offset += fetched
        if fetched < step:
            break


def _fetch_submission_check_direct(
    session: Session,
    alpha_id: str,
    *,
    polls: int,
    interval: float,
) -> Optional[Dict[str, object]]:
    last_payload: Optional[Dict[str, object]] = None
    for poll_idx in range(max(1, int(polls))):
        resp = request_with_retry(
            session,
            "GET",
            f"{API_BASE}/alphas/{alpha_id}/check",
            max_attempts=8,
            base_sleep=1.2,
            max_sleep=20,
        )
        payload = resp.json()
        if not isinstance(payload, dict):
            return last_payload
        last_payload = payload

        checks = ((payload.get("is") or {}).get("checks") or [])
        self_corr = _extract_check_entry(checks, "SELF_CORRELATION")
        if self_corr and str(self_corr.get("result", "")).upper() != "PENDING":
            return payload
        if poll_idx < polls - 1 and interval > 0:
            time.sleep(interval)
    return last_payload


def run_rename_qualified(
    username: str,
    password: str,
    *,
    status: str,
    max_scan: int,
    include_non_default_name: bool,
    enable_submission_check: bool,
    submission_check_polls: int,
    submission_check_interval: float,
    auto_name_state_file: Path,
) -> int:
    session = sign_in(username, password)
    state = load_json_state(auto_name_state_file)
    renamed = 0

    def preview_name_version(family_key: str, signature: str) -> Tuple[int, int]:
        families = state.get("families")
        family: Dict[str, object] = {}
        if isinstance(families, dict):
            raw_family = families.get(family_key)
            if isinstance(raw_family, dict):
                family = raw_family

        next_major = 1
        try:
            next_major = max(1, int(family.get("next_major", 1)))
        except (TypeError, ValueError):
            next_major = 1

        signatures = family.get("signatures")
        if isinstance(signatures, dict):
            raw_sig = signatures.get(signature)
            if isinstance(raw_sig, dict):
                try:
                    major = max(1, int(raw_sig.get("major", next_major)))
                    minor = max(1, int(raw_sig.get("next_minor", 1)))
                    return major, minor
                except (TypeError, ValueError):
                    pass
        return next_major, 1

    def commit_name_version(family_key: str, signature: str, major: int, minor: int) -> None:
        families = state.get("families")
        if not isinstance(families, dict):
            families = {}

        family = families.get(family_key)
        if not isinstance(family, dict):
            family = {"next_major": 1, "signatures": {}}

        signatures = family.get("signatures")
        if not isinstance(signatures, dict):
            signatures = {}
        signatures[signature] = {
            "major": max(1, int(major)),
            "next_minor": max(1, int(minor)) + 1,
        }
        family["signatures"] = signatures

        try:
            current_next_major = max(1, int(family.get("next_major", 1)))
        except (TypeError, ValueError):
            current_next_major = 1
        family["next_major"] = max(current_next_major, int(major) + 1)
        families[family_key] = family
        state["families"] = families
        save_json_state(auto_name_state_file, state)

    for alpha in _iter_user_alphas(session, status=status, max_scan=max_scan):
        alpha_id = alpha.get("id")
        if not isinstance(alpha_id, str) or not alpha_id:
            continue
        if not include_non_default_name and not _is_default_alpha_name(alpha.get("name")):
            continue

        prefix = _grade_prefix_from_grade(alpha.get("grade"))
        if not prefix:
            continue

        if enable_submission_check:
            check_payload: Optional[Dict[str, object]] = None
            try:
                check_payload = _fetch_submission_check_direct(
                    session,
                    alpha_id,
                    polls=submission_check_polls,
                    interval=submission_check_interval,
                )
            except requests.RequestException:
                session = sign_in(username, password)
                try:
                    check_payload = _fetch_submission_check_direct(
                        session,
                        alpha_id,
                        polls=1,
                        interval=0.0,
                    )
                except requests.RequestException:
                    continue
            AlphaSimulator._merge_check_payload(alpha, check_payload)
            checks = _checks_from_payload(alpha)
            self_corr_entry = _extract_check_entry(checks, "SELF_CORRELATION")
            if not self_corr_entry or str(self_corr_entry.get("result", "")).upper() != "PASS":
                continue
            if _count_failed_checks(checks) > 0:
                continue

        code = AlphaSimulator._regular_code_from_result(alpha)
        signature = _alpha_series_signature(code) or alpha_id
        family_key = f"{prefix}{current_local_name_date_code()}"
        major, minor = preview_name_version(family_key, signature)
        new_name = f"{family_key}-{major}.{minor}"

        renamed_ok = False
        for attempt in range(1, 3):
            try:
                request_with_retry(
                    session,
                    "PATCH",
                    f"{API_BASE}/alphas/{alpha_id}",
                    json={"name": new_name},
                    max_attempts=6,
                    base_sleep=1.2,
                    max_sleep=20,
                )
                renamed_ok = True
                break
            except requests.HTTPError as err:
                status_code = err.response.status_code if err.response is not None else None
                if status_code in (401, 403) and attempt == 1:
                    session = sign_in(username, password)
                    continue
                break
            except requests.RequestException:
                if attempt == 1:
                    session = sign_in(username, password)
                    continue
                break
        if not renamed_ok:
            continue

        commit_name_version(family_key, signature, major=major, minor=minor)
        renamed += 1
        print(f"[rename] id={alpha_id} -> {new_name}")

    return renamed


def run_scan_usable(
    username: str,
    password: str,
    *,
    status: str,
    min_grade: str,
    max_scan: int,
    max_check: int,
    min_fitness: float,
    min_sharpe: float,
    max_turnover: float,
    require_self_corr_pass: bool,
    require_no_fail_checks: bool,
    submission_check_polls: int,
    submission_check_interval: float,
    output_csv: Path,
) -> int:
    session = sign_in(username, password)
    rows: List[Dict[str, object]] = []
    checked = 0

    for alpha in _iter_user_alphas(session, status=status, max_scan=max_scan):
        grade = str(alpha.get("grade") or "").upper()
        if not _grade_at_least(grade, min_grade):
            continue

        ins = alpha.get("is")
        if not isinstance(ins, dict):
            continue
        sharpe = _safe_float(ins.get("sharpe"))
        fitness = _safe_float(ins.get("fitness"))
        turnover = _safe_float(ins.get("turnover"))
        margin = _safe_float(ins.get("margin"))
        if sharpe is None or fitness is None or turnover is None:
            continue
        if sharpe < min_sharpe or fitness < min_fitness or turnover > max_turnover:
            continue

        alpha_id = alpha.get("id")
        if not isinstance(alpha_id, str) or not alpha_id:
            continue
        checked += 1
        if max_check > 0 and checked > max_check:
            break

        checks: List[Dict[str, object]] = []
        try:
            check_payload = _fetch_submission_check_direct(
                session,
                alpha_id,
                polls=submission_check_polls,
                interval=submission_check_interval,
            )
        except requests.RequestException:
            session = sign_in(username, password)
            try:
                check_payload = _fetch_submission_check_direct(
                    session,
                    alpha_id,
                    polls=1,
                    interval=0.0,
                )
            except requests.RequestException:
                continue
        if isinstance(check_payload, dict):
            checks_raw = ((check_payload.get("is") or {}).get("checks") or [])
            if isinstance(checks_raw, list):
                checks = [c for c in checks_raw if isinstance(c, dict)]

        self_corr_entry = _extract_check_entry(checks, "SELF_CORRELATION")
        self_corr_result = str((self_corr_entry or {}).get("result", "")).upper()
        self_corr_value = (self_corr_entry or {}).get("value")
        fail_checks = [str(c.get("name", "")).upper() for c in checks if str(c.get("result", "")).upper() == "FAIL"]

        if require_self_corr_pass and self_corr_result != "PASS":
            continue
        if require_no_fail_checks and fail_checks:
            continue

        regular = alpha.get("regular")
        if isinstance(regular, dict):
            expression = regular.get("code")
        else:
            expression = regular

        row = {
            "id": alpha_id,
            "name": alpha.get("name"),
            "grade": grade,
            "status": alpha.get("status"),
            "sharpe": sharpe,
            "fitness": fitness,
            "turnover": turnover,
            "margin": margin,
            "self_correlation_result": self_corr_result,
            "self_correlation_value": self_corr_value,
            "failed_checks": ",".join(fail_checks),
            "regular": expression,
            "settings": json.dumps(alpha.get("settings"), ensure_ascii=True, separators=(",", ":")),
        }
        rows.append(row)

        if checked % 20 == 0:
            print(f"[scan-usable] checked={checked} usable={len(rows)}")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id",
        "name",
        "grade",
        "status",
        "sharpe",
        "fitness",
        "turnover",
        "margin",
        "self_correlation_result",
        "self_correlation_value",
        "failed_checks",
        "regular",
        "settings",
    ]
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    return len(rows)


def _today_local_date_str() -> str:
    local_tz = timezone(LOCAL_TIMEZONE_NAME)
    return datetime.now(local_tz).strftime("%Y-%m-%d")


def run_sync_submitted_cache(
    username: str,
    password: str,
    *,
    output_csv: Path,
    state_file: Path,
    max_scan: int,
    force: bool,
) -> Tuple[int, bool]:
    today = _today_local_date_str()
    state = load_json_state(state_file)
    last_sync_date = str(state.get("last_sync_date", ""))
    if (not force) and output_csv.exists() and last_sync_date == today:
        return 0, True

    session = sign_in(username, password)
    rows: List[Dict[str, object]] = []

    for alpha in _iter_user_alphas(session, status=None, max_scan=max_scan):
        status = str(alpha.get("status") or "").upper()
        if status in {"", "UNSUBMITTED", "DRAFT"}:
            continue

        regular = alpha.get("regular")
        if isinstance(regular, dict):
            expression = regular.get("code")
        else:
            expression = regular

        ins = alpha.get("is") if isinstance(alpha.get("is"), dict) else {}
        row = {
            "snapshot_date": today,
            "id": alpha.get("id"),
            "name": alpha.get("name"),
            "status": alpha.get("status"),
            "grade": alpha.get("grade"),
            "sharpe": _safe_float(ins.get("sharpe")),
            "fitness": _safe_float(ins.get("fitness")),
            "turnover": _safe_float(ins.get("turnover")),
            "margin": _safe_float(ins.get("margin")),
            "date_created": alpha.get("dateCreated"),
            "date_submitted": alpha.get("dateSubmitted"),
            "regular": expression,
            "settings": json.dumps(alpha.get("settings"), ensure_ascii=True, separators=(",", ":")),
        }
        rows.append(row)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "snapshot_date",
        "id",
        "name",
        "status",
        "grade",
        "sharpe",
        "fitness",
        "turnover",
        "margin",
        "date_created",
        "date_submitted",
        "regular",
        "settings",
    ]
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    save_json_state(
        state_file,
        {
            "last_sync_date": today,
            "updated_at": eastern_now_str("%Y-%m-%d %H:%M:%S"),
            "row_count": len(rows),
        },
    )
    return len(rows), False


def _extract_before_after_summary(payload: Dict[str, object]) -> Dict[str, object]:
    summary: Dict[str, object] = {}

    def _pick(*keys: str) -> Optional[object]:
        cur: object = payload
        for key in keys:
            if not isinstance(cur, dict):
                return None
            cur = cur.get(key)
        return cur

    candidates = {
        "before_score": [
            ("beforeSubmissionScore",),
            ("beforeSubmission", "score"),
            ("before", "score"),
            ("score", "before"),
        ],
        "after_score": [
            ("afterSubmissionScore",),
            ("afterSubmission", "score"),
            ("after", "score"),
            ("score", "after"),
        ],
        "score_change": [
            ("change", "score"),
            ("scoreChange",),
            ("change",),
        ],
        "before_sharpe": [
            ("stats", "before", "sharpe"),
            ("beforeSubmission", "aggregate", "sharpe"),
            ("before", "aggregate", "sharpe"),
        ],
        "after_sharpe": [
            ("stats", "after", "sharpe"),
            ("afterSubmission", "aggregate", "sharpe"),
            ("after", "aggregate", "sharpe"),
        ],
        "before_fitness": [
            ("stats", "before", "fitness"),
            ("beforeSubmission", "aggregate", "fitness"),
            ("before", "aggregate", "fitness"),
        ],
        "after_fitness": [
            ("stats", "after", "fitness"),
            ("afterSubmission", "aggregate", "fitness"),
            ("after", "aggregate", "fitness"),
        ],
        "before_turnover": [
            ("stats", "before", "turnover"),
            ("beforeSubmission", "aggregate", "turnover"),
            ("before", "aggregate", "turnover"),
        ],
        "after_turnover": [
            ("stats", "after", "turnover"),
            ("afterSubmission", "aggregate", "turnover"),
            ("after", "aggregate", "turnover"),
        ],
        "before_returns": [
            ("stats", "before", "returns"),
            ("beforeSubmission", "aggregate", "returns"),
            ("before", "aggregate", "returns"),
        ],
        "after_returns": [
            ("stats", "after", "returns"),
            ("afterSubmission", "aggregate", "returns"),
            ("after", "aggregate", "returns"),
        ],
        "before_drawdown": [
            ("stats", "before", "drawdown"),
            ("beforeSubmission", "aggregate", "drawdown"),
            ("before", "aggregate", "drawdown"),
        ],
        "after_drawdown": [
            ("stats", "after", "drawdown"),
            ("afterSubmission", "aggregate", "drawdown"),
            ("after", "aggregate", "drawdown"),
        ],
        "before_margin": [
            ("stats", "before", "margin"),
            ("beforeSubmission", "aggregate", "margin"),
            ("before", "aggregate", "margin"),
        ],
        "after_margin": [
            ("stats", "after", "margin"),
            ("afterSubmission", "aggregate", "margin"),
            ("after", "aggregate", "margin"),
        ],
    }

    for out_key, paths in candidates.items():
        value = None
        for path in paths:
            value = _pick(*path)
            if value is not None:
                break
        summary[out_key] = value

    if summary.get("score_change") is None:
        before_score = summary.get("before_score")
        after_score = summary.get("after_score")
        if isinstance(before_score, (int, float)) and isinstance(after_score, (int, float)):
            summary["score_change"] = after_score - before_score

    return summary


def fetch_before_after_performance(
    username: str,
    password: str,
    *,
    competition_id: str,
    alpha_ids: Sequence[str],
    output_csv: Optional[Path] = None,
) -> List[Dict[str, object]]:
    session = sign_in(username, password)
    rows: List[Dict[str, object]] = []

    for alpha_id in alpha_ids:
        alpha_id = str(alpha_id).strip()
        if not alpha_id:
            continue
        url = f"{API_BASE}/competitions/{competition_id}/alphas/{alpha_id}/before-and-after-performance"
        resp = request_with_retry(
            session,
            "GET",
            url,
            headers={"Accept": "application/json;version=2.0"},
            max_attempts=10,
            base_sleep=1.0,
            max_sleep=20.0,
        )
        payload: object = {}
        parse_error = ""
        try:
            payload = resp.json()
        except requests.exceptions.JSONDecodeError:
            parse_error = "JSONDecodeError"
            payload = {}
        summary = _extract_before_after_summary(payload if isinstance(payload, dict) else {})
        row = {
            "alpha_id": alpha_id,
            "competition_id": competition_id,
            **summary,
            "http_status": resp.status_code,
            "parse_error": parse_error,
            "raw_json": json.dumps(payload, ensure_ascii=True, separators=(",", ":")),
        }
        rows.append(row)

    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "alpha_id",
            "competition_id",
            "before_score",
            "after_score",
            "score_change",
            "before_sharpe",
            "after_sharpe",
            "before_fitness",
            "after_fitness",
            "before_turnover",
            "after_turnover",
            "before_returns",
            "after_returns",
            "before_drawdown",
            "after_drawdown",
            "before_margin",
            "after_margin",
            "http_status",
            "parse_error",
            "raw_json",
        ]
        with output_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)

    return rows


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.command == "generate":
        credentials_path = resolve_credentials_path(args.credentials)
        username, password = load_credentials(credentials_path)
        out = timestamped_csv_path(Path(args.output).resolve())
        out = dated_file_path(out, source_text=out.name)
        count = generate_pending_csv(
            username=username,
            password=password,
            dataset_id=args.dataset_id,
            field_type=args.field_type,
            search=args.search,
            output=out,
            max_fields=args.max_fields,
            seed=args.seed,
            generation_mode=args.generation_mode,
            max_alphas=args.max_alphas,
            pairwise_max=args.pairwise_max,
            gp_pop_size=args.gp_pop_size,
            gp_generations=args.gp_generations,
            gp_elite_size=args.gp_elite_size,
            gp_tournament_size=args.gp_tournament_size,
            gp_mutation_rate=args.gp_mutation_rate,
            gp_crossover_rate=args.gp_crossover_rate,
            gp_random_rate=args.gp_random_rate,
            gp_max_branches=args.gp_max_branches,
            gp_history_limit=args.gp_history_limit,
            gp_no_group_rank=args.gp_no_group_rank,
        )
        print(f"Generated {count} alphas -> {out}")
        return

    if args.command == "simulate":
        credentials_path = resolve_credentials_path(args.credentials)
        username, password = load_credentials(credentials_path)
        pending = Path(args.pending).resolve()
        if not args.disable_local_corr_gate:
            pending, total_count, kept_count, _ = apply_local_corr_gate(
                pending,
                cutoff=args.local_corr_cutoff,
                submitted_csv=Path(args.local_corr_submitted).resolve(),
                results_dir=Path(args.local_corr_results_dir).resolve(),
                max_result_files=args.local_corr_max_result_files,
                min_result_fitness=args.local_corr_result_min_fitness,
                min_result_sharpe=args.local_corr_result_min_sharpe,
            )
            if total_count > 0 and kept_count == 0:
                print("Simulation skipped: local correlation gate removed all pending alphas.")
                return
        result_csv_dir = Path(args.result_csv_dir).resolve()
        result_jsonl_dir = Path(args.result_jsonl_dir).resolve()
        failed_csv_dir = Path(args.failed_csv_dir).resolve()
        state_file = Path(args.pending_state_file).resolve() if args.pending_state_file else None
        run_simulation(
            username=username,
            password=password,
            pending_csv=pending,
            max_concurrent=args.max_concurrent,
            batch_size=args.batch_size,
            poll_interval=args.poll_interval,
            submit_retries=args.submit_retries,
            pending_state_file=state_file,
            reset_pending_state=args.reset_pending_state,
            log_file=Path(args.log_file).resolve(),
            result_csv_dir=result_csv_dir,
            result_jsonl_dir=result_jsonl_dir,
            failed_csv_dir=failed_csv_dir,
            enable_auto_name=not args.disable_auto_name,
            auto_name_state_file=Path(args.auto_name_state_file).resolve() if args.auto_name_state_file else None,
            enable_submission_check=not args.disable_submission_check,
        )
        print("Simulation flow completed.")
        return

    if args.command == "mine":
        credentials_path = resolve_credentials_path(args.credentials)
        username, password = load_credentials(credentials_path)
        pending = timestamped_csv_path(Path(args.pending).resolve())
        pending = dated_file_path(pending, source_text=pending.name)
        result_csv_dir = Path(args.result_csv_dir).resolve()
        result_jsonl_dir = Path(args.result_jsonl_dir).resolve()
        failed_csv_dir = Path(args.failed_csv_dir).resolve()
        state_file = Path(args.pending_state_file).resolve() if args.pending_state_file else None
        count = generate_pending_csv(
            username=username,
            password=password,
            dataset_id=args.dataset_id,
            field_type=args.field_type,
            search=args.search,
            output=pending,
            max_fields=args.max_fields,
            seed=args.seed,
            generation_mode=args.generation_mode,
            max_alphas=args.max_alphas,
            pairwise_max=args.pairwise_max,
            gp_pop_size=args.gp_pop_size,
            gp_generations=args.gp_generations,
            gp_elite_size=args.gp_elite_size,
            gp_tournament_size=args.gp_tournament_size,
            gp_mutation_rate=args.gp_mutation_rate,
            gp_crossover_rate=args.gp_crossover_rate,
            gp_random_rate=args.gp_random_rate,
            gp_max_branches=args.gp_max_branches,
            gp_history_limit=args.gp_history_limit,
            gp_no_group_rank=args.gp_no_group_rank,
        )
        print(f"Generated {count} alphas -> {pending}")
        sim_pending = pending
        if not args.disable_local_corr_gate:
            sim_pending, total_count, kept_count, _ = apply_local_corr_gate(
                pending,
                cutoff=args.local_corr_cutoff,
                submitted_csv=Path(args.local_corr_submitted).resolve(),
                results_dir=Path(args.local_corr_results_dir).resolve(),
                max_result_files=args.local_corr_max_result_files,
                min_result_fitness=args.local_corr_result_min_fitness,
                min_result_sharpe=args.local_corr_result_min_sharpe,
            )
            if total_count > 0 and kept_count == 0:
                print("Mine flow stopped: local correlation gate removed all generated alphas.")
                return
        run_simulation(
            username=username,
            password=password,
            pending_csv=sim_pending,
            max_concurrent=args.max_concurrent,
            batch_size=args.batch_size,
            poll_interval=args.poll_interval,
            submit_retries=args.submit_retries,
            pending_state_file=state_file,
            reset_pending_state=args.reset_pending_state,
            log_file=Path(args.log_file).resolve(),
            result_csv_dir=result_csv_dir,
            result_jsonl_dir=result_jsonl_dir,
            failed_csv_dir=failed_csv_dir,
            enable_auto_name=not args.disable_auto_name,
            auto_name_state_file=Path(args.auto_name_state_file).resolve() if args.auto_name_state_file else None,
            enable_submission_check=not args.disable_submission_check,
        )
        print("Mine flow completed.")
        return

    if args.command == "autopilot":
        credentials_path = resolve_credentials_path(args.credentials)
        username, password = load_credentials(credentials_path)
        found, result_csv, shortlist_csv = run_autopilot(
            username=username,
            password=password,
            dataset_id=args.dataset_id,
            field_type=args.field_type,
            search=args.search,
            max_rounds=args.max_rounds,
            round_max_fields=args.round_max_fields,
            round_max_alphas=args.round_max_alphas,
            round_pairwise_max=args.round_pairwise_max,
            qualified_sharpe=args.qualified_sharpe,
            qualified_fitness=args.qualified_fitness,
            max_turnover=args.max_turnover,
            min_margin=args.min_margin,
            seed=args.seed,
            max_concurrent=args.max_concurrent,
            batch_size=args.batch_size,
            poll_interval=args.poll_interval,
            submit_retries=args.submit_retries,
            log_file=Path(args.log_file).resolve(),
            result_csv_dir=Path(args.result_csv_dir).resolve(),
            result_jsonl_dir=Path(args.result_jsonl_dir).resolve(),
            failed_csv_dir=Path(args.failed_csv_dir).resolve(),
            enable_auto_name=not args.disable_auto_name,
            auto_name_state_file=Path(args.auto_name_state_file).resolve() if args.auto_name_state_file else None,
            enable_submission_check=not args.disable_submission_check,
        )
        if found:
            print(
                f"Autopilot success. Qualified candidates saved in {shortlist_csv} "
                f"(results {result_csv})."
            )
        else:
            print(
                f"Autopilot finished without qualified alpha. "
                f"Last result={result_csv}, last shortlist={shortlist_csv}"
            )
        return

    if args.command == "select":
        if args.input:
            input_csv = Path(args.input).resolve()
        else:
            latest = _latest_simulated_csv(Path.cwd())
            if latest is None:
                raise FileNotFoundError("No simulated_alphas_*.csv found in current directory.")
            input_csv = latest
        output_csv = Path(args.output).resolve()
        output_csv = dated_file_path(output_csv, source_text=input_csv.name)
        count = select_candidates(
            input_csv=input_csv,
            output_csv=output_csv,
            min_fitness=args.min_fitness,
            min_sharpe=args.min_sharpe,
            max_turnover=args.max_turnover,
            min_margin=args.min_margin,
            require_self_corr_pass=not args.allow_self_corr_fail,
        )
        print(f"Selected {count} candidates -> {output_csv} (from {input_csv})")
        return

    if args.command == "rename-qualified":
        credentials_path = resolve_credentials_path(args.credentials)
        username, password = load_credentials(credentials_path)
        renamed = run_rename_qualified(
            username=username,
            password=password,
            status=args.status,
            max_scan=args.max_scan,
            include_non_default_name=args.include_non_default_name,
            enable_submission_check=not args.disable_submission_check,
            submission_check_polls=args.submission_check_polls,
            submission_check_interval=args.submission_check_interval,
            auto_name_state_file=Path(args.auto_name_state_file).resolve(),
        )
        print(f"Renamed {renamed} qualified alphas.")
        return

    if args.command == "scan-usable":
        credentials_path = resolve_credentials_path(args.credentials)
        username, password = load_credentials(credentials_path)
        output_csv = timestamped_csv_path(Path(args.output).resolve())
        output_csv = dated_file_path(output_csv, source_text=output_csv.name)
        count = run_scan_usable(
            username=username,
            password=password,
            status=args.status,
            min_grade=args.min_grade,
            max_scan=args.max_scan,
            max_check=args.max_check,
            min_fitness=args.min_fitness,
            min_sharpe=args.min_sharpe,
            max_turnover=args.max_turnover,
            require_self_corr_pass=not args.allow_self_corr_fail,
            require_no_fail_checks=not args.allow_failed_checks,
            submission_check_polls=args.submission_check_polls,
            submission_check_interval=args.submission_check_interval,
            output_csv=output_csv,
        )
        print(f"Exported {count} usable candidates -> {output_csv}")
        return

    if args.command == "before-after":
        credentials_path = resolve_credentials_path(args.credentials)
        username, password = load_credentials(credentials_path)
        alpha_ids = [str(x).strip() for x in (args.alpha_id or []) if str(x).strip()]
        if args.input_csv:
            input_csv = Path(args.input_csv).resolve()
            if input_csv.exists():
                for line in input_csv.read_text(encoding="utf-8", errors="ignore").splitlines():
                    m = re.search(r"id=([^|]+)", line)
                    if m:
                        alpha_ids.append(m.group(1).strip())
        alpha_ids = _dedupe_preserve_order(alpha_ids)
        if not alpha_ids:
            raise ValueError("No alpha ids provided. Use --alpha-id or --input-csv.")
        output_csv = timestamped_csv_path(Path(args.output).resolve())
        output_csv = dated_file_path(output_csv, source_text=output_csv.name)
        rows = fetch_before_after_performance(
            username=username,
            password=password,
            competition_id=args.competition_id,
            alpha_ids=alpha_ids,
            output_csv=output_csv,
        )
        print(f"Fetched before/after performance for {len(rows)} alphas -> {output_csv}")
        for row in rows:
            print(
                f"[before-after] id={row['alpha_id']} before_score={row.get('before_score')} "
                f"after_score={row.get('after_score')} score_change={row.get('score_change')}"
            )
        return

    if args.command == "sync-submitted":
        credentials_path = resolve_credentials_path(args.credentials)
        username, password = load_credentials(credentials_path)
        output_csv = Path(args.output).resolve()
        state_file = Path(args.state_file).resolve()
        count, skipped = run_sync_submitted_cache(
            username=username,
            password=password,
            output_csv=output_csv,
            state_file=state_file,
            max_scan=args.max_scan,
            force=args.force,
        )
        if skipped:
            print(f"Submitted cache already updated today ({output_csv}). Use --force to refresh.")
        else:
            print(f"Synced {count} submitted-history rows -> {output_csv}")
        return

    raise RuntimeError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()

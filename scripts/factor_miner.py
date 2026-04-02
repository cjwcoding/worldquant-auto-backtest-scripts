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


API_BASE = "https://api.worldquantbrain.com"
RETRYABLE_STATUS = {429, 500, 502, 503, 504}
DEFAULT_PENDING_CSV = Path("data/csv/pending/alpha_list_pending_simulated.csv")
DEFAULT_RESULT_CSV_DIR = Path("data/csv/results")
DEFAULT_RESULT_JSONL_DIR = Path("data/jsonl/results")
DEFAULT_FAILED_CSV_DIR = Path("data/csv/failed")
DEFAULT_SHORTLIST_CSV = Path("data/csv/shortlist/shortlisted_alphas.csv")
DEFAULT_LOG_FILE = Path("data/logs/simulation.log")
DEFAULT_AUTO_NAME_STATE_FILE = Path("data/meta/auto_alpha_name_state.json")

TIMESTAMP_NAME_RE = re.compile(r".*_\d{4}-\d{2}-\d{2}_\d{6}$")
DATE_IN_NAME_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")
DATE_BUCKET_RE = re.compile(r"^(?:\d{1,2}_\d{1,2}|\d{2}_\d{1,2}_\d{1,2})$")
RESULT_KV_DELIM = " | "
RESULT_FIELDS = [
    "status",
    "regular",
    "fitness",
    "sharpe",
    "returns",
    "turnover",
    "margin",
    "date",
    "settings",
]
QUALIFIED_GRADE_PREFIX = {
    "AVERAGE": "A",
    "GOOD": "G",
    "EXCELLENT": "EX",
    "SPECTACULAR": "S",
}
AUTO_NAME_VERSION_RE = re.compile(r"^(A|G|EX|S)\d{3,4}-\d+\.\d+$")


@dataclass
class SearchScope:
    instrument_type: str = "EQUITY"
    region: str = "USA"
    delay: int = 1
    universe: str = "TOP3000"


DEFAULT_SETTINGS: Dict[str, object] = {
    "instrumentType": "EQUITY",
    "region": "USA",
    "universe": "TOP3000",
    "delay": 1,
    "decay": 0,
    "neutralization": "SUBINDUSTRY",
    "truncation": 0.01,
    "pasteurization": "ON",
    "unitHandling": "VERIFY",
    "nanHandling": "OFF",
    "language": "FASTEXPR",
    "visualization": False,
}


def eastern_now_str(fmt: str = "%Y-%m-%d_%H%M%S") -> str:
    eastern = timezone("US/Eastern")
    return datetime.now(eastern).strftime(fmt)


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
    eastern = timezone("US/Eastern")
    now = datetime.now(eastern)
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
    if result_dir.exists():
        candidates.extend(result_dir.rglob("simulated_alphas_*.csv"))
    if pending_dir.exists():
        candidates.extend(pending_dir.rglob("*.csv"))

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
    p2["neutralization"] = "INDUSTRY"
    p2["nanHandling"] = "ON"
    profiles.append(p2)

    p3 = dict(DEFAULT_SETTINGS)
    p3["neutralization"] = "SECTOR"
    p3["truncation"] = 0.02
    profiles.append(p3)

    p4 = dict(DEFAULT_SETTINGS)
    p4["decay"] = 4
    p4["truncation"] = 0.03
    profiles.append(p4)

    p5 = dict(DEFAULT_SETTINGS)
    p5["decay"] = 2
    p5["neutralization"] = "SUBINDUSTRY"
    p5["nanHandling"] = "ON"
    profiles.append(p5)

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

        self.session = sign_in(username, password)
        self.sim_queue: List[Dict[str, object]] = []
        self.active: Dict[str, Dict[str, object]] = {}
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

    @staticmethod
    def _grade_prefix(grade: object) -> Optional[str]:
        if not isinstance(grade, str):
            return None
        return QUALIFIED_GRADE_PREFIX.get(grade.strip().upper())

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

        summary = {
            "status": result.get("status"),
            "regular": regular_code,
            "fitness": insample.get("fitness"),
            "sharpe": insample.get("sharpe"),
            "returns": insample.get("returns"),
            "turnover": insample.get("turnover"),
            "margin": insample.get("margin"),
            "date": eastern_now_str("%Y-%m-%d"),
            "settings": result.get("settings"),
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
            self._auto_name_if_qualified(result)
            summary = self._to_summary(result)
            append_result_line(self.result_csv, summary)
            append_jsonl(self.result_jsonl, result)
            done_locations.append(location)
            self.completed_count += 1
            logging.info("Simulation complete: status=%s", summary.get("status"))
            print(
                f"[simulate] completed={self.completed_count} active={len(self.active)-1} "
                f"sharpe={summary.get('sharpe')} fitness={summary.get('fitness')}"
            )

        for loc in done_locations:
            self.active.pop(loc, None)

    def run(self) -> None:
        while True:
            self._fill_active()
            self._poll_active()
            if self.pending_exhausted and not self.sim_queue and not self.active:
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
    gen.add_argument("--generation-mode", choices=["diverse", "cartesian"], default="diverse")
    gen.add_argument("--max-alphas", type=int, default=300)
    gen.add_argument("--pairwise-max", type=int, default=120)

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

    mine = sub.add_parser("mine", help="Generate then simulate")
    mine.add_argument("--credentials", default="brain_credentials.txt")
    mine.add_argument("--dataset-id", default="fundamental6")
    mine.add_argument("--field-type", default="MATRIX")
    mine.add_argument("--search", default="")
    mine.add_argument("--pending", default=str(DEFAULT_PENDING_CSV))
    mine.add_argument("--max-fields", type=int, default=120)
    mine.add_argument("--seed", type=int, default=42)
    mine.add_argument("--generation-mode", choices=["diverse", "cartesian"], default="diverse")
    mine.add_argument("--max-alphas", type=int, default=300)
    mine.add_argument("--pairwise-max", type=int, default=120)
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

    sel = sub.add_parser("select", help="Filter simulated result csv to shortlist candidates")
    sel.add_argument("--input", default="")
    sel.add_argument("--output", default=str(DEFAULT_SHORTLIST_CSV))
    sel.add_argument("--min-fitness", type=float, default=1.0)
    sel.add_argument("--min-sharpe", type=float, default=1.0)
    sel.add_argument("--max-turnover", type=float, default=0.7)
    sel.add_argument("--min-margin", type=float, default=0.0)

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
    else:
        raise ValueError(f"unknown generation mode: {generation_mode}")

    history_exprs = _collect_expression_history(limit=8000)
    expressions = filter_novel_expressions(
        expressions=expressions,
        history_expressions=history_exprs,
        similarity_cutoff=0.82,
    )
    expressions = finalize_expressions(expressions, seed=seed, max_alphas=max_alphas)
    alphas = to_alpha_payloads(expressions, settings=DEFAULT_SETTINGS)
    count = write_alphas_csv(output, alphas)
    return count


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

        result_csv, _, _ = run_simulation(
            username=username,
            password=password,
            pending_csv=pending_path,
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
        selected.append(row)

    with output_csv.open("w", encoding="utf-8", newline="") as f:
        if selected:
            writer = csv.DictWriter(f, fieldnames=list(selected[0].keys()))
            writer.writeheader()
            writer.writerows(selected)
        else:
            writer = csv.writer(f)
            writer.writerow(["id", "name", "status", "regular", "fitness", "sharpe", "returns", "turnover", "margin", "date"])
    return len(selected)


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
        )
        print(f"Generated {count} alphas -> {out}")
        return

    if args.command == "simulate":
        credentials_path = resolve_credentials_path(args.credentials)
        username, password = load_credentials(credentials_path)
        pending = Path(args.pending).resolve()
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
        )
        print(f"Generated {count} alphas -> {pending}")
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
        )
        print(f"Selected {count} candidates -> {output_csv} (from {input_csv})")
        return

    raise RuntimeError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()

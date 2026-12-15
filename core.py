"""Core, LLM-free logic for the Server Log Incident Summarizer.

Everything numeric (counts, totals, averages, spike detection, filters) is computed
here with pandas. The LLM never sees the full log and never computes numbers.

Pipeline:
    load_logs -> validate -> mask ERROR messages -> error counts per service per
    15 min -> spike detection -> incidents -> group similar messages -> sample
    (max 20 lines) -> facts + sample for the AI.
"""
from __future__ import annotations

import io
import json
import re
from collections import Counter
from dataclasses import dataclass, field

import pandas as pd

REQUIRED_COLUMNS = ["timestamp", "service", "level", "status_code", "response_ms", "message"]
VALID_LEVELS = {"INFO", "WARN", "ERROR"}
WINDOW = "15min"
MAX_AI_LINES = 20          # hard cap on sampled lines sent to the AI (assignment rule)
MAX_MESSAGE_CHARS = 300    # truncate any one sampled message
DEFAULT_MIN_ERRORS = 5
DEFAULT_MULTIPLIER = 3.0


class LogValidationError(ValueError):
    """Raised with a user-readable message when the uploaded file is unusable."""


# --------------------------------------------------------------------------- #
# 1. Loading and validation
# --------------------------------------------------------------------------- #
@dataclass
class LoadResult:
    df: pd.DataFrame
    warnings: list[str] = field(default_factory=list)


def load_logs(source) -> LoadResult:
    """Read a CSV (path, file-like object or bytes) and validate it."""
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    try:
        raw = pd.read_csv(source)
    except pd.errors.EmptyDataError:
        raise LogValidationError(
            "The file is empty. Upload a CSV with a header row and at least one log row."
        ) from None
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise LogValidationError(
            f"This file could not be read as a CSV ({exc.__class__.__name__}). "
            "Please upload a comma-separated file with the expected columns."
        ) from None
    return validate_logs(raw)


def validate_logs(raw: pd.DataFrame) -> LoadResult:
    df = raw.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise LogValidationError(
            f"Missing required column(s): {', '.join(missing)}. "
            f"Columns found: {', '.join(df.columns) or '(none)'}. "
            f"Expected: {', '.join(REQUIRED_COLUMNS)}."
        )
    if df.empty:
        raise LogValidationError("The file has the right columns but contains no log rows.")

    df = df[REQUIRED_COLUMNS].copy()
    warnings: list[str] = []

    # timestamp: parse, treat everything as one clock, drop unparseable rows
    ts = pd.to_datetime(df["timestamp"], errors="coerce", utc=True, format="mixed")
    bad_ts = int(ts.isna().sum())
    if bad_ts == len(df):
        raise LogValidationError(
            "None of the values in the 'timestamp' column could be read as a date/time."
        )
    df["timestamp"] = ts.dt.tz_localize(None)
    if bad_ts:
        warnings.append(f"Dropped {bad_ts} row(s) with an unreadable timestamp.")
        df = df[df["timestamp"].notna()]

    # level
    df["level"] = (
        df["level"].astype("string").str.strip().str.upper().replace({"WARNING": "WARN"})
    )
    unknown = int((~df["level"].isin(VALID_LEVELS)).sum())
    if unknown == len(df):
        raise LogValidationError(
            "The 'level' column has no INFO / WARN / ERROR values, so errors cannot be identified."
        )
    if unknown:
        warnings.append(
            f"{unknown} row(s) have a level other than INFO/WARN/ERROR; they are kept but "
            "not counted as errors."
        )
    df["level"] = df["level"].fillna("UNKNOWN").astype(str)

    df["service"] = df["service"].astype("string").str.strip().fillna("unknown").astype(str)
    df["status_code"] = pd.to_numeric(df["status_code"], errors="coerce").astype("Int64")
    df["response_ms"] = pd.to_numeric(df["response_ms"], errors="coerce")
    df["message"] = df["message"].fillna("").astype(str)

    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    return LoadResult(df=df, warnings=warnings)


# --------------------------------------------------------------------------- #
# 2. Masking (regex) - runs BEFORE any grouping or API call
# --------------------------------------------------------------------------- #
_SECRET_KEYS = (
    r"api[_-]?key|apikey|access[_-]?token|auth[_-]?token|refresh[_-]?token|client[_-]?secret|"
    r"secret|token|password|passwd|pwd"
)

# (category, compiled regex, replacement). Order matters: specific patterns first.
_MASK_RULES: list[tuple[str, re.Pattern, str]] = [
    ("email", re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"), "[MASKED_EMAIL]"),
    (
        "token_or_secret",
        re.compile(r"(?i)\b(Bearer)\s+(?=[A-Za-z0-9\-._~+/]*\d)[A-Za-z0-9\-._~+/]{8,}=*"),
        r"\1 [MASKED_TOKEN]",
    ),
    ("token_or_secret", re.compile(r"\b(Basic)\s+[A-Za-z0-9+/]{12,}={0,2}"), r"\1 [MASKED_TOKEN]"),
    (
        "token_or_secret",
        re.compile(r"\beyJ[A-Za-z0-9_\-]{5,}\.[A-Za-z0-9_\-]{5,}\.[A-Za-z0-9_\-]*"),
        "[MASKED_TOKEN]",
    ),
    (
        "token_or_secret",
        re.compile(
            r"\b(?:(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{8,}|gsk_[A-Za-z0-9]{16,}|"
            r"ghp_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|"
            r"xox[baprs]-[A-Za-z0-9\-]{10,}|AIza[0-9A-Za-z_\-]{30,})"
        ),
        "[MASKED_TOKEN]",
    ),
    (
        "token_or_secret",
        re.compile(
            rf"(?i)\b({_SECRET_KEYS})([\"']?\s*[=:]\s*[\"']?)(?!\[MASKED)([^\s,;&\"']+)"
        ),
        r"\1\2[MASKED_TOKEN]",
    ),
    (
        "token_or_secret",
        re.compile(r"\b(?=[A-Za-z0-9]*\d)(?=[A-Za-z0-9]*[A-Za-z])[A-Za-z0-9]{32,}\b"),
        "[MASKED_TOKEN]",
    ),
    (
        "ip_address",
        re.compile(
            r"\b(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b"
        ),
        "[MASKED_IP]",
    ),
    (
        "ip_address",
        re.compile(
            r"\b(?:[A-Fa-f0-9]{1,4}:){7}[A-Fa-f0-9]{1,4}\b|"
            r"(?<![A-Za-z0-9:])(?:[A-Fa-f0-9]{1,4}:){1,7}:(?:[A-Fa-f0-9]{1,4}\b)?"
        ),
        "[MASKED_IP]",
    ),
]


def mask_text(text: str) -> tuple[str, Counter]:
    """Mask emails, IP addresses and tokens/secrets. Returns (masked_text, counts)."""
    counts: Counter = Counter()
    out = "" if text is None else str(text)
    for category, pattern, repl in _MASK_RULES:
        out, n = pattern.subn(repl, out)
        if n:
            counts[category] += n
    return out, counts


def mask_messages(messages: pd.Series) -> tuple[pd.Series, Counter]:
    total: Counter = Counter()
    masked = []
    for msg in messages:
        m, c = mask_text(msg)
        masked.append(m)
        total.update(c)
    return pd.Series(masked, index=messages.index, dtype="object"), total


# --------------------------------------------------------------------------- #
# 3. Error counts per service per 15 minutes + spike detection (pandas only)
# --------------------------------------------------------------------------- #
def error_counts_by_window(df: pd.DataFrame, freq: str = WINDOW) -> pd.DataFrame:
    """Wide table: index = 15-min window start, columns = services, values = ERROR counts.

    Quiet windows are filled with 0 so the baseline reflects normal behaviour.
    """
    windows = df["timestamp"].dt.floor(freq)
    all_windows = pd.date_range(windows.min(), windows.max(), freq=freq)
    services = sorted(df["service"].unique())
    errors = df[df["level"] == "ERROR"]
    if errors.empty:
        grid = pd.DataFrame(0, index=all_windows, columns=services, dtype="int64")
    else:
        grid = (
            errors.assign(window=windows[errors.index])
            .groupby(["window", "service"])
            .size()
            .unstack("service", fill_value=0)
            .reindex(index=all_windows, columns=services, fill_value=0)
            .astype("int64")
        )
    grid.index.name = "window"
    return grid


def detect_spikes(
    grid: pd.DataFrame,
    min_errors: int = DEFAULT_MIN_ERRORS,
    multiplier: float = DEFAULT_MULTIPLIER,
) -> pd.DataFrame:
    """Flag windows whose error count is abnormally high for that service.

    Rule (per service, so a noisy service doesn't hide a quiet one):
        baseline  = median errors per window for that service (quiet windows included)
        threshold = max(min_errors, multiplier * max(baseline, 1))
        spike     = errors >= threshold
    A z-score is also reported for context.
    """
    parts = []
    for service in grid.columns:
        s = grid[service]
        baseline = float(s.median())
        std = float(s.std(ddof=0))
        mean = float(s.mean())
        threshold = max(float(min_errors), float(multiplier) * max(baseline, 1.0))
        part = pd.DataFrame(
            {
                "window": s.index,
                "service": service,
                "errors": s.to_numpy(),
                "baseline": baseline,
                "threshold": threshold,
                "zscore": ((s - mean) / std).round(2).to_numpy() if std > 0 else 0.0,
            }
        )
        part["is_spike"] = part["errors"] >= threshold
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def build_incidents(
    spikes: pd.DataFrame, df: pd.DataFrame, freq: str = WINDOW
) -> list[dict]:
    """Merge consecutive spiking windows of one service into an incident."""
    delta = pd.Timedelta(freq)
    flagged = spikes[spikes["is_spike"]]
    errors = df[df["level"] == "ERROR"]
    incidents: list[dict] = []

    for service, g in flagged.groupby("service"):
        g = g.sort_values("window")
        run_id = (g["window"].diff() != delta).cumsum()
        for _, run in g.groupby(run_id):
            start = run["window"].min()
            end = run["window"].max() + delta
            in_span = (df["service"] == service) & (df["timestamp"] >= start) & (df["timestamp"] < end)
            e = errors[(errors["service"] == service) & (errors["timestamp"] >= start) & (errors["timestamp"] < end)]
            peak = run.loc[run["errors"].idxmax()]
            codes = e["status_code"].dropna().astype(int).value_counts().head(3)
            n_rows = int(in_span.sum())
            incidents.append(
                {
                    "service": service,
                    "start": start,
                    "end": end,
                    "first_error": e["timestamp"].min(),
                    "last_error": e["timestamp"].max(),
                    "error_count": int(len(e)),
                    "service_log_rows_in_span": n_rows,
                    "error_rate_pct": round(100 * len(e) / n_rows, 1) if n_rows else 0.0,
                    "windows_in_spike": int(len(run)),
                    "peak_window_start": peak["window"],
                    "peak_window_errors": int(peak["errors"]),
                    "baseline_errors_per_window": round(float(peak["baseline"]), 2),
                    "top_status_codes": {str(k): int(v) for k, v in codes.items()},
                    "avg_response_ms": round(float(e["response_ms"].mean()), 0) if len(e) else None,
                    "max_response_ms": round(float(e["response_ms"].max()), 0) if len(e) else None,
                }
            )

    incidents.sort(key=lambda i: (i["start"], i["service"]))
    for n, inc in enumerate(incidents, start=1):
        inc["incident_id"] = f"INC-{n:03d}"
    for inc in incidents:
        inc["overlaps_with"] = [
            o["incident_id"]
            for o in incidents
            if o is not inc and o["start"] < inc["end"] and inc["start"] < o["end"]
        ]
    return incidents


def incidents_frame(incidents: list[dict]) -> pd.DataFrame:
    cols = [
        "incident_id", "service", "start", "end", "error_count", "error_rate_pct",
        "peak_window_errors", "baseline_errors_per_window", "top_status_codes",
        "avg_response_ms", "overlaps_with",
    ]
    if not incidents:
        return pd.DataFrame(columns=cols)
    out = pd.DataFrame(incidents)[cols].copy()
    out["top_status_codes"] = out["top_status_codes"].map(
        lambda d: ", ".join(f"{k}×{v}" for k, v in d.items())
    )
    out["overlaps_with"] = out["overlaps_with"].map(lambda x: ", ".join(x) if x else "-")
    return out


# --------------------------------------------------------------------------- #
# 4. Group similar ERROR messages and sample <= 20 lines for the AI
# --------------------------------------------------------------------------- #
_DIGITS = re.compile(r"\d+")


def normalize_message(message: str) -> str:
    """Template of a message: numbers -> <N>, lowercase, collapsed whitespace."""
    return re.sub(r"\s+", " ", _DIGITS.sub("<N>", message)).strip().lower()


def group_error_messages(errors: pd.DataFrame) -> pd.DataFrame:
    """Group similar (already masked) ERROR messages per service.

    `errors` needs columns: timestamp, service, status_code, message_masked.
    """
    cols = ["service", "pattern", "count", "first_seen", "last_seen", "status_code", "example"]
    if errors.empty:
        return pd.DataFrame(columns=cols)
    e = errors.assign(pattern=errors["message_masked"].map(normalize_message))

    def _mode(s: pd.Series):
        m = s.dropna().mode()
        return int(m.iloc[0]) if len(m) else pd.NA

    grouped = (
        e.groupby(["service", "pattern"], sort=False)
        .agg(
            count=("pattern", "size"),
            first_seen=("timestamp", "min"),
            last_seen=("timestamp", "max"),
            status_code=("status_code", _mode),
            example=("message_masked", "first"),
        )
        .reset_index()
        .sort_values(["count", "service"], ascending=[False, True])
        .reset_index(drop=True)
    )
    return grouped[cols]


def select_ai_sample(groups: pd.DataFrame, max_lines: int = MAX_AI_LINES) -> list[str]:
    """Pick at most `max_lines` grouped lines, round-robin across services so one noisy
    service cannot crowd out the others."""
    max_lines = min(int(max_lines), MAX_AI_LINES)
    if groups.empty or max_lines <= 0:
        return []
    queues = {svc: list(g.itertuples(index=False)) for svc, g in groups.groupby("service", sort=False)}
    order = sorted(queues, key=lambda s: -queues[s][0].count)
    lines: list[str] = []
    while len(lines) < max_lines and any(queues.values()):
        for svc in order:
            if queues[svc] and len(lines) < max_lines:
                r = queues[svc].pop(0)
                msg = r.example if len(r.example) <= MAX_MESSAGE_CHARS else r.example[:MAX_MESSAGE_CHARS] + "..."
                status = "n/a" if pd.isna(r.status_code) else int(r.status_code)
                lines.append(
                    f"[{r.service}] x{int(r.count)} | status {status} | "
                    f"{r.first_seen:%H:%M}-{r.last_seen:%H:%M} | {msg}"
                )
    return lines


def _errors_in_incidents(errors: pd.DataFrame, incidents: list[dict]) -> pd.DataFrame:
    if not incidents:
        return errors
    keep = pd.Series(False, index=errors.index)
    for inc in incidents:
        keep |= (
            (errors["service"] == inc["service"])
            & (errors["timestamp"] >= inc["start"])
            & (errors["timestamp"] < inc["end"])
        )
    return errors[keep]


# --------------------------------------------------------------------------- #
# 5. Facts for the AI + the full analysis object
# --------------------------------------------------------------------------- #
def _fmt(ts) -> str | None:
    return None if pd.isna(ts) else pd.Timestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def build_facts(df: pd.DataFrame, incidents: list[dict], mask_counts: Counter) -> dict:
    """Pandas-computed facts. The AI is told to treat these as authoritative."""
    errors = df[df["level"] == "ERROR"]
    return {
        "log_window": {"from": _fmt(df["timestamp"].min()), "to": _fmt(df["timestamp"].max())},
        "total_log_rows": int(len(df)),
        "total_error_rows": int(len(errors)),
        "errors_by_service": {k: int(v) for k, v in errors["service"].value_counts().items()},
        "spike_window_minutes": 15,
        "incident_count": len(incidents),
        "incidents": [
            {
                "incident_id": i["incident_id"],
                "service": i["service"],
                "start": _fmt(i["start"]),
                "end": _fmt(i["end"]),
                "first_error": _fmt(i["first_error"]),
                "last_error": _fmt(i["last_error"]),
                "error_count": i["error_count"],
                "error_rate_pct_of_service_rows": i["error_rate_pct"],
                "peak_errors_in_one_15min_window": i["peak_window_errors"],
                "normal_errors_per_15min_window": i["baseline_errors_per_window"],
                "top_status_codes": i["top_status_codes"],
                "avg_error_response_ms": i["avg_response_ms"],
                "max_error_response_ms": i["max_response_ms"],
                "overlaps_in_time_with": i["overlaps_with"],
            }
            for i in incidents
        ],
        "values_masked_before_ai": dict(mask_counts),
    }


@dataclass
class Analysis:
    df: pd.DataFrame
    warnings: list[str]
    grid: pd.DataFrame
    spikes: pd.DataFrame
    incidents: list[dict]
    mask_counts: Counter
    groups: pd.DataFrame
    sample_lines: list[str]
    facts: dict
    final_check_extra_masked: int
    has_errors: bool

    @property
    def total_masked(self) -> int:
        return int(sum(self.mask_counts.values()))

    @property
    def facts_json(self) -> str:
        return json.dumps(self.facts, indent=2, default=str)

    @property
    def samples_text(self) -> str:
        if not self.sample_lines:
            return "(no ERROR messages)"
        return "\n".join(f"{n}. {line}" for n, line in enumerate(self.sample_lines, start=1))

    @property
    def payload_text(self) -> str:
        """Exactly what the AI sees (besides the instructions)."""
        return f"FACTS:\n{self.facts_json}\n\nSAMPLED ERROR MESSAGES:\n{self.samples_text}"


def analyze(
    df: pd.DataFrame,
    warnings: list[str] | None = None,
    min_errors: int = DEFAULT_MIN_ERRORS,
    multiplier: float = DEFAULT_MULTIPLIER,
) -> Analysis:
    grid = error_counts_by_window(df)
    spikes = detect_spikes(grid, min_errors=min_errors, multiplier=multiplier)
    incidents = build_incidents(spikes, df)

    errors = df[df["level"] == "ERROR"].copy()
    has_errors = not errors.empty
    mask_counts: Counter = Counter()
    if has_errors:
        errors["message_masked"], mask_counts = mask_messages(errors["message"])
    else:
        errors["message_masked"] = pd.Series(dtype="object")

    ai_errors = _errors_in_incidents(errors, incidents)
    groups = group_error_messages(ai_errors)
    sample_lines = select_ai_sample(groups)

    facts = build_facts(df, incidents, mask_counts)
    analysis = Analysis(
        df=df,
        warnings=list(warnings or []),
        grid=grid,
        spikes=spikes,
        incidents=incidents,
        mask_counts=mask_counts,
        groups=groups,
        sample_lines=sample_lines,
        facts=facts,
        final_check_extra_masked=0,
        has_errors=has_errors,
    )

    # Defence in depth: re-scan the final payload. Anything still matching is masked
    # in the sample lines and counted (expected: 0).
    _, extra = mask_text(analysis.payload_text)
    if extra:
        cleaned = [mask_text(line)[0] for line in analysis.sample_lines]
        analysis.sample_lines = cleaned
        analysis.final_check_extra_masked = int(sum(extra.values()))
        analysis.mask_counts.update(extra)
    assert len(analysis.sample_lines) <= MAX_AI_LINES
    return analysis

"""Read-only live CLV report over the board-published bet ledger.

Every number comes from the ledger's own CLV fields, computed by the ledger under
``tracking.ledger.CLV_METHOD`` (``same_book_two_sided_v2``):

- ``clv_probability``: the selected side's closing two-sided no-vig probability minus its
  entry no-vig probability, at the same book and the same line (a fraction; x100 gives
  percentage points). Positive means the close moved toward the selection.
- ``clv_points``: selected-side line movement in the bettor's favour (line points).
  Moneylines have no line, so they have no points CLV.

No new CLV definition is introduced. Records are reduced once per game/cell with the
ledger's own ``dedupe_game_market`` (the frozen first entry), exactly like
``compute_clv_summary``. A record whose game has not kicked off by ``as_of`` is pending:
its close is not final, so it is counted but excluded from the statistics. Every other
record without a comparable close is counted with its reason. Nothing is imputed.

Diagnostic only: not wired into any promotion gate and never changes staking.
"""

from __future__ import annotations

import math
import random
import statistics
import zlib
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

from gbsv_nfl.domain.markets import MARKETS, SEGMENTS
from gbsv_nfl.tracking.ledger import (
    CLV_METHOD,
    BetRecord,
    BetRecordStore,
    compute_clv_summary,
    dedupe_game_market,
)
from gbsv_nfl.tracking.publisher import LEAN_BLOCK_REASON

SCHEMA_VERSION = "nfl-live-clv-v1"
DEFAULT_BOOTSTRAP_SAMPLES = 2000
DEFAULT_SEED = 20261129
DEFAULT_CONFIDENCE = 0.95

KIND_BET = "bet"
KIND_LEAN = "lean"
KIND_QUOTED_PASS = "quoted_pass"
KIND_UNQUOTED = "unquoted"
POPULATIONS: dict[str, frozenset[str]] = {
    "bets": frozenset({KIND_BET}),
    "picks": frozenset({KIND_BET, KIND_LEAN}),
    "quoted": frozenset({KIND_BET, KIND_LEAN, KIND_QUOTED_PASS}),
    "all": frozenset({KIND_BET, KIND_LEAN, KIND_QUOTED_PASS, KIND_UNQUOTED}),
}
DEFAULT_POPULATION = "picks"

STATUS_COMPARABLE = "comparable"
STATUS_POINTS_ONLY = "points_only"
STATUS_MISSING = "missing"
STATUS_PENDING = "pending"

REASON_NAIVE_KICKOFF = "kickoff_utc missing or not timezone-aware"
REASON_PENDING = "kickoff after as_of; close not final"
REASON_NO_ENTRY_QUOTE = "cell had no entry quote"
REASON_NO_SIDE = "selection side not recorded"
REASON_NO_CLOSE = "no same-book closing snapshot attached"
REASON_LEGACY_CLOSE = f"legacy close not validated under {CLV_METHOD}"
REASON_ENTRY_ONE_SIDED = "entry quote not two-sided (no entry no-vig probability)"
REASON_CLOSE_ONE_SIDED = "closing quote not two-sided (no closing no-vig probability)"
REASON_LINE_MOVED = "line moved between entry and close (no same-line probability)"
REASON_PROBABILITY_UNAVAILABLE = "probability CLV unavailable"

DEFINITIONS = {
    "clv_method": CLV_METHOD,
    "no_vig_probability": (
        "ledger clv_probability: selected-side closing two-sided no-vig probability minus "
        "entry no-vig probability, same book, same line; fraction (x100 = percentage "
        "points); positive = close moved toward the selection"
    ),
    "line_points": (
        "ledger clv_points: selected-side line movement in the bettor's favour, in line "
        "points; moneyline has no line and so no points CLV"
    ),
    "dedupe": "tracking.ledger.dedupe_game_market: frozen first entry per game/segment/market",
    "pending": "kickoff after as_of: counted, excluded from statistics",
    "ci": "percentile bootstrap of the mean, seeded per group (reproducible)",
}


def _sides(market: str) -> frozenset[str]:
    return frozenset({"home", "away"} if market in {"spread", "moneyline"} else {"over", "under"})


def record_kind(record: BetRecord) -> str:
    """bet / lean / quoted_pass / unquoted, from what the board published."""
    if record.stake_policy == "BET":
        return KIND_BET
    if record.block_reason == LEAN_BLOCK_REASON:
        return KIND_LEAN
    if record.stake_policy == "PASS" and record.bookmaker not in {"N/A", ""}:
        return KIND_QUOTED_PASS
    return KIND_UNQUOTED


def clv_status(record: BetRecord, *, as_of_utc: datetime) -> tuple[str, str | None]:
    """(status, reason) of a ledger record's CLV; reason is None only when comparable."""
    kickoff = record.kickoff_utc
    if kickoff.utcoffset() is None:
        return STATUS_MISSING, REASON_NAIVE_KICKOFF
    if kickoff > as_of_utc:
        return STATUS_PENDING, REASON_PENDING
    if record_kind(record) == KIND_UNQUOTED:
        return STATUS_MISSING, REASON_NO_ENTRY_QUOTE
    if record.selection_side not in _sides(record.market):
        return STATUS_MISSING, REASON_NO_SIDE
    if record.clv_method != CLV_METHOD:
        if record.closing_timestamp_utc is None:
            return STATUS_MISSING, REASON_NO_CLOSE
        return STATUS_MISSING, REASON_LEGACY_CLOSE
    if record.clv_probability is not None:
        return STATUS_COMPARABLE, None
    if record.opening_no_vig_probability is None:
        reason = REASON_ENTRY_ONE_SIDED
    elif record.closing_no_vig_probability is None:
        reason = REASON_CLOSE_ONE_SIDED
    elif record.line != record.closing_line:
        reason = REASON_LINE_MOVED
    else:
        reason = REASON_PROBABILITY_UNAVAILABLE
    return (STATUS_POINTS_ONLY if record.clv_points is not None else STATUS_MISSING), reason


def _round(value: float | None, digits: int = 6) -> float | None:
    return None if value is None else round(value, digits)


def _bootstrap_ci(
    values: Sequence[float], *, samples: int, seed: int, confidence: float
) -> tuple[float, float] | None:
    n = len(values)
    if n < 2 or samples <= 0:
        return None
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(values, k=n)) for _ in range(samples))
    alpha = 1.0 - confidence
    low = means[math.floor((alpha / 2) * (samples - 1))]
    high = means[math.ceil((1 - alpha / 2) * (samples - 1))]
    return low, high


def describe(
    values: Sequence[float],
    *,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = DEFAULT_SEED,
    confidence: float = DEFAULT_CONFIDENCE,
) -> dict[str, Any]:
    """n, mean, median, sd, se, sign shares and a bootstrap CI of the mean."""
    n = len(values)
    if n == 0:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "stdev": None,
            "se": None,
            "share_positive": None,
            "share_zero": None,
            "share_negative": None,
            "ci_low": None,
            "ci_high": None,
        }
    stdev = statistics.stdev(values) if n >= 2 else None
    ci = _bootstrap_ci(values, samples=bootstrap_samples, seed=seed, confidence=confidence)
    return {
        "n": n,
        "mean": _round(statistics.fmean(values)),
        "median": _round(float(statistics.median(values))),
        "stdev": _round(stdev),
        "se": _round(stdev / math.sqrt(n) if stdev is not None else None),
        "share_positive": _round(sum(1 for v in values if v > 0) / n, 4),
        "share_zero": _round(sum(1 for v in values if v == 0) / n, 4),
        "share_negative": _round(sum(1 for v in values if v < 0) / n, 4),
        "ci_low": _round(ci[0]) if ci else None,
        "ci_high": _round(ci[1]) if ci else None,
    }


def _with_percentage_points(stats: dict[str, Any]) -> dict[str, Any]:
    out = dict(stats)
    for key in ("mean", "median", "ci_low", "ci_high"):
        value = stats.get(key)
        out[f"{key}_pp"] = None if value is None else round(float(value) * 100.0, 4)
    return out


def _group(
    key: str,
    items: Sequence[tuple[BetRecord, str, str | None]],
    *,
    bootstrap_samples: int,
    seed: int,
    confidence: float,
) -> dict[str, Any]:
    group_seed = seed ^ zlib.crc32(key.encode("utf-8"))
    pending = sum(1 for _r, status, _reason in items if status == STATUS_PENDING)
    eligible = [(r, s, why) for r, s, why in items if s != STATUS_PENDING]
    probability = [
        float(r.clv_probability)
        for r, s, _why in eligible
        if s == STATUS_COMPARABLE and r.clv_probability is not None
    ]
    points = [
        float(r.clv_points)
        for r, s, _why in eligible
        if s in {STATUS_COMPARABLE, STATUS_POINTS_ONLY} and r.clv_points is not None
    ]
    missing_reasons = Counter(why for _r, s, why in eligible if s != STATUS_COMPARABLE and why)
    closing_sources = Counter(
        r.closing_source or "unknown" for r, s, _why in eligible if s == STATUS_COMPARABLE
    )
    n_eligible = len(eligible)
    n_missing = n_eligible - len(probability)
    return {
        "published": len(items),
        "pending": pending,
        "eligible": n_eligible,
        "no_vig_probability": _with_percentage_points(
            describe(
                probability,
                bootstrap_samples=bootstrap_samples,
                seed=group_seed,
                confidence=confidence,
            )
        ),
        "line_points": describe(
            points,
            bootstrap_samples=bootstrap_samples,
            seed=group_seed + 1,
            confidence=confidence,
        ),
        "coverage": {
            "comparable_probability": len(probability),
            "comparable_points": len(points),
            "missing_probability": n_missing,
            "missing_probability_rate": (round(n_missing / n_eligible, 4) if n_eligible else None),
            "missing_reasons": dict(sorted(missing_reasons.items())),
            "closing_source": dict(sorted(closing_sources.items())),
        },
    }


def _week_key(record: BetRecord) -> str:
    week = f"W{record.week:02d}" if isinstance(record.week, int) else "Wunknown"
    return f"{record.season}-{week}"


def build_live_clv_report(
    records: Iterable[BetRecord],
    *,
    as_of_utc: datetime,
    population: str = DEFAULT_POPULATION,
    season: int | None = None,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = DEFAULT_SEED,
    confidence: float = DEFAULT_CONFIDENCE,
    ledger_source: str | None = None,
) -> dict[str, Any]:
    """Per segment x market and per week CLV statistics with explicit coverage."""
    if population not in POPULATIONS:
        raise ValueError(f"population must be one of {sorted(POPULATIONS)}")
    if as_of_utc.utcoffset() is None:
        raise ValueError("as_of_utc must be timezone-aware")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    as_of = as_of_utc.astimezone(UTC)
    raw = tuple(records)
    if season is not None:
        raw = tuple(r for r in raw if r.season == season)
    deduped = dedupe_game_market(raw)
    kinds = Counter(record_kind(r) for r in deduped)
    wanted = POPULATIONS[population]
    selected = sorted(
        (r for r in deduped if record_kind(r) in wanted),
        key=lambda r: (r.season, r.week or 0, r.game_id, r.segment, r.market),
    )
    items = [(r, *clv_status(r, as_of_utc=as_of)) for r in selected]
    group = partial(_group, bootstrap_samples=bootstrap_samples, seed=seed, confidence=confidence)

    cell_keys = [f"{segment.value}/{market.value}" for segment in SEGMENTS for market in MARKETS]
    by_cell: dict[str, list[tuple[BetRecord, str, str | None]]] = {key: [] for key in cell_keys}
    by_week: dict[str, list[tuple[BetRecord, str, str | None]]] = {}
    by_kind: dict[str, list[tuple[BetRecord, str, str | None]]] = {}
    unrecognized = 0
    for item in items:
        record = item[0]
        cell = f"{record.segment}/{record.market}"
        if cell not in by_cell:
            unrecognized += 1
            by_cell[cell] = []
        by_cell[cell].append(item)
        by_week.setdefault(_week_key(record), []).append(item)
        by_kind.setdefault(record_kind(record), []).append(item)

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "as_of_utc": as_of.isoformat(),
        "ledger_source": ledger_source,
        "population": population,
        "population_kinds": sorted(wanted),
        "season": season,
        "definitions": DEFINITIONS,
        "bootstrap": {
            "samples": bootstrap_samples,
            "seed": seed,
            "confidence": confidence,
        },
        "records_read": len(raw),
        "records_after_dedupe": len(deduped),
        "record_kind_counts": dict(sorted(kinds.items())),
        "records_in_population": len(selected),
        "unrecognized_cell_records": unrecognized,
        "overall": group("overall", items),
        "by_segment_market": {key: group(key, value) for key, value in by_cell.items()},
        "by_week": {key: group(key, by_week[key]) for key in sorted(by_week)},
        "by_kind": {key: group(key, by_kind[key]) for key in sorted(by_kind)},
        "note": "read-only diagnostic over the bet ledger; not a promotion gate",
    }


def ledger_clv_summary(
    records: Iterable[BetRecord],
    *,
    population: str = DEFAULT_POPULATION,
    season: int | None = None,
    ledger_source: str | None = None,
) -> dict[str, Any]:
    """``compute_clv_summary`` (the ledger's own method) overall and per segment x market."""
    if population not in POPULATIONS:
        raise ValueError(f"population must be one of {sorted(POPULATIONS)}")
    raw = tuple(records)
    if season is not None:
        raw = tuple(r for r in raw if r.season == season)
    wanted = POPULATIONS[population]
    selected = tuple(r for r in dedupe_game_market(raw) if record_kind(r) in wanted)
    by_cell: dict[str, Any] = {}
    for segment in SEGMENTS:
        for market in MARKETS:
            cell = tuple(
                r for r in selected if r.segment == segment.value and r.market == market.value
            )
            by_cell[f"{segment.value}/{market.value}"] = asdict(compute_clv_summary(cell))
    return {
        "source": "ledger",
        "ledger_source": ledger_source,
        "clv_method": CLV_METHOD,
        "population": population,
        "population_kinds": sorted(wanted),
        "season": season,
        "records_read": len(raw),
        "records_in_population": len(selected),
        "overall": asdict(compute_clv_summary(selected)),
        "by_segment_market": by_cell,
        "see_also": "gbsv-nfl reports live-clv (distributions, CIs, coverage reasons, weeks)",
        "note": "read-only diagnostic; not a promotion gate",
    }


def read_ledger_records(
    data_dir: Path, *, season: int | None = None
) -> tuple[tuple[BetRecord, ...], str]:
    """Read the ledger without creating one; returns (records, source description)."""
    store = BetRecordStore(data_dir)
    if store.blob_configured():
        source = f"blob:{BetRecordStore.LEDGER_BLOB}"
    elif store.local_path.exists():
        source = str(store.local_path)
    else:
        raise FileNotFoundError(f"no bet ledger at {store.local_path} and no blob configured")
    records = store.for_season(season) if season is not None else store.all()
    return records, source


def _fmt(value: object, *, pct: bool = False) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.2%}" if pct else f"{value:+.4f}"
    return str(value)


def render_markdown(report: dict[str, Any]) -> str:
    """Concise human-readable rendering of a :func:`build_live_clv_report` payload."""

    def row(key: str, group: dict[str, Any]) -> str:
        prob = group["no_vig_probability"]
        pts = group["line_points"]
        cov = group["coverage"]
        ci = (
            f"[{prob['ci_low_pp']:+.2f}, {prob['ci_high_pp']:+.2f}]"
            if prob.get("ci_low_pp") is not None
            else "-"
        )
        mean_pp = "-" if prob.get("mean_pp") is None else f"{prob['mean_pp']:+.2f}"
        median_pp = "-" if prob.get("median_pp") is None else f"{prob['median_pp']:+.2f}"
        return (
            f"| {key} | {group['published']} | {group['pending']} | {prob['n']} | "
            f"{mean_pp} | {median_pp} | {ci} | {_fmt(prob['share_positive'], pct=True)} | "
            f"{pts['n']} | {_fmt(pts['mean'])} | {cov['missing_probability']} |"
        )

    header = (
        "| group | published | pending | n prob | mean pp | median pp | CI pp | "
        "share > 0 | n pts | mean pts | no comparable close |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|"
    )
    lines = [
        "# Live CLV (bet ledger)",
        "",
        f"- as of: {report['as_of_utc']}",
        f"- ledger: {report['ledger_source']}",
        f"- population: {report['population']} ({', '.join(report['population_kinds'])})",
        f"- season: {report['season'] if report['season'] is not None else 'all'}",
        f"- CLV method: {report['definitions']['clv_method']}",
        f"- records read / after dedupe / in population: {report['records_read']} / "
        f"{report['records_after_dedupe']} / {report['records_in_population']}",
        f"- CI: {int(report['bootstrap']['confidence'] * 100)}% percentile bootstrap, "
        f"{report['bootstrap']['samples']} samples, seed {report['bootstrap']['seed']}",
        "- pp = no-vig probability percentage points; pts = line points",
        "",
        "## Overall",
        "",
        header,
        row("overall", report["overall"]),
        "",
        "## By segment x market",
        "",
        header,
        *(row(key, group) for key, group in report["by_segment_market"].items()),
        "",
        "## By week",
        "",
        header,
        *(row(key, group) for key, group in report["by_week"].items()),
        "",
        "## Why published picks lack a comparable close",
        "",
    ]
    reasons = report["overall"]["coverage"]["missing_reasons"]
    if reasons:
        lines.extend(f"- {reason}: {count}" for reason, count in reasons.items())
    else:
        lines.append("- none")
    lines.extend(["", f"_{report['note']}_", ""])
    return "\n".join(lines)

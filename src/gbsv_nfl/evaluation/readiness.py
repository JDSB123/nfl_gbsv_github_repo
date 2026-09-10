"""Local readiness gates for fail-closed serving behavior."""

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from gbsv_nfl.domain.models import OddsObservation
from gbsv_nfl.evaluation.coverage import coverage_by_event_book_date, generate_freshness_report


@dataclass(frozen=True, slots=True)
class ReadinessThresholds:
    min_games_covered_today: int = 4
    min_full_15_groups_today: int = 1
    max_observation_age_hours: int = 8


@dataclass(frozen=True, slots=True)
class ReadinessReport:
    ready: bool
    generated_at_utc: str
    quote_date_utc: str
    blockers: tuple[str, ...]
    evidence: dict[str, Any]


def evaluate_readiness(
    data_dir: Path,
    *,
    now_utc: datetime | None = None,
    thresholds: ReadinessThresholds | None = None,
) -> ReadinessReport:
    ts = thresholds or ReadinessThresholds()
    now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    current_quote_date = now.date().isoformat()
    quote_date = current_quote_date

    observations = _load_observations_for_date(data_dir, quote_date)
    if not observations:
        latest_quote_date = _latest_observation_date(data_dir)
        if latest_quote_date is not None:
            quote_date = latest_quote_date
            observations = _load_observations_for_date(data_dir, quote_date)
    freshness = generate_freshness_report(
        observations,
        provider="the_odds_api",
        date_str=quote_date,
    )
    coverage = coverage_by_event_book_date(observations)
    latest_predictions = _load_latest_predictions(data_dir)

    blockers: list[str] = []

    if freshness.observation_count == 0:
        blockers.append("no same-day observations")

    if freshness.games_covered < ts.min_games_covered_today:
        blockers.append(
            "insufficient games covered today: "
            f"{freshness.games_covered} < {ts.min_games_covered_today}"
        )

    full_15_count = sum(1 for row in coverage if row.quoted_cell_count == 15)
    if full_15_count < ts.min_full_15_groups_today:
        blockers.append(
            "no bookmaker/event group reached full 15-cell coverage"
        )

    last_observation = _parse_optional_utc(freshness.last_observation_utc)
    if last_observation is None or (
        now - last_observation > timedelta(hours=ts.max_observation_age_hours)
    ):
        blockers.append("observations are stale for serving window")

    model_quality_values = {
        str(item.get("model_quality"))
        for item in latest_predictions
        if isinstance(item, dict) and item.get("model_quality") is not None
    }
    if not model_quality_values or any(value.endswith("_stub") for value in model_quality_values):
        blockers.append("model quality is still stub")

    clv_values = [
        item.get("clv")
        for item in latest_predictions
        if isinstance(item, dict) and "clv" in item
    ]
    if not clv_values or all(value is None for value in clv_values):
        blockers.append("clv is unavailable in latest predictions")

    evidence = {
        "freshness": asdict(freshness),
        "coverage": {
            "report_count": len(coverage),
            "full_15_count": full_15_count,
        },
        "predictions": {
            "latest_count": len(latest_predictions),
            "model_quality_values": sorted(model_quality_values),
            "has_non_null_clv": any(value is not None for value in clv_values),
        },
        "quote_date_selection": {
            "current_utc_date": current_quote_date,
            "selected_quote_date": quote_date,
        },
    }
    return ReadinessReport(
        ready=not blockers,
        generated_at_utc=now.isoformat(),
        quote_date_utc=quote_date,
        blockers=tuple(blockers),
        evidence=evidence,
    )


def _load_observations_for_date(data_dir: Path, quote_date: str) -> tuple[OddsObservation, ...]:
    from gbsv_nfl.storage.observations import ObservationStore

    return ObservationStore(data_dir).for_provider_timestamp_date(quote_date)


def _latest_observation_date(data_dir: Path) -> str | None:
    from gbsv_nfl.storage.observations import ObservationStore

    observations = ObservationStore(data_dir).all()
    if not observations:
        return None
    return max(
        observation.provider_timestamp_utc.date().isoformat() for observation in observations
    )


def _load_latest_predictions(data_dir: Path) -> list[dict[str, Any]]:
    pipeline_root = data_dir / "pipeline"
    if not pipeline_root.exists():
        return []
    date_dirs = sorted(path for path in pipeline_root.iterdir() if path.is_dir())
    if not date_dirs:
        return []
    latest_predictions_path = date_dirs[-1] / "predictions.json"
    if not latest_predictions_path.exists():
        return []
    try:
        payload = json.loads(latest_predictions_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    if not isinstance(payload, list):
        return []
    return [item for item in payload if isinstance(item, dict)]


def _parse_optional_utc(value: str | None) -> datetime | None:
    if value is None:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.utcoffset() is None:
        return None
    return parsed.astimezone(UTC)

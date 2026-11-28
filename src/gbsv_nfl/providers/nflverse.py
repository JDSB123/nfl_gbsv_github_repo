"""Immutable nflverse schedule ingestion with strict schema and UTC normalization."""

import csv
import hashlib
import io
import json
import logging
import os
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast
from zoneinfo import ZoneInfo

import httpx

from gbsv_nfl.canonical.events import canonical_scheduled_game_id
from gbsv_nfl.canonical.teams import resolve_team
from gbsv_nfl.canonical.venues import RoofType, VenueRoofObservation, canonical_venue_id
from gbsv_nfl.domain.models import CanonicalGame, GameStatus, ProviderEventMapping
from gbsv_nfl.storage.raw import RawObjectStore, RawPayloadRef
from gbsv_nfl.telemetry import create_resilient_instrumented_client

logger = logging.getLogger(__name__)

PROVIDER = "nflverse"
SOURCE_REPOSITORY = "https://github.com/nflverse/nfldata"
BRANCH_SOURCE_URL = f"{SOURCE_REPOSITORY}/raw/master/data/games.csv"
COMMIT_API_URL = "https://api.github.com/repos/nflverse/nfldata/commits"
SOURCE_TIMEZONE = "America/New_York"
SOURCE_ODDS_COLUMNS = frozenset(
    {
        "away_moneyline",
        "home_moneyline",
        "spread_line",
        "away_spread_odds",
        "home_spread_odds",
        "total_line",
        "under_odds",
        "over_odds",
    }
)
COMMIT_CACHE_TTL_HOURS = 12
EXPECTED_COLUMNS = (
    "game_id",
    "season",
    "game_type",
    "week",
    "gameday",
    "weekday",
    "gametime",
    "away_team",
    "away_score",
    "home_team",
    "home_score",
    "location",
    "result",
    "total",
    "overtime",
    "old_game_id",
    "gsis",
    "nfl_detail_id",
    "pfr",
    "pff",
    "espn",
    "ftn",
    "away_rest",
    "home_rest",
    "away_moneyline",
    "home_moneyline",
    "spread_line",
    "away_spread_odds",
    "home_spread_odds",
    "total_line",
    "under_odds",
    "over_odds",
    "div_game",
    "roof",
    "surface",
    "temp",
    "wind",
    "away_qb_id",
    "home_qb_id",
    "away_qb_name",
    "home_qb_name",
    "away_coach",
    "home_coach",
    "referee",
    "stadium_id",
    "stadium",
)


@dataclass(frozen=True, slots=True)
class NflverseArtifact:
    commit_sha: str
    source_url: str
    immutable_url: str
    retrieved_at_utc: datetime
    sha256: str
    commit_metadata_ref: RawPayloadRef
    csv_ref: RawPayloadRef
    columns: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class NflverseScheduleRecord:
    game: CanonicalGame
    provider_mapping: ProviderEventMapping
    venue_observation: VenueRoofObservation
    source_gameday: str
    source_gametime: str
    source_timezone: str
    is_neutral_site: bool
    home_rest: int
    away_rest: int
    div_game: bool
    surface: str
    home_score: int | None
    away_score: int | None
    home_moneyline: int | None
    away_moneyline: int | None
    spread_line: float | None
    total_line: float | None
    source_row_sha256: str
    raw_payload_ref: str
    source_quality_flags: tuple[str, ...]
    temp: float | None = None
    wind: float | None = None
    referee: str | None = None
    home_qb_id: str | None = None
    away_qb_id: str | None = None
    home_qb_name: str | None = None
    away_qb_name: str | None = None
    home_coach: str | None = None
    away_coach: str | None = None


@dataclass(frozen=True, slots=True)
class NflverseScheduleIngestion:
    artifact: NflverseArtifact
    season: int
    records: tuple[NflverseScheduleRecord, ...]


@dataclass(frozen=True, slots=True)
class _CommitCacheEntry:
    commit_sha: str
    cached_at_utc: datetime
    metadata: Any


class _CommitCache:
    """In-memory and blob-backed cache for GitHub commit lookups to avoid rate limits."""

    def __init__(self, data_dir: Path) -> None:
        self._data_dir = data_dir
        self._memory_cache: _CommitCacheEntry | None = None
        self._cache_file = data_dir / "cache" / "nflverse_latest_commit.json"

    def get(self) -> _CommitCacheEntry | None:
        if self._memory_cache is not None:
            age = datetime.now(UTC) - self._memory_cache.cached_at_utc
            if age < timedelta(hours=COMMIT_CACHE_TTL_HOURS):
                logger.debug(
                    "GitHub commit cache hit (memory): sha=%s", self._memory_cache.commit_sha[:8]
                )
                return self._memory_cache
        if self._cache_file.exists():
            try:
                with open(self._cache_file, encoding="utf-8") as f:
                    data = json.load(f)
                cached_at = datetime.fromisoformat(data["cached_at_utc"])
                age = datetime.now(UTC) - cached_at
                if age < timedelta(hours=COMMIT_CACHE_TTL_HOURS):
                    entry = _CommitCacheEntry(
                        commit_sha=data["commit_sha"],
                        cached_at_utc=cached_at,
                        metadata=data["metadata"],
                    )
                    self._memory_cache = entry
                    logger.debug("GitHub commit cache hit (blob): sha=%s", entry.commit_sha[:8])
                    return entry
            except Exception as error:
                logger.warning("Failed to load GitHub commit cache: %s", error)
        return None

    def set(self, commit_sha: str, metadata: Any) -> None:
        entry = _CommitCacheEntry(
            commit_sha=commit_sha,
            cached_at_utc=datetime.now(UTC),
            metadata=metadata,
        )
        self._memory_cache = entry
        try:
            self._cache_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self._cache_file, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "commit_sha": commit_sha,
                        "cached_at_utc": entry.cached_at_utc.isoformat(),
                        "metadata": metadata,
                    },
                    f,
                )
            logger.debug("Cached GitHub commit: sha=%s", commit_sha[:8])
        except Exception as error:
            logger.warning("Failed to persist GitHub commit cache: %s", error)


class NflverseSchedules:
    def __init__(
        self,
        raw_store: RawObjectStore,
        *,
        client: httpx.Client | None = None,
        timeout_seconds: float = 30.0,
        espn_client: httpx.Client | None = None,
        reconcile_kickoffs: bool | None = None,
    ) -> None:
        self._raw_store = raw_store
        # ESPN kickoff reconciliation (providers/espn_schedule.py). On by default for the
        # production client; an injected nflverse client (tests, replays) turns it off
        # unless an ESPN client is injected too.
        self._reconcile = (
            reconcile_kickoffs
            if reconcile_kickoffs is not None
            else (client is None or espn_client is not None)
        )
        self._espn_client = espn_client
        self._client = client or create_resilient_instrumented_client(
            timeout=timeout_seconds,
            max_retries=3,
            follow_redirects=True,
            headers=self._build_headers(),
        )
        self._commit_cache = _CommitCache(raw_store.root)

    def _build_headers(self) -> dict[str, str]:
        headers = {"User-Agent": "gbsv-nfl-schedule-ingestion/0.1"}
        github_token = os.environ.get("GITHUB_TOKEN", "").strip()
        if github_token:
            headers["Authorization"] = f"token {github_token}"
        return headers

    def fetch(self, season: int) -> NflverseScheduleIngestion:
        retrieved_at = datetime.now(UTC)
        cached = self._commit_cache.get()
        if cached is not None:
            commit_sha = cached.commit_sha
            metadata = cached.metadata
            metadata_ref = self._raw_store.persist(PROVIDER, metadata, cached.cached_at_utc)
        else:
            try:
                metadata_response = self._client.get(
                    COMMIT_API_URL,
                    params={"path": "data/games.csv", "per_page": "1"},
                )
                metadata_response.raise_for_status()
                metadata = cast(Any, metadata_response.json())
                commit_sha = _extract_commit_sha(metadata)
                self._commit_cache.set(commit_sha, metadata)
                metadata_ref = self._raw_store.persist(PROVIDER, metadata, retrieved_at)
                logger.info("Fetched latest GitHub commit: sha=%s", commit_sha[:8])
            except httpx.HTTPStatusError as error:
                if error.response.status_code in {403, 429}:
                    logger.warning(
                        "GitHub API rate limit hit (status=%d), "
                        "attempting stale-while-error fallback",
                        error.response.status_code,
                    )
                    stale = self._get_stale_cache()
                    if stale is not None:
                        commit_sha = stale.commit_sha
                        metadata = stale.metadata
                        metadata_ref = self._raw_store.persist(
                            PROVIDER, metadata, stale.cached_at_utc
                        )
                        logger.info(
                            "Using stale GitHub commit cache (age=%s): sha=%s",
                            datetime.now(UTC) - stale.cached_at_utc,
                            commit_sha[:8],
                        )
                    else:
                        raise ValueError(
                            f"GitHub API rate limit exceeded and no cached commit "
                            f"available: {error}"
                        ) from error
                else:
                    raise

        immutable_url = (
            f"https://raw.githubusercontent.com/nflverse/nfldata/{commit_sha}/data/games.csv"
        )

        csv_response = self._client.get(immutable_url)
        csv_response.raise_for_status()
        csv_payload = csv_response.content
        csv_ref = self._raw_store.persist_bytes(PROVIDER, csv_payload, retrieved_at, suffix=".csv")
        columns = _read_columns(csv_payload)
        artifact = NflverseArtifact(
            commit_sha=commit_sha,
            source_url=BRANCH_SOURCE_URL,
            immutable_url=immutable_url,
            retrieved_at_utc=retrieved_at,
            sha256=csv_ref.sha256,
            commit_metadata_ref=metadata_ref,
            csv_ref=csv_ref,
            columns=columns,
        )
        records = normalize_schedule_csv(csv_payload, season=season, artifact=artifact)
        if self._reconcile:
            records = self._reconcile_kickoffs(records)
        return NflverseScheduleIngestion(artifact=artifact, season=season, records=records)

    def _reconcile_kickoffs(
        self, records: tuple[NflverseScheduleRecord, ...]
    ) -> tuple[NflverseScheduleRecord, ...]:
        from gbsv_nfl.providers.espn_schedule import reconcile_with_espn

        try:
            if self._espn_client is None:
                self._espn_client = create_resilient_instrumented_client(
                    timeout=10.0,
                    max_retries=1,
                    follow_redirects=True,
                    headers={"User-Agent": "gbsv-nfl-schedule-ingestion/0.1"},
                )
            return reconcile_with_espn(records, self._espn_client)
        except Exception as error:  # fail open: keep the nflverse kickoffs
            logger.warning("ESPN kickoff reconciliation failed: %s", error)
            return records

    def _get_stale_cache(self) -> _CommitCacheEntry | None:
        """Get cached commit even if expired, for stale-while-error fallback."""
        if self._commit_cache._memory_cache is not None:
            return self._commit_cache._memory_cache
        if self._commit_cache._cache_file.exists():
            try:
                with open(self._commit_cache._cache_file, encoding="utf-8") as f:
                    data = json.load(f)
                return _CommitCacheEntry(
                    commit_sha=data["commit_sha"],
                    cached_at_utc=datetime.fromisoformat(data["cached_at_utc"]),
                    metadata=data["metadata"],
                )
            except Exception as error:
                logger.warning("Failed to load stale GitHub commit cache: %s", error)
        return None


def normalize_schedule_csv(
    csv_payload: bytes,
    *,
    season: int,
    artifact: NflverseArtifact,
) -> tuple[NflverseScheduleRecord, ...]:
    if season < 1920:
        raise ValueError("season must be a valid NFL season")
    text = csv_payload.decode("utf-8-sig", errors="strict")
    reader = csv.DictReader(io.StringIO(text, newline=""))
    columns = tuple(reader.fieldnames or ())
    _validate_schema(columns)
    records = tuple(
        _normalize_row(row, artifact) for row in reader if _parse_int(row, "season") == season
    )
    if not records:
        raise ValueError(f"nflverse schedule contains no records for season {season}")
    return records


def _read_columns(csv_payload: bytes) -> tuple[str, ...]:
    text = csv_payload.decode("utf-8-sig", errors="strict")
    reader = csv.reader(io.StringIO(text, newline=""))
    try:
        columns = tuple(next(reader))
    except StopIteration as error:
        raise ValueError("nflverse schedule CSV is empty") from error
    _validate_schema(columns)
    return columns


def _validate_schema(columns: tuple[str, ...]) -> None:
    if columns != EXPECTED_COLUMNS:
        missing = sorted(set(EXPECTED_COLUMNS) - set(columns))
        unexpected = sorted(set(columns) - set(EXPECTED_COLUMNS))
        raise ValueError(
            "nflverse schedule schema drift detected: "
            f"missing={missing}, unexpected={unexpected}, order_or_duplicates_changed="
            f"{not missing and not unexpected}"
        )


def _extract_commit_sha(metadata: Any) -> str:
    if not isinstance(metadata, list) or not metadata or not isinstance(metadata[0], dict):
        raise ValueError("nflverse commit metadata response is malformed")
    sha = metadata[0].get("sha")
    if not isinstance(sha, str) or re.fullmatch(r"[0-9a-f]{40}", sha) is None:
        raise ValueError("nflverse commit metadata lacks a valid commit SHA")
    return sha


def _normalize_row(
    row: dict[str, str | None], artifact: NflverseArtifact
) -> NflverseScheduleRecord:
    source_game_id = _required(row, "game_id")
    season = _parse_int(row, "season")
    week = _parse_int(row, "week")
    season_type = _required(row, "game_type").upper()
    source_gameday = _required(row, "gameday")
    source_gametime = _required(row, "gametime")
    kickoff = _parse_eastern_kickoff(source_gameday, source_gametime)
    away = resolve_team(_required(row, "away_team"))
    home = resolve_team(_required(row, "home_team"))
    location = _required(row, "location")
    if location not in {"Home", "Neutral"}:
        raise ValueError(f"unsupported nflverse location for {source_game_id}: {location!r}")

    game_id = canonical_scheduled_game_id(
        season=season,
        season_type=season_type,
        week=week,
        home_team=home.team_id,
        away_team=away.team_id,
    )
    venue_source_id = _required(row, "stadium_id")
    stadium_name = _required(row, "stadium")

    # For neutral-site games, nflverse often has the wrong stadium_id (home team's stadium)
    # but the correct stadium name. Map known international venues by name.
    if location == "Neutral":
        name_lower = stadium_name.lower()
        if "tottenham" in name_lower:
            venue_source_id = "LON02"
        elif "wembley" in name_lower:
            venue_source_id = "LON00"
        elif "twickenham" in name_lower:
            venue_source_id = "LON01"
        elif "azteca" in name_lower or ("estadio" in name_lower and "mexico" in name_lower):
            venue_source_id = "MEX00"
        elif "allianz" in name_lower and ("munich" in name_lower or "germany" in name_lower):
            venue_source_id = "MUN00"  # Germany venue
        elif "deutsche" in name_lower or "frankfurt" in name_lower:
            venue_source_id = "FRA00"  # Germany venue
        # Otherwise keep the provided stadium_id (may be US neutral site)

    venue_id = canonical_venue_id(venue_source_id)
    status = _status_from_scores(row, source_game_id)
    game = CanonicalGame(
        game_id=game_id,
        season=season,
        season_type=season_type,
        week=week,
        scheduled_start_utc=kickoff,
        home_team_id=home.team_id,
        away_team_id=away.team_id,
        venue_id=venue_id,
        status=status,
        created_at_utc=artifact.retrieved_at_utc,
        updated_at_utc=artifact.retrieved_at_utc,
    )
    mapping = ProviderEventMapping(
        provider=PROVIDER,
        provider_event_id=source_game_id,
        game_id=game_id,
        first_seen_at_utc=artifact.retrieved_at_utc,
        last_seen_at_utc=artifact.retrieved_at_utc,
        method="exact season/type/week/teams",
        confidence=1.0,
        audit_notes="nflverse game_id retained only as a provider mapping",
    )
    roof_text = (row.get("roof") or "").strip().lower()
    try:
        roof = RoofType(roof_text) if roof_text else None
    except ValueError as error:
        raise ValueError(
            f"unsupported nflverse roof value for {source_game_id}: {roof_text!r}"
        ) from error
    venue = VenueRoofObservation(
        venue_id=venue_id,
        source=PROVIDER,
        source_venue_id=venue_source_id,
        source_venue_name=_required(row, "stadium"),
        roof=roof,
        observed_for_game_id=game_id,
        observed_at_utc=kickoff,
    )
    serialized_row = json.dumps(row, sort_keys=True, separators=(",", ":")).encode()

    def _optional_text(field: str) -> str | None:
        value = (row.get(field) or "").strip()
        return value or None

    return NflverseScheduleRecord(
        game=game,
        provider_mapping=mapping,
        venue_observation=venue,
        source_gameday=source_gameday,
        source_gametime=source_gametime,
        source_timezone=SOURCE_TIMEZONE,
        is_neutral_site=location == "Neutral",
        home_rest=_parse_int(row, "home_rest"),
        away_rest=_parse_int(row, "away_rest"),
        div_game=_parse_int(row, "div_game") == 1,
        surface=(row.get("surface") or "").strip() or "Unknown",
        home_score=_parse_int_optional(row, "home_score"),
        away_score=_parse_int_optional(row, "away_score"),
        home_moneyline=_parse_int_optional(row, "home_moneyline"),
        away_moneyline=_parse_int_optional(row, "away_moneyline"),
        spread_line=_parse_float_optional(row, "spread_line"),
        total_line=_parse_float_optional(row, "total_line"),
        temp=_parse_float_optional(row, "temp"),
        wind=_parse_float_optional(row, "wind"),
        referee=_optional_text("referee"),
        home_qb_id=_optional_text("home_qb_id"),
        away_qb_id=_optional_text("away_qb_id"),
        home_qb_name=_optional_text("home_qb_name"),
        away_qb_name=_optional_text("away_qb_name"),
        home_coach=_optional_text("home_coach"),
        away_coach=_optional_text("away_coach"),
        source_row_sha256=hashlib.sha256(serialized_row).hexdigest(),
        raw_payload_ref=artifact.csv_ref.relative_path,
        source_quality_flags=(
            "status_inferred_from_score_presence",
            "source_has_no_explicit_postponed_or_cancelled_status",
            "schedule_odds_fields_excluded_from_direct_quote_models",
        ),
    )


def _parse_eastern_kickoff(gameday: str, gametime: str) -> datetime:
    try:
        local = datetime.strptime(f"{gameday} {gametime}", "%Y-%m-%d %H:%M").replace(
            tzinfo=ZoneInfo(SOURCE_TIMEZONE)
        )
    except ValueError as error:
        raise ValueError(
            f"invalid nflverse Eastern kickoff: gameday={gameday!r}, gametime={gametime!r}"
        ) from error
    return local.astimezone(UTC)


def _status_from_scores(row: dict[str, str | None], source_game_id: str) -> GameStatus:
    away_score = (row.get("away_score") or "").strip()
    home_score = (row.get("home_score") or "").strip()
    if bool(away_score) != bool(home_score):
        raise ValueError(f"partial score state for nflverse game {source_game_id}")
    return GameStatus.FINAL if away_score else GameStatus.SCHEDULED


def _required(row: dict[str, str | None], field: str) -> str:
    value = (row.get(field) or "").strip()
    if not value:
        raise ValueError(f"nflverse schedule field {field!r} is required")
    return value


def _parse_int_optional(row: dict[str, str | None], key: str) -> int | None:
    val = (row.get(key) or "").strip()
    return int(val) if val else None


def _parse_float_optional(row: dict[str, str | None], key: str) -> float | None:
    val = (row.get(key) or "").strip()
    return float(val) if val else None


def _parse_int(row: dict[str, str | None], field: str) -> int:
    value = _required(row, field)
    try:
        return int(value)
    except ValueError as error:
        raise ValueError(f"nflverse schedule field {field!r} must be an integer") from error

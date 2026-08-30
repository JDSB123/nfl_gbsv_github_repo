import csv
import io
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
import respx

from gbsv_nfl.domain.models import GameStatus
from gbsv_nfl.providers.nflverse import (
    BRANCH_SOURCE_URL,
    COMMIT_API_URL,
    EXPECTED_COLUMNS,
    NflverseArtifact,
    NflverseSchedules,
    normalize_schedule_csv,
)
from gbsv_nfl.storage.raw import RawObjectStore

TEST_COMMIT = "a" * 40
RETRIEVED_AT = datetime(2026, 8, 14, 23, 45, tzinfo=UTC)


def _csv_payload(*rows: dict[str, str], columns: tuple[str, ...] = EXPECTED_COLUMNS) -> bytes:
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=columns, lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        complete = dict.fromkeys(columns, "")
        complete.update(row)
        writer.writerow(complete)
    return output.getvalue().encode()


def _row(**overrides: str) -> dict[str, str]:
    row = {
        "game_id": "2026_01_DAL_PHI",
        "season": "2026",
        "game_type": "REG",
        "week": "1",
        "gameday": "2026-09-10",
        "weekday": "Thursday",
        "gametime": "20:20",
        "away_team": "DAL",
        "home_team": "PHI",
        "location": "Home",
        "roof": "outdoors",
        "stadium_id": "PHI00",
        "stadium": "Lincoln Financial Field",
        "home_rest": "7",
        "away_rest": "7",
        "div_game": "1",
        "surface": "grass",
        "away_moneyline": "125",
        "home_moneyline": "-145",
    }
    row.update(overrides)
    return row


def _artifact(tmp_path: Path, payload: bytes) -> NflverseArtifact:
    store = RawObjectStore(tmp_path)
    metadata_ref = store.persist("nflverse", [{"sha": TEST_COMMIT}], RETRIEVED_AT)
    csv_ref = store.persist_bytes("nflverse", payload, RETRIEVED_AT, suffix=".csv")
    return NflverseArtifact(
        commit_sha=TEST_COMMIT,
        source_url="test-only-moving-url",
        immutable_url="test-only-immutable-url",
        retrieved_at_utc=RETRIEVED_AT,
        sha256=csv_ref.sha256,
        commit_metadata_ref=metadata_ref,
        csv_ref=csv_ref,
        columns=EXPECTED_COLUMNS,
    )


@respx.mock
def test_fetch_resolves_commit_then_preserves_exact_immutable_csv(tmp_path: Path) -> None:
    payload = _csv_payload(_row())
    metadata_route = respx.get(COMMIT_API_URL).mock(
        return_value=httpx.Response(200, json=[{"sha": TEST_COMMIT}])
    )
    immutable_url = (
        f"https://raw.githubusercontent.com/nflverse/nfldata/{TEST_COMMIT}/data/games.csv"
    )
    csv_route = respx.get(immutable_url).mock(return_value=httpx.Response(200, content=payload))
    store = RawObjectStore(tmp_path)

    result = NflverseSchedules(store).fetch(2026)

    assert metadata_route.called and csv_route.called
    assert result.artifact.immutable_url == immutable_url
    assert store.read_bytes(result.artifact.csv_ref) == payload
    assert store.read(result.artifact.commit_metadata_ref) == [{"sha": TEST_COMMIT}]


@respx.mock
def test_fetch_falls_back_to_raw_master_when_github_api_is_rate_limited(
    tmp_path: Path,
) -> None:
    payload = _csv_payload(_row())
    respx.get(COMMIT_API_URL).mock(return_value=httpx.Response(403, text="rate limit exceeded"))
    csv_route = respx.get(BRANCH_SOURCE_URL).mock(
        return_value=httpx.Response(200, content=payload)
    )
    result = NflverseSchedules(RawObjectStore(tmp_path)).fetch(2026)
    assert csv_route.called
    assert result.artifact.commit_sha == "raw-master-unresolved"
    assert result.artifact.immutable_url == BRANCH_SOURCE_URL
    assert len(result.records) == 1


def test_normalization_preserves_source_time_and_converts_eastern_to_utc(
    tmp_path: Path,
) -> None:
    payload = _csv_payload(
        _row(),
        _row(
            game_id="2026_09_LAR_JAX",
            week="9",
            gameday="2026-11-01",
            gametime="13:00",
            away_team="LA",
            home_team="JAX",
            location="Neutral",
            roof="retractable",
            stadium_id="LON02",
            stadium="Wembley Stadium",
        ),
    )
    records = normalize_schedule_csv(payload, season=2026, artifact=_artifact(tmp_path, payload))

    assert records[0].source_gametime == "20:20"
    assert records[0].source_timezone == "America/New_York"
    assert records[0].game.scheduled_start_utc == datetime(2026, 9, 11, 0, 20, tzinfo=UTC)
    assert records[1].game.scheduled_start_utc == datetime(2026, 11, 1, 18, 0, tzinfo=UTC)
    assert records[1].is_neutral_site is True
    assert records[1].game.home_team_id == "JAX"
    assert records[1].game.away_team_id == "LAR"
    assert records[1].venue_observation.roof == "retractable"


def test_schedule_odds_are_quarantined_and_scores_only_drive_status(tmp_path: Path) -> None:
    payload = _csv_payload(
        _row(away_score="17", home_score="24", away_moneyline="999", spread_line="-3")
    )
    record = normalize_schedule_csv(payload, season=2026, artifact=_artifact(tmp_path, payload))[0]
    assert record.game.status is GameStatus.FINAL
    assert "schedule_odds_fields_excluded_from_direct_quote_models" in record.source_quality_flags
    assert record.away_moneyline == 999


@pytest.mark.parametrize(
    ("columns", "match"),
    [
        (EXPECTED_COLUMNS[:-1], "missing"),
        ((*EXPECTED_COLUMNS, "new_field"), "unexpected"),
        ((EXPECTED_COLUMNS[1], EXPECTED_COLUMNS[0], *EXPECTED_COLUMNS[2:]), "order"),
    ],
)
def test_schema_drift_is_rejected(columns: tuple[str, ...], match: str, tmp_path: Path) -> None:
    payload = _csv_payload(_row(), columns=columns)
    with pytest.raises(ValueError, match=match):
        normalize_schedule_csv(payload, season=2026, artifact=_artifact(tmp_path, payload))


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"gametime": ""}, "gametime"),
        ({"home_team": "UNKNOWN"}, "unknown NFL team"),
        ({"location": "Away"}, "location"),
        ({"roof": "sometimes"}, "roof"),
        ({"away_score": "7", "home_score": ""}, "partial score"),
    ],
)
def test_malformed_schedule_rows_are_quarantined(
    overrides: dict[str, str], match: str, tmp_path: Path
) -> None:
    payload = _csv_payload(_row(**overrides))
    with pytest.raises(ValueError, match=match):
        normalize_schedule_csv(payload, season=2026, artifact=_artifact(tmp_path, payload))


def test_missing_season_is_explicit(tmp_path: Path) -> None:
    payload = _csv_payload(_row())
    with pytest.raises(ValueError, match="no records"):
        normalize_schedule_csv(payload, season=2025, artifact=_artifact(tmp_path, payload))


def test_malformed_commit_metadata_is_rejected(tmp_path: Path) -> None:
    with respx.mock:
        respx.get(COMMIT_API_URL).mock(return_value=httpx.Response(200, json=[{"sha": "bad"}]))
        with pytest.raises(ValueError, match="valid commit SHA"):
            NflverseSchedules(RawObjectStore(tmp_path)).fetch(2026)

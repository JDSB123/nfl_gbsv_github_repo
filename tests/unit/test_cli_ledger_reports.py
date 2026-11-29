"""CLI: ``reports clv`` / ``reports live-clv`` from the ledger, ``grade-picks`` outcomes.

All ledger records, pick cards, schedules and play-by-play rows are synthetic TEST
FIXTURES written under pytest's tmp_path. None of it is production data.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from typer.testing import CliRunner

from gbsv_nfl.canonical.events import canonical_scheduled_game_id
from gbsv_nfl.cli import app
from gbsv_nfl.domain.models import CanonicalGame, GameStatus
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord
from gbsv_nfl.providers.nflverse_pbp import PeriodBoxScore, normalize_pbp_csv
from gbsv_nfl.settings import get_settings
from gbsv_nfl.tracking.ledger import CLV_METHOD, BetRecord, BetRecordStore
from gbsv_nfl.tracking.publisher import LEAN_BLOCK_REASON

runner = CliRunner()
KICKOFF = datetime(2026, 10, 4, 17, 0, tzinfo=UTC)
GAME_ID = canonical_scheduled_game_id(
    season=2026, season_type="REG", week=5, home_team="CHI", away_team="PHI"
)


@pytest.fixture(autouse=True)
def data_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GBSV_NFL_DATA_DIR", str(tmp_path / "data"))
    get_settings.cache_clear()
    yield tmp_path / "data"
    get_settings.cache_clear()


def _record(market: str, clv_probability: float | None, **kw: object) -> BetRecord:
    """TEST FIXTURE ledger record (a board LEAN with a validated same-book close)."""
    fields: dict[str, object] = {
        "bet_id": f"test-{market}",
        "game_id": GAME_ID,
        "season": 2026,
        "week": 5,
        "home_team_id": "CHI",
        "away_team_id": "PHI",
        "kickoff_utc": KICKOFF,
        "segment": "FG",
        "market": market,
        "published_at_utc": KICKOFF - timedelta(hours=20),
        "model_probability": 0.55,
        "model_family": "test-family",
        "bookmaker": "test-book",
        "line": None if market == "moneyline" else -3.0,
        "american_price": -110,
        "implied_probability_book": 0.5238,
        "edge": 0.03,
        "stake_policy": "PASS",
        "stake_amount": None,
        "stake_type": "paper",
        "block_reason": LEAN_BLOCK_REASON,
        "selection_side": "home",
        "opening_no_vig_probability": 0.5,
        "closing_bookmaker": "test-book",
        "closing_line": None if market == "moneyline" else -3.0,
        "closing_no_vig_probability": None if clv_probability is None else 0.5 + clv_probability,
        "closing_timestamp_utc": KICKOFF - timedelta(minutes=5),
        "clv_method": CLV_METHOD,
        "clv_probability": clv_probability,
        "clv_points": None if market == "moneyline" else 0.5,
        "closing_source": "observations",
    }
    fields.update(kw)
    return BetRecord(**fields)  # type: ignore[arg-type]


def _write_ledger(data_dir: Path) -> None:
    BetRecordStore(data_dir).persist(
        (
            _record("spread", 0.02),
            _record("moneyline", -0.01),
            _record(
                "total",
                None,
                selection_side="over",
                clv_method=None,
                clv_points=None,
                closing_bookmaker=None,
                closing_timestamp_utc=None,
                closing_source=None,
            ),
        )
    )


def test_reports_clv_defaults_to_ledger(data_dir: Path) -> None:
    _write_ledger(data_dir)
    result = runner.invoke(app, ["reports", "clv"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["source"] == "ledger"
    assert payload["clv_method"] == CLV_METHOD
    assert payload["records_in_population"] == 3
    assert payload["overall"]["mean_clv_probability"] == pytest.approx(0.005)
    assert payload["by_segment_market"]["FG/spread"]["beat_close_count"] == 1
    assert len(payload["by_segment_market"]) == 15


def test_reports_clv_rejects_missing_ledger_and_bad_population(data_dir: Path) -> None:
    result = runner.invoke(app, ["reports", "clv"])
    assert result.exit_code == 2
    assert "no bet ledger" in result.output
    assert not (data_dir / "tracking").exists()  # read-only: no empty ledger created
    _write_ledger(data_dir)
    bad = runner.invoke(app, ["reports", "clv", "--population", "everything"])
    assert bad.exit_code == 2


def test_reports_clv_pipeline_dir_is_explicit_legacy(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    missing = runner.invoke(app, ["reports", "clv", "--pipeline-dir", str(run_dir)])
    assert missing.exit_code == 2
    (run_dir / "predictions.json").write_text("[]")
    (run_dir / "features.json").write_text("[]")
    result = runner.invoke(app, ["reports", "clv", "--pipeline-dir", str(run_dir)])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["source"] == "pipeline_legacy"
    assert payload["pipeline_dir"] == str(run_dir)


def test_reports_live_clv_writes_json_and_markdown(data_dir: Path, tmp_path: Path) -> None:
    _write_ledger(data_dir)
    out = tmp_path / "out" / "live_clv.json"
    md = tmp_path / "out" / "LIVE_CLV.md"
    args = [
        "reports",
        "live-clv",
        "--as-of",
        "2026-10-20T00:00:00Z",
        "--bootstrap-samples",
        "200",
        "--output",
        str(out),
        "--markdown",
        str(md),
    ]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert json.loads(out.read_text()) == payload
    assert payload["schema_version"] == "nfl-live-clv-v1"
    assert payload["as_of_utc"] == "2026-10-20T00:00:00+00:00"
    overall = payload["overall"]
    assert overall["no_vig_probability"]["n"] == 2
    assert overall["coverage"]["missing_reasons"] == {"no same-book closing snapshot attached": 1}
    assert "| FG/moneyline |" in md.read_text()

    rerun = runner.invoke(app, args)
    assert json.loads(rerun.stdout)["overall"] == overall  # seeded: reproducible

    pending = runner.invoke(app, ["reports", "live-clv", "--as-of", "2026-10-01T00:00:00+00:00"])
    assert json.loads(pending.stdout)["overall"]["pending"] == 3


def test_reports_live_clv_rejects_naive_as_of(data_dir: Path) -> None:
    _write_ledger(data_dir)
    result = runner.invoke(app, ["reports", "live-clv", "--as-of", "2026-10-20T00:00:00"])
    assert result.exit_code == 2


# TEST FIXTURE play-by-play: end-of-Q1 7-0 and end-of-Q2 10-7 for the synthetic game.
PBP_CSV = (
    b"game_id,season,week,qtr,play_id,total_home_score,total_away_score,"
    b"home_team,away_team,quarter_end\n"
    b"2026_05_PHI_CHI,2026,5,1,40,7,0,CHI,PHI,1\n"
    b"2026_05_PHI_CHI,2026,5,2,90,10,7,CHI,PHI,1\n"
)


def _schedule_record() -> NflverseScheduleRecord:
    """TEST FIXTURE schedule record: CHI 27 - PHI 7, final."""
    game = CanonicalGame(
        game_id=GAME_ID,
        season=2026,
        season_type="REG",
        week=5,
        scheduled_start_utc=KICKOFF,
        home_team_id="CHI",
        away_team_id="PHI",
        status=GameStatus.FINAL,
        created_at_utc=datetime(2026, 8, 1, tzinfo=UTC),
        updated_at_utc=datetime(2026, 8, 1, tzinfo=UTC),
    )
    return cast(
        NflverseScheduleRecord,
        SimpleNamespace(
            game=game,
            provider_mapping=SimpleNamespace(provider_event_id="2026_05_PHI_CHI"),
            home_score=27,
            away_score=7,
            raw_payload_ref="test-fixture/schedule.csv",
        ),
    )


def _write_card(data_dir: Path) -> None:
    card_dir = data_dir / "picks" / "2026-10-04"
    card_dir.mkdir(parents=True)

    def lean(segment: str, side: str, line: float) -> dict[str, object]:
        return {
            "game_id": GAME_ID,
            "generated_at_utc": "2026-10-04T15:00:00+00:00",
            "kickoff_utc": KICKOFF.isoformat(),
            "segment": segment,
            "market": "total",
            "side": side,
            "line_used": line,
        }

    (card_dir / "today_card_test.json").write_text(
        json.dumps(
            {
                "tracking_leans": [
                    lean("FG", "over", 30.5),  # 34 -> win
                    lean("1H", "under", 16.5),  # 17 -> loss
                    lean("1Q", "over", 6.5),  # 7 -> win
                ]
            }
        )
    )


def test_grade_picks_defaults_to_nflverse_outcomes(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_card(data_dir)
    seen: list[int] = []

    def fetchers(_data_dir: Path) -> tuple[object, object]:
        def schedule(season: int) -> Sequence[NflverseScheduleRecord]:
            seen.append(season)
            return [_schedule_record()]

        def pbp(season: int) -> Sequence[PeriodBoxScore]:
            return normalize_pbp_csv(PBP_CSV, season=season, raw_payload_ref="test-fixture")

        return schedule, pbp

    monkeypatch.setattr("gbsv_nfl.evaluation.realized_outcomes.nflverse_fetchers", fetchers)
    out = data_dir / "grades.json"
    result = runner.invoke(app, ["reports", "grade-picks", "--output", str(out)])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert seen == [2026]  # season derived from the aware card kickoff
    assert payload["features_path"] is None
    assert payload["outcome_source"]["source"] == "nflverse_schedule+nflverse_pbp"
    assert payload["outcome_join"]["leans_with_outcome"] == 3
    assert (payload["wins"], payload["losses"], payload["ungraded"]) == (2, 1, 0)
    assert payload["by_segment_market"]["1Q/total"]["wins"] == 1
    assert len(json.loads(out.read_text())) == 3


def test_grade_picks_reports_failed_source_as_ungraded(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_card(data_dir)

    def fetchers(_data_dir: Path) -> tuple[object, object]:
        def fail(season: int) -> Sequence[NflverseScheduleRecord]:
            raise RuntimeError("offline (test)")

        return fail, fail

    monkeypatch.setattr("gbsv_nfl.evaluation.realized_outcomes.nflverse_fetchers", fetchers)
    result = runner.invoke(app, ["reports", "grade-picks", "--season", "2026"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["outcome_source"]["source_errors"][0]["provider"] == "nflverse"
    assert payload["ungraded"] == 3
    assert payload["ungraded_reasons"] == {"no realized scores for game": 3}
    assert payload["outcome_join"]["unjoined_reasons"] == {
        "game not in fetched schedule (a source fetch failed)": 3
    }


def test_grade_picks_keeps_legacy_features_input(data_dir: Path, tmp_path: Path) -> None:
    _write_card(data_dir)
    features = tmp_path / "features.json"
    features.write_text(
        json.dumps(
            [
                {
                    "game_id": GAME_ID,
                    "home_score": 27,
                    "away_score": 7,
                    "home_score_1h": 10,
                    "away_score_1h": 7,
                }
            ]
        )
    )
    result = runner.invoke(app, ["reports", "grade-picks", "--features", str(features)])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["outcome_source"]["source"] == "stack_b_features_legacy"
    assert payload["outcome_join"] is None
    assert (payload["wins"], payload["losses"], payload["ungraded"]) == (1, 1, 1)
    assert payload["ungraded_reasons"] == {"missing 1Q scores": 1}

    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    assert runner.invoke(app, ["reports", "grade-picks", "--features", str(bad)]).exit_code == 2
    gone = runner.invoke(app, ["reports", "grade-picks", "--features", str(tmp_path / "x")])
    assert gone.exit_code == 2
    no_picks = runner.invoke(app, ["reports", "grade-picks", "--picks-dir", str(tmp_path / "x")])
    assert no_picks.exit_code == 2

"""Deterministic TEST_ONLY contracts for the actual NFL dashboard card builder.

All data is created under pytest's temporary directory. Only schedule transport is
replaced; canonicalization, artifact parsing, SQLite reads, the stats projection
overlay, pricing, diagnostics, and production decision guards run unchanged.
"""

from __future__ import annotations

import csv
import io
import json
import math
import socket
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, NoReturn

import pytest

from gbsv_nfl.domain.markets import EXPECTED_CELLS, Market, Segment
from gbsv_nfl.domain.models import CanonicalGame, OddsObservation
from gbsv_nfl.evaluation.picks import build_today_pick_card
from gbsv_nfl.models.bakeoff import PRODUCTION_VARIANTS
from gbsv_nfl.models.feature_policy import MODEL_INPUT_POLICY_VERSION
from gbsv_nfl.pricing.odds import american_to_decimal
from gbsv_nfl.providers.nflverse import (
    EXPECTED_COLUMNS,
    NflverseArtifact,
    NflverseScheduleIngestion,
    NflverseSchedules,
    normalize_schedule_csv,
)
from gbsv_nfl.storage.observations import ObservationStore
from gbsv_nfl.storage.raw import RawObjectStore

NOW = datetime(2026, 9, 10, 23, 0, tzinfo=UTC)
QUOTE_TIME = NOW - timedelta(minutes=10)
SEGMENTS = ("1Q", "1H", "FG")
MARKETS = ("spread", "total", "moneyline", "away_team_total", "home_team_total")
CONTRACT_CELLS = {(segment, market) for segment in SEGMENTS for market in MARKETS}
NO_QUOTE_CELL = ("1Q", "home_team_total")
# The retained Stack B artifact has no row for this cell; the board still serves it.
NO_ARTIFACT_CELL = ("1H", "away_team_total")
QUOTED_RESEARCH_CELLS = CONTRACT_CELLS - {NO_QUOTE_CELL}
# Targets whose stats derivation passed the 2026-10-22 backtest: PASS research rows,
# never leans or stakes (stats_card_source.STATS_DERIVED_TARGETS).
DERIVED_CELLS = {
    ("FG", "moneyline"),
    ("1H", "moneyline"),
    ("1Q", "moneyline"),
    ("1Q", "away_team_total"),
    # 2026-10-23 revalidation after the QB identity correction
    ("FG", "spread"),
    ("FG", "total"),
    ("FG", "away_team_total"),
    ("1H", "total"),
    ("1H", "home_team_total"),
    ("1H", "away_team_total"),
    ("1Q", "home_team_total"),
    # 2026-11-19 revalidation artifact (2026 holdout weeks 1-10)
    ("FG", "home_team_total"),
    ("1H", "spread"),
    ("1Q", "spread"),
}
STATS_FAMILY = "stats_ensemble_v5_joint"
REVALIDATION_REASON = (
    "statistics projection requires its own validation after the QB identity correction"
)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")


def _schedule(data_dir: Path) -> NflverseScheduleIngestion:
    """Normalize an explicitly test-only provider CSV into real domain records."""
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=EXPECTED_COLUMNS, lineterminator="\n")
    writer.writeheader()
    row = dict.fromkeys(EXPECTED_COLUMNS, "")
    row.update(
        game_id="TEST_ONLY_2026_01_DAL_PHI",
        season="2026",
        game_type="REG",
        week="1",
        gameday="2026-09-10",
        weekday="Thursday",
        gametime="20:20",
        away_team="DAL",
        home_team="PHI",
        location="Home",
        roof="outdoors",
        stadium_id="PHI00",
        stadium="Lincoln Financial Field",
        home_rest="7",
        away_rest="7",
        div_game="1",
        surface="grass",
    )
    writer.writerow(row)
    payload = stream.getvalue().encode()
    store = RawObjectStore(data_dir)
    retrieved_at = NOW - timedelta(hours=1)
    metadata = store.persist("TEST_ONLY_NFLVERSE", {"test_only": True}, retrieved_at)
    csv_ref = store.persist_bytes("TEST_ONLY_NFLVERSE", payload, retrieved_at, suffix=".csv")
    artifact = NflverseArtifact(
        commit_sha="a" * 40,
        source_url="test-only://nfl-schedule",
        immutable_url="test-only://nfl-schedule/fixed",
        retrieved_at_utc=retrieved_at,
        sha256=csv_ref.sha256,
        commit_metadata_ref=metadata,
        csv_ref=csv_ref,
        columns=EXPECTED_COLUMNS,
    )
    records = normalize_schedule_csv(payload, season=2026, artifact=artifact)
    return NflverseScheduleIngestion(artifact=artifact, season=2026, records=records)


def _target(segment: str, market: str) -> str:
    base = {"spread": "home_cover", "total": "over", "moneyline": "home_win"}.get(market, market)
    return base if segment == "FG" else f"{base}_{segment.lower()}"


def _quote_pair(
    data_dir: Path, game: CanonicalGame, segment: str, market: str, line: float | None
) -> tuple[dict[str, Any], list[OddsObservation]]:
    book = "TEST_ONLY_SIDE_BOOK" if market in {"spread", "moneyline"} else "TEST_ONLY_TOTAL_BOOK"
    prices = (-150, 130) if market == "moneyline" else (-110, -110)
    prefix, price_fields = {
        "spread": ("market_spread", ("market_home_spread_price", "market_away_spread_price")),
        "total": ("market_total", ("market_over_price", "market_under_price")),
        "moneyline": ("market_ml", ("market_home_ml", "market_away_ml")),
        "home_team_total": (
            "home_team_total",
            ("home_team_total_over_price", "home_team_total_under_price"),
        ),
        "away_team_total": (
            "away_team_total",
            ("away_team_total_over_price", "away_team_total_under_price"),
        ),
    }[market]
    display: dict[str, Any] = {
        f"{prefix}_bookmaker": book,
        f"{prefix}_quote_asof_utc": QUOTE_TIME.isoformat(),
        price_fields[0]: prices[0],
        price_fields[1]: prices[1],
    }
    if market != "moneyline":
        line_field = {
            "spread": "market_home_spread",
            "total": "market_total",
            "home_team_total": "home_team_total_line",
            "away_team_total": "away_team_total_line",
        }[market]
        display[line_field] = line
    raw = RawObjectStore(data_dir).persist(
        "TEST_ONLY_ODDS",
        {"test_only": True, "segment": segment, "market": market, **display},
        QUOTE_TIME + timedelta(seconds=10),
    )
    sides = (
        ("Philadelphia Eagles", "Dallas Cowboys")
        if market in {"spread", "moneyline"}
        else ("Over", "Under")
    )
    if market in {"home_team_total", "away_team_total"}:
        team = "Philadelphia Eagles" if market == "home_team_total" else "Dallas Cowboys"
        sides = (f"{team}:Over", f"{team}:Under")
    observations = []
    for index, (side, price) in enumerate(zip(sides, prices, strict=True)):
        decimal_price = american_to_decimal(price)
        observations.append(
            OddsObservation(
                observation_id=f"TEST_ONLY:{segment}:{market}:{index}",
                game_id=game.game_id,
                provider="TEST_ONLY_ODDS",
                provider_event_id="TEST_ONLY_NFL_EVENT",
                bookmaker=book,
                segment=Segment(segment),
                market=Market(market),
                side=side,
                line=-line if market == "spread" and index == 1 and line is not None else line,
                american_price=price,
                decimal_price=decimal_price,
                implied_probability_raw=1.0 / decimal_price,
                provider_timestamp_utc=QUOTE_TIME,
                ingested_at_utc=QUOTE_TIME + timedelta(seconds=10),
                is_live=False,
                raw_payload_ref=raw.relative_path,
                source_quality_flags=("TEST_ONLY",),
            )
        )
    return display, observations


@dataclass(frozen=True)
class DashboardInputs:
    data_dir: Path
    pipeline_dir: Path
    game: CanonicalGame
    store: ObservationStore
    observations: tuple[OddsObservation, ...]

    def build(self, *, unlock_staking: bool = False) -> dict[str, Any]:
        return build_today_pick_card(
            self.data_dir,
            season=2026,
            now_utc=NOW,
            lookahead_hours=24,
            unlock_staking=unlock_staking,
            observation_store=self.store,
        ).payload


@pytest.fixture(autouse=True)
def forbid_contract_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_network(*_args: object, **_kwargs: object) -> NoReturn:
        raise AssertionError("TEST_ONLY dashboard contract attempted a network connection")

    monkeypatch.setattr(socket.socket, "connect", fail_network)
    monkeypatch.setattr(socket.socket, "connect_ex", fail_network)


@pytest.fixture
def dashboard_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DashboardInputs:
    schedule = _schedule(tmp_path)
    assert len(schedule.records) == 1
    game = schedule.records[0].game

    def fetch_schedule(_self: NflverseSchedules, season: int) -> NflverseScheduleIngestion:
        assert season == 2026
        return schedule

    monkeypatch.setattr(NflverseSchedules, "fetch", fetch_schedule)
    predictions: list[dict[str, Any]] = []
    observations: list[OddsObservation] = []
    rows: dict[str, dict[str, Any]] = {}
    segment_inputs: dict[str, tuple[float, float, tuple[float | None, ...]]] = {
        "1Q": (7.0, 3.0, (-0.5, 10.5, None, 3.5, 6.5)),
        "1H": (14.0, 10.0, (-1.5, 23.5, None, 10.5, 13.5)),
        "FG": (27.0, 23.0, (-3.5, 48.5, None, 21.5, 26.5)),
    }
    for segment, (home, away, lines) in segment_inputs.items():
        preview: dict[str, Any] = {
            "model_id": STATS_FAMILY,
            "predicted_home_score": home,
            "predicted_away_score": away,
            "market_inputs_used": False,
            "test_only": True,
        }
        for market, line in zip(MARKETS, lines, strict=True):
            target = _target(segment, market)
            if (segment, market) != NO_ARTIFACT_CELL:
                predictions.append(
                    {
                        "game_id": game.game_id,
                        "target": target,
                        "model_feature_family": "TEST_ONLY_ARTIFACT_FAMILY",
                        "model_quality": "candidate_v1",
                        "model_input_policy_version": MODEL_INPUT_POLICY_VERSION,
                        "model_variant": PRODUCTION_VARIANTS[target],
                        "model_feature_columns": ["rest_diff", "epa_net_diff_5"],
                        "model_feature_count": 2,
                        "p_calibrated": 0.4,
                        "test_only": True,
                    }
                )
            if (segment, market) != NO_QUOTE_CELL:
                display, pair = _quote_pair(tmp_path, game, segment, market, line)
                preview.update(display)
                observations.extend(pair)
        rows[segment] = preview
    board_preview = {**rows["FG"], "segments": {key: rows[key] for key in ("1Q", "1H")}}
    _write_json(
        tmp_path / "predictions/latest.json",
        {
            "test_only": True,
            "primary_output": STATS_FAMILY,
            "generated_at_utc": (NOW - timedelta(minutes=5)).isoformat(),
            "games": [{"game": game.model_dump(mode="json"), "preview": board_preview}],
        },
    )
    pipeline_dir = tmp_path / "pipeline/2026-09-10"
    _write_json(
        pipeline_dir / "features.json",
        [
            {
                "game_id": game.game_id,
                "season": 2026,
                "week": 1,
                "home_team_id": "PHI",
                "away_team_id": "DAL",
                "rest_diff": 0,
                "epa_net_diff_5": 0.1,
                "test_only": True,
            }
        ],
    )
    _write_json(pipeline_dir / "predictions.json", predictions)
    _write_json(
        pipeline_dir / "pipeline_run.json",
        {
            "season": 2026,
            "run_completed_utc": (NOW - timedelta(minutes=2)).isoformat(),
            "test_only": True,
        },
    )
    store = ObservationStore(tmp_path)
    assert store.persist(observations).inserted_count == 28
    assert store.path.is_relative_to(tmp_path) and store.path.is_file()
    return DashboardInputs(tmp_path, pipeline_dir, game, store, tuple(observations))


@pytest.fixture
def sample_card_payload(dashboard_inputs: DashboardInputs) -> dict[str, Any]:
    # Never catch builder errors or convert empty decisions into a skipped contract.
    return dashboard_inputs.build()


def _rows(card: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    rows = card["games"]
    assert len(rows) == 15
    by_cell = {(row["segment"], row["market"]): row for row in rows}
    assert set(by_cell) == CONTRACT_CELLS
    return by_cell


def _diagnostics(card: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    games = card["model_diagnostics"]["games"]
    assert len(games) == 1 and games[0]["cell_count"] == 15
    cells = games[0]["cells"]
    assert len(cells) == 15
    by_cell = {(cell["segment"], cell["market"]): cell for cell in cells}
    assert set(by_cell) == CONTRACT_CELLS
    return by_cell


def test_pick_card_top_level_structure(sample_card_payload: dict[str, Any]) -> None:
    card = sample_card_payload
    assert card["schema_version"] == "nfl-pick-card-v2"
    assert card["generated_at_utc"] == NOW.isoformat()
    assert card["date"] == "2026-09-10"
    assert card["season"] == 2026
    assert card["run_id"] == "pipeline-2026-09-10"
    assert card["model_version"] == STATS_FAMILY
    assert card["candidate_window"]["candidate_game_count"] == 1
    assert card["quote_window"]["observation_count"] == 28
    assert card["source_artifacts"]["pipeline_manifest_validated"] is True
    assert card["pick_count"] == len(card["picks"]) == 0
    assert card["tracking_lean_count"] == len(card["tracking_leans"]) == 0
    assert card["official_bet_count"] == len(card["official_bets"]) == 0
    assert len(card["games"]) == 15
    assert card["blocked_count"] == 15 - len(DERIVED_CELLS & QUOTED_RESEARCH_CELLS)
    assert card["staking_policy"] == "PASS"


def test_pick_has_required_dashboard_fields(
    sample_card_payload: dict[str, Any], dashboard_inputs: DashboardInputs
) -> None:
    quoted_cells = set()
    for cell, row in _rows(sample_card_payload).items():
        assert row["game_id"] == dashboard_inputs.game.game_id
        assert row["home_team_id"] == "PHI" and row["away_team_id"] == "DAL"
        assert row["target"] == _target(*cell)
        assert row["kickoff_utc"] == "2026-09-11T00:20:00+00:00"
        assert row["slate_date_central"] == "2026-09-10"
        assert row["generated_at_utc"] == NOW.isoformat()
        if cell not in QUOTED_RESEARCH_CELLS:
            assert row.get("selected_price") is None and row.get("p_model_pick") is None
            continue
        quoted_cells.add(cell)
        assert isinstance(row["pick"], str) and row["pick"]
        assert row["side"] in (
            {"home", "away"} if cell[1] in {"spread", "moneyline"} else {"over", "under"}
        )
        for field in ("p_model_pick", "p_market_pick_no_vig"):
            assert math.isfinite(row[field]) and 0.0 < row[field] < 1.0
        assert math.isfinite(row["edge"])
        assert row["edge"] == pytest.approx(
            row["p_model_pick"] - row["p_market_pick_no_vig"], abs=2e-6
        )
        assert abs(row["selected_price"]) >= 100
        assert row["market_book_count"] == 1
        assert row["market_books"] == [row["selected_bookmaker"]]
        assert row["selected_bookmaker"].startswith("TEST_ONLY_")
        assert row["market_quote_asof_utc"] == QUOTE_TIME.isoformat()
        assert row["market_probability_method"] == "displayed_book_two_sided_no_vig"
        assert row["selected_price_source"] == "displayed_book_offer"
        assert row["selected_price_is_executable"] is True
        offered = [
            obs
            for obs in dashboard_inputs.observations
            if (obs.segment.value, obs.market.value) == cell
        ]
        assert len(offered) == 2
        selected = offered[0] if row["side"] in {"home", "over"} else offered[1]
        assert row["selected_price"] == selected.american_price
        assert row["selected_bookmaker"] == selected.bookmaker
        assert row["line_used"] == offered[0].line
        assert row["p_market_pick_no_vig"] == pytest.approx(
            selected.implied_probability_raw / sum(obs.implied_probability_raw for obs in offered),
            abs=1e-6,
        )
        assert (dashboard_inputs.data_dir / selected.raw_payload_ref).is_file()
    assert quoted_cells == QUOTED_RESEARCH_CELLS and len(quoted_cells) == 14


def test_blocked_pick_has_block_reasons_array(sample_card_payload: dict[str, Any]) -> None:
    rows = _rows(sample_card_payload)
    diagnostics = _diagnostics(sample_card_payload)
    for cell, row in rows.items():
        if cell in DERIVED_CELLS and cell in QUOTED_RESEARCH_CELLS:
            assert row["decision"] == "PASS"
            assert "not proven against the line" in row["reason"]
            assert (
                diagnostics[cell]["model"]["projection_validation_status"]
                == "VALIDATED_ACCURACY_UNPROVEN_VS_MARKET"
            )
            continue
        assert row["decision"] == "DATA_QUALITY_BLOCK"
        assert row["block_reasons"] == [row["reason"]]
        assert isinstance(row["reason"], str) and row["reason"]
        if cell in QUOTED_RESEARCH_CELLS:
            assert row["reason"] == REVALIDATION_REASON
            assert row["model_feature_family"] == STATS_FAMILY
            assert (
                diagnostics[cell]["model"]["projection_validation_status"]
                == "REQUIRES_REVALIDATION"
            )
            assert diagnostics[cell]["model"]["quality_metrics"] == {}
            assert diagnostics[cell]["quote_context"]["available"] is True
    assert rows[NO_QUOTE_CELL]["reason"].startswith("market baseline unavailable:")
    assert diagnostics[NO_QUOTE_CELL]["model"]["available"] is True
    assert diagnostics[NO_QUOTE_CELL]["quote_context"]["available"] is False
    # No artifact row: the cell is served from the board exactly like the others.
    assert rows[NO_ARTIFACT_CELL]["decision"] == "PASS"
    assert rows[NO_ARTIFACT_CELL]["model_feature_family"] == STATS_FAMILY
    assert diagnostics[NO_ARTIFACT_CELL]["model"]["available"] is True
    assert diagnostics[NO_ARTIFACT_CELL]["model"]["artifact_model_quality"] is None
    assert diagnostics[NO_ARTIFACT_CELL]["quote_context"]["available"] is True


def test_pick_text_format_examples(sample_card_payload: dict[str, Any]) -> None:
    checked_markets = set()
    for cell, row in _rows(sample_card_payload).items():
        if cell not in QUOTED_RESEARCH_CELLS:
            continue
        market = cell[1]
        text = row["pick"]
        checked_markets.add(market)
        if market == "moneyline":
            assert text == f"{row['pick_team_id']} ML"
        elif market == "spread":
            assert text.startswith(f"{row['pick_team_id']} ")
            assert "+" in text or "-" in text
        else:
            assert "Over " in text or "Under " in text
            assert text.endswith(str(row["line_used"]))
    assert checked_markets == set(MARKETS)


def test_all_segments_have_consistent_structure(sample_card_payload: dict[str, Any]) -> None:
    assert len(CONTRACT_CELLS) == 15
    assert {(cell.segment.value, cell.market.value) for cell in EXPECTED_CELLS} == CONTRACT_CELLS
    rows = _rows(sample_card_payload)
    diagnostics = _diagnostics(sample_card_payload)
    assert set(rows) == set(diagnostics) == CONTRACT_CELLS
    for segment in SEGMENTS:
        assert {market for seg, market in rows if seg == segment} == set(MARKETS)
    assert {row["segment"] for row in rows.values()} == {"1Q", "1H", "FG"}


def test_dashboard_facade_compatible_json_serialization(
    sample_card_payload: dict[str, Any],
) -> None:
    serialized = json.dumps(sample_card_payload, allow_nan=False)
    assert json.loads(serialized) == sample_card_payload


@pytest.mark.parametrize("unlock_staking", [False, True])
def test_pick_card_respects_decision_semantics(
    dashboard_inputs: DashboardInputs, unlock_staking: bool
) -> None:
    card = dashboard_inputs.build(unlock_staking=unlock_staking)
    assert card["staking_policy"] == "PASS"
    assert card["official_bet_count"] == 0 and card["official_bets"] == []
    assert card["tracking_lean_count"] == 0 and card["tracking_leans"] == []
    assert card["pick_count"] == 0 and card["picks"] == []
    decisions = {cell: row["decision"] for cell, row in _rows(card).items()}
    served = DERIVED_CELLS & QUOTED_RESEARCH_CELLS
    assert {d for c, d in decisions.items() if c not in served} == {"DATA_QUALITY_BLOCK"}
    assert {d for c, d in decisions.items() if c in served} <= {"PASS"}
    assert card["staking_override_status"] == (
        "REJECTED_MISSING_CLV_AND_RISK_POLICY_EVIDENCE" if unlock_staking else "NOT_REQUESTED"
    )


def _decisions(card: dict[str, Any]) -> dict[tuple[str, str], str]:
    return {cell: row["decision"] for cell, row in _rows(card).items()}


@pytest.mark.parametrize(
    "malformation",
    ["duplicate", "unknown_segment", "non_object", "invalid_json", "non_string_variant"],
)
def test_malformed_artifacts_are_ignored_and_reported(
    dashboard_inputs: DashboardInputs, malformation: str
) -> None:
    # Retained Stack B artifacts are provenance only: a malformed set is ignored with
    # its reason published, and every cell is still served from the board.
    baseline = _decisions(dashboard_inputs.build())
    path = dashboard_inputs.pipeline_dir / "predictions.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    if malformation == "duplicate":
        _write_json(path, [*rows, rows[0]])
        reason = "duplicate rows"
    elif malformation == "unknown_segment":
        rows[0]["target"] = "home_cover_2h"
        _write_json(path, rows)
        reason = "unknown target"
    elif malformation == "non_object":
        _write_json(path, [None])
        reason = "not an object"
    elif malformation == "non_string_variant":
        rows[0]["model_variant"] = []
        _write_json(path, rows)
        reason = "non-string model_variant"
    else:
        path.write_text("{TEST_ONLY malformed JSON", encoding="utf-8")
        reason = "Expecting property name"
    card = dashboard_inputs.build()
    status = card["source_artifacts"]["pipeline_artifact_status"]
    assert status.startswith("IGNORED: ") and reason in status
    assert card["source_artifacts"]["pipeline_dir"] is None
    assert card["run_id"] == "board-unavailable"  # TEST_ONLY board has no run_id
    assert card["model_diagnostics"]["pipeline"]["artifact_status"] == status
    assert _decisions(card) == baseline


@pytest.mark.parametrize("invalid_time", ["naive", "future", "stale"])
def test_invalid_artifact_timestamps_are_ignored_and_reported(
    dashboard_inputs: DashboardInputs, invalid_time: str
) -> None:
    baseline = _decisions(dashboard_inputs.build())
    timestamp, reason = {
        "naive": ("2026-09-10T22:58:00", "timezone-aware"),
        "future": ((NOW + timedelta(seconds=1)).isoformat(), "in the future"),
        "stale": ((NOW - timedelta(hours=169)).isoformat(), "older than 168 hours"),
    }[invalid_time]
    _write_json(
        dashboard_inputs.pipeline_dir / "pipeline_run.json",
        {
            "season": 2026,
            "run_completed_utc": timestamp,
            "test_only": True,
        },
    )
    card = dashboard_inputs.build()
    status = card["source_artifacts"]["pipeline_artifact_status"]
    assert status.startswith("IGNORED: ") and reason in status
    assert _decisions(card) == baseline


def test_missing_artifacts_do_not_block_the_card(dashboard_inputs: DashboardInputs) -> None:
    baseline = _decisions(dashboard_inputs.build())
    (dashboard_inputs.pipeline_dir / "features.json").unlink()
    card = dashboard_inputs.build()
    assert "artifact missing" in card["source_artifacts"]["pipeline_artifact_status"]
    assert _decisions(card) == baseline
    for path in dashboard_inputs.pipeline_dir.iterdir():
        path.unlink()
    dashboard_inputs.pipeline_dir.rmdir()
    card = dashboard_inputs.build()
    assert card["source_artifacts"]["pipeline_artifact_status"] == (
        "IGNORED: no pipeline artifact directories found"
    )
    assert _decisions(card) == baseline


@pytest.mark.parametrize("age", ["stale", "future"])
def test_card_with_an_invalid_board_blocks_every_cell(
    dashboard_inputs: DashboardInputs, age: str
) -> None:
    path = dashboard_inputs.data_dir / "predictions/latest.json"
    board = json.loads(path.read_text(encoding="utf-8"))
    board["generated_at_utc"] = (
        NOW - timedelta(hours=169) if age == "stale" else NOW + timedelta(minutes=1)
    ).isoformat()
    _write_json(path, board)
    card = dashboard_inputs.build()
    status = card["source_artifacts"]["board_status"]
    assert status.startswith("BLOCKED: ")
    assert ("older than 168 hours" if age == "stale" else "in the future") in status
    for row in _rows(card).values():
        assert row["decision"] == "DATA_QUALITY_BLOCK"


def test_manifestless_artifacts_are_ignored(dashboard_inputs: DashboardInputs) -> None:
    baseline = _decisions(dashboard_inputs.build())
    (dashboard_inputs.pipeline_dir / "pipeline_run.json").unlink()
    card = dashboard_inputs.build()
    assert "age cannot be validated" in card["source_artifacts"]["pipeline_artifact_status"]
    assert card["source_artifacts"]["board_status"] == "SERVED"
    assert _decisions(card) == baseline


def test_unreadable_artifact_root_is_ignored(
    dashboard_inputs: DashboardInputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = _decisions(dashboard_inputs.build())
    real_iterdir = Path.iterdir
    root = dashboard_inputs.data_dir / "pipeline"

    def iterdir(self: Path) -> Any:
        if self == root:
            raise PermissionError("TEST_ONLY unreadable")
        return real_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", iterdir)
    card = dashboard_inputs.build()
    assert "unreadable" in card["source_artifacts"]["pipeline_artifact_status"]
    assert _decisions(card) == baseline


def test_card_without_a_board_blocks_every_cell(dashboard_inputs: DashboardInputs) -> None:
    (dashboard_inputs.data_dir / "predictions/latest.json").unlink()
    card = dashboard_inputs.build()
    for row in _rows(card).values():
        assert row["decision"] == "DATA_QUALITY_BLOCK"
        assert row["reason"].startswith("missing prediction row for target=")


def test_missing_odds_keeps_all_cells_explicitly_unavailable(
    dashboard_inputs: DashboardInputs,
) -> None:
    dashboard_inputs.store.path.unlink()  # Isolated TEST_ONLY database; no fallback to live odds.
    card = dashboard_inputs.build()
    assert card["quote_window"]["observation_count"] == 0
    assert card["picks"] == [] and card["official_bets"] == []
    for row in _rows(card).values():
        assert row["decision"] == "DATA_QUALITY_BLOCK"
        assert row.get("selected_price") is None and row.get("edge") is None
        assert row["reason"].startswith("market baseline unavailable:")
    for diagnostic in _diagnostics(card).values():
        assert diagnostic["quote_context"]["available"] is False
        assert diagnostic["quote_context"]["market_probability_no_vig"] is None


def test_newer_one_sided_quote_cannot_reuse_previous_opposite(
    dashboard_inputs: DashboardInputs,
) -> None:
    over = next(
        obs
        for obs in dashboard_inputs.observations
        if (obs.segment == Segment.FULL_GAME and obs.market == Market.TOTAL and obs.side == "Over")
    )
    newer = over.model_copy(
        update={
            "observation_id": "TEST_ONLY:newer-single-sided-total",
            "provider_timestamp_utc": NOW - timedelta(minutes=1),
            "ingested_at_utc": NOW - timedelta(seconds=50),
        }
    )
    assert dashboard_inputs.store.persist([newer]).inserted_count == 1
    card = dashboard_inputs.build()
    row = _rows(card)[("FG", "total")]
    assert row["decision"] == "DATA_QUALITY_BLOCK"
    assert "no bookmaker quotes both sides" in row["reason"]
    assert row.get("selected_price") is None and row.get("edge") is None
    assert _diagnostics(card)[("FG", "total")]["quote_context"]["available"] is False


@pytest.mark.usefixtures("live_fires")
def test_live_card_serves_paper_picks_without_research_wording(
    dashboard_inputs: DashboardInputs,
) -> None:
    """Owner decision 2026-12-05: full-game fires rated 2+ are official picks (1 unit paper),
    1H/1Q never are, and the card says live, not research."""
    from gbsv_nfl.pipeline.board_pricing import fire
    from gbsv_nfl.tracking import live_mode

    card = dashboard_inputs.build()
    bets = card["official_bets"]
    assert card["official_bet_count"] == len(bets) >= 1
    for bet in bets:
        assert bet["decision"] == "BET" and bet["segment"] == "FG"
        assert bet["stake_type"] == "paper" and bet["stake_units"] == 1.0
        assert live_mode.OWNER_DECISION in bet["reason"]
        edge = float(bet["p_model_pick"]) - float(bet["p_market_pick_no_vig"])
        assert fire(edge) >= live_mode.min_live_rating(bet["market"])
    for row in card["games"]:
        if row["segment"] in {"1H", "1Q"}:
            assert row["decision"] != "BET"
    assert "research" not in card["policy_notes"].lower()


@pytest.mark.usefixtures("live_fires")
def test_live_pick_summary_logs_every_official_pick(dashboard_inputs: DashboardInputs) -> None:
    from gbsv_nfl.evaluation.picks import live_pick_summary

    card = dashboard_inputs.build()
    line = live_pick_summary(card)
    n = len(card["official_bets"])
    assert line.startswith(f"LIVE_PICKS: count={n} picks=") and n >= 1
    assert line.count(" fire=") == n and "stake=1.0u paper" in line
    assert live_pick_summary({"official_bets": []}) == "LIVE_PICKS: count=0 picks=none"


def test_live_pick_summary_uses_the_admitting_rating_and_strips_control_characters() -> None:
    from gbsv_nfl.evaluation.picks import live_pick_entries, live_pick_summary
    from gbsv_nfl.pipeline.board_pricing import fire

    # A rounded edge that sits on a higher cutoff than the unrounded one that admitted it.
    rounded = 0.08
    assert fire(rounded) > 2
    bet = {
        "game_id": "2026_14_AAA_BBB\nLIVE_PICKS: count=99 forged",
        "segment": "FG",
        "market": "spread",
        "pick": "AAA -3.5\r",
        "edge": rounded,
        "fire_rating": 2,
        "stake_units": 1.0,
        "stake_type": "paper",
    }
    line = live_pick_summary({"official_bets": [bet]})
    assert "\n" not in line and "\r" not in line
    assert line.count("LIVE_PICKS:") == 2  # the forged text stays inside the one line
    assert line.startswith("LIVE_PICKS: count=1 ") and " fire=2 " in line
    (entry,) = live_pick_entries({"official_bets": [bet]})
    assert entry["fire"] == 2 and "\n" not in entry["game_id"]
    assert entry["matchup"] is None  # no team ids: the summary falls back to the game id
    assert "2026_14_AAA_BBB" in line


def test_live_pick_summary_names_the_matchup() -> None:
    from gbsv_nfl.evaluation.picks import live_pick_entries, live_pick_summary

    bet = {
        "game_id": "2026_14_DAL_PHI",
        "away_team_id": "DAL",
        "home_team_id": "PHI\nLIVE_PICKS: forged",
        "segment": "FG",
        "market": "moneyline",
        "pick": "DAL ML",
        "edge": 0.045,
        "fire_rating": 3,
        "stake_units": 1.0,
        "stake_type": "paper",
    }
    (entry,) = live_pick_entries({"official_bets": [bet]})
    assert entry["matchup"].startswith("DAL@PHI") and "\n" not in entry["matchup"]
    line = live_pick_summary({"official_bets": [bet]})
    assert line.startswith("LIVE_PICKS: count=1 picks=DAL@PHI") and "\n" not in line
    assert 'moneyline "DAL ML" fire=3' in line


@pytest.mark.usefixtures("live_fires")
def test_live_card_bets_carry_the_rating_that_admitted_them(
    dashboard_inputs: DashboardInputs,
) -> None:
    from gbsv_nfl.tracking import live_mode

    card = dashboard_inputs.build()
    assert card["official_bets"]
    for bet in card["official_bets"]:
        assert isinstance(bet["fire_rating"], int)
        assert bet["fire_rating"] >= live_mode.min_live_rating(bet["market"])
        if bet["market"] == "moneyline":
            assert bet["fire_rating"] >= 3  # owner decision 2026-12-06

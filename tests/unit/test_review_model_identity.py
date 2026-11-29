"""Review regressions using isolated, synthetic test-only players and observations."""

from __future__ import annotations

import runpy
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from gbsv_nfl.evaluation.stats_card_source import overlay_stats_predictions
from gbsv_nfl.models import learners, stats_qb_adjust, total_recal
from gbsv_nfl.models.qb_identity import QB_IDENTITY_VERSION, QbIdentityIndex
from gbsv_nfl.models.stats_ensemble import GameRow, _qb_ratings, attach_market_comparison, predict
from gbsv_nfl.models.stats_joint import (
    QB_EPA_MISSING,
    JointInputs,
    qb_change_flags,
    qb_epa_by_name,
    qbr_trailing,
)
from gbsv_nfl.providers import nflverse_pbp_efficiency, nflverse_qb_context
from gbsv_nfl.providers.nflverse_pbp_efficiency import (
    QbGameEfficiency,
    TeamGameEfficiency,
    UnitGameEfficiency,
    aggregate_pbp_all,
)
from gbsv_nfl.providers.nflverse_qb_context import parse_qbr_csv
from gbsv_nfl.storage.raw import RawObjectStore


def test_same_surname_qbs_keep_separate_epa_and_recency_values() -> None:
    rows = [
        QbGameEfficiency(2026, 1, "AAA", "J.Allen", 30.0, 100),
        QbGameEfficiency(2026, 1, "BBB", "K.Allen", -30.0, 100),
        QbGameEfficiency(2026, 1, "CCC", "D.Jones", 20.0, 100),
        QbGameEfficiency(2026, 1, "DDD", "M.Jones", -20.0, 100),
    ]
    wi = {(2026, 1): 1, (2026, 2): 2}
    trailing = qb_epa_by_name(iter(rows), wi, 2)
    recency = stats_qb_adjust.qb_value_fn(iter(rows), wi, 2, 16)
    for positive, negative, epa in (
        ("Josh Allen", "Kyle Allen", 30.0),
        ("Daniel Jones", "Mac Jones", 20.0),
    ):
        assert trailing(positive) == pytest.approx(epa / 250)
        assert trailing(negative) == pytest.approx(-epa / 250)
        assert recency(positive) > recency(negative)
    assert trailing("Allen") == QB_EPA_MISSING
    assert trailing(None) == QB_EPA_MISSING
    surname_only = [QbGameEfficiency(2026, 1, "AAA", "Allen", 30.0, 100)]
    assert qb_epa_by_name(surname_only, wi, 2)("Allen") == QB_EPA_MISSING


def test_ids_separate_identical_names_and_ambiguous_initials() -> None:
    rows = [
        QbGameEfficiency(2026, 1, "AAA", "J.Smith", 20.0, 50, "test-john"),
        QbGameEfficiency(2026, 1, "BBB", "J.Smith", -20.0, 50, "test-jack"),
        # No identity can safely attribute this initial-only observation.
        QbGameEfficiency(2026, 1, "AAA", "J.Smith", 5000.0, 50),
    ]
    identity = QbIdentityIndex(
        [("John Smith", "test-john"), ("Jack Smith", "test-jack")]
        + [(q.passer, q.passer_id) for q in rows]
    )
    wi = {(2026, 1): 1, (2026, 2): 2}
    trailing = qb_epa_by_name(rows, wi, 2, identity=identity)
    assert trailing("John Smith") == pytest.approx(0.1)
    assert trailing("Jack Smith") == pytest.approx(-0.1)
    assert trailing("J.Smith") == QB_EPA_MISSING
    assert trailing(None, "test-john") == pytest.approx(0.1)
    assert identity.describe("J.Smith")["method"] == "unresolved"
    assert identity.resolve("James Smith") is None

    duplicate_full_name = QbIdentityIndex(
        [("Test Person", "test-one"), ("Test Person", "test-two")]
    )
    assert duplicate_full_name.resolve("Test Person") is None
    assert duplicate_full_name.resolve("Test Person", "test-one") == "gsis:test-one"


def test_full_names_do_not_collapse_and_unique_suffix_aliases_resolve() -> None:
    index = QbIdentityIndex(
        [("John Smith", None), ("Jack Smith", None), ("M.Penix Jr.", "test-penix")]
    )
    assert index.resolve("John Smith") != index.resolve("Jack Smith")
    assert index.resolve("J.Smith") is None
    assert index.resolve("Michael Penix Jr.") == "gsis:test-penix"
    assert index.resolve("Penix") is None
    assert index.resolve(None, "NA") is None
    # Full names that share a provider's initial-only ID cannot both be assigned to it.
    ambiguous = QbIdentityIndex(
        [("J.Smith", "test-id"), ("John Smith", None), ("Jack Smith", None)]
    )
    assert ambiguous.resolve("John Smith") != ambiguous.resolve("Jack Smith")
    assert ambiguous.resolve("J.Smith") is None


def test_future_identity_rows_do_not_change_prior_qb_features() -> None:
    prior = [QbGameEfficiency(2026, 1, "AAA", "J.Test", 20.0, 50, "test-one")]
    future = QbGameEfficiency(2026, 3, "BBB", "J.Test", -1000.0, 50, "test-two")
    wi = {(2026, 1): 1, (2026, 2): 2, (2026, 3): 3}
    for source in (prior, [*prior, future]):
        assert qb_epa_by_name(source, wi, 2)("John Test") == pytest.approx(0.1)
        assert stats_qb_adjust.qb_value_fn(source, wi, 2, 16)("John Test") == pytest.approx(0.175)


def test_backup_counts_and_starter_changes_follow_ids() -> None:
    history = [
        GameRow(
            f"test-{week}",
            2026,
            week,
            "AAA",
            "BBB",
            21,
            17,
            home_qb="Josh Allen",
            away_qb="Other Player",
            home_qb_id="test-josh",
        )
        for week in range(1, 13)
    ]
    history.append(
        replace(history[-1], game_id="test-backup", home_qb="Kyle Allen", home_qb_id="test-kyle")
    )
    backup = stats_qb_adjust.backup_fn(history)
    assert backup("AAA", "Kyle Allen", "test-kyle") == 1.0
    assert backup("AAA", "Josh Allen", "test-josh") == 0.0
    same = replace(history[0], game_id="same", home_qb="J.Allen", home_score=None)
    changed = replace(same, game_id="changed", home_qb_id="test-new")
    flags, _ = qb_change_flags(history[:6], [same, changed])
    assert flags["same"][0] == 0
    assert flags["changed"][0] == 1


def test_pbp_aggregation_preserves_ids_and_combines_same_id_aliases() -> None:
    payload = (
        b"season,week,posteam,defteam,play_type,epa,success,passer_player_name,"
        b"passer_player_id,qb_epa,qb_dropback\n"
        b"2026,1,AAA,BBB,pass,1,1,J.Smith,test-one,1,1\n"
        b"2026,1,AAA,BBB,pass,2,1,John Smith,test-one,2,1\n"
        b"2026,1,AAA,BBB,pass,-2,0,J.Smith,test-two,-2,1\n"
        b"2026,1,AAA,BBB,pass,3,1,,test-three,3,1\n"
    )
    _, qbs, _ = aggregate_pbp_all(payload)
    by_id = {q.passer_id: q for q in qbs}
    assert set(by_id) == {"test-one", "test-two", "test-three"}
    assert by_id["test-one"].qb_epa_sum == 3.0
    assert by_id["test-one"].dropbacks == 2
    assert by_id["test-two"].qb_epa_sum == -2.0
    assert by_id["test-three"].passer == ""


def test_team_qb_fallback_keeps_shared_provider_names_separate() -> None:
    qbs = [
        QbGameEfficiency(2026, 1, "AAA", "J.Smith", 30.0, 100, "test-one"),
        QbGameEfficiency(2026, 1, "BBB", "J.Smith", -30.0, 100, "test-two"),
    ]
    ratings = _qb_ratings(qbs, {(2026, 1): 1, (2026, 2): 2}, 2)
    assert ratings == {"AAA": pytest.approx(0.12), "BBB": pytest.approx(-0.12)}


def test_qbr_retains_full_identity_across_teams_and_same_team() -> None:
    payload = (
        b"season,season_type,game_week,team_abb,name_display,qbr_total,qb_plays\n"
        b"2026,Regular,1,AAA,Daniel Jones,90,100\n"
        b"2026,Regular,1,AAA,Mac Jones,10,100\n"
    )
    qbr = parse_qbr_csv(payload)
    assert {r.name_key for r in qbr} == {"danieljones", "macjones"}
    value = qbr_trailing(qbr, {(2026, 1): 1, (2026, 2): 2}, 2)
    assert value("AAA", "Daniel Jones") == pytest.approx(66.0)
    assert value("AAA", "Mac Jones") == pytest.approx(34.0)
    assert value("NEW", "Daniel Jones") == pytest.approx(66.0)
    assert value("NEW", "Jones") == 50.0


def test_identity_change_invalidates_provider_aggregates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    names: list[str] = []

    def cached(name: str, *_args: Any, **_kwargs: Any) -> Any:
        names.append(name)
        return [[], [], []] if name.startswith("pbp_") else []

    monkeypatch.setattr(nflverse_pbp_efficiency, "cached_aggregate", cached)
    monkeypatch.setattr(nflverse_qb_context, "cached_aggregate", cached)
    store = RawObjectStore(tmp_path)
    nflverse_pbp_efficiency.NflversePbpEfficiency(store).fetch_all(2026)
    nflverse_qb_context.NflverseQbContext(store).qbr(2024)
    assert names == ["pbp_units_v4_rzdrives", "qbr_week_v2_full_names"]


@pytest.mark.parametrize(
    ("learner", "estimator_name"),
    [(learners.ELASTIC_NET, "ElasticNetCV"), (learners.GBM_FULL, "HistGradientBoostingRegressor")],
)
def test_requested_learner_constructs_its_own_estimator(
    learner: str, estimator_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    actual: list[str] = []
    for name in ("ElasticNetCV", "HistGradientBoostingRegressor"):
        constructor = getattr(learners, name)

        def tracked(*args: Any, _name: str = name, _ctor: Any = constructor, **kwargs: Any) -> Any:
            actual.append(_name)
            return _ctor(*args, **kwargs)

        monkeypatch.setattr(learners, name, tracked)
    rng = np.random.default_rng(20261019)
    x = pd.DataFrame(rng.normal(size=(90, 4)), columns=list("abcd"))
    y = pd.Series(3 * x["a"] - x["b"] + rng.normal(scale=0.2, size=90))
    fitted = learners.fit_regressor(
        learner, x.iloc[:80], y.iloc[:80], x.iloc[80:], sample_weight=np.ones(80)
    )
    assert actual == [estimator_name]
    assert fitted.learner == learner
    assert len(fitted.mu_test) == 10
    if learner == learners.ELASTIC_NET:
        assert "l1_ratio" in fitted.details and "alpha" in fitted.details
        assert "sigma_method" not in fitted.details


def test_old_prediction_residual_seed_cannot_recalibrate_corrected_identity() -> None:
    residuals = [(2026, 1, 10, 100.0)]
    assert total_recal.offset(2026, 2, residuals, identity_version=QB_IDENTITY_VERSION) == 0.0
    assert (
        total_recal.offset(
            2026,
            2,
            residuals,
            identity_version=QB_IDENTITY_VERSION,
            residual_identity_version=QB_IDENTITY_VERSION,
        )
        > 0.0
    )


def test_research_replay_keeps_history_ids_but_hides_unknown_target_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "src"))
    replay = runpy.run_path(str(root / "scripts/research/score_gap/backtest_joint.py"))
    source = SimpleNamespace(
        game_id="test-game",
        season=2026,
        week=1,
        home_team="AAA",
        away_team="BBB",
        home_score=24,
        away_score=17,
        result=7,
        home_rest=7,
        away_rest=7,
        location="Home",
        roof="outdoors",
        temp=70,
        wind=5,
        home_qb_name="John Player",
        away_qb_name="Jack Player",
        home_qb_id="test-home",
        away_qb_id="test-away",
        div_game=0,
        gameday="2026-09-10",
        stadium_id="test-venue",
    )
    history = replay["row"](source)
    target = replay["row"](source, blind=True)
    assert (history.home_qb_id, history.away_qb_id) == ("test-home", "test-away")
    assert target.home_qb is None and target.home_qb_id is None
    assert target.away_qb is None and target.away_qb_id is None


@pytest.mark.usefixtures("pre_shrink_calibration")
def test_market_fields_do_not_enter_stats_scores_but_change_pricing() -> None:
    from gbsv_nfl.pipeline.board import _to_rows
    from gbsv_nfl.pipeline.board_preview import build_game_preview

    record = SimpleNamespace(
        game=SimpleNamespace(
            game_id="target",
            season=2026,
            week=8,
            home_team_id="AAA",
            away_team_id="BBB",
            scheduled_start_utc=datetime(2026, 10, 25, tzinfo=UTC),
        ),
        home_score=None,
        away_score=None,
        home_rest=7,
        away_rest=7,
        is_neutral_site=False,
        temp=70,
        wind=5,
        venue_observation=SimpleNamespace(roof=None, source_venue_id=None),
        home_qb_name="Josh Allen",
        away_qb_name="Kyle Allen",
        home_qb_id="test-josh",
        away_qb_id="test-kyle",
        spread_line=3,
        total_line=42,
        home_moneyline=-150,
        away_moneyline=130,
    )
    first = _to_rows([record])
    record.spread_line, record.total_line = -14, 70
    record.home_moneyline, record.away_moneyline = 250, -300
    second = _to_rows([record])
    assert first == second
    assert first[0].home_qb_id == "test-josh"
    history = [GameRow(f"hist-{w}", 2026, w, "AAA", "BBB", 24 + w, 17) for w in range(1, 8)]
    p1 = predict(first, history, sims=200)[0]
    p2 = predict(second, history, sims=200)[0]
    assert p1["ensemble"] == p2["ensemble"]
    assert p1["market_inputs_used"] is False
    compared1 = attach_market_comparison(p1, -3, 42)
    compared2 = attach_market_comparison(p2, 14, 70)
    assert compared1["ensemble"] == compared2["ensemble"]
    assert compared1["market_comparison"] != compared2["market_comparison"]
    game = {"game_id": "target", "home_team_id": "AAA", "away_team_id": "BBB"}
    cells = [
        {
            "segment": "FG",
            "market": "spread",
            "line": -3,
            "american_price": -110,
            "opposite_american_price": -110,
        }
    ]
    v1 = build_game_preview(game, cells, p1)
    cells[0]["american_price"], cells[0]["opposite_american_price"] = -300, 250
    v2 = build_game_preview(game, cells, p1)
    assert v1["predicted_home_score"] == v2["predicted_home_score"]
    assert v1["predicted_away_score"] == v2["predicted_away_score"]
    assert v1["home_cover_edge_prob"] != v2["home_cover_edge_prob"]


def test_card_uses_stats_projection_and_has_no_market_model_fallback() -> None:
    artifact = {"test": {"home_win": {"p_calibrated": 0.99, "model_quality": "test-only"}}}
    assert overlay_stats_predictions(artifact, {}, ["test"]) == {"test": {}}
    board = {
        "games": [
            {
                "game": {"game_id": "test"},
                "preview": {
                    "predicted_home_score": 24.0,
                    "predicted_away_score": 20.0,
                    "home_win_prob": 0.61,
                    "model_id": "stats_ensemble_v5_joint",
                },
            }
        ]
    }
    result = overlay_stats_predictions(artifact, board, ["test"])["test"]["home_win"]
    # FG card prob is exactly the board's stats-only calibrated prob (no market fallback)
    assert result["p_calibrated"] == 0.61
    assert result["probability_method"] == "board_calibrated_home_win_prob"
    assert result["projection_source"] == "board_stats_ensemble"
    board["games"][0]["preview"]["predicted_home_score"] = None  # type: ignore[index]
    assert overlay_stats_predictions(artifact, board, ["test"]) == {"test": {}}


def test_joint_model_tracks_ids_and_does_not_reuse_replaced_starter_id() -> None:
    history: list[GameRow] = []
    team_eff: list[TeamGameEfficiency] = []
    qb_eff: list[QbGameEfficiency] = []
    units: list[UnitGameEfficiency] = []
    # Synthetic small league: enough completed observations for the unit model.
    names = {"AAA": "John Player", "BBB": "Jack Player", "CCC": "Casey Three", "DDD": "Drew Four"}
    ids = {team: f"test-{team}" for team in names}
    opponents = {"AAA": "BBB", "BBB": "AAA", "CCC": "DDD", "DDD": "CCC"}
    for week in range(1, 29):
        for home, away in (("AAA", "BBB"), ("CCC", "DDD")):
            history.append(
                GameRow(
                    f"test-{week}-{home}",
                    2026,
                    week,
                    home,
                    away,
                    24,
                    17,
                    home_qb=names[home],
                    away_qb=names[away],
                    home_qb_id=ids[home],
                    away_qb_id=ids[away],
                )
            )
        for team, opponent in opponents.items():
            epa = 0.2 if team == "AAA" else -0.1
            team_eff.append(TeamGameEfficiency(2026, week, team, opponent, epa, 0.45, 60))
            qb_eff.append(
                QbGameEfficiency(
                    2026,
                    week,
                    team,
                    "J.Player" if team in {"AAA", "BBB"} else names[team],
                    epa * 35,
                    35,
                    ids[team],
                )
            )
            units.append(
                UnitGameEfficiency(
                    2026,
                    week,
                    team,
                    opponent,
                    epa,
                    0.45,
                    epa,
                    epa,
                    0.1,
                    0.02,
                    0.06,
                    0.4,
                    0.5,
                    0.0,
                )
            )
    qb_eff.append(QbGameEfficiency(2026, 28, "AAA", "K.Backup", -8.0, 35, "test-backup"))
    target = GameRow(
        "test-target",
        2026,
        29,
        "AAA",
        "BBB",
        home_qb=names["AAA"],
        away_qb=names["BBB"],
        home_qb_id=ids["AAA"],
        away_qb_id=ids["BBB"],
    )
    result = predict(
        [target], history, sims=20, team_eff=team_eff, qb_eff=qb_eff, joint=JointInputs(units=units)
    )[0]["components"]["joint"]
    assert result["qb_identity"][0]["identity_key"] == "gsis:test-AAA"
    assert result["qb_identity"][1]["identity_key"] == "gsis:test-BBB"
    assert result["features"]["qb_epa_d"] > 0.0
    assert result["qb_identity_version"] == QB_IDENTITY_VERSION
    assert result["total_recal"]["status"] == "UNAVAILABLE_INCOMPATIBLE_QB_IDENTITY"
    assert result["total_recal"]["offset"] == 0.0
    hurt = predict(
        [target],
        history,
        sims=20,
        team_eff=team_eff,
        qb_eff=qb_eff,
        joint=JointInputs(
            units=units,
            qb_out={"AAA": frozenset({"johnplayer"})},
            depth_qbs={"AAA": ("John Player", "Kelly Backup")},
        ),
    )
    assert hurt[0]["components"]["joint"]["qb_identity"][0]["identity_key"] == "gsis:test-backup"
    id_only = predict(
        [replace(target, home_qb=None, home_qb_id="test-backup")],
        history,
        sims=20,
        team_eff=team_eff,
        qb_eff=qb_eff,
        joint=JointInputs(units=units, qb_out={"AAA": frozenset({"johnplayer"})}),
    )[0]["components"]["joint"]
    assert id_only["qb_names"][0] is None
    assert id_only["qb_identity"][0]["identity_key"] == "gsis:test-backup"

"""The refit gate scores what serving serves (review of #18); SYNTHETIC TEST-ONLY fixtures."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
import pytest
import synthetic_refit_data as syn
from pydantic import ValidationError

from gbsv_nfl.models import coefficient_registry as reg
from gbsv_nfl.models import model_fixes_round2 as mf
from gbsv_nfl.models import refit_common, refit_job, segment_scores, stats_residual

NOW = datetime(2026, 12, 1, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _restore(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("GBSV_ROSTER_STRENGTH_ENABLED", "0")
    yield
    reg.restore_baseline()
    reg.RUNTIME.reset()


def _build(inputs: refit_job.RefitInputs | None = None) -> tuple[reg.CoefficientSet, Any]:
    base = reg.baseline_set()
    return refit_job.build_candidate(
        inputs or syn.build(),
        base,
        reg.sha256_hex(reg.canonical_bytes(base)),
        now=NOW,
        protocol=syn.TEST_PROTOCOL,
    )


# --- finding 1: segment ridge scored exactly as served -------------------------------------


def _outcomes(inputs: refit_job.RefitInputs) -> pd.DataFrame:
    games = refit_job.cut_games(inputs.games, inputs.cutoff)
    return refit_common.segment_outcomes(
        inputs.segment_rows, games, list(range(2015, 2023)), allow_extra_pbp=(2022,)
    )


def _production(rows: list[Any], outcomes: pd.DataFrame) -> dict[tuple[str, int], float]:
    out: dict[tuple[str, int], float] = {}
    for g in outcomes[outcomes["season"] >= 2021].itertuples(index=False):
        pts = segment_scores.predict_segment_scores(rows, g.home, g.away, g.gameday)
        if pts:
            out[(str(g.game_id), 1)], out[(str(g.game_id), 0)] = pts["1h"]
    return out


def test_ridge_scoring_matches_serving_with_fallback_means_and_floor() -> None:
    inputs = syn.build()
    rows = list(inputs.segment_rows)
    # ARI never observed ``passr`` before 2021: serving falls back to the set's raw_means.
    j = 3 + list(segment_scores.VARS).index("passr")
    rows = [
        tuple(
            None if (r[2] == "ARI" and i == j and str(r[1]) < "2021") else v
            for i, v in enumerate(r)
        )
        for r in rows
    ]
    outcomes = _outcomes(inputs)
    hold = outcomes[outcomes["season"] >= 2021]
    group = reg.baseline_set().groups.segment_scores
    design, preds = refit_job._ridge_preds(rows, hold, group)
    mine = refit_job._by_row(design, preds["h1"])
    served = _production(rows, outcomes)
    assert mine.keys() == served.keys() and len(mine) > 400
    assert max(abs(mine[k] - served[k]) for k in mine) < 1e-9
    # A block that predicts below zero is floored at 0 by both paths.
    body = group.model_dump(mode="json")
    body["segments"]["h1"]["intercept"] = -50.0
    low = reg.SegmentScoresGroup.model_validate(body)
    design, preds = refit_job._ridge_preds(rows, hold, low)
    assert float(np.min(preds["h1"])) == 0.0
    groups = reg.baseline_set().groups.model_dump(mode="json")
    groups["segment_scores"] = body
    reg.install(reg.CoefficientGroups.model_validate(groups))
    floored = _production(rows, outcomes)
    assert set(floored.values()) == {0.0}


# --- finding 2: downstream serving stages -----------------------------------------------------


def test_served_projection_applies_residuals_and_public_rounding() -> None:
    inputs = syn.build()
    frame = inputs.replay.head(30)
    base = reg.baseline_set().groups
    margin, total = refit_job.project(frame, base.joint, base.qb_adjust)
    sm, st = refit_job.served_projection(frame, base.joint, base.qb_adjust)
    expect_m = np.round(np.round(margin + frame["residual_margin_adj"], 2), 1)
    assert np.max(np.abs(sm - expect_m)) <= 0.1 + 1e-9
    assert np.all(np.abs(sm * 10 - np.round(sm * 10)) < 1e-9)  # one decimal, as published
    assert np.max(np.abs(st - (total + frame["rz_total_adj"]))) <= 0.06


def test_consistency_checks_the_final_published_projection() -> None:
    inputs = syn.build()
    replay = inputs.replay.copy()
    replay["served_margin"] = replay["served_margin"] + 0.5  # board served something else
    _, ev = _build(syn.replace_replay(inputs, replay))
    assert ev["consistency_check"]["ok"] is False
    assert ev["consistency_check"]["max_abs_served_margin_diff"] == pytest.approx(0.5)
    assert not ev["gate"]["promotable"]
    replay = inputs.replay.copy()
    replay["pred_total"] = replay["pred_total"] + 1.0  # a nonzero total recalibration
    _, ev = _build(syn.replace_replay(inputs, replay))
    assert ev["consistency_check"]["ok"] is False
    replay = inputs.replay.drop(columns=["served_margin", "served_total"])
    _, ev = _build(syn.replace_replay(inputs, replay))
    assert "replay lacks" in ev["consistency_check"]["reason"]
    assert ev["serving_stages"]["public_projection"] == "NOT_REPRODUCIBLE"


def test_unreproducible_roster_strength_refuses_fg_projection_groups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GBSV_ROSTER_STRENGTH_ENABLED")  # default on, as in production
    _cand, ev = _build(syn.build(cutoff_week=34))
    assert ev["serving_stages"]["roster_strength"].startswith("NOT_REPRODUCIBLE")
    assert "joint" in ev["changed_groups"]
    assert any("cannot reproduce (roster_strength)" in r for r in ev["gate"]["reasons"])
    assert ev["gate"]["promotable"] is False
    assert refit_job.stage_blocks(ev["serving_stages"], ["segment_scores"]) == []
    monkeypatch.setenv("GBSV_ROSTER_STRENGTH_ENABLED", "0")
    _, ok = _build(syn.build(cutoff_week=34))
    assert ok["serving_stages"]["roster_strength"] == "DISABLED"
    assert ok["gate"]["promotable"] is True


def test_pit_replay_records_the_served_stages(monkeypatch: pytest.MonkeyPatch) -> None:
    from gbsv_nfl.models import pit_replay

    pred: dict[str, Any] = {
        "game_id": "g",
        "ensemble": {"home_margin": 3.04, "total": 44.06},
        "components": {"joint": {"features": {}}},
    }
    monkeypatch.setattr(
        "gbsv_nfl.pipeline.board._apply_qb_injury_residual",
        lambda p, *a: (
            p["components"].update(qb_injury_residual={"home_margin_adjustment": 0.5})
            or p["ensemble"].update(home_margin=3.54)
        ),
    )
    monkeypatch.setattr(
        "gbsv_nfl.pipeline.board._apply_rz_total_residual",
        lambda p, *a: (
            p["components"].update(rz_total_residual={"total_adjustment": -0.4})
            or p["ensemble"].update(total=43.66)
        ),
    )
    out = pit_replay.served_stages(pred, [], [], [], [], [])
    assert out == {
        "residual_margin_adj": 0.5,
        "rz_total_adj": -0.4,
        "served_margin": 3.5,
        "served_total": 43.7,
        "roster_margin_adj": 0.0,
        "roster_strength_replayed": False,
    }
    assert pred["ensemble"]["home_margin"] == 3.04  # the recorded prediction is untouched


def test_pit_replay_replays_key_player_roster_strength(monkeypatch: pytest.MonkeyPatch) -> None:
    """With roster strength on, the replay runs the board's own path with no ESPN roster for
    either team (rosters == {}): only injury-report Out/Doubtful key players count."""
    from gbsv_nfl.models import pit_replay

    monkeypatch.setenv("GBSV_ROSTER_STRENGTH_ENABLED", "1")
    seen: list[Any] = []

    def residual(p: dict[str, Any], *args: Any) -> None:
        seen.append(args[-1])
        p["components"]["qb_injury_residual"] = {
            "home_margin_adjustment": 0.9,
            "roster_strength": {"home_margin_adjustment": 0.4},
        }

    monkeypatch.setattr("gbsv_nfl.pipeline.board._apply_qb_injury_residual", residual)
    monkeypatch.setattr("gbsv_nfl.pipeline.board._apply_rz_total_residual", lambda p, *a: None)
    pred: dict[str, Any] = {
        "game_id": "g",
        "ensemble": {"home_margin": 3.0, "total": 44.0},
        "components": {"joint": {"features": {}}},
    }
    out = pit_replay.served_stages(pred, [], [], [], [], [])
    assert seen == [{}]  # board path, no ESPN roster for any team
    assert out["roster_margin_adj"] == 0.4 and out["residual_margin_adj"] == 0.9
    assert out["roster_strength_replayed"] == pit_replay.ROSTER_REPLAY_VARIANT

    # A residual that returned early (or failed) records no roster component: not replayed.
    monkeypatch.setattr(
        "gbsv_nfl.pipeline.board._apply_qb_injury_residual", lambda p, *a: seen.append(a[-1])
    )
    skipped = pit_replay.served_stages(pred, [], [], [], [], [])
    assert skipped["roster_strength_replayed"] is False and skipped["roster_margin_adj"] == 0.0


def test_key_player_roster_replay_unblocks_fg_projection_groups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Roster strength on and every replay row carrying the key-player variant: the stage is
    reproduced and no longer refuses FG-projection groups; one row without it still refuses."""
    from gbsv_nfl.models import pit_replay

    monkeypatch.setenv("GBSV_ROSTER_STRENGTH_ENABLED", "1")
    inputs = syn.build(cutoff_week=34)
    replay = inputs.replay.copy()
    replay["roster_strength_replayed"] = pit_replay.ROSTER_REPLAY_VARIANT
    _, ev = _build(syn.replace_replay(inputs, replay))
    assert ev["serving_stages"]["roster_strength"].startswith("REPRODUCED_KEY_PLAYERS")
    assert not any("roster_strength" in r for r in ev["gate"]["reasons"])
    assert ev["gate"]["promotable"] is True
    holdout_row = replay.index[replay["season"] == replay["season"].max()][0]
    replay.loc[holdout_row, "roster_strength_replayed"] = False
    _, partial = _build(syn.replace_replay(inputs, replay))
    assert partial["serving_stages"]["roster_strength"].startswith("NOT_REPRODUCIBLE")
    assert partial["gate"]["promotable"] is False


# --- finding 3: each set's own SDs ---------------------------------------------------------


def test_samplers_use_each_sets_own_sds() -> None:
    rows = pd.DataFrame(
        {
            "game_id": ["a", "b"],
            "season": [2025, 2025],
            "week": [1, 2],
            "home_moneyline": [-150.0, 130.0],
            "away_moneyline": [130.0, -150.0],
            "result": [3.0, -7.0],
        }
    )
    narrow, _ = mf.fg_ml_sample(rows, [3.0, -3.0], sd=6.0)
    default, _ = mf.fg_ml_sample(rows, [3.0, -3.0])
    assert narrow["p_model"].iloc[0] > default["p_model"].iloc[0]
    params = (0.5, 0.5, 3.0, 3.0, 0.0)
    a = mf.ml_sample(["g"], [2025], [1], [10.0], [8.0], [10.0], [3.0], "1h", params)
    b = mf.ml_sample(["g"], [2025], [1], [10.0], [8.0], [10.0], [3.0], "1h")
    assert a["x"].iloc[0] > b["x"].iloc[0]  # smaller SD -> more confident


def test_holdout_samplers_receive_each_sets_params(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_ml: list[Any] = []
    seen_fg: list[float] = []
    real_ml, real_fg = mf.ml_sample, mf.fg_ml_sample

    def ml_spy(*args: Any) -> Any:
        seen_ml.append(args[8] if len(args) > 8 else None)
        return real_ml(*args)

    def fg_spy(rows: Any, margin: Any, *, sd: float = mf.FG_SIGMA_MARGIN) -> Any:
        seen_fg.append(sd)
        return real_fg(rows, margin, sd=sd)

    monkeypatch.setattr(mf, "ml_sample", ml_spy)
    monkeypatch.setattr(mf, "fg_ml_sample", fg_spy)
    cand, _ = _build()
    assert None not in seen_ml
    params = {tuple(cand.groups.segment_params.params[s]) for s in ("1h", "1q")}
    params |= {tuple(reg.baseline_set().groups.segment_params.params[s]) for s in ("1h", "1q")}
    assert {tuple(p) for p in seen_ml} <= params
    assert set(seen_fg) == {11.75}  # both sets' cal_moneyline_market.sd


# --- finding 4: absence-sign invariant ------------------------------------------------------


def test_registry_rejects_sets_breaking_the_absence_sign_invariant() -> None:
    body = reg.baseline_set().model_dump(mode="json")
    body.update(version="refit-bad", kind="refit_candidate", parent_version="0")
    body["groups"]["joint"]["stack"]["v4"] = 0.5
    body["groups"]["joint"]["enet_coefs"].pop("inj_d")
    base = stats_residual.base_injury_points_per_unit(
        body["groups"]["joint"]["stack"],
        body["groups"]["joint"]["v4"],
        body["groups"]["joint"]["enet_coefs"],
    )
    violations = stats_residual.absence_sign_violations(base)
    assert set(violations) == {"ol"}
    assert violations["ol"]["upper_bound"] == pytest.approx(0.30215, abs=1e-5)
    assert violations["ol"]["raw_coefficient"] == pytest.approx(0.38803, abs=1e-5)
    with pytest.raises(ValidationError, match="absence-sign invariant"):
        reg.CoefficientSet.model_validate(body)
    assert reg.absence_sign_violations(reg.baseline_set().groups.joint) == {}


def test_refit_carries_the_joint_set_forward_when_it_breaks_the_invariant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = reg.absence_sign_violations
    baseline_joint = reg.baseline_set().groups.joint

    def refit_joint_violates(joint: reg.JointGroup) -> dict[str, dict[str, float]]:
        if joint != baseline_joint:  # the refit joint set
            return {"ol": {"raw_coefficient": 0.39, "upper_bound": 0.30}}
        return real(joint)

    monkeypatch.setattr(reg, "absence_sign_violations", refit_joint_violates)
    cand, ev = _build(syn.build(cutoff_week=34))
    base = reg.baseline_set().groups
    assert cand.groups.joint == base.joint and cand.groups.qb_adjust == base.qb_adjust
    assert ev["refit_notes"]["joint_refit_rejected"]["reason"] == "absence-sign invariant"
    assert any("absence-sign invariant" in r for r in ev["gate"]["reasons"])
    assert ev["gate"]["promotable"] is False

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from gbsv_nfl.models import (
    joint_refit,
    stats_ensemble,
    stats_joint,
    stats_joint_coefs,
    stats_qb_adjust,
)


def _frame(seed: int = 7, per_season: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    feature_names = sorted(
        {
            *(c[2:] for c in joint_refit.V4_INPUTS.values() if c.startswith("f_")),
            *joint_refit.TOTAL_INPUTS,
            "extra_noise",
        }
    )
    for season in range(2016, 2026):
        for i in range(per_season):
            rec: dict[str, Any] = {"game_id": f"{season}_{i:03d}", "season": season}
            for name in feature_names:
                rec[f"f_{name}"] = float(rng.normal(0, 0.1 if name in {"sr_m", "sr_t"} else 1))
            for col in ("elo_c", "massey_c", "od_m_c", "po_m_c"):
                rec[col] = float(rng.normal(0, 5))
            margin = 2 * rec["elo_c"] / 5 + 30 * rec["f_sr_m"] + rng.normal(0, 3)
            total = 44 + 2 * rec["f_epa_t"] + rng.normal(0, 3)
            rec["result"] = round(float(margin))
            rec["home_score"] = 24
            rec["away_score"] = 24 - rec["result"]
            rec["total"] = round(float(total))
            rec["spread_line"] = round(float(margin + rng.normal(0, 2)) * 2) / 2
            rec["total_line"] = round(float(total + rng.normal(0, 2)) * 2) / 2
            rec["stacked"] = rec["qbadj_margin"] = rec["v4"] = 0.0
            rec["v3_total"] = rec["qbadj_total"] = 0.0
            rec["qbadj_qb_value_diff"] = float(rng.normal(0, 0.1))
            rec["qbadj_qb_value_sum"] = float(rng.normal(0, 0.1))
            rec["qbadj_backup_sum"] = float(rng.integers(0, 2))
            rows.append(rec)
    return pd.DataFrame(rows)


def test_ridge_back_transform_recovers_raw_scale_coefficients() -> None:
    rng = np.random.default_rng(1)
    frame = pd.DataFrame({"a": rng.normal(10, 0.05, 500), "b": rng.normal(-3, 20, 500)})
    frame["y"] = 4.0 + 80.0 * frame["a"] - 0.25 * frame["b"]
    fit = joint_refit.fit_ridge(frame, {"a": "a", "b": "b"}, "y", alpha=1e-9)
    assert fit.coefs["a"] == pytest.approx(80.0, rel=1e-6)
    assert fit.coefs["b"] == pytest.approx(-0.25, rel=1e-6)
    assert fit.intercept == pytest.approx(4.0, abs=1e-4)
    np.testing.assert_allclose(fit.predict(frame, {"a": "a", "b": "b"}), frame["y"], atol=1e-6)


def test_penalty_is_on_standardized_inputs() -> None:
    # Same signal on two scales: a standardized penalty shrinks both coefficients by the
    # same factor once expressed in sd units, a raw-scale penalty would crush the small one.
    rng = np.random.default_rng(2)
    z = rng.normal(0, 1, (400, 2))
    frame = pd.DataFrame({"small": z[:, 0] * 0.01, "big": z[:, 1] * 100.0})
    frame["y"] = z[:, 0] + z[:, 1]
    fit = joint_refit.fit_ridge(frame, {"small": "small", "big": "big"}, "y", alpha=100.0)
    sd_units = (fit.coefs["small"] * frame["small"].std(ddof=0), fit.coefs["big"] * 100.0)
    assert sd_units[0] == pytest.approx(sd_units[1], rel=0.05)


def test_constant_feature_gets_zero_coefficient() -> None:
    frame = pd.DataFrame({"c": [0.0] * 50, "x": np.arange(50.0)})
    frame["y"] = 2 * frame["x"]
    fit = joint_refit.fit_ridge(frame, {"c": "c", "x": "x"}, "y", alpha=1e-9)
    assert fit.coefs["c"] == 0.0


def test_platt_slope_recovers_known_slope() -> None:
    rng = np.random.default_rng(3)
    edge = rng.normal(0, 6, 40_000)
    p = 1 / (1 + np.exp(-0.4 * edge / 10.0))
    won = (rng.random(edge.size) < p).astype(float)
    assert joint_refit.fit_platt_slope(edge, won, 10.0) == pytest.approx(0.4, abs=0.03)


def test_platt_rejects_empty_or_zero_edges() -> None:
    with pytest.raises(ValueError):
        joint_refit.fit_platt_slope(np.zeros(5), np.ones(5), 10.0)


def test_folds_fit_only_on_earlier_train_seasons(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[int, ...]] = []
    real = joint_refit.fit_ridge

    def spy(frame: pd.DataFrame, *args: Any, **kwargs: Any) -> joint_refit.LinearFit:
        seen.append(tuple(sorted(frame["season"].unique())))
        return real(frame, *args, **kwargs)

    monkeypatch.setattr(joint_refit, "fit_ridge", spy)
    result = joint_refit.refit(_frame())
    test_seasons = set(result.config.test_seasons)
    assert all(not (set(s) & test_seasons) for s in seen)
    for fold in result.config.fold_seasons:
        assert tuple(range(2016, fold)) in seen
    assert set(result.oof["season"]) == set(result.config.fold_seasons)
    assert set(result.test["season"]) == test_seasons


def test_refit_recovers_signal_and_reports_metrics() -> None:
    result = joint_refit.refit(_frame(per_season=120))
    assert result.v4.coefs["sr"] > 10
    assert result.total.coefs["epa_t"] > 1
    assert result.cal_cover_a != 0.0
    metrics = result.metrics
    assert metrics["n_test_games"] == 360
    assert set(metrics["margin_mae"]) >= {"refit_served", "committed_served", "close"}
    coefs = joint_refit.coefficients(result)
    assert coefs["cal_cover"]["b"] == 0.0
    assert coefs["cal_cover"]["sd"] == stats_joint_coefs.CAL_COVER["sd"]


def test_training_only_refit_never_touches_the_test_seasons(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = _frame(per_season=120)
    full = joint_refit.refit(frame)

    def no_metrics(_r: Any) -> dict[str, Any]:  # pragma: no cover - must not run
        raise AssertionError("training-only refit must not score the test seasons")

    monkeypatch.setattr(joint_refit, "_metrics", no_metrics)
    # Garbage in every test-season feature: a training-only fit must not see it.
    poisoned = frame.copy()
    test_rows = poisoned["season"].isin(joint_refit.RefitConfig().test_seasons)
    f_cols = [c for c in poisoned.columns if c.startswith("f_") or c.endswith("_c")]
    poisoned.loc[test_rows, f_cols] = 1e6
    train_only = joint_refit.refit(poisoned, score_test=False)
    assert train_only.metrics == {}
    assert train_only.test.empty
    assert "refit_stacked" not in train_only.test.columns
    assert train_only.v4.as_dict() == full.v4.as_dict()
    assert train_only.stack.as_dict() == full.stack.as_dict()
    assert train_only.cal_cover_a == pytest.approx(full.cal_cover_a)
    pd.testing.assert_frame_equal(
        train_only.oof.reset_index(drop=True), full.oof.reset_index(drop=True)
    )
    # The default path is unchanged and still scores the test seasons.
    monkeypatch.undo()
    assert joint_refit.refit(frame).metrics["n_test_games"] == 360


def test_calibration_sample_excludes_pushes() -> None:
    frame = pd.DataFrame({"result": [3, 7, -1], "spread_line": [3.0, 3.0, 3.0]})
    edge, won = joint_refit._cover_sample(frame, np.array([5.0, 5.0, 5.0]))
    assert list(won) == [1.0, 0.0]
    assert list(edge) == [2.0, 2.0]


def test_config_rejects_leaky_splits() -> None:
    with pytest.raises(ValueError):
        joint_refit.RefitConfig(test_seasons=(2022, 2023))
    with pytest.raises(ValueError):
        joint_refit.RefitConfig(fold_seasons=(2016, 2017))
    with pytest.raises(ValueError):
        joint_refit.RefitConfig(fold_seasons=(2023,))


def test_attach_outcomes_is_one_to_one_and_requires_lines() -> None:
    feats = pd.DataFrame({"game_id": ["g1", "g2"]})
    games = pd.DataFrame(
        {"game_id": ["g1", "g2"], **{c: [1, 2] for c in joint_refit.OUTCOME_COLUMNS}}
    )
    assert list(joint_refit.attach_outcomes(feats, games)["result"]) == [1, 2]
    with pytest.raises(ValueError):
        joint_refit.attach_outcomes(feats, games.drop(columns=["spread_line"]))


def test_missing_columns_are_reported() -> None:
    with pytest.raises(ValueError, match="missing columns"):
        joint_refit.refit(_frame().drop(columns=["f_sr_m"]))


def test_committed_view_matches_production_formulas() -> None:
    committed = joint_refit.committed_coefficients()
    assert committed["v4"] == stats_ensemble.STACK_MARGIN_AVAIL
    rng = np.random.default_rng(4)
    feats = {name: float(rng.normal()) for name in stats_joint_coefs.ENET_COEFS}
    feats.update({name: float(rng.normal()) for name in joint_refit.TOTAL_INPUTS})
    frame = pd.DataFrame([{f"f_{k}": v for k, v in feats.items()}])
    enet = joint_refit.LinearFit(
        committed["enet"]["intercept"],
        {k: v for k, v in committed["enet"].items() if k != "intercept"},
    )
    stack = joint_refit.LinearFit(
        committed["stack"]["intercept"],
        {k: v for k, v in committed["stack"].items() if k != "intercept"},
    )
    enet_pred = enet.predict(frame, {k: f"f_{k}" for k in enet.coefs})[0]
    frame["enet"], frame["v4"] = enet_pred, 1.5
    stacked = stack.predict(frame, {"enet": "enet", "v4": "v4"})[0]
    want_stacked, want_enet = stats_joint.joint_margin(feats, 1.5)
    assert enet_pred == pytest.approx(want_enet)
    assert stacked == pytest.approx(want_stacked)
    total = joint_refit.LinearFit(
        committed["total_v3"]["intercept"],
        {k: v for k, v in committed["total_v3"].items() if k != "intercept"},
    )
    got_total = total.predict(frame, {k: f"f_{k}" for k in total.coefs})[0]
    assert got_total == pytest.approx(stats_joint.v3_total(feats))


def test_coefficient_diff_lists_terms_from_both_sides() -> None:
    diff = joint_refit.coefficient_diff({"b": {"x": 1.0}}, {"b": {"y": 2.0}})
    assert diff == {
        "b": {"x": {"refit": 1.0, "committed": 0.0}, "y": {"refit": 0.0, "committed": 2.0}}
    }


def test_served_projection_applies_the_affine_production_qb_adjustment() -> None:
    frame = pd.DataFrame(
        {"qbadj_qb_value_diff": [0.12], "qbadj_qb_value_sum": [-0.05], "qbadj_backup_sum": [1.0]}
    )
    want_m, want_t, _ = stats_qb_adjust.adjust(
        4.0, 47.0, qb_margin=(0.12, 0.0), qb_total=(-0.05, 0.0), backup=(1.0, 0.0)
    )
    assert joint_refit._served_margin(frame, np.array([4.0]))[0] == pytest.approx(want_m)
    assert joint_refit._served_total(frame, np.array([47.0]))[0] == pytest.approx(want_t)


def test_cover_calibration_uses_a_nested_walk_forward_stack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stack_fits: list[tuple[int, ...]] = []
    real = joint_refit.fit_ridge

    def spy(frame: pd.DataFrame, columns: Any, *args: Any, **kwargs: Any) -> Any:
        if "enet" in columns:
            stack_fits.append(tuple(sorted(frame["season"].unique())))
        return real(frame, columns, *args, **kwargs)

    monkeypatch.setattr(joint_refit, "fit_ridge", spy)
    result = joint_refit.refit(_frame())
    folds = result.config.fold_seasons
    assert tuple(folds) in stack_fits  # the pooled stack that is served
    for season in folds[1:]:
        assert tuple(range(folds[0], season)) in stack_fits
    first = result.oof[result.oof["season"] == folds[0]]
    assert first["cal_stacked"].isna().all()
    later = result.oof[result.oof["season"] > folds[0]]
    assert later["cal_stacked"].notna().all()


def test_attach_outcomes_rejects_duplicate_and_unmatched_games() -> None:
    games = pd.DataFrame(
        {"game_id": ["g1", "g1"], **{c: [1, 2] for c in joint_refit.OUTCOME_COLUMNS}}
    )
    with pytest.raises(ValueError, match="repeats game_id"):
        joint_refit.attach_outcomes(pd.DataFrame({"game_id": ["g1"]}), games)
    games = games.iloc[:1]
    with pytest.raises(ValueError, match="not in the games table"):
        joint_refit.attach_outcomes(pd.DataFrame({"game_id": ["g1", "g9"]}), games)
    with pytest.raises(ValueError, match="repeats game_id"):
        joint_refit.attach_outcomes(pd.DataFrame({"game_id": ["g1", "g1"]}), games)


def test_refit_rejects_games_without_results() -> None:
    frame = _frame()
    frame.loc[0, "result"] = np.nan
    with pytest.raises(ValueError, match="without a final result"):
        joint_refit.refit(frame)


def test_validate_coverage_rejects_partial_replays() -> None:
    games = pd.DataFrame(
        {
            "game_id": ["a", "b", "c", "p"],
            "season": [2020, 2020, 2020, 2020],
            "game_type": ["REG", "REG", "SB", "REG"],
            "result": [3, -7, 1, np.nan],
        }
    )
    full = pd.DataFrame({"game_id": ["a", "b", "c"], "season": [2020] * 3})
    assert joint_refit.validate_coverage(full, games, [2020]) == {2020: 3}
    with pytest.raises(ValueError, match="season 2020"):
        joint_refit.validate_coverage(full.iloc[:2], games, [2020])
    with pytest.raises(ValueError, match="season 2020"):
        joint_refit.validate_coverage(
            pd.concat([full, pd.DataFrame({"game_id": ["p"], "season": [2020]})]), games, [2020]
        )


def _fit_joint_module() -> Any:
    path = Path(__file__).resolve().parents[1] / "scripts" / "fit" / "fit_joint.py"
    spec = importlib.util.spec_from_file_location("fit_joint_script", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_publish_swaps_in_a_complete_artifact_set(tmp_path: Path) -> None:
    publish = _fit_joint_module()._publish
    out = tmp_path / "refit"
    out.mkdir()
    (out / "stale.json").write_text("{}")
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"games.csv": {}}')
    publish(out, {"coefficients.json": {"a": 1}, "results.json": {"b": 2}}, manifest)
    assert sorted(p.name for p in out.iterdir()) == [
        "coefficients.json",
        "nflverse_manifest.json",
        "results.json",
    ]
    assert json.loads((out / "results.json").read_text()) == {"b": 2}
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == []


def test_publish_failure_keeps_the_previous_artifacts(tmp_path: Path) -> None:
    publish = _fit_joint_module()._publish
    out = tmp_path / "refit"
    out.mkdir()
    (out / "results.json").write_text('{"old": true}')
    with pytest.raises(FileNotFoundError):
        publish(out, {"results.json": {"new": True}}, tmp_path / "missing_manifest.json")
    assert json.loads((out / "results.json").read_text()) == {"old": True}
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == []

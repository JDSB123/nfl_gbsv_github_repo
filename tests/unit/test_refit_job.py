"""Scheduled shadow refit end to end on SYNTHETIC TEST-ONLY fixtures (synthetic_refit_data)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import synthetic_refit_data as syn

from gbsv_nfl.models import coefficient_registry as reg
from gbsv_nfl.models import model_lifecycle as life
from gbsv_nfl.models import refit_job

NOW = datetime(2026, 12, 1, 12, 17, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _restore(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    # The board's ESPN roster-strength stage cannot be replayed; these tests run with it off
    # (test_roster_strength_stage_blocks_fg_groups covers the default-on refusal).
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


def test_candidate_is_valid_versioned_and_season_ordered() -> None:
    cand, ev = _build()
    assert cand.kind == "refit_candidate" and cand.parent_version == "0"
    assert cand.version == "refit-2022w20-20261201T121700Z"
    assert reg.parse_set(reg.canonical_bytes(cand)) == cand
    window = ev["data_window"]
    assert window["train_seasons"] == [2016, 2017, 2018, 2019, 2020]
    assert window["holdout_seasons"] == [2021, 2022]
    assert window["cutoff"] == {"season": 2022, "week": 20}
    assert ev["leakage_checks"]["holdout_seasons_in_any_fit"] == []
    assert ev["leakage_checks"]["joint_fit_seasons"] == [2016, 2017, 2018, 2019, 2020]
    assert ev["consistency_check"]["ok"] is True
    assert ev["candidate_sha256"] == reg.sha256_hex(reg.canonical_bytes(cand))
    assert set(ev["metrics"]) == set(life.METRICS)
    # Baseline segment scores / params were fit on seasons that overlap this holdout.
    assert "segment_scores" in ev["active_trained_on_holdout_seasons"]
    json.dumps(ev, allow_nan=True)  # serializable


def test_owner_overrides_are_carried_forward_with_rule_outputs() -> None:
    cand, ev = _build()
    base = reg.baseline_set()
    assert cand.groups.fg_calibration == base.groups.fg_calibration
    assert cand.groups.segment_calibration.entries["fg/team_total"] == (0.1062, -0.0262)
    paths = {o["path"]: o for o in ev["owner_overrides"]}
    assert set(paths) == {o.path for o in base.owner_overrides}
    # rule_output is this refit's shrink-rule result (training OOF only), not the override.
    assert paths["fg_calibration.cal_cover.a"]["rule_output"] == round(
        ev["refit_notes"]["calibration_rule_outputs"]["fg_cover"]["a_shrunk"], 5
    )
    assert "fg_calibration" not in ev["changed_groups"]


def test_1h_1q_segment_calibration_and_fire_thresholds_are_carried_forward() -> None:
    cand, _ = _build()
    base = reg.baseline_set().groups.segment_calibration
    got = cand.groups.segment_calibration
    for key, value in base.entries.items():
        if not key.startswith("fg/"):
            assert got.entries[key] == value
    assert got.fire_thresholds == base.fire_thresholds
    assert cand.provenance["segment_calibration"].status == "CARRIED_FORWARD"


def test_fitters_never_see_holdout_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    from gbsv_nfl.models import joint_refit
    from gbsv_nfl.models import segment_score_refit as ssr

    seen: dict[str, Any] = {}
    real_joint, real_scores = joint_refit.refit, ssr.refit

    def joint_spy(frame: pd.DataFrame, config: Any, **kw: Any) -> Any:
        seen["joint"] = sorted(int(s) for s in frame["season"].unique())
        return real_joint(frame, config, **kw)

    def scores_spy(rows: Any, outcomes: Any, config: Any) -> Any:
        seen["scores"] = (config.holdout_train_seasons, config.production_train_seasons)
        return real_scores(rows, outcomes, config)

    monkeypatch.setattr(joint_refit, "refit", joint_spy)
    monkeypatch.setattr(ssr, "refit", scores_spy)
    _build()
    assert seen["joint"] == [2016, 2017, 2018, 2019, 2020]
    assert all(max(s) <= 2020 for s in seen["scores"])


def test_holdout_outcomes_cannot_change_the_candidate() -> None:
    """Leakage: redraw every 2021-22 final score; the fitted coefficients must not move."""
    a, ev_a = _build(syn.build(seed=7))
    b, ev_b = _build(syn.build(seed=7, holdout_seed=99))
    assert a.groups == b.groups
    assert ev_a["metrics"]["fg_margin_abs_error"] != ev_b["metrics"]["fg_margin_abs_error"]


def test_training_outcomes_do_change_the_candidate() -> None:
    a, _ = _build(syn.build(seed=7))
    b, _ = _build(syn.build(seed=8))
    assert a.groups.joint != b.groups.joint


def test_data_window_helpers() -> None:
    games = pd.DataFrame(
        {
            "game_id": ["g1", "g2", "g3", "g4"],
            "season": [2026] * 4,
            "week": [1, 1, 2, 3],
            "game_type": ["REG"] * 4,
            "result": [3.0, -7.0, 1.0, None],
        }
    )
    assert refit_job.last_complete_week(games, {"g1", "g2", "g3"}, 2026) == 2
    assert refit_job.last_complete_week(games, {"g1", "g3"}, 2026) is None  # week 1 lacks pbp
    cut = refit_job.cut_games(games, (2026, 1))
    assert list(cut["game_id"]) == ["g1", "g2"]
    plan = refit_job.plan_holdout(range(2016, 2027), (2026, 12), refit_job.RefitProtocol())
    assert plan.holdout_seasons == (2025, 2026) and plan.train_seasons[-1] == 2024
    with pytest.raises(ValueError, match="need"):
        refit_job.plan_holdout(range(2020, 2024), (2023, 5), refit_job.RefitProtocol())
    with pytest.raises(ValueError, match="contiguous"):
        refit_job.plan_holdout(
            [2016, 2017, 2018, 2020, 2021, 2022, 2023], (2023, 5), refit_job.RefitProtocol()
        )


def test_paired_metric_small_samples_are_insufficient() -> None:
    out = refit_job.paired_metric("fg_margin_abs_error", [1.0], [2.0], [2025], [1])
    assert out["decision"] == life.INSUFFICIENT and out["diff"] is None


def test_run_refit_is_shadow_only_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(life.AUTO_PROMOTE_ENV, raising=False)
    store = syn.FakeBlobStore()
    summary = refit_job.run_refit(
        store,
        work_dir=Path("unused"),
        now=NOW,
        loader=lambda _d, _g: syn.build(),
        protocol=syn.TEST_PROTOCOL,
    )
    version = summary["version"]
    assert reg.ACTIVE_POINTER_BLOB not in store.blobs  # served set untouched
    assert summary["promoted"] is False and summary["active_version"] == "0"
    cand = reg.parse_set(store.blobs[reg.coefficients_blob(version)])
    evaluation = json.loads(store.blobs[reg.evaluation_blob(version)])
    latest = json.loads(store.blobs[reg.LATEST_CANDIDATE_BLOB])
    assert latest["version"] == version == cand.version
    assert latest["sha256"] == evaluation["candidate_sha256"]
    assert evaluation["gate"]["rule_id"] == life.RULE_ID
    # The CLI promote path accepts it only if the gate passed.
    if not evaluation["gate"]["promotable"]:
        with pytest.raises(life.PromotionError):
            life.promote(store, version, actor="test")


def test_run_refit_auto_promotes_only_when_flag_on_and_gate_passed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = syn.FakeBlobStore()
    inputs = syn.build(cutoff_week=34)
    monkeypatch.setenv(life.AUTO_PROMOTE_ENV, "true")
    summary = refit_job.run_refit(
        store,
        work_dir=Path("unused"),
        now=NOW,
        loader=lambda _d, _g: inputs,
        protocol=syn.TEST_PROTOCOL,
    )
    assert summary["promotable"] is True  # SYNTHETIC data: the candidate passes every metric
    assert summary["promoted"] is True
    pointer = reg.parse_pointer(store.blobs[reg.ACTIVE_POINTER_BLOB])
    assert pointer.version == summary["version"] and pointer.actor.startswith("refit_job")
    # The next run evaluates against the promoted set and installs it for the replay.
    later = refit_job.run_refit(
        store,
        work_dir=Path("unused"),
        now=NOW.replace(day=8),
        loader=lambda _d, _g: inputs,
        protocol=syn.TEST_PROTOCOL,
    )
    assert later["active_version"] == summary["version"]
    evaluation = json.loads(store.blobs[reg.evaluation_blob(later["version"])])
    assert evaluation["active_version"] == summary["version"]
    assert evaluation["consistency_check"]["ok"] is False  # replay was built on version 0
    assert later["promoted"] is False
    monkeypatch.setattr(
        life,
        "gate",
        lambda *a, **k: {
            "promotable": False,
            "reasons": ["x"],
            "rule_id": "r",
            "metric_decisions": {},
        },
    )
    store2 = syn.FakeBlobStore()
    out = refit_job.run_refit(
        store2,
        work_dir=Path("unused"),
        now=NOW,
        loader=lambda _d, _g: inputs,
        protocol=syn.TEST_PROTOCOL,
    )
    assert out["promoted"] is False and reg.ACTIVE_POINTER_BLOB not in store2.blobs


def test_project_matches_the_production_formula() -> None:
    inputs = syn.build()
    base = reg.baseline_set().groups
    margin, _total = refit_job.project(inputs.replay.head(20), base.joint, base.qb_adjust)
    assert list(margin) == list(inputs.replay["qbadj_margin"].head(20))
    with pytest.raises(ValueError, match="no column"):
        refit_job.project(inputs.replay[["game_id"]], base.joint, base.qb_adjust)


def test_load_inputs_plumbing_installs_active_set_for_the_replay(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from gbsv_nfl.models import pit_replay, refit_common, stats_joint_coefs
    from gbsv_nfl.providers import nflverse_cache

    inputs = syn.build()
    body = reg.baseline_set().groups.model_dump(mode="json")
    body["joint"]["stack"]["v4"] = 0.75
    active = reg.CoefficientGroups.model_validate(body)

    def fake_fetch(url: str, dest: Path) -> None:
        inputs.games.to_csv(dest, index=False)

    monkeypatch.setattr(nflverse_cache, "fetch", fake_fetch)
    monkeypatch.setattr(nflverse_cache, "build_cache", lambda *a, **k: {"games.csv": {}})

    def fake_rows(paths: dict[int, Path], workers: int = 1) -> dict[int, list[Any]]:
        return {s: [r for r in inputs.segment_rows if str(r[1]).startswith(str(s))] for s in paths}

    replays: list[tuple[int, int | None, float]] = []

    def fake_replay(season: int, *, mode: str, cache: Path, max_week: int | None) -> Any:
        assert mode == "pregame"
        replays.append((season, max_week, stats_joint_coefs.STACK["v4"]))
        frame = inputs.replay[inputs.replay["season"] == season]
        return frame if max_week is None else frame[frame["week"] <= max_week]

    monkeypatch.setattr(refit_common, "load_segment_rows", fake_rows)
    monkeypatch.setattr(pit_replay, "replay_season", fake_replay)
    out = refit_job.load_inputs(tmp_path, protocol=syn.TEST_PROTOCOL, workers=1, active=active)
    assert out.cutoff == (2022, 23)  # last week final in games.csv and present in pbp
    assert [r[0] for r in replays] == list(range(2016, 2023))
    assert replays[-1][1] == 23 and all(r[1] is None for r in replays[:-1])
    assert {r[2] for r in replays} == {0.75}
    assert len(out.replay) == int(
        ((inputs.replay["season"] < 2022) | (inputs.replay["week"] <= 23)).sum()
    )


def test_served_mismatch_counts_only_when_rounding_explains_it() -> None:
    """public_projection rounds margin/total, then home, away and the margin again: a 0.01
    nudge at (-9.96, 40.0) moves the published margin from -10.0 to -9.8 (two steps). That
    is reproduced; a published value no nudge within the tolerance can reach is not."""
    from gbsv_nfl.models import refit_job as rj
    from gbsv_nfl.pipeline.board_projection import public_projection

    here = public_projection({"home_margin": -9.96, "total": 40.0})
    nudged = public_projection({"home_margin": -9.95, "total": 40.01})
    assert here is not None and nudged is not None
    assert abs(here["home_margin"] - nudged["home_margin"]) > rj.SERVED_TOLERANCE
    # The replay published the nudged pair; the active set's unrounded value is 0.01 away.
    assert rj.rounding_explained(-9.96, 40.0, nudged["home_margin"], nudged["total"])
    assert not rj.rounding_explained(-9.96, 40.0, nudged["home_margin"] + 1.0, nudged["total"])
    assert not rj.rounding_explained(-9.96, 40.0, here["home_margin"], here["total"] + 0.5)


def test_non_finite_served_value_fails_consistency() -> None:
    """A missing published value is never reproduced (NaN compares false everywhere)."""
    from dataclasses import replace

    inputs = syn.build()
    replay = inputs.replay.copy()
    holdout_row = replay.index[replay["season"] == replay["season"].max()][0]
    replay.loc[holdout_row, "served_margin"] = float("nan")
    _, ev = _build(replace(inputs, replay=replay))
    check = ev["consistency_check"]
    assert check["ok"] is False
    assert check["served_rows_non_finite"] == 1 and check["served_rows_unexplained"] == 1

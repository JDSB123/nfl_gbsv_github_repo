"""Round-2 model fixes: apply the four pre-registered rules (gbsv_nfl.models.model_fixes_round2).

Rules: docs/decisions/ADR_MODEL_FIXES_ROUND2.md, spec docs/evaluation/model_fixes_2026-11-29/
rules.json. Training estimates use training seasons (2016-22) only; the 2023-25 test seasons
are scored once, and only with --score-test. Without it, test blocks are omitted (use that to
check a run end to end without computing any test number).

Inputs are read in place and never written:
  * ``bt_pregame_<season>.csv`` 2016-2025 (and optionally ``bt_sched`` for a sensitivity) from
    ``scripts/research/score_gap/backtest_joint.py``
  * nflverse ``games.csv`` (finals, closing lines and moneylines: events and benchmarks only)
  * nflverse ``pbp_<season>.csv.gz`` 2015-2025 (segment outcomes and segment-ridge features),
    optionally a later season's pbp (``--extra-pbp 2026=PATH``) for an out-of-sample
    sensitivity of rule 3 with the production ridge coefficients

Run (docs/evaluation/model_fixes_2026-11-29):
  uv run python scripts/fit/model_fixes_round2.py --bt .cache/bt_pregame \
      --bt-sched .cache/bt_sched --games .cache/nflverse/games.csv --pbp-dir .cache/nflverse \
      --extra-pbp 2026=<dir>/pbp_2026.csv.gz --score-test \
      --out docs/evaluation/model_fixes_2026-11-29
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gbsv_nfl.models import joint_refit, refit_common, segment_params_refit, segment_score_refit
from gbsv_nfl.models import model_fixes_round2 as mf

SEASONS = tuple(range(2016, 2026))
PBP_SEASONS = tuple(range(2015, 2026))


def _extra(values: list[str]) -> dict[int, Path]:
    out: dict[int, Path] = {}
    for item in values:
        season, _, path = item.partition("=")
        out[int(season)] = Path(path)
    return out


def _replay(bt: Path, mode: str, games: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    replay, sha = refit_common.load_replay(bt, mode, SEASONS)
    coverage = joint_refit.validate_coverage(replay, games, SEASONS)
    frame = joint_refit.attach_outcomes(replay, games)
    ml = games.loc[:, ["game_id", "home_moneyline", "away_moneyline"]]
    frame = frame.merge(ml, on="game_id", how="left", validate="one_to_one")
    return frame, {"backtest_tables": sha, "games_per_season": coverage}


def _qb_rules(joint: joint_refit.RefitResult) -> dict[str, Any]:
    oof = joint.oof
    return {kind: mf.qb_stack_rule(oof, kind) for kind in ("margin", "total")}


def _fg_ml_train(joint: joint_refit.RefitResult, margin_stack: dict[str, float]) -> Any:
    rows = joint.oof[joint.oof["cal_stacked"].notna()]
    margin = mf.qb_adjust_refit.apply(margin_stack, rows, mf.margin_inputs("cal_stacked"))
    return mf.fg_ml_sample(rows, margin)


def _write(out: Path, name: str, body: dict[str, Any]) -> None:
    refit_common.publish_dir(out / name, {"results.json": body})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bt", type=Path, required=True, help="bt_pregame directory")
    ap.add_argument("--bt-sched", type=Path, help="bt_sched directory (training sensitivity)")
    ap.add_argument("--games", type=Path, required=True)
    ap.add_argument("--pbp-dir", type=Path, required=True)
    ap.add_argument("--extra-pbp", action="append", default=[], metavar="SEASON=PATH")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--score-test", action="store_true", help="score 2023-25 (once)")
    args = ap.parse_args()

    games = pd.read_csv(args.games, low_memory=False)
    frame, replay_inputs = _replay(args.bt, "pregame", games)
    common_inputs = {
        "games_csv_sha256": refit_common.sha256_file(args.games),
        "rules_id": mf.RULES_ID,
        "test_scored": bool(args.score_test),
    }
    joint = joint_refit.refit(frame, joint_refit.RefitConfig(), score_test=args.score_test)
    test = frame[frame["season"].isin(mf.TEST_SEASONS)].copy()

    # --- rule 1 ---------------------------------------------------------------------------
    qb = _qb_rules(joint)
    margin_stack = qb["margin"]["served_stack"]
    total_stack = qb["total"]["served_stack"]
    qb_body: dict[str, Any] = {
        "rule": mf.RULES_SPEC["rules"]["qb_stack"] | {"id": mf.RULES_ID},
        "inputs": common_inputs | replay_inputs,
        "training": qb,
        "downstream_training_check_calibration_shrink": mf.shrink_recheck(
            joint.oof, margin_stack, total_stack
        ),
        "served_after_rule": {"MARGIN_STACK": margin_stack, "TOTAL_STACK": total_stack},
        "pre_round2": {
            "MARGIN_STACK": mf.PRE_ROUND2["MARGIN_STACK"],
            "TOTAL_STACK": mf.PRE_ROUND2["TOTAL_STACK"],
        },
    }
    if args.bt_sched is not None:
        sched, sched_inputs = _replay(args.bt_sched, "sched", games)
        sched_joint = joint_refit.refit(sched, joint_refit.RefitConfig(), score_test=False)
        sq = _qb_rules(sched_joint)
        qb_body["sensitivity_sched_training_only"] = {
            "inputs": sched_inputs,
            "margin_chosen": sq["margin"]["chosen"],
            "total_chosen": sq["total"]["chosen"],
            "training": sq,
        }
    if args.score_test:
        qb_body["test"] = {}
        for kind, base, refit_base in (
            ("margin", "stacked", "refit_stacked"),
            ("total", "v3_total", "refit_total"),
        ):
            stacks = mf.fixed_stacks(kind) | {"refit_oof": qb[kind]["refit_oof_stack_all_rows"]}
            qb_body["test"][kind] = {
                "committed_base": mf.score_qb_stacks(test, kind, stacks, base),
                "sensitivity_refit_joint_base": mf.score_qb_stacks(
                    joint.test, kind, stacks, refit_base
                ),
            }
        # Report-only subgroup sensitivity, requested after the rule's result; it is not part
        # of the rule and does not change ``served_after_rule``.
        flags = mf.qb_change_flags(frame)
        change = flags.set_index("game_id")["qb_change"]
        oof = joint.oof
        m_seasons = qb["margin"]["training_rows"]["evaluation_seasons"]
        t_seasons = qb["total"]["training_rows"]["evaluation_seasons"]
        m_rows = oof[oof["cal_stacked"].notna() & oof["season"].isin(m_seasons)]
        t_rows = oof[oof["oof_total"].notna() & oof["season"].isin(t_seasons)]
        in_test = flags["game_id"].isin(test["game_id"].astype(str))
        qb_body["sensitivity_qb_change_subgroup"] = {
            "report_only": "requested after the rule's result; not part of the rule and not used "
            "for served_after_rule",
            "definition": " ".join(str(mf.qb_change_flags.__doc__).split()),
            "criterion_counts_test_games": {
                c: int(flags.loc[in_test, c].sum())
                for c in ("name_change", "production_qb_flag", "backup", "override", "qb_change")
            },
            "test_2023_25": {
                "margin": mf.qb_change_sensitivity(test, "margin", "stacked", change),
                "total": mf.qb_change_sensitivity(test, "total", "v3_total", change),
            },
            "training_oof": {
                "margin": mf.qb_change_sensitivity(m_rows, "margin", "cal_stacked", change)
                | {"seasons": m_seasons},
                "total": mf.qb_change_sensitivity(t_rows, "total", "oof_total", change)
                | {"seasons": t_seasons},
            },
        }

    # --- rule 4 (training) -----------------------------------------------------------------
    fg_train, fg_counts = _fg_ml_train(joint, margin_stack)
    fg_fit = mf.fg_ml_estimate(fg_train)
    fg_est = fg_fit.as_dict()
    fg_body: dict[str, Any] = {
        "rule": mf.RULES_SPEC["rules"]["fg_moneyline_market"] | {"id": mf.RULES_ID},
        "inputs": common_inputs | replay_inputs,
        "margin_stack_used": margin_stack,
        "training_counts": fg_counts,
        "training_seasons": sorted(int(s) for s in fg_train["season"].unique()),
        "estimate": fg_est,
        "served_after_rule": {"FG_ML_MARKET_SLOPE": round(fg_fit.a_shrunk, 5)},
        "pre_round2": {"FG_ML_MARKET_SLOPE": mf.PRE_ROUND2["FG_ML_MARKET_SLOPE"]},
    }
    if args.bt_sched is not None:
        s_margin = sq["margin"]["served_stack"]
        s_train, s_counts = _fg_ml_train(sched_joint, s_margin)
        fg_body["sensitivity_sched_training_only"] = {
            "counts": s_counts,
            "estimate": mf.fg_ml_estimate(s_train).as_dict(),
        }
    if args.score_test:
        t_margin, _ = mf.served_projection(test, margin_stack, total_stack)
        fg_test, fg_test_counts = mf.fg_ml_sample(test, t_margin)
        slopes = {
            "pre_round2_raw_normal_a1": float(mf.PRE_ROUND2["FG_ML_MARKET_SLOPE"]),
            "served_after_rule": float(fg_body["served_after_rule"]["FG_ML_MARKET_SLOPE"]),
        }
        p_margin, _ = mf.served_projection(
            test, mf.PRE_ROUND2["MARGIN_STACK"], mf.PRE_ROUND2["TOTAL_STACK"]
        )
        pre_test, _ = mf.fg_ml_sample(test, p_margin)
        fg_body["test"] = {
            "counts": fg_test_counts,
            "served_margin": mf.score_fg_ml(fg_test, slopes),
            "sensitivity_pre_round2_margin": mf.score_fg_ml(pre_test, slopes),
            "diagnostic_test_period_slope_fit_not_used": {
                "a_hat": round(
                    mf.fit_offset_slope(fg_test["x"], fg_test["offset"], fg_test["won"]), 4
                )
            },
        }

    # --- pbp-based rules 2 and 3 -----------------------------------------------------------
    extra = _extra(args.extra_pbp)
    paths = {s: args.pbp_dir / f"pbp_{s}.csv.gz" for s in PBP_SEASONS} | extra
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise SystemExit(f"missing pbp files: {missing}")
    by_season = refit_common.load_segment_rows(paths, workers=args.workers)
    rows = [r for s in sorted(by_season) for r in by_season[s]]
    outcomes = refit_common.segment_outcomes(
        rows, games, sorted(paths), allow_extra_pbp=tuple(extra)
    )
    weeks = games.set_index("game_id")["week"]
    pbp_inputs = {
        "pbp_sha256": {p.name: refit_common.sha256_file(p) for p in paths.values()},
        "extra_pbp_games_not_yet_in_schedule": int(outcomes.attrs["dropped_extra_pbp"]),
    }

    # --- rule 2 ---------------------------------------------------------------------------
    served = frame.copy()
    served["pred_margin"], served["pred_total"] = mf.served_projection(
        served, margin_stack, total_stack
    )
    share_frame = segment_params_refit.build_frame(
        served, outcomes[outcomes["season"].isin(SEASONS)]
    )
    share_frame["week"] = share_frame["game_id"].map(weeks).astype(int)
    share_train = share_frame[share_frame["season"].isin(mf.TRAIN_SEASONS)]
    share_test = share_frame[share_frame["season"].isin(mf.TEST_SEASONS)]
    candidate = mf.candidate_shares(share_train)
    committed = mf.PRE_ROUND2["SEGMENT_PARAMS"]
    share_body: dict[str, Any] = {
        "rule": mf.RULES_SPEC["rules"]["segment_shares"] | {"id": mf.RULES_ID},
        "inputs": common_inputs | replay_inputs | pbp_inputs,
        "projection_stacks": {"MARGIN_STACK": margin_stack, "TOTAL_STACK": total_stack},
        "n_train_games": len(share_train),
        "candidate_shares": {s: [round(v, 4) for v in candidate[s]] for s in candidate},
        "pre_round2_shares": {s: list(committed[s][:2]) for s in mf.SHARE_SEGMENTS},
    }
    if args.score_test:
        cand_params = mf.with_shares(candidate)
        decision = mf.score_shares(share_test, cand_params, committed)
        share_body["test"] = decision
        share_body["test_full_metrics"] = {
            "committed": segment_params_refit.evaluate(share_test, dict(committed)),
            "candidate": segment_params_refit.evaluate(share_test, cand_params),
        }
        share_body["served_after_rule"] = {
            s: (
                [round(v, 4) for v in candidate[s]]
                if decision[s]["adopt"]
                else list(committed[s][:2])
            )
            for s in mf.SHARE_SEGMENTS
        }
        share_body["adopted"] = {s: bool(decision[s]["adopt"]) for s in mf.SHARE_SEGMENTS}

    # --- rule 3 ---------------------------------------------------------------------------
    hl = float(mf.SEGMENT_RIDGE["halflife_games"])
    design = segment_score_refit.build_design(
        outcomes, segment_score_refit.pregame_features(rows, hl)
    )
    week_of = np.array([int(weeks[g]) for g in design.game_id[0::2]])
    gids = design.game_id[0::2]
    season_of = design.season[0::2]
    ml_body: dict[str, Any] = {
        "rule": mf.RULES_SPEC["rules"]["segment_ml_outcome_calibration"] | {"id": mf.RULES_ID},
        "inputs": common_inputs | pbp_inputs,
        "ridge": mf.SEGMENT_RIDGE,
        "estimates": {},
        "pre_round2_stats_prob_slope_analytic": {
            s: round(
                mf.PRE_ROUND2["SEGMENT_ML_MC_SLOPE"][s]
                * mf.PRE_ROUND2["SEGMENT_ML_MC_TO_ANALYTIC_BETA"][s],
                6,
            )
            for s in mf.SHARE_SEGMENTS
        },
    }
    test_ml: dict[str, Any] = {}
    a_full: dict[str, float] = {}  # full-precision a* (decisions); rounded only when served
    for seg in mf.SHARE_SEGMENTS:
        key = mf.SEGMENT_RIDGE_KEY[seg]
        alpha = float(mf.SEGMENT_RIDGE["alpha"][key])
        y = design.y[key]
        pred = np.full(len(y), np.nan)
        for season in mf.ML_FOLDS:
            fit_rows = (design.season >= min(mf.ML_HOLDOUT_TRAIN)) & (design.season < season)
            score = design.season == season
            fit = segment_score_refit.fit_segment(design.x[fit_rows], y[fit_rows], alpha)
            pred[score] = fit.predict(design.x[score])
        oof_games = np.isin(season_of, mf.ML_FOLDS)

        def sample(mask: Any, p: Any, seg: str = seg, y: Any = y) -> pd.DataFrame:
            return mf.ml_sample(
                gids[mask],
                season_of[mask],
                week_of[mask],
                p[0::2][mask],
                p[1::2][mask],
                y[0::2][mask],
                y[1::2][mask],
                seg,
            )

        train_sample = sample(oof_games, pred)
        est_fit = mf.ml_outcome_estimate(train_sample, seg)
        est = est_fit.as_dict()
        a_full[seg] = est_fit.a_shrunk
        ml_body["estimates"][seg] = est | {"seasons": list(mf.ML_FOLDS)}
        if args.score_test:
            hold = np.isin(design.season, mf.ML_HOLDOUT_TRAIN)
            hfit = segment_score_refit.fit_segment(design.x[hold], y[hold], alpha)
            test_games = np.isin(season_of, mf.TEST_SEASONS)
            hp = hfit.predict(design.x)
            test_ml[seg] = mf.score_ml_calibration(sample(test_games, hp), seg, a_full[seg])
            sens: dict[str, Any] = {}
            if extra:
                cp = segment_score_refit.committed_fit(key).predict(design.x)
                extra_games = np.isin(season_of, sorted(extra))
                sens["extra_seasons_production_ridge_coefs"] = mf.score_ml_calibration(
                    sample(extra_games, cp), seg, a_full[seg]
                ) | {"seasons": sorted(extra)}
            # FG-share fallback path (pregame replay projection after rule 1, shares after
            # rule 2): training estimate and test score, report only.
            kh, ka = share_body["served_after_rule"][seg]
            fs = share_frame.copy()
            col = mf._SEG_COL[seg]

            def share_sample(
                sub: pd.DataFrame, kh: float = kh, ka: float = ka, col: str = col, seg: str = seg
            ) -> Any:
                return mf.ml_sample(
                    sub["game_id"].to_numpy(),
                    sub["season"].to_numpy(),
                    sub["week"].to_numpy(),
                    kh * sub["pred_home"].to_numpy(),
                    ka * sub["pred_away"].to_numpy(),
                    sub[f"{col}_h"].to_numpy(),
                    sub[f"{col}_a"].to_numpy(),
                    seg,
                )

            fs_train = share_sample(fs[fs["season"].isin(mf.TRAIN_SEASONS)])
            fs_est = mf.ml_outcome_estimate(fs_train, seg).as_dict()
            sens["fg_share_fallback_path"] = {
                "training_estimate_2016_22": fs_est,
                "test_with_ridge_slope": mf.score_ml_calibration(
                    share_sample(fs[fs["season"].isin(mf.TEST_SEASONS)]),
                    seg,
                    a_full[seg],
                ),
            }
            test_ml[seg]["sensitivity"] = sens
    if args.score_test:
        ml_body["test"] = test_ml
        ml_body["served_after_rule"] = {
            s: (round(a_full[s], 4) if test_ml[s]["adopt"] else None) for s in mf.SHARE_SEGMENTS
        }
        ml_body["adopted"] = {s: bool(test_ml[s]["adopt"]) for s in mf.SHARE_SEGMENTS}

    for name, body in (
        ("qb_adjust", qb_body),
        ("segment_shares", share_body),
        ("segment_ml_calibration", ml_body),
        ("fg_moneyline_market", fg_body),
    ):
        _write(args.out, name, body)
    summary = {
        "margin": qb["margin"]["chosen"],
        "total": qb["total"]["chosen"],
        "fg_ml_a_shrunk": fg_est["a_shrunk"],
        "ml_outcome_a_shrunk": {
            s: ml_body["estimates"][s]["a_shrunk"] for s in ml_body["estimates"]
        },
        "candidate_shares": share_body["candidate_shares"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

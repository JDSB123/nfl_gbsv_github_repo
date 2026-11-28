"""Joint stats-only margin model (elastic net over all stats sources, stacked with v4) and
v3 totals ridge. Coefficients are serialized from the research fit (no sklearn at runtime).

Research: /workspace/prediction_board/prod_joint_fit.py. Pre-registered grid (joint_space.json),
tuned on 2016-2022 expanding walk-forward (folds 2018-22), final fit on 2016-2022, tested once on
2023-2025 vs close: margin MAE 10.105 (v4 10.128, close 9.786); totals MAE 10.309 (close 10.12).
Market lines are never inputs. These are historical fit results under the former
QB identity joins, not validation of the corrected GSIS/full-name input policy.
The serving metadata explicitly requires revalidation before new performance claims.

In-repo refit (2026-11-28): src/gbsv_nfl/models/joint_refit.py, run end to end with
scripts/fit/run_joint_refit.sh. Penalties are on standardized inputs; coefficients are on the
raw scale. Under the current GSIS QB joins it reproduces these blocks closely. These values
replay to the documented 2023-25 holdout (stacked margin MAE 10.103) only with hindsight
inputs (actual starters, observed weather). On point-in-time inputs the stacked MAE is 10.152
and the closing line is 9.786. The refit is not materially better, so these values stay. See
docs/evaluation/joint_refit_2026-11-28/REPORT.md.
"""

from __future__ import annotations

JOINT_MODEL_ID = "stats_joint_v1"
UNIT_LAMBDA, UNIT_TAU_WEEKS, UNIT_LOOKBACK_WEEKS = 15.0, 6.0, 60
JOINT_TOTAL_SD = 13.5

# Elastic net (alpha=1, l1_ratio=0.5): 27 of 86 features nonzero, raw-scale coefficients.
ENET_INTERCEPT = 2.404275
ENET_COEFS = {
    "elo": 0.152428,
    "massey": 0.121086,
    "od_m": 0.115243,
    "po_m": 0.112208,
    "epa_m": 3.087727,
    "sr_m": 13.688953,
    "od_t": -0.023896,
    "po_t": -0.009523,
    "qb_epa_d": 4.132536,
    "inj_d": -0.379222,
    "cont_d": 1.257743,
    "ttt_d": 0.18671,
    "qbr_d": 0.040842,
    "depth_chg_s": 0.139411,
    "qb_h": -1.34203,
    "qb_a": 0.001138,
    "epa_hm": 1.513817,
    "epa_d": 8.574449,
    "sr_d": 32.874502,
    "pass_epa_d": 1.345872,
    "rush_epa_d": 3.15831,
    "expl_am": -30.337333,
    "expl_d": 4.013494,
    "sack_am": 45.844616,
    "sack_d": -59.888644,
    "st_epa_hm": 0.111394,
    "st_epa_d": 0.448335,
}

# Ridge stack (alpha=1) on walk-forward OOF [elastic net, v4 linear].
STACK = {
    "intercept": -0.50917,
    "enet": 0.212012,
    "v4": 0.807271,
}

# v3 totals ridge (alpha=100, fit 2016-2022), raw-scale coefficients.
TOTAL_V3 = {
    "intercept": 25.809645,
    "od_t": 0.111812,
    "po_t": 0.319617,
    "epa_t": 5.862339,
    "sr_t": 3.449558,
    "wind": -0.315832,
    "cold": -1.525743,
    "dome": 2.215372,
    "qb_h": -4.234931,
    "qb_a": -0.353241,
    "div": -1.034914,
    "qb_epa_s": 10.010556,
    "cont_s": 1.694669,
}

# Platt calibration of cover/over probabilities: p = 1/(1+exp(-(a*edge/sd + b))), edge in points
# (model minus line). Fit on 2018-2022 walk-forward OOF; chosen over isotonic/none by
# leave-one-season-out log loss (cover 0.6921 vs raw 0.7040; over 0.6935 vs 0.7054).
# 2023-25 test log loss: cover
# 0.7137 -> 0.6954, over 0.7049 -> 0.6949. Lines are used only here (never as score-model inputs).
#
# Intercept fixed at b=0 (2026-10-14). The free intercept (cover b=-0.080, over b=-0.103) encoded
# the 2018-22 base rates (home covered 47.7%, overs 47.5%, pushes excluded) and pinned every
# calibrated home-cover/over probability below 0.5 at zero edge. It did not hold out of sample:
# 2023-25 home cover 50.8%, over 50.7%. Slope-only refit on the same 2018-22 OOF data improves
# 2023-25 test log loss: cover 0.6954 -> 0.6944, over 0.6949 -> 0.6931 (mean p 0.50 vs actual
# 0.51). Probabilities are P(home covers | no push) and P(over | no push).
CAL_COVER = {"a": 0.31386, "b": 0.0, "sd": 11.75}
CAL_OVER = {"a": 0.03268, "b": 0.0, "sd": 13.5}

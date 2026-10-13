"""Joint stats-only margin model (elastic net over all stats sources, stacked with v4) and
v3 totals ridge. Coefficients are serialized from the research fit (no sklearn at runtime).

Research: /workspace/prediction_board/prod_joint_fit.py. Pre-registered grid (joint_space.json),
tuned on 2016-2022 expanding walk-forward (folds 2018-22), final fit on 2016-2022, tested once on
2023-2025 vs close: margin MAE 10.105 (v4 10.128, close 9.786); totals MAE 10.309 (close 10.12).
Market lines are never inputs.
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

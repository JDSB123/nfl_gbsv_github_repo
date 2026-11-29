# Round-2 model fixes (2026-11-29)

This round makes four pre-registered decisions (`docs/decisions/ADR_MODEL_FIXES_ROUND2.md`).
- The rules were committed and pushed first (`56d96c0`).
- The script then ran once with 2023-25 scoring.
- A rerun after the production changes is byte-identical.

## Reproduce

    uv run python scripts/fit/model_fixes_round2.py --bt .cache/bt_pregame --bt-sched .cache/bt_sched \
      --games .cache/nflverse/games.csv --pbp-dir .cache/nflverse \
      --extra-pbp 2026=<dir>/pbp_2026.csv.gz --score-test --out docs/evaluation/model_fixes_2026-11-29

- **Inputs** are read in place. Their sha256 values are in each `results.json`.
- **Without `--score-test`,** only the training estimates are computed.

**Outputs.**
- `rules.json` is the rule spec.
- `{qb_adjust, segment_shares, segment_ml_calibration, fg_moneyline_market}/results.json` each hold
  the protocol, inputs, training table, test table, `served_after_rule` and the pre-round-2 values.
- Tests pin production to `served_after_rule` (`tests/unit/test_model_fixes_round2_production.py`).

SE = max(iid, (season, week) cluster). The bar is 1.96 SE.

## 1. QB stacks: drop both

Training (walk-forward out-of-fold, pregame), MAE difference vs drop:

| Market | Rows | Committed | OOF refit | Chosen |
| --- | --- | --- | --- | --- |
| Margin | 2020-22, 838 | −0.014 ± 0.032 | +0.149 ± 0.056 | drop |
| Total | 2019-22, 1,105 | −0.029 ± 0.055 | +0.108 ± 0.053 | drop |

The sched replay gives the same choice: committed −0.011 ± 0.034 for the margin, −0.075 ± 0.057
for the total.

Test 2023-25 (855 games, MAE, replayed committed base):

| Market | Drop | Committed | OOF refit | Close |
| --- | --- | --- | --- | --- |
| Margin | **10.152** | 10.187 (+0.036 ± 0.031) | 10.166 (+0.014 ± 0.023) | 9.786 |
| Total | 10.364 | **10.342** (−0.022 ± 0.055) | 10.349 (−0.015 ± 0.041) | 10.120 |

- On the refit joint base, committed vs drop is +0.020 ± 0.032 (margin) and −0.005 ± 0.056
  (total).
- Every difference is within noise, and the close beats all of them.
- Production now serves the bare base projection.
- With that projection, the FG cover/over calibration slopes still shrink to 0.

### Report-only QB-change subgroup

This was requested after the result and is not part of the rule. A game counts as a QB change if
either team:
- names a different pregame starter from its previous replay game;
- has a non-zero production QB-change flag;
- has a backup flag; or
- has a recorded QB override.

That covers 333 of the 855 test games.

Paired MAE, committed − drop, ± SE (positive means the committed stack is worse):

| | QB-change games | Other games |
| --- | --- | --- |
| Test 2023-25, margin | n 333: +0.040 ± 0.054 | n 522: +0.033 ± 0.036 |
| Test 2023-25, total | n 333: −0.163 ± 0.110 | n 522: +0.069 ± 0.055 |
| Training OOF, margin (2020-22) | n 324: −0.006 ± 0.057 | n 514: −0.018 ± 0.038 |
| Training OOF, total (2019-22) | n 411: −0.090 ± 0.114 | n 694: +0.006 ± 0.055 |

Mean |served margin − close spread| on 2023-25:
- QB-change games: drop 2.72, committed 2.95.
- Other games: drop 1.98, committed 2.12.

For the total, the mean |served total − close total| in QB-change games is 2.88 under drop and
2.66 under committed.

No subgroup differs beyond 1.96 SE. The committed total stack does somewhat better when a QB
changes (about 1.5 SE on test, 0.8 SE on training), which is worth watching. Rolling the total back
is a one-line change (the rollback values are in `stats_qb_adjust`).

## 2. 1H/1Q shares: adopt both

**Candidate** (2016-22, 1,906 games, against the projection served after rule 1):
- 1H: 0.5175 / 0.4814 (committed 0.5244 / 0.4866).
- 1Q: 0.2036 / 0.1822 (committed 0.2052 / 0.1861).

Test 2023-25 (855 games), paired NLL candidate − committed (SE):

| Seg | Home | Away | Margin | Total | Abs margin bias, cand / comm |
| --- | --- | --- | --- | --- | --- |
| 1H | −0.0005 (0.0008) | +0.0001 (0.0006) | +0.0000 (0.0002) | −0.0006 (0.0011) | 0.19 / 0.24 |
| 1Q | −0.0004 (0.0003) | +0.0008 (0.0007) | +0.0005 (0.0003) | −0.0003 (0.0008) | 0.40 / 0.36 (SE 0.22) |

- **Result.** No criterion is worse beyond 1.96 SE. The 1Q margin NLL is the closest, at 1.89 SE.
- **Production effect.** Only on the fallback path, when there are no direct 1H/1Q ridge scores.

## 3. 1H/1Q moneyline outcome calibration: adopt both

Training (out-of-fold ridge, 2017-22):
- 1H: a_hat 1.002, se 0.107, n 1,505 → a* 0.9573.
- 1Q: a_hat 1.044, se 0.203, n 1,286 → a* 0.8934.

Test 2023-25 (ridge fit on 2015-22):

| Seg | n | Raw | Committed (spread reuse) | Candidate | Paired cand − comm |
| --- | --- | --- | --- | --- | --- |
| 1H | 801 | 0.6612 | 0.6894 | 0.6614 | −0.028 ± 0.008 |
| 1Q | 673 | 0.6759 | 0.6892 | 0.6769 | −0.012 ± 0.004 |

Sensitivities (report only):
- **2026**, production ridge coefficients (156 / 131 games): −0.066 ± 0.017 and −0.020 ± 0.010.
- **FG-share fallback path:** training a_hat 1.125 / 1.126; test −0.036 ± 0.008 and
  −0.014 ± 0.005.

This is a display probability only. It adds no edge versus the market, and 1H/1Q stays gated.

## 4. FG moneyline vs the market: shrink to 0

Training (out-of-fold 2019-22, 1,100 games):
- pregame: a_hat 0.009, se 0.145 (95% CI −0.28 to 0.29) → a* = 0.
- sched: 0.048 ± 0.156 → 0.

Test 2023-25 (854 games, 1 tie excluded):

| | Log loss | Brier | Edge ≥ 0.02: games / won / flat ROI at close | Edge ≥ 0.03 |
| --- | --- | --- | --- | --- |
| Close (no-vig) | **0.6077** | 0.2102 | — | — |
| Raw Normal (a = 1, served until now) | 0.6310 (+0.023 ± 0.006) | 0.2203 | 687 / 44.8% / −6.8% | 591 / 44.0% / −6.5% |
| a* = 0 (served now) | 0.6077 | 0.2102 | 0 | 0 |

- **With the pre-round-2 margin,** the raw Normal scores 0.6337. Its 674 games at an edge of 0.02
  or more won 47.9%, for −9.0% flat at the close.
- **Diagnostic only, not used:** a slope fit on the test period itself is −0.14.

## Caveats

- **Method.** Decisions use full-precision statistics; published values are rounded. The FG
  moneyline slope is fit by a damped Newton that fails loudly on non-convergence or separable
  data. Without `--score-test` the script never fits on, predicts or scores 2023-25, including in
  the sched sensitivity.
- **Test numbers already published.** Some 2023-25 numbers appeared in #13: the QB margin +0.036
  and the 1H/1Q direct-calibration diagnostic. Rules 1 and 4 decide on training rows only. Rules 2
  and 3 are holdout gates fixed in advance.
- **QB stacks.** The committed stacks were fit on 2015-22 outcomes, so they are in sample on the
  training rows. They still did not qualify.
- **Point in time.** The pregame replay approximates the starter as the last starter unless listed
  Out/Doubtful. The QB-value hyperparameters were not re-searched.
- **nflverse closing moneylines.** They have no book and no timestamp. They are a benchmark, not a
  quote history.
- **No 2026 FG replay.** The FG-projection rules are scored on 2023-25 only.
- **Ridge in sample.** The production ridge coefficients are in sample through 2025. The rule 3
  holdout uses a 2015-22 fit.
- **Card 1H/1Q moneyline.** The card still uses the raw Normal (slope 1), close to the new board
  slopes (0.96 / 0.89).

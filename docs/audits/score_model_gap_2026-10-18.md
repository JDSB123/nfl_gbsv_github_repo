# Why the stats-only score model trails the close, and what fixes it (2026-10-18)

Research only. No production code changed, nothing deployed, no builds queued. Market lines are
used only to grade results. They are never model inputs.

## Findings first
1. **The ~10.2 margin MAE was the wrong path.** The 10.23 / 10.44 figures came from the
   scores-only fallback. A walk-forward re-run of the **full production joint path** (pbp EPA,
   unit matchups, QBR/NGS, injuries and snap continuity, QB Out overrides, qb_value_v1),
   calling the production `stats_ensemble.predict` one week at a time, gives on 2023-25 (n=855):

   | path | margin MAE | close | gap (±SE) | total MAE | close | gap (±SE) |
   |---|---|---|---|---|---|---|
   | scores-only | 10.234 | 9.786 | +0.448 ± 0.101 | 10.408 | 10.120 | +0.288 ± 0.104 |
   | **full joint (production)** | **10.099** | 9.786 | **+0.313 ± 0.095** | **10.326** | 10.120 | **+0.206 ± 0.086** |
   | full joint, starter unknown ("blind") | 10.213 | 9.786 | +0.427 | 10.337 | 10.120 | +0.217 |

   ATS vs close: 429/835, 51.4%, z = +0.80. O/U vs close: 415/838, 49.5%, z = −0.28.
   The production model is about **3.2% worse than the close on margin MAE and 2.0% worse on totals**.
2. **On margin, the model has no information the close lacks.** Regressing
   (actual − close) on (model − close) gives β = −0.01 ± 0.15 (z = −0.05). For totals,
   β = 0.15 ± 0.17 (z = 0.9). The model and the close disagree by 2.3 pts on average, and that
   disagreement is noise. Where the model disagrees by more than 3 pts it is 0.6 to 1.1 pts worse
   than the close.
3. **The margin gap is in competitive games, not blowouts.** Games still live with 5:00 left
   (n=526) account for the whole margin gap: +0.55 vs the close. Games decided early (n=329)
   show −0.07. Graded against the score at the moment the game was decided, model and close are
   equal (11.55 vs 11.53). By final margin, the gap is +0.63 in 0-3 pt games and +0.71 in 4-7 pt
   games, and about 0 in games decided by 14+. Garbage time is noise to both. The close is simply
   sharper about the true strength of evenly matched teams.
4. **Other segments (margin gap / total gap vs the close):**
   - QB change from the previous game (n=198): +0.40 / +0.14. The same QB (n=657): +0.29 / +0.23.
     Not knowing the starter costs a lot. In QB-change games the blind margin MAE is 11.26,
     versus 10.76 when the schedule QB is known.
   - Injury-differential top quartile: **+0.62 / +0.53**, the largest identifiable segment. It
     contributes 0.15 of the 0.31 margin gap.
   - Weeks 1-4: +0.06 / +0.07 (about even). **Weeks 5-9: +0.54 / +0.22.** Weeks 10-13: +0.36.
     Weeks 14-18: +0.34. Playoffs: 0.00. The model does not lose early. It loses mid-season,
     once books have updated on information beyond box-score EPA.
   - Weather: wind of 15+ mph has a total gap of **+1.11** (n=51). Dome totals: +0.01.
   - The top 5% of misses (n=43) contribute 0.11 of the margin gap. The 50-90% band contributes 0.28.
5. **The qb_value_v1 layer (PR 819) is neutral in the real path.** Margin goes 10.0991 → 10.0994,
   and totals get worse, 10.313 → 10.326. Its research gains were measured on the research
   pipeline, not the production one. (This is an observation on the test window. It was not
   used for selection.)

## Improvements tested (tuned only on ≤2022; tested once on 2023-25; 2026 not used)
Protocol (`experiments.py`): the base is the production walk-forward prediction. Every candidate
is a median (LAD) residual layer on the base, or a free LAD weight refit for the ensemble
candidates. Selection used expanding-window CV with folds 2019-22, trained from 2017, and a
grid search inside each group. Groups were combined by forward selection with a minimum CV gain
of 0.01 pts against the unmodified base. The final layer was refit on 2017-22 and scored once.

| candidate (grid) | margin CV | totals CV |
|---|---|---|
| base (identity) | 10.013 | 10.668 |
| ensemble refit, components (Elo/Massey/ridge/Poisson/EPA/QB/injury) | 10.087 | 10.809 |
| … + elo_v2 (PR 878) / elo_v2 replacing Elo / stack + elo_v2 | 10.099 / 10.086 / 10.029 | — |
| QB value with separate backup replacement level, starter-vs-primary drop (H, K, R, R_backup) | 10.024 | 10.740 |
| opp-adjusted EPA/SR/pass/rush ridge (τ 4-20 wk, offseason gap 0-16 wk, λ) | 10.007 | 10.620 |
| pace: opp-adjusted plays, neutral sec/play, no-huddle | — | 10.648 |
| wind ≥15 + excess wind | — | 10.746 |
| early-season shrinkage toward prior (τ 1-6 wk) | 10.026 | 10.684 |

Selected: **margin: nothing** (no group cleared 0.01 over the base). **Totals: opp-adjusted
EPA (τ12, no gap, λ900) + pace (plays τ8)**, with a CV gain of 0.073.

**Single test, 2023-25:**

| | margin MAE | gap vs close | ATS vs close | total MAE | gap vs close | O/U vs close |
|---|---|---|---|---|---|---|
| production base | 10.099 | +0.313 | 429/835 51.4% z +0.80 | 10.326 | +0.206 | 415/838 49.5% z −0.28 |
| selected layer | 10.099 (=base) | +0.313 | same | **10.413** | +0.293 | 420/848 49.5% z −0.27 |

The selected totals layer **failed out of sample** (+0.087 ± 0.087). It under-projected
2024-25 totals by 2-3 pts, a scoring-level drift in the absolute plays/EPA features that ≤2022
did not reveal. **The best version is the current production path, unchanged.**

Disclosure only (each group fit alone on ≤2022 and scored on 2023-25; not used for selection):
margin QB-backup layer 10.072 (−0.028 ± 0.026), stack + elo_v2 10.079, opp-adjusted EPA 10.125,
early shrinkage 10.127. Totals wind 10.306 (−0.021 ± 0.042), QB 10.321, opp-adjusted EPA
10.331, pace 10.362. Every change is within about 1 SE. The CV ranking on ≤2022 did not predict
the test ranking.

## Honest bottom line
- In production, the gap to the close is **0.31 pts on margin (3%) and 0.21 on totals (2%)**,
  not 0.45. None of the five requested improvements narrows it by more than noise out of sample.
- The remaining gap is information the close has and box scores do not: market-quality strength
  estimates in close games, injury and availability news (largest segment), and mid-season
  updates. Garbage time, early-season priors and blowouts are not where the model loses.
- Most promising next inputs: (a) a better injury and availability signal, since the
  top-quartile injury games carry half the margin gap; (b) the projected starter at prediction
  time (blind vs known starter is worth 0.11 MAE overall and 0.5 in QB-change games); (c) a
  nonlinear wind effect on totals. Each one needs a fresh pre-registered test. 2023-25 has now
  been looked at several times, so 2026 should be the next clean holdout.
- Production note (not used for tuning): the 2026 YTD full-path totals are 11.48 vs a close of
  10.63, O/U 28/79 (z −2.6). This is worth monitoring.

## Reproduce
```
PY=<venv with repo deps + scikit-learn>
cd scripts/research/score_gap
for s in 2017 ... 2026; do $PY backtest_joint.py $s --mode sched --elo-v2-src <PR878 checkout>/src; done
for s in 2017 ... 2026; do $PY backtest_joint.py $s --mode blind; done   # and --mode scores
$PY pbp_summary.py && $PY features.py
$PY step1_summary.py && $PY decompose.py && $PY experiments.py
```
Inputs: the nflverse cache (`NFLVERSE_CACHE`: games, pbp, snaps, injuries, NGS) and QBR
(`NFLVERSE_EXTRA`). Outputs: `SCOREGAP_OUT` (default `/workspace/scoregap_out`).
Machine-readable results: `docs/audits/score_gap/{step1,decompose_sched,experiments}.json`.
Limitations: the historical "sched" QB is the actual starter, which is mildly optimistic.
Depth-chart change features exist only for 2026. Production stack weights were fit on 2016-22,
so base CV on ≤2022 is partly in-sample, which biases selection against weight refits. The
test-window disclosure table above covers that.

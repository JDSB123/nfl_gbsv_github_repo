# Results: player availability + projected starting QB + nonlinear wind (2026-10-18)

The pre-registration is `availability_qbproj_prereg_2026-10-18.md` (commit 847813b). Amendment A
and the frozen layer were committed in 51a71a4, before any test scoring. Each test window was
scored once (`evaluate.py`). This is research only. No production code changed, nothing was
deployed, and no builds were queued.

## Verdict
**This does not count as an improvement under the pre-registered rule.** It is worse on the
primary test (2026 wk1-5, n=79), though inside 1 SE. It is better on the secondary window
(2023-25), and for totals the wind variant improves by about 2 SE there. Nothing should ship. The
wind and availability totals layer is a forward-tracking candidate.

## Primary: 2026 weeks 1-5 (n=79), graded against the close
| | margin MAE | gap to close (9.779) | ATS vs close | total MAE | gap to close (10.627) | O/U vs close |
|---|---|---|---|---|---|---|
| base (pregame production path) | 9.912 | +0.13 ± 0.32 | 39/73 53.4% z +0.59 | 11.596 | +0.97 ± 0.30 | 29/79 36.7% z −2.36 |
| **A** (rule-selected) | 9.995 | +0.22 ± 0.30 | 38/73 52.1% z +0.35 | 11.696 | +1.07 ± 0.35 | 28/79 35.4% z −2.59 |
| **B** (A + wind) | 9.995 | +0.22 | same as A | 11.791 | +1.16 ± 0.38 | 30/79 38.0% z −2.14 |
| oracle (actual starter known) | 9.948 | +0.17 | 38/72 52.8% z +0.47 | 11.485 | +0.86 | 28/79 35.4% z −2.59 |

Paired change vs base: A margin +0.08 ± 0.11; A total +0.10 ± 0.20; B total +0.19 ± 0.22.
All three are worse, all within 1 SE. As expected, n=79 cannot resolve changes smaller than
about 0.2-0.4 pts. The base itself is 1 pt worse than the close on 2026 totals. Every variant
leans the wrong side (O/U z ≈ −2.4), so 2026 totals have a problem that predates these features.

## Secondary: 2023-25 (n=855; viewed before, supporting evidence only)
| | margin MAE (close 9.786) | ATS vs close | total MAE (close 10.120) | O/U vs close |
|---|---|---|---|---|
| base (pregame) | 10.213 | 423/835 50.7% z +0.38 | 10.364 | 419/840 49.9% z −0.07 |
| A | 10.197 (−0.017 ± 0.027) | 414/835 49.6% z −0.24 | 10.293 (−0.071 ± 0.057) | 448/848 52.8% z +1.65 |
| **B** | 10.197 | 49.6% z −0.24 | **10.229 (−0.135 ± 0.069)** | **465/848 54.8% z +2.82** |
| oracle (actual starter known) | 10.099 | 51.4% z +0.80 | 10.326 | 49.5% z −0.28 |

With B, the totals gap to the close narrows from +0.24 to +0.11. That is the closest the stats
model has come on totals. It does not hold up in 2026 (−2.1 z there), and 2023-25 has been looked
at several times, so the 2.8 z should be treated as heavily discounted.

## What was built (all as of prediction time)
- **Projected starting QB.** The team's primary starter returns if they are on this week's
  report and not Out/Doubtful. An Out/Doubtful starter is replaced by the QB with the most recent
  dropbacks. A Questionable starter enters as a P(play) mix. Starter accuracy: 88.0% vs 86.1%
  for last starter (2026); 88.3% vs 86.8% (2023-25); 90.8% vs 88.5% (≤2022).
  - It recovers only about 0.02 of the 0.11 margin MAE that knowing the actual starter is worth.
    Most of that value is in information injury reports do not carry: benchings, week-1
    starters, late scratches.
  - In production, the nflverse projected-starter field is the better source, when present.
  - Layer: margin +15.2 × Δ QB value. Halflife 16 QB-games, K = 50, replacement level 0.
- **Player availability.** Role is snap share over the last 8 team games, for OL/WR/TE/RB/DL/
  LB/CB/S. P(miss) is a ≤2022 table indexed by report status × practice status × played-last-game.
  For example, Questionable+DNP: 0.57; Questionable+LP: 0.24; Questionable+FP: 0.11; not listed
  and missed last game: 0.88. Skill players also carry EWMA scrimmage EPA.
  - **Margin: it did not help in CV** (10.088 vs 10.068) for any variant (per-group, off/def,
    collapsed; raw or relative), so it is not in the margin layer.
  - Totals: −0.58 × offense missing + 0.45 × defense missing + 0.18 × skill-EPA missing, all
    summed over both teams.
- **Nonlinear wind.** Open-Meteo kickoff wind: −0.98 pts/mph above 10 mph and +0.90 above
  15 mph, so the effect saturates at about −5 pts by 15 mph.
  - Pooled CV did not select it. Folds 2019 and 2020 got worse; 2021 and 2022 improved by 0.11
    and 0.18. It was forced in as pre-registered Variant B.

## Findings that matter regardless
1. **Production never sees weather.** nflverse `temp`/`wind` are filled only after the game
   (2026 week 5 is still blank), so every earlier backtest that used them was optimistic.
   Removing them costs 0.03 total MAE on 2023-25 and about 0 on 2026 (−0.01). A forecast feed such as the
   Open-Meteo forecast API would be needed in production.
2. The fair production baseline, with the starter unknown and no weather, is **10.21 / 10.36 on
   2023-25**, not 10.10 / 10.33.
3. The residual layers need **no intercept**. On ≤2022 the season-level total bias swings from
   −2.6 to +1.4, and learning it from past seasons adds error.

## Reproduce
```
cd scripts/research/score_gap && for s in 2017..2026; do $PY backtest_joint.py $s --mode pregame; done   # + --mode sched
cd ../availability && $PY build_features.py && $PY tune.py && $PY evaluate.py
```
Weather for 2026 comes from `bakeoff/scripts/evaluation/fetch_open_meteo_weather.py
--first-season 2026 --last-season 2026` (set the `OM_2026` path). Historical files:
`open_meteo_kickoff.csv` in the nflverse cache. Machine-readable outputs are in
`docs/audits/availability/` (frozen.json, pmiss_table.json, evaluation.json).

**Limitations:**
- The nflverse injury file carries one practice status per player-week, not the day-by-day log.
- Historical depth charts were downloaded but not used for QB order, because of timestamp
  ambiguity. Recent dropbacks serve as the depth proxy.
- OL/DL/CB value is snap-share only. There is no per-player quality metric.
- Open-Meteo is ERA5 reanalysis at kickoff (observed), standing in for a near-kickoff forecast.

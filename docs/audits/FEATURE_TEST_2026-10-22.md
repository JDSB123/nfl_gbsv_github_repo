# Candidate feature test: red zone, 3rd/4th down, head-to-head (2026-10-22)

Scope: add candidate stats features to `stats_ensemble_v5_joint` (+ the live QB/injury
residual, i.e. production) and keep only those that improve the 2026 holdout without
worsening 2023-25. Markets are never inputs.

## Protocol
- Inputs strictly prior to kickoff: team rates pool each team's previous 16 games (across
  seasons, `shift(1)`), shrunk to the 2015-16 league rate (RZ 20 drives, 3rd down 50 att.,
  4th down 15 att.). Head-to-head: prior meetings in the last 6 seasons, venue-adjusted
  (1.5 pts) margin from today's home view, shrunk with 4 pseudo-games of 0.
- Matchup features: margin = (home off + away def allowed) - (away off + home def allowed);
  total = sum of both. Feature history from 2015; model rows from 2017 (first season with
  walk-forward base predictions).
- Walk-forward annual refit: season S predicted by a ridge fit on 2017..S-1 (residual on the
  production margin / total). Ridge alpha tuned only on 2019-2022 folds.
- Judge: 2026 wk1-6 (93 games, primary) and 2023-25 (855 games, must not be worse).
  Brier uses the shipped Platt calibration (a=0.128357, b=-0.035295); ECE = 10-bin expected
  calibration error. Δ = paired MAE change vs production (mean ± SE).
- Baseline reproduces production exactly: 2026 63.4% winners, margin MAE 9.531.

## Results (scripts/research/feature_test_20261022/exp_candidates.py)
| Variant | 2026 win% | 2026 margin MAE | 2026 total MAE | 2026 Brier | 2026 ECE | 23-25 win% | 23-25 margin MAE | 23-25 total MAE | 23-25 Brier | 23-25 ECE |
|---|---|---|---|---|---|---|---|---|---|---|
| Production (v5_joint + QB/injury residual) | 63.4 | 9.531 (+0.000±0.0) | 11.504 (+0.000±0.0) | 0.2226 | 0.1073 | 64.7 | 10.182 (+0.000±0.0) | 10.364 (+0.000±0.0) | 0.2202 | 0.0199 |
| + Red-zone TD rate (margin + total) | 63.4 | 9.53 (-0.001±0.011) | 11.413 (-0.092±0.052) | 0.2229 | 0.1038 | 64.6 | 10.182 (+0.000±0.003) | 10.339 (-0.025±0.009) | 0.2202 | 0.0194 |
| + 3rd-down conv. rate | 63.4 | 9.516 (-0.015±0.008) | 11.497 (-0.007±0.008) | 0.2223 | 0.1035 | 64.6 | 10.182 (+0.000±0.002) | 10.363 (-0.001±0.002) | 0.2202 | 0.0172 |
| + 4th-down conv. rate | 63.4 | 9.536 (+0.005±0.007) | 11.559 (+0.055±0.03) | 0.2225 | 0.0961 | 64.7 | 10.182 (-0.000±0.002) | 10.355 (-0.009±0.014) | 0.2202 | 0.0197 |
| + Head-to-head (6 seasons, shrunk) | 63.4 | 9.538 (+0.007±0.008) | 11.504 (+0.000±0.0) | 0.2224 | 0.1134 | 64.8 | 10.191 (+0.009±0.006) | 10.364 (+0.000±0.0) | 0.2203 | 0.0166 |
| + All four combined | 63.4 | 9.557 (+0.026±0.036) | 11.465 (-0.039±0.069) | 0.2238 | 0.0926 | 64.1 | 10.19 (+0.008±0.013) | 10.348 (-0.016±0.021) | 0.2203 | 0.0225 |

## Decisions
- **Red-zone TD rate, totals: SHIPPED** (totals only; margin unchanged, so winner %, Brier and
  calibration are identical to production). Live-code backtest
  (`exp_live.py`, using `gbsv_nfl.models.stats_rz_total` on `aggregate_pbp_all` unit rows,
  drive-weighted): total MAE 2026 11.504 -> 11.425 (Δ -0.080 ± 0.044), 2023-25
  10.364 -> 10.350 (Δ -0.014 ± 0.006). alpha=1 chosen honestly on 2019-22 folds. On the
  margin side RZ adds nothing (Δ ≈ 0.000) and 23-25 winners drop one game, so it is not used.
- **3rd-down conversion: not shipped.** 2026 margin Δ -0.015 ± 0.008, but 2023-25 winners
  64.7 -> 64.6% (worse) and no total gain.
- **4th-down conversion: not shipped.** 2026 margin and total both worse.
- **Head-to-head: not shipped.** Worse margin MAE in both windows (2026 +0.007, 23-25
  +0.009); 2026 ECE worse. H2H is already explained by team strength.
- **All combined: not shipped.** 2026 margin MAE 9.557 (+0.026), Brier worse.

## Live change
`stats_rz_total` adds `total_adjustment = 0.434 * (rz_s - 0.0326) / 0.1237` to the FG total
(split evenly between teams, simulated totals shifted) on the joint path, recorded as
`components.rz_total_residual`. Unit aggregates gain `rz_drives` (cache key
`pbp_units_v4_rzdrives`; the first board build after deploy re-aggregates 3 seasons of PBP).
With a pre-v4 cache the residual is skipped. Week-7 examples: NE @ CHI -0.22, PIT @ NO -0.28,
SF @ ATL +0.83 points.

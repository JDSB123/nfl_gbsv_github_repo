# QB/injury residual: lineman sign audit + roster-departure refit — 2026-11-19

Trigger: IND@HOU (wk 11) showed `qb_injury_residual` = -2.72 home points with the `ol` term
contributing about -0.66 for HOU, i.e. Indianapolis' missing tackles appeared to *help*
Indianapolis. The market (HOU -13, 24 books) was far from the model (HOU -5.5).

## Root cause of the "wrong-sign" OL term
Not a feature-construction or sign-convention bug. `ol` is home-minus-away snap-weighted
Out/Doubtful absences, and the residual is fit on `actual margin - joint base margin`.
The joint base already penalises the same absences through `inj_d`
(Out 1.0 / Doubtful 0.85 x position weight x snap share; OL weight 0.6, the top tier):
0.807 (stack v4) x 1.185 + 0.212 (enet) x 0.379 = **1.037 points per unit**, so an Out
starting tackle costs his team ~0.62 points in the base. The residual's `ol` coefficient
(+0.388 points/unit) is a correction to that hand-set prior, not a standalone effect; the
combined effect is still ~-0.23 points against the team missing the lineman. For IND@HOU the
base `inj_d` term gives HOU +1.27, the residual absence groups -1.85 (mostly HOU's own RB/DL
absences), so reading the residual alone was misleading.

What was genuinely missing was a guarantee: the fit was unconstrained, and with lighter
ridge shrinkage (alpha 1-100) the unconstrained OL correction is 0.55-0.58 points/unit,
larger than the base penalty for a Doubtful OL (0.529) - i.e. the net sign *can* flip.

## Fix
* `stats_residual.ABSENCE_UPPER_BOUNDS`: per-group upper bound on the residual coefficient
  = base penalty x smallest Out/Doubtful status weight x smallest position weight in the
  group, derived from the live base coefficients (no hard-coded numbers). The refit solves the
  ridge as bounded least squares, so base + residual can never make a team's own missing
  players raise its margin. A unit test asserts the served coefficients satisfy the bounds and
  that every Out/Doubtful position's net effect is against its own team.
* Board components now carry `qb_injury_residual.absence_terms`
  (`base_injury_margin`, `residual_absence_margin`, `net_absence_margin`) so the net effect is
  visible instead of only the residual correction.

## Roster departures (traded / released players)
`stats_residual.departures` + `RosterIndex` (nflverse weekly rosters): non-QB players with
snaps for the club in its last 6 games this season whose latest roster row at or before the
game week shows them with another club or cut/traded/retired; valued like `injury_impact`.
Point-in-time: roster rows after the game week and snaps from the game week onward are never
read; players with no roster rows (data gaps) or ambiguous name keys are not counted.
IND wk 11: Q. Nelson (SEA), D. Buckner (SF), J. Downs (KC), K. Allen (SF), G. Pratt (cut) =
1.86 units vs HOU 0.21.

## Refit (one run, `scripts/research/residual_refit_20261119/`)
Same protocol as 2026-10-21: frozen pregame joint base, alpha tuned on 2019-22 folds
(1000 both), walk-forward annual refit, final fit 2017-2025, 2026 wk1-10 untouched holdout
(150 games). Win prob = board's normal margin probability (sd 11.75); market = no-vig
closing moneyline (nflverse); ATS vs nflverse closing spread, pushes excluded.

| window | model | margin MAE | winner % | win LL | win Brier | win skill vs no-vig | ATS LL | ATS Brier |
|---|---|---|---|---|---|---|---|---|
| 2023-25 (855) | frozen base | 10.2134 | 63.74 | 0.63531 | 0.22184 | -0.0454 | 0.72007 | 0.26196 |
| 2023-25 | v1 walk-forward (current spec) | 10.1818 | 64.68 | 0.63309 | 0.22092 | -0.0417 | 0.71647 | 0.26050 |
| 2023-25 | v2 = v1 + dep, bounded | 10.1856 | 64.56 | 0.63320 | 0.22095 | -0.0419 | 0.71669 | 0.26061 |
| 2026 wk1-10 (150) | current production | 9.6694 | 68.67 | 0.60864 | 0.21050 | +0.0108 | 0.70079 | 0.25356 |
| 2026 wk1-10 | v2 | 9.6673 | 68.67 | 0.60861 | 0.21048 | +0.0108 | 0.70063 | 0.25348 |

(Production coefficients are in-sample for 2023-25, so the v1 walk-forward row is the fair
comparison there.) Paired margin |err| v2 - v1: 2023-25 +0.0038 (SE 0.0020), 2026 -0.0020
(SE 0.0018). The departure coefficient is -0.087 points/unit (univariate +0.33 +/- 0.93): the
base `cont_d` snap-continuity term already prices most departures once a game has been played
without the player. v2 would move IND@HOU by +0.14 HOU points.

**Decision: v2 not deployed** (worse on every 2023-25 metric, gains on 2026 < 1 SE).
The bounded v1 refit reproduces the production coefficients exactly (max |beta diff| 1.6e-15;
OL 0.388 <= bound 0.529), so served margins are unchanged; the bounds and the net
`absence_terms` ship. Departures stay research-only until they show out-of-sample skill.
Full numbers: `scripts/research/residual_refit_20261119/refit_results.json`.

Reproduce: `mv1019/refresh_inputs.sh` (nflverse 2026 inputs, base preds wk1-10),
`stats_improvement_20261021/live_residual_bt.py` -> `rawfeats.pkl`,
`residual_refit_20261119/build_departures.py` -> `depfeats.pkl`, then `fit.py rawfeats.pkl`.
Weekly rosters: nflverse `weekly_rosters/roster_weekly_{2017..2026}.csv` (fetched 2026-11-19).

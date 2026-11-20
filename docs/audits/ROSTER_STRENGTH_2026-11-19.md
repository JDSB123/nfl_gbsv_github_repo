# Roster strength (player-value) live enablement — 2026-11-19

**Status:** ENABLED live by owner decision on 2026-11-19 at 6:17 PM CST ("Ship roster
strength now even though it failed testing"). **It FAILED the acceptance test.**
Model id: `roster_strength_snap_value_prior_week_v1`. Revert by setting the app setting
`GBSV_ROSTER_STRENGTH_ENABLED=0` (the default is on). No code change is needed to revert.

## What it does
For each team before a game:
- **Contributors:** non-QB players with snaps in the team's last 6 games this season.
- **Value:** position weight × mean snap share over the player's last 6 appearances.
- **Unavailable** if any of these holds:
  - the week's injury report lists the player as Out or Doubtful;
  - his current ESPN team-roster entry carries IR, PUP, NFI or a suspension;
  - he is no longer on the ESPN team roster (traded, cut, released).
- **Home margin adjustment:** `-0.426 × (home unavailable value − away unavailable value)`.
  This is added on top of the v1 QB/injury residual.
- **Missing ESPN roster:** that team counts only injury-report absences.
- **Audit field:** each game's `components.qb_injury_residual.roster_strength` records
  `enabled`, `model_id`, `acceptance: FAILED`, the coefficient, the adjustment and the
  per-side breakdown.

## Fit (leakage-free variant)
- Roster status comes from the *prior week's* nflverse weekly roster. Same-week rows are
  revised through game day and leak late information.
- The coefficient comes from a walk-forward bounded ridge (alpha 1000), fit jointly with the
  v1 residual features on 2017–2025.
- Live serving uses the v1 coefficients unchanged plus this one term, which approximates the
  joint fit.
- Departure evidence differs between fit and serving. The fit required positive evidence of
  departure from nflverse. Live, a player absent from the ESPN team roster counts as gone.

## Backtest (production v1 is the baseline)
| Window | Spec | MAE | Home-win skill vs no-vig | Win Brier | ATS log loss | ATS Brier |
|---|---|---|---|---|---|---|
| 2023-25 (855 games) | v1 (production) | 10.1818 | -0.04173 | 0.22092 | 0.71647 | 0.26050 |
| 2023-25 | roster strength, prior-week roster | 10.1798 | **-0.04198 (worse)** | 0.22092 (tie) | 0.71622 | 0.26036 |
| 2026 wk1-10 (150 games) | v1 (production) | 9.6694 | +0.01075 | 0.21050 | 0.70079 | 0.25356 |
| 2026 wk1-10 | roster strength, prior-week roster | 9.6435 | +0.01074 (tie) | 0.21032 | 0.69848 | 0.25248 |

- **Result:** acceptance requires beating production on every metric in both windows. This
  spec fails 2023-25 home-win skill, and 2023-25 win Brier is only a tie.
- **Same-week roster variant:** it passed every metric, but it uses game-day-revised rosters
  (leakage), so it was not shipped.
- **Retest:** dated roster snapshots (PR 1379, `rosters/snapshots/`) will allow a fair retest
  once at least 3 weeks of snapshots exist.
- **Gating:** official picks stay gated and staking stays PASS. This change does not touch
  pick or staking gating.

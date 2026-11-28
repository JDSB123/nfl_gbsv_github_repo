# Pre-registration: player-level availability + projected starting QB + nonlinear wind (2026-10-18)

This was written and committed **before** any 2026 or 2023-25 outcome was scored for these
features. It is research only and changes nothing in production.

## Primary test (pre-registered)
**2026 regular season weeks 1-5**: every game with a final score in the nflverse `games.csv`
cache (snapshot 2026-10-17, n = 79). Lines are the nflverse closing `spread_line` / `total_line`.
**Secondary**: 2023-25 (n = 855). That window has already been viewed several times, so it is
reported only as supporting evidence.

## Base
The production full joint path (`stats_ensemble_v5_joint`), walk-forward, in **blind QB mode**:
the target-week starter is not taken from the schedule. The base uses the last starter, replaced
only if that player is Out/Doubtful. Historical schedule QB names are the actual starters, so
using them would leak information. The sched-mode (actual-starter) run is reported only as an
oracle reference.

## Candidate features (all computed as of prediction time, from data before the target week)
1. **Projected starting QB.** Rules are fixed in advance (`qb_projection.py`). The primary
   starter is the team's most frequent starter in its last 8 games. They return if they appear
   on this week's injury report with a status other than Out/Doubtful. A primary or last starter
   listed Out/Doubtful is replaced by the QB with the next-most recent dropbacks. A Questionable
   starter enters as a probability mix of starter and backup, using an empirical P(play) taken
   from ≤2022. Feature: the change in QB value (shrunk EWMA EPA/dropback) between the projected
   starter and the last starter, by side (diff and sum).
2. **Player-level availability by position group** (OL, WR, TE, RB, DL, LB, CB, S; QB
   excluded). Role is the player's mean snap share over the games they played in the team's
   last 8. P(miss) is an empirical table indexed by report status × practice status × played
   last game, estimated on ≤2022 only. Expected missing value per group is Σ P(miss)·role.
   A "relative" variant subtracts the team's realized missing value averaged over its prior 8
   games. Skill players also get Σ P(miss)·EWMA scrimmage EPA per game. The position-group
   weights (the WAR-style value) are learned by the layer on ≤2022.
3. **Nonlinear wind for totals.** The source is Open-Meteo ERA5 kickoff-hour 10 m wind, used as
   a stand-in for a near-kickoff forecast; nflverse `wind` is filled only after the game, so
   production never sees it. Outdoor/open games only. Hinges at 10, 15 and 20 mph, plus an
   indicator for precipitation ≥ 1 mm.

## Fitting and selection (≤2022 only)
- Median (LAD) residual layer on the base prediction (base weight fixed at 1).
- Expanding-window CV, folds 2019-2022, training from 2017. Grid choices (QB halflife/shrink,
  availability raw vs relative, per-group vs offense/defense collapse) are made inside each group.
- Forward selection across groups with a minimum pooled CV gain of 0.01 pts. Margin and total are
  selected separately.
- Final fit on 2017-2022. The coefficients are written to `frozen.json` and committed before
  evaluation.

## Metrics (reported for base, candidate and oracle)
- MAE vs actual and vs the close, and the paired gap to the close (±SE).
- Paired change vs base (±SE).
- ATS vs close: win %, pushes and zero-edge games excluded, z = (w − n/2)/√(n/4).
- O/U vs close, scored the same way.
- QB projection accuracy (projected starter = actual starter), compared with last-starter accuracy.

## Decision rule and power
- "Improvement" means a lower MAE than the base on 2026 wk1-5 **and** a lower MAE than the base on
  2023-25.
- Shipping would additionally need ATS/O-U z ≥ 1.64 on the primary test. That is not expected:
  with n = 79, the SE of the MAE change is about 0.05-0.15 pts, and z = 1.64 needs about a
  59% win rate.
- Changes inside ±1 SE are reported as no effect.

## Amendment A (committed before any 2026 or 2023-25 scoring of these features)
Two changes were made, both based only on ≤2022 cross-validation:
1. **The layer intercept is now a CV choice (on/off).** On ≤2022 the season-level bias of the
   total residual is non-stationary (median by season ranges from −2.6 to +1.4), so an intercept
   learned from earlier seasons adds error. CV picked **no intercept** for both margin and total.
2. **The rule selected no wind for totals.** Pooled CV gain was −0.003: the 2019 fold (trained on
   2017-18 only) and the 2020 fold (no crowds) got worse, while 2021 and 2022 improved by 0.11 and
   0.18. The user explicitly requested a nonlinear wind effect, so a second variant is now
   pre-registered:
   - **Variant A (rule-selected; primary):**
     - margin = base + 15.24·Δ projected-QB value
     - total = base − 0.58·off_missing + 0.45·def_missing + 0.18·skill_EPA_missing
   - **Variant B (wind forced):** Variant A plus, on totals only, −0.98·(wind−10)⁺ + 0.90·(wind−15)⁺.
     That is about −1 pt/mph from 10 to 15 mph, then nearly flat.
   - Frozen coefficients: `docs/audits/availability/frozen.json` (fit 2017-22).
   - Availability did not help margin in CV (10.088 vs base 10.068), so it is not in the margin layer.

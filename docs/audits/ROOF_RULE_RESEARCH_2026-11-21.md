# Pre-game roof rule for retractable-roof stadiums (2026-11-21, shipped: always closed)

**Status:** owner approved shipping **always_closed** on 2026-11-21 (10:59 PM CST). Shipped on
branch `fix/retractable-closed-20261121` under pipeline 12 (nfl-gbsv-ci). See "Shipped" below.
The research sections are unchanged from the draft.
**Script:** `scripts/research/roof_rule_20261121/roofrule.py`. **Results:** `results.json` in the
same folder.

## Problem
nflverse leaves `roof` blank until a game is played. Live serving treats a blank roof as
outdoors (`dome=0`, forecast wind), so ARI, ATL, DAL, HOU and IND home games are served as
outdoor games. Training and backtests use the realized roof (`closed`/`open`).

## Exact effect on the model
- **Spreads:** no roof term in the margin models, so roof never moves a spread. ATS is
  unaffected.
- **Totals:** roof enters only through the v3 totals ridge (`dome` +2.215372;
  `wind = max(wind-10,0)` at -0.315832). The v3 total is then shrunk by the QB stack
  (x0.406899). So closing the roof moves the final total by
  0.406899 x (2.215 + 0.316 x wind_excess), which is **+0.90 points with no wind**.
- **Correction to the earlier ~52.3 estimate for TEN@DAL:** it ignored the 0.407 stack. The
  correct closed-roof total is **49.7**, against 47.9 live and 55.5 in the market.

## Data and leakage controls
- **Games:** 2018 to 2026-11-20 at the five venues; international games excluded.
- **Roof label:** nflverse `roof` (`closed` = 0; `open`/`outdoors` = 1).
- **Weather:** Open-Meteo archive hourly at the venue: temperature, wind and humidity at the
  kickoff hour, and precipitation from 6 hours before to 3 hours after. This is a proxy for
  the forecast; realized weather is slightly optimistic. nflverse `temp`/`wind` are never
  read, because they are blank exactly when the roof is closed (leakage).
- **Model totals:** `bt_pregame` walk-forward predictions, recomputed for each roof variant
  with the formula above.
- **Protocol:** tune on 2018-22, freeze, then evaluate 2023-25 and 2026 to date.

## Rules compared
- **current_outdoor:** blank roof is outdoors (live today).
- **always_closed.**
- **venue_modal_prior_seasons:** closed unless the venue's open share in prior seasons is
  above 0.5. This was identical to always_closed in every period.
- **weather_tuned:** grid search on 2018-22 over temperature band, precipitation, wind and
  venue set. Frozen result: open when 55-80F, at most 0.2 mm precipitation, wind at most
  15 mph, and the venue is ATL or IND.
- **oracle:** the realized roof (upper bound; what the backtests use).

**Pre-game announcements:** I found no structured per-game roof field. ESPN's venue
`indoor` flag is static, and the Odds API has none.

## Results
Total MAE is against the actual total, "vs close" is against the nflverse closing total, and
O/U is the directional hit rate against the closing line.

| Period (n games) | Rule | Roof accuracy | Total MAE | MAE vs close | O/U hit |
|---|---|---|---|---|---|
| 2018-22 tune (207; 30 open) | current_outdoor | 0.145 | 11.154 | 2.498 | 0.473 |
| | always_closed | 0.855 | 11.054 | 2.213 | 0.483 |
| | weather_tuned | 0.899 | 10.999 | 2.234 | 0.483 |
| | oracle | 1.000 | 11.020 | 2.266 | 0.478 |
| 2023-25 holdout (130; 11 open) | current_outdoor | 0.085 | 10.055 | 2.068 | 0.504 |
| | **always_closed** | **0.915** | 10.022 | 2.185 | 0.508 |
| | weather_tuned | 0.792 | 9.985 | 2.138 | 0.562 |
| | oracle | 1.000 | 10.027 | 2.153 | 0.500 |
| 2026 holdout (23; 7 open; 22 with predictions) | current_outdoor | 0.304 | 9.788 | 3.488 | 0.455 |
| | always_closed | 0.696 | 9.432 | 3.423 | 0.429 |
| | weather_tuned | 0.870 | 9.535 | 3.462 | 0.429 |
| | oracle | 1.000 | 9.451 | 3.378 | 0.429 |

**Paired difference in total MAE, always_closed minus current (bootstrap 95% CI):**
- 2018-22: -0.100 [-0.244, 0.046]
- 2023-25: -0.033 [-0.202, 0.139]
- 2026: -0.356 [-0.682, -0.011]
- The mean shift in total is +0.91 to +1.03 points.

**Findings:**
- The weather rule does not generalize. Roof accuracy goes 0.899 (tune) to 0.792 (2023-25)
  to 0.870 (2026).
- always_closed is the most accurate frozen rule on the main holdout (0.915) and the
  simplest.
- 2026 is different: 7 of 23 games were open (30%), against 30 of 207 (14.5%) in 2018-22 and
  11 of 130 (8.5%) in 2023-25. IND was open 3 of 5 and ATL 2 of 5.
- The prediction effect is small and mostly within noise. Total MAE improves in every period,
  significantly only in 2026. Distance to the closing line gets worse in 2023-25 (2.068 to
  2.185) but better in 2018-22 and 2026.
- Every rule leaves a large negative total bias at these venues (-2.3 to -4.7 points). That is
  a separate, bigger issue than the roof.

## Recommendation
Ship **always_closed** for retractable venues when the pre-game `roof` is blank.
- It is identical to the prior-season venue-modal rule and matches the label the model was
  trained on in 85-92% of games.
- Weather-based opening is not supported out of sample.
- When a game's realized roof is known (post-game), it is still used for training and
  backtests, as now.

**Remaining 18 games:** under the recommendation every one is served closed, which adds
0.906 + 0.1285 x forecast wind_excess points to the current live total.
- TEN@DAL 47.9 -> **49.7** (market 55.5)
- PHI@DAL 44.8 -> 45.7
- BAL@HOU 45.6 -> 46.5
- NYG@IND 39.8 -> 40.7
- WAS@ARI 39.6 -> 40.5
- DET@ATL 47.1 -> 48.0
- The other 12 (weeks 15-18) get about +0.9 points each.

## Shipped (2026-11-21)
1. **Maintained list:** `gbsv_nfl.canonical.venues.RETRACTABLE_ROOF_STADIUM_IDS` =
   PHO00 (ARI), ATL97 (ATL), DAL00 (DAL), HOU00 (HOU), IND00 (IND). International and
   neutral venues are not on it.
2. **Resolver:** `pregame_roof_value(roof, source_venue_id)` returns the recorded roof when
   there is one (`dome`, `closed`, `open`, `outdoors`, ...). It returns `closed` only when the
   roof is blank and the venue is on the list. Any other blank stays blank (outdoors).
3. **Applied everywhere live code decides indoor vs outdoor:**
   - `board._roof` and `board._to_rows` (the `GameRow.roof` that drives the
     `stats_ensemble` `indoor` rule: `dome=1`, `wind=0`);
   - board weather integrity (`NOT_APPLICABLE_INDOOR`);
   - `feature_health` (it receives `board._roof` values);
   - the `forecast_weather` fill (it no longer fetches these games).
4. **Not changed:** no retraining and no coefficient change; backtests and research scripts
   read the realized post-game roof from games.csv; completed games keep their realized
   label; `pregame_weather` capture records keep the raw nflverse roof; the legacy
   `features/builder.py` features are unchanged. Spreads have no roof term.
5. **Tests:** `tests/unit/test_retractable_roof_rule.py`.
6. **Expected live effect:** about +0.9 points on the total for each upcoming game at these
   venues (+0.1285 x forecast wind excess); TEN@DAL 47.9 -> about 49.7.

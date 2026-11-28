# Player-prop expansion: research (2026-10-18)

This is research only. Nothing was deployed. Market lines are never inputs to the projections.

## Data inventory (2023–25, games with priced quotes)
- **Odds API historical props:** there are T-24h and close snapshots for 2023–25 (all markets below, on the main US books). New today: **T-6h** snapshots for 19 non-tackle markets (855 games, region `us`, `pull_t6.py.txt`). The T-6h tackle snapshots come from the 2026-10-17 tackle study. The full counts by market, snapshot and season are in `inventory_quotes.csv`. Every requested market has 750–855 games at T-24h, T-6h and close. The exceptions are sacks (~530–560), PATs (~570, which start in 2024) and solo tackles at T-24h (372).
- **Not covered:** we have no T-6h or T-24h data for longest completion. ESPN has no "long pass" stat, so it can't be graded, and it was dropped.
- **BetsAPI / bet365:** BetsAPI history only goes back for ML, spread and total. **There are no bet365 prop quotes for 2023–25**, so bet365 can't be backtested. The 2026 captures are evaluated as a shadow book below.

## Pre-registered method (`sweep2.py.txt`)
- **Projection (stats only).** For each player I take the EWMA of the graded stat over prior played games (at least 3). That is multiplied by (2-game snap share / EWMA snap share)^beta, clipped to 0.5–1.5, and by q_mult if the player was listed Questionable or Doubtful that week. alpha, beta and q_mult are tuned per market on **≤2022 MAE only** (see `meta.json`).
- **Probability.** P(over) and P(under) come from the outcomes of the 500 nearest ≤2022 projections in the same market.
- **Rule (fixed, not tuned on lines).** Bet the side with the larger edge when edge ≥ 0.04, measured against the median implied probability across the main books (DK, FD, MGM, Caesars) at the modal line. One bet per player, market and game.
- **Grading.** Bets are graded on the ESPN box score. A player who didn't play is void, and pushes are dropped.
- **CLV.** Implied probability of the close median at the same line and side, minus the implied probability at bet time.
- **Test.** 2023–25 was scored once, at T-24h and at T-6h separately. 2026 weeks 1–5 are reported as a holdout only (2026 T-6h data was not pulled).
- **Gate:** win rate > breakeven at actual prices, **z ≥ 3.44** (Bonferroni: one-sided α 0.02275 over 78 tested cells, n ≥ 30), and CLV > 0.

## Results (2023–25 test; all 78 tested cells)
| market | side | snap | bets | games | win | BE | z | ROI | CLV | raw gate | Bonferroni gate | 2026 n / z |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| anytime_td | O | T-24h | 3331 | 815 | 0.100 | 0.126 | -4.59 | -0.270 | -0.0041 | – | – | 355 / -1.55 |
| anytime_td | O | T-6h | 3603 | 821 | 0.103 | 0.124 | -3.75 | -0.229 | -0.0025 | – | – | – |
| field_goals | O | T-24h | 141 | 140 | 0.447 | 0.441 | +0.14 | +0.004 | +0.0093 | – | – | 12 / -0.12 |
| field_goals | O | T-6h | 142 | 142 | 0.472 | 0.441 | +0.74 | +0.059 | +0.0074 | – | – | – |
| field_goals | U | T-24h | 166 | 155 | 0.506 | 0.490 | +0.42 | +0.019 | -0.0042 | – | – | 22 / 1.01 |
| field_goals | U | T-6h | 179 | 169 | 0.497 | 0.489 | +0.22 | -0.005 | -0.0027 | – | – | – |
| kicking_points | O | T-24h | 330 | 314 | 0.554 | 0.533 | +0.78 | +0.041 | +0.0047 | – | – | 29 / 0.2 |
| kicking_points | O | T-6h | 328 | 314 | 0.555 | 0.535 | +0.71 | +0.040 | +0.0025 | – | – | – |
| kicking_points | U | T-24h | 207 | 194 | 0.541 | 0.528 | +0.37 | +0.022 | -0.0013 | – | – | 31 / 1.94 |
| kicking_points | U | T-6h | 221 | 207 | 0.507 | 0.530 | -0.69 | -0.046 | -0.0013 | – | – | – |
| pass_attempts | O | T-24h | 273 | 250 | 0.516 | 0.533 | -0.56 | -0.032 | +0.0018 | – | – | 42 / -1.04 |
| pass_attempts | O | T-6h | 282 | 261 | 0.500 | 0.533 | -1.12 | -0.061 | +0.0002 | – | – | – |
| pass_attempts | U | T-24h | 378 | 337 | 0.518 | 0.531 | -0.50 | -0.026 | +0.0004 | – | – | 27 / -0.09 |
| pass_attempts | U | T-6h | 388 | 353 | 0.523 | 0.531 | -0.29 | -0.015 | +0.0002 | – | – | – |
| pass_completions | O | T-24h | 240 | 218 | 0.463 | 0.534 | -2.21 | -0.135 | +0.0012 | – | – | 21 / -0.52 |
| pass_completions | O | T-6h | 259 | 239 | 0.456 | 0.530 | -2.40 | -0.142 | +0.0015 | – | – | – |
| pass_completions | U | T-24h | 490 | 424 | 0.498 | 0.534 | -1.62 | -0.069 | +0.0022 | – | – | 36 / 0.32 |
| pass_completions | U | T-6h | 511 | 437 | 0.495 | 0.534 | -1.77 | -0.073 | +0.0013 | – | – | – |
| pass_interceptions | O | T-24h | 55 | 55 | 0.418 | 0.443 | -0.37 | -0.030 | +0.0049 | – | – | 11 / 0.17 |
| pass_interceptions | O | T-6h | 55 | 55 | 0.382 | 0.443 | -0.91 | -0.130 | +0.0025 | – | – | – |
| pass_interceptions | U | T-24h | 404 | 368 | 0.500 | 0.492 | +0.32 | +0.013 | +0.0023 | – | – | 25 / -0.13 |
| pass_interceptions | U | T-6h | 424 | 386 | 0.495 | 0.491 | +0.19 | +0.006 | +0.0018 | – | – | – |
| pass_rush_yds | O | T-24h | 219 | 201 | 0.466 | 0.534 | -2.04 | -0.128 | -0.0010 | – | – | 22 / -0.73 |
| pass_rush_yds | O | T-6h | 219 | 202 | 0.479 | 0.534 | -1.63 | -0.103 | -0.0009 | – | – | – |
| pass_rush_yds | U | T-24h | 355 | 315 | 0.490 | 0.534 | -1.67 | -0.083 | -0.0008 | – | – | 30 / 0.73 |
| pass_rush_yds | U | T-6h | 380 | 333 | 0.482 | 0.534 | -2.05 | -0.099 | +0.0001 | – | – | – |
| pass_tds | O | T-24h | 189 | 177 | 0.460 | 0.475 | -0.43 | -0.046 | +0.0061 | – | – | 22 / 1.91 |
| pass_tds | O | T-6h | 189 | 177 | 0.450 | 0.470 | -0.58 | -0.052 | +0.0054 | – | – | – |
| pass_tds | U | T-24h | 502 | 426 | 0.476 | 0.517 | -1.86 | -0.071 | -0.0006 | – | – | 35 / 0.11 |
| pass_tds | U | T-6h | 523 | 435 | 0.470 | 0.518 | -2.22 | -0.088 | -0.0005 | – | – | – |
| pass_yds | O | T-24h | 288 | 260 | 0.431 | 0.533 | -3.50 | -0.192 | -0.0003 | – | – | 24 / 0.09 |
| pass_yds | O | T-6h | 293 | 265 | 0.420 | 0.531 | -3.81 | -0.208 | +0.0010 | – | – | – |
| pass_yds | U | T-24h | 403 | 363 | 0.484 | 0.535 | -2.06 | -0.096 | -0.0029 | – | – | 29 / -0.17 |
| pass_yds | U | T-6h | 418 | 374 | 0.490 | 0.535 | -1.81 | -0.084 | -0.0024 | – | – | – |
| pats | O | T-24h | 209 | 203 | 0.450 | 0.524 | -2.17 | -0.139 | +0.0045 | – | – | 37 / -1.28 |
| pats | O | T-6h | 212 | 206 | 0.462 | 0.524 | -1.81 | -0.113 | +0.0031 | – | – | – |
| pats | U | T-24h | 305 | 281 | 0.518 | 0.540 | -0.78 | -0.034 | -0.0023 | – | – | 39 / -0.54 |
| pats | U | T-6h | 311 | 285 | 0.530 | 0.539 | -0.30 | -0.007 | -0.0014 | – | – | – |
| reception_longest | O | T-24h | 977 | 551 | 0.478 | 0.534 | -3.51 | -0.104 | +0.0004 | – | – | 75 / -0.43 |
| reception_longest | O | T-6h | 1073 | 581 | 0.473 | 0.533 | -3.94 | -0.112 | +0.0008 | – | – | – |
| reception_longest | U | T-24h | 3411 | 827 | 0.542 | 0.535 | +0.75 | +0.011 | +0.0013 | – | – | 277 / 1.14 |
| reception_longest | U | T-6h | 3800 | 832 | 0.545 | 0.536 | +1.19 | +0.018 | +0.0013 | – | – | – |
| reception_yds | O | T-24h | 950 | 536 | 0.498 | 0.534 | -2.21 | -0.065 | +0.0000 | – | – | 105 / 0.05 |
| reception_yds | O | T-6h | 1083 | 568 | 0.475 | 0.531 | -3.75 | -0.106 | +0.0016 | – | – | – |
| reception_yds | U | T-24h | 3651 | 833 | 0.523 | 0.534 | -1.33 | -0.020 | -0.0024 | – | – | 392 / -0.78 |
| reception_yds | U | T-6h | 4173 | 842 | 0.527 | 0.532 | -0.69 | -0.010 | -0.0006 | – | – | – |
| receptions | O | T-24h | 977 | 516 | 0.470 | 0.511 | -2.60 | -0.082 | +0.0048 | – | – | 101 / 0.72 |
| receptions | O | T-6h | 1078 | 541 | 0.459 | 0.509 | -3.29 | -0.097 | +0.0020 | – | – | – |
| receptions | U | T-24h | 3252 | 807 | 0.553 | 0.531 | +2.51 | +0.043 | +0.0013 | PASS | – | 373 / -0.05 |
| receptions | U | T-6h | 3784 | 830 | 0.544 | 0.530 | +1.70 | +0.028 | +0.0010 | – | – | – |
| rush_attempts | O | T-24h | 336 | 280 | 0.518 | 0.526 | -0.32 | -0.018 | +0.0034 | – | – | 42 / 0.82 |
| rush_attempts | O | T-6h | 375 | 308 | 0.491 | 0.529 | -1.50 | -0.070 | +0.0015 | – | – | – |
| rush_attempts | U | T-24h | 1505 | 710 | 0.547 | 0.531 | +1.29 | +0.029 | -0.0001 | – | – | 124 / 0.17 |
| rush_attempts | U | T-6h | 1673 | 743 | 0.537 | 0.531 | +0.51 | +0.009 | -0.0010 | – | – | – |
| rush_longest | O | T-24h | 277 | 229 | 0.469 | 0.532 | -2.10 | -0.119 | +0.0015 | – | – | 17 / -1.98 |
| rush_longest | O | T-6h | 303 | 261 | 0.446 | 0.532 | -3.01 | -0.162 | -0.0005 | – | – | – |
| rush_longest | U | T-24h | 1461 | 710 | 0.531 | 0.533 | -0.11 | -0.002 | -0.0006 | – | – | 163 / -0.11 |
| rush_longest | U | T-6h | 1614 | 746 | 0.541 | 0.533 | +0.68 | +0.016 | -0.0005 | – | – | – |
| rush_reception_yds | O | T-24h | 459 | 330 | 0.484 | 0.533 | -2.14 | -0.093 | +0.0021 | – | – | 22 / -0.74 |
| rush_reception_yds | O | T-6h | 555 | 369 | 0.461 | 0.534 | -3.46 | -0.136 | -0.0000 | – | – | – |
| rush_reception_yds | U | T-24h | 1786 | 703 | 0.527 | 0.534 | -0.59 | -0.013 | -0.0007 | – | – | 110 / 0.64 |
| rush_reception_yds | U | T-6h | 2058 | 727 | 0.534 | 0.534 | +0.02 | +0.000 | -0.0003 | – | – | – |
| rush_yds | O | T-24h | 397 | 306 | 0.476 | 0.530 | -2.17 | -0.112 | +0.0007 | – | – | 50 / -1.02 |
| rush_yds | O | T-6h | 464 | 343 | 0.457 | 0.527 | -3.05 | -0.140 | +0.0021 | – | – | – |
| rush_yds | U | T-24h | 2047 | 807 | 0.551 | 0.537 | +1.19 | +0.024 | -0.0027 | – | – | 230 / 0.53 |
| rush_yds | U | T-6h | 2300 | 822 | 0.544 | 0.536 | +0.77 | +0.015 | -0.0014 | – | – | – |
| sacks | O | T-24h | 90 | 65 | 0.189 | 0.229 | -0.91 | -0.116 | +0.0025 | – | – | 12 / -1.39 |
| sacks | O | T-6h | 151 | 112 | 0.212 | 0.233 | -0.62 | -0.053 | +0.0018 | – | – | – |
| sacks | U | T-24h | 962 | 320 | 0.658 | 0.638 | +1.30 | +0.037 | -0.0010 | – | – | 58 / 0.59 |
| sacks | U | T-6h | 1528 | 488 | 0.649 | 0.636 | +1.10 | +0.026 | -0.0014 | – | – | – |
| solo_tackles | O | T-24h | 133 | 103 | 0.413 | 0.509 | -2.23 | -0.185 | +0.0021 | – | – | 15 / -0.27 |
| solo_tackles | O | T-6h | 188 | 148 | 0.431 | 0.512 | -2.26 | -0.160 | +0.0004 | – | – | 34 / 1.61 |
| solo_tackles | U | T-24h | 1943 | 369 | 0.588 | 0.529 | +5.31 | +0.116 | +0.0011 | PASS | **PASS** | 66 / 0.32 |
| solo_tackles | U | T-6h | 2718 | 543 | 0.594 | 0.527 | +6.94 | +0.127 | +0.0003 | PASS | **PASS** | 233 / 0.77 |
| tackles_assists | O | T-24h | 358 | 247 | 0.500 | 0.520 | -0.76 | -0.039 | +0.0095 | – | – | 18 / -0.32 |
| tackles_assists | O | T-6h | 431 | 308 | 0.485 | 0.518 | -1.39 | -0.058 | +0.0077 | – | – | 44 / -0.34 |
| tackles_assists | U | T-24h | 2892 | 604 | 0.566 | 0.529 | +3.95 | +0.070 | +0.0020 | PASS | **PASS** | 77 / 1.48 |
| tackles_assists | U | T-6h | 3769 | 793 | 0.561 | 0.529 | +4.04 | +0.063 | +0.0008 | PASS | **PASS** | 253 / 0.74 |
## What passes
- **Bonferroni gate:** only the two tackle Unders pass. Both are **already in production** (`solo_tackles_under`, `tackles_assists_under`). They pass at T-24h and at T-6h. This independently re-confirms the existing T-6h fallback.
- **Closest new market:** **receptions Under at T-24h** (3,252 bets, 55.3% vs 53.1% breakeven, z 2.51, CLV +0.0013). It passes the old raw gate but **fails Bonferroni** (it needs 3.44), and its T-6h version gives z 1.70. On the 2026 holdout it's flat (n 373, z −0.05). **Not recommended to ship.** It could be tracked as a paper-only candidate.
- **Everything else fails:** pass yds, attempts, completions, TDs and INTs; rush yds, attempts and longest; receiving yds and longest; rush+rec and pass+rush; anytime TD; sacks; kicking points, FGs and PATs. All Overs are negative, and anytime TD Yes is strongly negative (z −4.6 / −3.8).
- **Caveat:** this harness is generic. It does **not** reproduce the approved `rec_yds_over` layer, which uses targets>0 games and ratio-quantile probabilities: here receiving yds Over gives z −2.21 vs the approved 2.95. These results say nothing against that live layer. They only show that the generic stats projection finds no new edge.

**Recommendation: ship no new prop markets.** Keep the three existing layers.

## bet365 as an additional book / shadow (`b365_shadow.json`, 2026 captures only)
- **solo tackles (DK-equivalent "Player Tackles"):** 11 games and 140 players at T-6h, versus 126 players at the Odds API books. 86.5% of overlapping players have the same line. bet365's median hold is 7.25%. At the same line, the **bet365 Under price beats the median other book by +1.24 pp of implied probability** (better 58% of the time, n = 154). The Over is −1.75 pp, which is consistent with bet365 shading toward the public Over.
- **Other bet365 prop markets** (receiving/rushing/passing yards, receptions, passing TDs, rush+rec, TD scorers, to record a sack) are **one-sided milestone ladders** ("20+ yds"), not two-sided O/U lines. They can't be devigged or matched to our O/U rule. Tackles+assists O/U is empty in every capture.
- **Recommendation:** keep bet365 as a **shadow / price-shopping book for the tackle Unders**. The Under price edge is a reason to include it when we grade or price shopping, but it has no historical validation. Adding it to production pricing needs a few weeks of 2026 shadow CLV first.

## Odds API credits
This study used **153,470 credits** (900 smoke test + 152,570 for the T-6h pull, 855 games × ~150 credits each, 19 markets). Remaining: **22,572,740**.

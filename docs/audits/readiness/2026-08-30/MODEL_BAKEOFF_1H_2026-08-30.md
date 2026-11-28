# 2025 1H bake-off

Walk-forward week-ahead, seasons 2022–2025, 1H labels from nflverse PBP end-of-Q2.
Consensus prefers Pinnacle, then lowvig, then square.

Do not train 1H on FG scores. Do not stake.

## Silver grids

Same cells: `h2h_h1` / `spreads_h1` / `totals_h1`, regions `us,eu`.

| | Sparse 5-week | Weekly Thu/Sun | + Fri/Sat |
| --- | ---: | ---: | ---: |
| Stamps | 10 | 36 | **72** |
| 1H observations | 7,522 | 26,360 | **50,930** |
| Games with any 1H quote | 90 | 272 | 272 |
| Pinnacle 1H ML games | 86 | 262 | **268** |
| Pinnacle two-print games | — | 30 | **90** |
| Same-book CLV n | 14 | 28 | **83** |

Pinnacle 1H timestamp counts after Fri/Sat: 178 one-print, 90 with two or more.

## Moneyline — Thu/Sun/Fri/Sat grid

| Family | n | logloss ↓ | hit | ECE | CLV n | beat-close |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **market_implied** | 250 | **0.651** | 0.596 | 0.044 | 83 | 0.410 |
| blend (mean w=0.44) | 250 | 0.660 | 0.564 | 0.078 | 83 | 0.458 |
| combined | 235 | 0.714 | 0.570 | 0.084 | 82 | 0.463 |
| context | 1054 | 0.703 | 0.606 | 0.056 | 83 | 0.458 |

CLV path: 0.357 (n=14) → 0.429 (n=28) → **0.458 (n=83)**. Still under 0.50.

## Verdict

1. Close-time skill vs Pinnacle 1H: **no**. Blend 0.660 > market 0.651 on n=250.
2. Open-time CLV: **no**. Beat-close 0.458 on n=83. Sample is now honest. Edge is not there.
3. Fri/Sat stamps were the right increment. They tripled Pinnacle two-print games (30 → 90).
4. Combined is still dead. Context hit rate is still not edge.

Keep rule unchanged. 1H production family remains the market. Decision **PASS**.
1Q stays out. FG v1 unchanged: blend 0.623 / CLV 0.478 / PASS.

A new 1H feature has to beat **0.651** on this split before CLV is worth another look.
More snapshots will not invent edge.

## Rejected: prior-week 1H PF/PA + H1 surplus

Leakage-safe rolling prior-game first-half points for/against and
`2 * 1H_margin - FG_margin` (H1 minus H2). Current-game PBP stayed labels only.

| Family | before | after |
| --- | ---: | ---: |
| market logloss | 0.651 | 0.651 |
| blend logloss | 0.660 | 0.659 |
| context logloss | **0.703** | **0.709** |
| context hit | 0.606 | 0.577 |
| blend CLV beat-close | 0.458 | 0.482 |

Fail keep rule. Columns stay on the dataset. They are not in the fitted context.

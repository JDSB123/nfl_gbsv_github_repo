# 2025 1H bake-off

Walk-forward week-ahead, seasons 2022–2025, 1H labels from nflverse PBP end-of-Q2.
Consensus prefers Pinnacle, then lowvig, then square.

Do not train 1H on FG scores. Do not stake.

## Silver — weekly 2025 grid vs sparse 5-week grid

Same cells: `h2h_h1` / `spreads_h1` / `totals_h1`, regions `us,eu`.
Weekly grid is every Thursday 17:00 UTC + Sunday 17:00 UTC, 2025 week 1–18 (36 stamps).

| | Sparse 5-week | Weekly 18-week |
| --- | ---: | ---: |
| 1H observations | 7,522 | **26,360** |
| Games with any 1H quote | 90 | **272** |
| Pinnacle 1H observations | 606 | **1,938** |
| Games with Pinnacle 1H ML | 86 | **262** |
| Preferred-book two-print CLV rows | 14 | **28** |
| Games with any-book two-print | — | 240 |
| Games with Pinnacle two-print | — | 30 |

Pinnacle 1H timestamp counts on the Thu/Sun grid: 232 games have **one** print, 30 have two or more.
Square books (DK/FD/MGM) two-print 230+ games. Same-book CLV cannot borrow those opens.

## Moneyline — weekly grid

| Family | n | logloss ↓ | hit | ECE | CLV n | beat-close |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **market_implied** (Pinnacle/sharp 1H) | 250 | **0.651** | 0.600 | 0.040 | 28 | 0.357 |
| blend (mean w=0.45) | 250 | 0.660 | 0.564 | 0.078 | 28 | 0.429 |
| combined (fit the 1H line) | 235 | 0.717 | 0.566 | 0.091 | 28 | 0.393 |
| context (rest + margin + EPA, no quotes) | 1054 | 0.703 | 0.606 | 0.056 | 28 | 0.429 |

Sparse 5-week reference: market 0.647 (n=83) / blend 0.677 / CLV 0.357 (n=14).

## Verdict

1. Close-time skill vs Pinnacle 1H: **still no**. Blend 0.660 > market 0.651 on n=250.
2. Open-time CLV: **still no**. Beat-close 0.429 on n=28. Better than 0.357, still under 0.50, still a small sample.
3. Missing weeks were not the two-print bottleneck. Pinnacle 1H rarely posts twice in a Thursday/Sunday pair.
4. Combined is still dead. Context hit rate is still not edge.

Keep rule unchanged. 1H production family remains the market. Decision **PASS**.
1Q stays out. FG v1 unchanged: blend 0.623 / CLV 0.478 / PASS.

Next data increment that can grow same-book CLV n: Friday and Saturday stamps, not more Sundays.

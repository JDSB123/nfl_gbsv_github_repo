# 2025 1H bake-off

Walk-forward week-ahead, seasons 2022–2025, 1H labels from nflverse PBP end-of-Q2.
1H quotes from The Odds API historical additional markets, `us,eu`, 10 Thursday-open
+ Sunday-close stamps. Consensus prefers Pinnacle, then lowvig, then square.

Do not train 1H on FG scores. Do not stake.

## Silver used for this run

| | |
| --- | ---: |
| 1H observations | 7,522 |
| Games with any 1H quote | 90 |
| Pinnacle 1H observations | 606 |
| Games with Pinnacle 1H ML | 86 |
| Two-print CLV rows | 14 |

PBP labels 2022–2025: 1,139 games with complete 1H boxes; 1H ties stay unlabeled.

## Moneyline

| Family | n | logloss ↓ | hit | ECE | CLV n | beat-close |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **market_implied** (Pinnacle/sharp 1H) | 83 | **0.647** | 0.578 | 0.084 | 14 | 0.357 |
| blend (mean w=0.57) | 83 | 0.677 | 0.518 | 0.152 | 14 | 0.357 |
| context (rest + margin + EPA, no quotes) | 1054 | 0.703 | 0.606 | 0.056 | 14 | 0.357 |
| combined (fit the 1H line) | 68 | 0.783 | 0.559 | 0.187 | 14 | 0.357 |

## Verdict

1. Close-time skill vs Pinnacle 1H: **no**. Blend logloss 0.677 > market 0.647.
2. Open-time betting CLV: **no**. Beat-close 0.357 on n=14. Coin flip with a small sample.
3. Context hit rate 0.606 is not edge. It is a large unlabeled-by-market set and still loses CLV.
4. Combined is dead again. Do not fit the line.

Keep rule from FG v1: a family ships only if it beats Pinnacle on logloss **and**
side-aware CLV beat-close > 0.50. 1H blend fails both.

Production 1H decision remains **PASS**.
1Q models stay out of scope.
FG v1 unchanged: blend 0.623 / CLV 0.478 / PASS.

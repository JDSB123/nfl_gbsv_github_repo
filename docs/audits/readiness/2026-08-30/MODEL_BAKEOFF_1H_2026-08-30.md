# 2025 1H bake-off — labels unlocked

Walk-forward machinery is the same as FG v1. Labels are **not**.

## What changed

nflverse play-by-play now yields end-of-Q1 and end-of-Q2 scores. Those scores are
**labels only**. Current-game PBP does not enter features. Full-game schedule
scores are never substituted when a quarter or half is missing.

CLI targets now accepted: `1h_ml`, `1h_spread`, `1h_total`.
`1q_*` stays out of scope until this 1H lock is measured against Pinnacle.

## Live PBP probe (2025)

Source: `nflverse-data` release `pbp/play_by_play_2025.csv.gz`.

| | |
| --- | ---: |
| Games with PBP | 285 |
| Complete 1Q boxes | 285 |
| Complete 1H boxes | 285 |
| 1H ties (unlabeled ML) | 24 |
| 1H home leads | 147 |

Sample (away @ home):

- ARI 17 @ NO 10 at half (Q1 was 3-0 ARI)
- BAL 20 @ BUF 13 at half
- DAL 20 @ PHI 21 at half

Those are not final scores. That is the point.

## How 1H grading works

| Target | Label |
| --- | --- |
| `1h_ml` | home 1H score > away 1H score; ties stay `None` |
| `1h_spread` | home 1H + 1H consensus spread vs away 1H; FG schedule spread is not used |
| `1h_total` | 1H combined vs 1H consensus total; FG schedule total is not used |

Market families (`market_implied`, `blend`) use **1H** quotes only. A FanDuel
full-game moneyline cannot leak into a 1H consensus.

## What this sandbox could not finish

The previous session's silver store (17,372 period observations, 91 games with
Pinnacle 1H) is not in this workspace. Without those quotes:

- context-only 1H logloss can be run from PBP + schedule + EPA
- Pinnacle-implied 1H and two-print 1H CLV cannot

Do **not** treat a context-only 1H hit rate as edge. FG v1 already showed
context can look fine on logloss and still lose CLV.

## Locked decisions

- FG v1 unchanged: blend logloss 0.623, CLV beat-close 0.478, **PASS**
- 1H is a real labeled dataset, not a stub
- 1H staking remains **PASS** until a Pinnacle two-print CLV series beats 0.50
- 1Q models remain out of scope
- Circa is still not on The Odds API

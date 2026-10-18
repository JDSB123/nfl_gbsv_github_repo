# elo_v2 tuning (2026-10-18)

Elo now lives in `gbsv_nfl/models/elo.py` and has these terms:
- 538 margin-of-victory multiplier
- offseason regression toward 1505
- QB-change adjustment
- rest (clipped to ±7 days)
- travel distance and time-zone shift, measured from each team's home stadium to the venue
- a tuned constant HFA

Each game produces a projected spread (25 Elo = 1 pt) and a win probability. These feed `stats_ensemble` as the `elo` component (v2/v3/v4 stacks and the joint elastic-net `elo` feature). Market lines are never inputs.

## Protocol
- Data: nflverse `games.csv`. Production-faithful window: for target season S, Elo runs over S-2..S, the same window `board.py` loads, and pregame predictions are scored for S.
- Tuning: coordinate descent over a fixed grid, minimising win log loss (margin MAE breaks ties), on 2005–2022 pregame predictions only.
- Test: 2023–2025, scored with the tuned parameters. 2026 is held out (not scored).
- Disclosure: an adaptive-HFA variant (rolling home margin) was also tuned on ≤2022 and scored on 2023–25. It was worse (log loss 0.6310, MAE 10.217) and is not shipped. This was a second look at the test set.

Grid: k {12..32}, hfa {15..65}, revert {0.2..0.75}, qb {0..120}, rest {0..8} Elo/day, travel {0..16} Elo/1000 mi, tz {0..12} Elo/hour.

Tuned: k=20, hfa=45, revert=0.4, qb=75, rest=4, travel=2, tz=0. The time-zone term tuned to 0, so it carries no signal on ≤2022.

## Elo alone (projected spread / win prob)
| | n | margin MAE | close MAE | win log loss | ATS vs close |
|---|---|---|---|---|---|
| v1 (k20 hfa35 rev.5 qb60), 2005–22 | 4843 | 10.546 | 10.301 | 0.6264 | 2420/4716 51.3% |
| v2 tuned, 2005–22 | 4843 | 10.523 | 10.301 | 0.6247 | 2410/4716 51.1% |
| **v1, 2023–25** | 855 | **10.199** | 9.786 | **0.6296** | **408/836 48.8% (z −0.69)** |
| **v2, 2023–25** | 855 | **10.203** | 9.786 | **0.6294** | **402/836 48.1% (z −1.11)** |

## stats_ensemble (score-only stack path, no pbp/injury inputs), 2023–25
| | margin MAE | Elo component MAE | win log loss | ATS vs close |
|---|---|---|---|---|
| before (main) | 10.234 | 10.249 | 0.6341 | 418/835 50.1% |
| after (elo_v2) | 10.215 | 10.203 | 0.6322 | 413/835 49.5% |

Stack and joint elastic-net coefficients were **not** refit. They still carry the weights fit on v1 Elo, which is the same points scale. The full joint path (pbp, injuries, QB value) was not re-backtested.

Conclusion: the extra Elo terms are close to neutral out of sample. They are slightly better on log loss and ensemble MAE and slightly worse ATS. Nothing passes the staking gate, and staking stays PASS.

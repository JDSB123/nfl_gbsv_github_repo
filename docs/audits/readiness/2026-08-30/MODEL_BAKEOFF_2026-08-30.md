# 2025 FG bake-off — v1 lock

Walk-forward week-ahead, seasons 2022–2025, eval window 2025.

Context: rest / div / short week, prior-5 margin diff, net EPA diff, CPOE diff, outdoor roof, neutral site.
Travel miles, tz shift, prior-week skill/QB Out, temp/wind are **computed** but not in the fitted context (sparse intersection wrecked n and pushed blend `w` to ~0).
Blend: `p = (1-w)*p_market + w*p_context`, `w` from prior weeks only.

## Moneyline (locked)

| Family | n | logloss ↓ | hit | ECE | notes |
| --- | ---: | ---: | ---: | ---: | --- |
| **blend** | 265 | **0.623** | 0.638 | — | mean `w` = 0.52. Beats market. |
| market_implied | 265 | 0.636 | 0.611 | 0.063 | Pinnacle/sharp no-vig close. |
| context | 1139 | 0.659 | 0.616 | — | No quotes. |
| combined | 249 | 1.223 | 0.663 | — | Dead. Do not fit the line. |

## Side-aware CLV (context side, open → Pinnacle close)

| two-print n | beat_close_rate | verdict |
| ---: | ---: | --- |
| 92 | **0.478** | Coin flip. **Do not stake.** |

Close-time skill ≠ betting CLV. Production decision remains PASS.

## Historical additional markets

One event at 2025-12-07T17:00Z, `us` only: HTTP **200 ENTITLED**. Returned all 9 requested keys: 1Q/1H spreads, totals, h2h, team totals, plus FG team_totals. Featured sport-level snapshots remain h2h/spreads/totals. Period cells are **not** in the walk-forward series yet.

## v1 lock

- Probability family: `blend` (never combined).
- Betting: **PASS** until valid CLV beat-close > 0.50 on this split.
- 1Q/1H/team-total models: out of scope until a period-market historical series exists.
- Circa: not on The Odds API.

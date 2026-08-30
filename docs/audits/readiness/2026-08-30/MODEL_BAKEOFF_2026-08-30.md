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

One event at 2025-12-07T17:00Z, then a 10-stamp sport-level series (`us` then `us,eu`): **14,644 + 2,728** period observations inserted. Silver now has 1Q/1H quotes on **91 games**, including Pinnacle. 1Q/1H **models** still need period scores (nflverse PBP). Do not train 1H on FG scores.

## v1 lock

- Probability family: `blend` (never combined).
- Betting: **PASS** until valid CLV beat-close > 0.50 on this split.
- 1Q models: still out of scope.
- 1H models: labels now come from nflverse PBP end-of-Q2 scores. Do not train 1H on FG scores.
- Circa: not on The Odds API.

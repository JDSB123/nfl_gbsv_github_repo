# 2025 FG bake-off — do we beat the market?

Walk-forward week-ahead, seasons 2022–2025, eval window 2025. Context features: rest / div / short week, prior-5 margin diff, net EPA diff (off−def, window 5), CPOE diff (window 5). Consensus prefers Pinnacle. Blend weight `w` is chosen on **prior weeks only** (grid 0.0–1.0 by 0.1) to mix `p = (1-w)*p_market + w*p_context`.

## Moneyline

| Family | n | logloss ↓ | hit | ECE | notes |
| --- | ---: | ---: | ---: | ---: | --- |
| **blend** | 265 | **0.623** | 0.642 | **0.036** | mean `w` = 0.60. Beats market on logloss. |
| market_implied (Pinnacle/sharp no-vig) | 265 | 0.636 | 0.611 | 0.063 | The close-time thing to beat. |
| context (no quotes) | 1139 | 0.655 | 0.618 | 0.028 | Improved vs 0.685 before net EPA/CPOE. Still worse than market alone. |
| combined (quotes as features) | 249 | 1.206 | 0.655 | 0.119 | Still dead. Do not fit the line. |

**Close-time verdict:** context has residual information. A walk-forward blend beats Pinnacle-implied logloss (0.623 vs 0.636). Combined logistic-on-quotes does not.

## Side-aware CLV (open → close, context side only)

Blend copies **context** CLV (no close in the bet side). That is the valid betting number.

| Family | two-print n | clv_mean | beat_close_rate |
| --- | ---: | ---: | ---: |
| context / blend (valid) | 92 | +0.49 pp | **0.489** |
| market_implied (contaminated side) | 92 | +0.85 pp | 0.467 |

**Open-time verdict:** still a coin flip against Pinnacle close. **Do not stake.** Close-time logloss ≠ CLV.

## Data

- 36,202 silver observations, 1,170 Pinnacle quotes
- Circa not on The Odds API

# 2025 FG bake-off — do we beat the market?

Evaluated 2026-08-30 after `us,eu` historical ingest (Pinnacle present) and nflverse team-week EPA.

Walk-forward week-ahead, seasons 2022–2025, evaluation window 2025. Logistic is scaled (`StandardScaler`) + isotonic. Consensus prefers Pinnacle, then lowvig, then square. Features for combined use the **latest** pre-kickoff print only.

## Moneyline (primary)

| Family | n | logloss | hit | ECE | notes |
| --- | ---: | ---: | ---: | ---: | --- |
| **market_implied** (no-vig preferred-book home p) | 265 | **0.636** | 0.611 | 0.063 | Not a fitted model. This is the thing to beat. |
| context (rest + margin + EPA) | 1139 | 0.685 | 0.616 | **0.021** | Worse than market. Better calibrated. |
| combined (context + quotes) | 249 | 1.086 | 0.627 | 0.108 | Worse than market. Overfit / poorly calibrated. |

**Verdict:** we are **not** optimizing edge. The closing-ish Pinnacle/sharp consensus is a better moneyline forecast than the fitted model. Combined is not allowed to be the production family until its logloss is **below** market_implied on this same split.

## Spread / total

Context logloss beats combined on both (spread 0.626 vs 0.929; total 0.704 vs 0.750). Combined hit rates on the quoted subset are not evidence of edge.

## CLV

Two prints now exist (Thursday open + Sunday as-of, `us,eu`). ML `clv` is `100 * (p_close - p_open)` on the preferred book (market movement, not model PnL). Mean ~0.85 probability points. Spread CLV mean 0.0 (same line both prints on the sampled books).

True betting CLV (bet at open vs Pinnacle close, by model side) is the next measurement, not a staking go.

## Data

- 36,202 silver observations, 266 games, **1,170 Pinnacle quotes**
- Historical regions `us,eu`; live default `us,eu`
- Circa still absent (not in The Odds API)

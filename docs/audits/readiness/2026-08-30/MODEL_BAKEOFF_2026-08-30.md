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

## Side-aware CLV (bet the model's side at open vs preferred-book close)

`clv` = market move in the **model's side**. ML units are probability points (`100*(p_close-p_open)` for home). Only **context** is a valid betting CLV: it does not see quotes. Combined / market_implied pick a side with the close print in the feature, so their CLV is contaminated.

| Family | two-print n | clv_mean | beat_close_rate |
| --- | ---: | ---: | ---: |
| context (valid) | 92 | +0.49 pp | **0.457** |
| combined (contaminated) | 78 | +0.68 pp | 0.487 |
| market_implied (contaminated) | 92 | +0.85 pp | 0.467 |

Context is a coin flip against Pinnacle close (under 50% beat rate). Mean slightly positive from a right tail, not a process. **Do not stake.**

Spread two-print CLV is 0.0 (same line both prints on the sampled books). Totals: context clv_mean −0.12, beat_close 0.145.

## Data

- 36,202 silver observations, 266 games, **1,170 Pinnacle quotes**
- Historical regions `us,eu`; live default `us,eu`
- Circa still absent (not in The Odds API)

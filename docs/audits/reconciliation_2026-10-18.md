# Reconciliation: 2026-10-18 (main 6d288ca)

Read-only, end-to-end. Snapshots: board `predictions/latest.json` run 20261018T213001Z; pick card `picks_snapshot_lh168.json` 4:19 PM CT; pipeline `pipeline/2026-10-18` (kickoff run 1:45–1:55 PM CT); Odds API raw pull 4:00 PM CT; props ledgers; `tracking/bet_ledger.sqlite3` 4:30 PM CT. Times are CT.
**Limitation:** Azure SQL `odds_observations` cannot be reached from the audit box (firewall). Raw payloads, board cells and the card's quote context stand in for SQL.

## Summary
- **Odds:** the board matches the raw pull exactly (30/30 cells for DAL@GB and WAS@SF). The pick card disagrees with the board's line in 12/50 cells. The card prices at the modal line across ~34 books; the board uses Pinnacle (LowVig fallback). The DAL@GB 1H "sign flip" (card GB −0.5, board +0.5) is a real split between books (5 books at −0.5, 3 at +0.5), not a code sign bug.
- **Models:** the card family (`ridgecv_market_anchor_v2_pit` / `context_market_injury_h2h_v6`) and the board (`stats_ensemble_v5_joint`) conflict in **24/32 games**: 8 disagree on margin direction, 10 pick the opposite ATS side, 15 the opposite O/U side. The card family also contradicts itself: its team totals don't sum to its own total (up to 6 pts) and don't match its own margin (up to 4.6 pts). Each target is fit independently, with no joint constraint.
- **FG ML mu/sigma = 0:** confirmed as a display artifact. `home_win` is a classification route (`p_calibrated` only, mu/sigma null), so anything rendering null as 0 shows 0. Related real bug: the card published the training-time **decimal price as "market line 1.6"** (live −111). Fixed in PR 890.
- **Board math:** passes across all 96 game×segment cells for side, edge, fire, spread sign, cover/over probability direction and 1Q ≤ 1H ≤ FG. One defect: displayed team scores are Monte Carlo means of rounded scores and drift up to 0.3 pts from the analytic total (WAS@SF 30.4+19.2=49.6 vs 49.3). Fixed in PR 890.
- **Props:** 116 ledger picks. 67 picks on finished games were still pending at 4:30 PM. 11 Under picks have a projection above the line. The tackles_assists ledger has no team and no player ID. T-24h prices can't be verified because quote docs keep only t6 and close. Grades are correct where checked (SEA@DEN rec yds 3-2; 7 JAX/HOU tackle grades match the ESPN box).
- **Game ledger:** 15,530 rows on finished games are ungraded, 85 are graded, and **0 rows have closing line or CLV**. This is the bug PR 879 fixes (tonight's batch).

## Discrepancies
| # | Area | Severity | Finding | Root cause (code) | Fix |
|---|---|---|---|---|---|
| R-01 | Models | **High** | Card and board families conflict in 24/32 games: direction (DAL@GB, CIN@BAL, CLE@TEN, DAL@PHI, LV@NYJ, ATL@TB, PHI@WAS) and gaps up to 10.9 pts (LAC@LAR) | `evaluation/picks.py` card reads `predictions.json` baseline family; board reads `stats_ensemble` | Move the card onto the stats-only scores (follow-up PR, per Joshua) |
| R-02 | Models | **High** | Card family isn't internally coherent: TT sum ≠ total (NE@CHI 49.9 vs 54.3, BAL@BUF 49.9 vs 54.3, CLE@PIT 42.1 vs 36.3); TT margin ≠ margin (DAL@GB −5.1 vs −0.5) | Independent per-target ridge regressions (`models/baseline.py`) | Same as R-01 |
| R-03 | Odds | Medium | Card line ≠ board line in 12/50 cells (DAL@GB FG −1.5 vs −1.0, 1H total 27 vs 25.5; WAS@SF 1H total 26.5 vs 24.5; NE@CHI −1.5 vs −2.5; PIT@NO 2.5 vs 1.5) | Card `consensus_for_cell` takes the modal line over all books, including exchanges and offshore; board takes Pinnacle/LowVig | Price the card at the board's displayed book and line (in the R-01 PR) |
| R-04 | Odds | Low | Board cell provenance points to Sept raw blobs that don't exist | Stale provenance field carried forward in board cell builder | Rebuild provenance from current observation ids |
| R-05 | Odds | Low | 90 board cells for future weeks are 4–7 h old | Odds API doesn't return every event every pull | Informational; show cell age |
| R-06 | Data | Medium | `silver/odds_observations.sqlite3` is re-uploaded hourly but its content stops at 10-16 | Mirror upload doesn't refresh from SQL | Rebuild the mirror from SQL, or stop uploading it |
| R-07 | Card | **High** | FG/1H/1Q ML show "market line 1.6/1.93" (stale decimal price from the artifact) | `_score_row` publishes `prediction.line_used` for ML; `model_projection` uses `artifact_line` | **PR 890** |
| R-08 | Card | Medium | Card projection line ≠ the live line it's priced at (1H total 26.5 vs 27.0) | `model_projection` uses `artifact_line` | **PR 890** |
| R-09 | Card | Low | `home_moneyline`/`away_moneyline` come from the feature row (pipeline time), not live | `_score_row` uses `feature.get(...)` | Use quote prices |
| R-10 | Board | Low | Team scores don't sum to total (up to 0.3 pts) | `models/stats_ensemble.py` MC means of rounded/clamped scores (fingerprint file, untouched) | **PR 890** derives scores from margin/total in `board_preview*.py` |
| R-11 | Board | Cosmetic | Fire 4 at edge 0.0799 shown as 0.08 | Rounding at the fire cut | none |
| R-12 | Board | Medium | Fire 5 at edges 0.10–0.13 is likely overconfident (model MAE above close MAE) | Fixed σ 11.75/13.5 | Calibrate σ from 2023–25 residuals |
| R-13 | Props | Medium | 67 picks on finished games still pending at 4:30 PM | Grader cadence; tackles ledger last write 1:31 PM | Grade after each game window |
| R-14 | Props | Medium | 11 tackle Unders with projection > line (Brownlee 3.73 vs 3.5, Payton Wilson 7.67 vs 7.5, DaRon Bland 4.82 vs 4.5…) | Count-distribution skew (P(X≤line) > 0.5 even when the mean is above the line) | Show the median, or block mean-contradicting picks |
| R-15 | Props | Medium | tackles_assists ledger has no `team` and uses name-slug IDs; 2 players missing from the ESPN box (Andru Phillips, Jarvis Brownlee) | Ledger writer omits team; no ID join | Add team plus gsis/ESPN id |
| R-16 | Props | Low | T-24h priced picks can't be traced to stored quotes (docs keep t6 and close only) | Quote doc schema | PR 882 archives T-24h |
| R-17 | Props | Low | Large projection vs 2026 mean gaps (Devin Lloyd solo 3.9 vs 7.0, Delane 3.6 vs 6.7) | Heavy multi-season shrinkage | Review prior weight |
| R-18 | Ledger | **High** | 0 closing/CLV values; 15,530 finished rows ungraded | Ledger grade/CLV write bug | **PR 879** (tonight) |
| R-19 | CLV | Low | Props CLV = implied(close) − implied(pick), with vig and across books | props ledger CLV calc | No-vig, same book |
| R-20 | Data | Low | No `pipeline/2026-10-17` | No games Saturday | none |

## Data freshness (blob last write, as of 4:31 PM CT)
| Source | Last write | Expected | OK |
|---|---|---|---|
| Odds API raw | 4:00 PM | hourly | ✓ |
| Board `latest.json` | 4:30 PM | 15 min | ✓ |
| Picks snapshot / lh168 / lh240 | 4:16 / 4:19 / 4:21 | :10/:40 | ✓ |
| nflverse / injuries / snaps | 4:30 PM | per run | ✓ |
| bet365 prematch | 3:01 PM | hourly-ish | ✓ |
| props rec_yds | 4:16 PM | hourly | ✓ |
| props tackles (both) | 3:01 PM | hourly | ✓ |
| tracking ledger | 4:30 PM | per run (but no grades/CLV, R-18) | ⚠ |
| pipeline/2026-10-18 | 1:57 PM | kickoff runs | ✓ |
| silver odds mirror | 4:00 PM (content 10-16) | hourly | ✗ R-06 |
| silver historical odds | 10-12 | static | ✓ |

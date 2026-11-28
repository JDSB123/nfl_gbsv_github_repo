# bet365 (BetsAPI) historical player props: what exists (2026-10-18)

Probed 11:30 AM–12:50 PM CT, read-only. The token came from Key Vault through an env var. It was never printed and is not in any log here (the logs record params without the token). Every call and response summary is in `probe*_log.json` and `archive_log`.

## Endpoints tried for 2023–25 NFL events (example: 2023 W1 DET@KC, BetsAPI event 6639170, bet365 FI 137560447)
| Endpoint | Result |
|---|---|
| `v1/event/view?event_id=6639170` | 200. Returns `bet365_id`=137560447, so FI mapping works for every season. |
| `v1/bet365/prematch`, `v2`, `v3`, `v4` `?FI=137560447` (and v4 `&raw=1`) | 200 `success:1`, body only `{"FI","event_id","sport_id"}` (81 bytes). **No markets.** |
| `v1/bet365/event?FI=137560447` | `PARAM_INVALID FI` (in-play only) |
| `v1/bet365/result?event_id=137560447` | 200. Score/stats only, no odds |
| `v2/event/odds?event_id&source=bet365` | 200. Full tick history, but markets are only `12_1/12_2/12_3` (ML/spread/total) |
| `v2/event/odds ... &odds_market=4..13,20` | 200 with empty `odds:{}` |
| `v2/event/odds/summary` | 200. 12 books, only `12_1/2/3` |
| `v1/bet365/upcoming?sport_id=12&day=20230910` | 200. Lists historical FIs (13 NFL), but `v4/bet365/prematch` on them returns the same 81-byte stub |
| `v1/event/history`, `v1/event/lineup`, `v1/event/stats_trend` | no odds |

The docs (`docs/events/odds.html`) say Event Odds history "does not include" other markets: "if you need all markets, please try Bet365 API". The Bet365 API has no history endpoint. `bet365/prematch` returns the *current/last* snapshot per FI.

## Retention test (same calls, one event per date)
| Kickoff date | prematch body |
|---|---|
| 2024-10-13, 2025-10-12, 2026-01-11, 2026-02-08 (SB), 2026-09-10, 2026-09-13 | stub (no markets) |
| 2026-09-20, 2026-09-27, 2026-10-04, 2026-10-11/12 | **full props snapshot** (~350–540 KB) |

**Conclusion: the 52k-event history covers ML/spread/total ticks only. bet365 player props are served only as the final pre-kickoff snapshot, and only for about the last 30 days.** No 2023–25 bet365 prop quotes can be retrieved.

## What exists and was archived now (before it expires)
- 66 NFL events, 2026-09-14 to 10-17. **62 have the full prop snapshot** (2026 W3–W6). The rest are stubs or 2 transient errors. Snapshots are in `/workspace/propexp/ba/snap/` on the box (24 MB, not committed).
- The snapshot's `updated_at` is about kickoff (≈ closing). Markets in all 62: passing yds/att/comp/TD/INT/longest (ladder + O/U), rushing yds/att/longest, rush+rec yds, receiving yds/receptions/longest (ladder + O/U), 1st-quarter yds, tackles+assists (ladder + O/U), player tackles, assists, def INT, to record a sack, kicking points O/U, and anytime/first/last/multi TD scorers.
- Our own stores: blob `raw/provider=betsapi_bet365_prematch/` only has 2026-10-15 (36) and 2026-10-18 (96). No 2023–25 BetsAPI prop data exists in blob. The SQL observation store holds game markets only (turn-4 audit).

## Backtest impact
The pre-registered test window is 2023–25, and there are 0 bet365 prop quotes in it. So the backtest **cannot** include bet365, and the PR 880 results are unchanged (no market passes). The 62 available games are 2026 = holdout, about one snapshot each, and n is too small for the Bonferroni gate, so no test was run on them. Recommendation: capture bet365 props on every pull from now on (and keep these 62) so a forward test is possible.

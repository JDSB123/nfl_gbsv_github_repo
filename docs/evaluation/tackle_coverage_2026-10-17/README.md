# Tackle Under coverage expansion — 2026-10-17

Layers: `solo_tackles_under`, `tackles_assists_under` (the only prop layers that passed the gate).
Problem: week 7 had T-24h tackle lines for only a few Sunday games, all DraftKings.

## What the data says

**Root cause.** Books post tackle props late. In week 7, DraftKings posted ~20-24h before a 1 PM ET
kickoff (often after the 22h floor of the T-24h window, e.g. NYJ@NE and NO@NYG first appear at
21.99h). BetOnline/BetRivers posted ~17-19h out. `record_quotes` keeps only 22-26h (t24) and <=3h
(close). The T-6h pregame checkpoint already fetches props, but the layers threw that snapshot away.

**Books (live probe 2026-10-17, event-markets, all regions, 7 credits)** that carry the markets:

| book | region | player_solo_tackles | player_tackles_assists |
|---|---|---|---|
| draftkings | us | yes (+ alternates) | yes (+ alternates) |
| betonlineag | us | – | yes (it was in our payloads but the layer book filter dropped it) |
| betrivers | us | – | yes (it was in our payloads but the layer book filter dropped it) |
| espnbet, fliff, hardrockbet (+ hardrockbet_fl) | us2 | yes | yes |
| ballybet, betparx | us2 | – | yes |
| novig, prophetx | us_ex | – | yes (exchanges, not validated, excluded) |
| unibet (eu), tabtouch (au) | eu / au | – | yes (not validated, excluded) |
| courtside | – | alternates only | alternates only |

FanDuel, BetMGM, Caesars and Pinnacle had no tackle lines this week, though MGM and Caesars did in
2023-25. Production fetched props with `region="us"` only, so the us2 books were never requested.

**bet365 (BetsAPI prematch, `d_st` section).** "Player Tackles" (solo tackles; its lines match DK
solo), "Player Assists", and "Tackles and Assists O/U" (empty in every capture). Both sides are
quoted, and bet365 covers more players (DL) than DK. It posted early (62-73h out) but only for 3 of
13 week-7 games at capture time. BetsAPI lists US games with home/away swapped. We have no 2023-25
bet365 history, so bet365 can't be validated and is ingested as a **shadow** book only.

## Backtest (honest rules: tune <=2022, test 2023-25, gate = win>BE & z>=2 & CLV>0, 2026 holdout)

The repro script is `bt_cov.py.txt`. The new historical snapshots come from `pull_hist.py.txt`: the
Odds API historical endpoint, KO-6h (us+us2) and KO-24h/KO-5m (us2), 2,790 calls, 56,330 credits.
Solo uses the `recyds_bt/bt3.py` logic. T+A uses the `propsweep/sweep.py` logic. Both baselines
reproduce the approved numbers: solo 1704 bets z 6.18, and T+A 3078 bets z 3.54 against the sweep's
3079 bets z 3.59.
"all books" = current layer books + espnbet, fliff, hardrockbet, ballybet, betparx, betonlineag,
betrivers, bovada, unibet_us, barstool (every US book with 2023-25 tackle quotes).

### player_solo_tackles (Under)

> **Correction (2026-10-20):** the Odds API has no `player_solo_tackles` quotes for 2023
> (see `docs/evaluation/prop_expansion_2026-10-18/inventory_quotes.csv`: solo rows start in 2024).
> Every solo-tackle test number below is effectively a **2024-25** test, not 2023-25. The
> `coverage_games_2023_25` field likewise covers only 2024-25 for solo. T+A figures are unaffected.

| scenario | test bets | games | win / BE | z | CLV | gate | T-6h-fallback-only (test) | 2026 holdout n / z |
|---|---|---|---|---|---|---|---|---|
| baseline_t24_current_books | 1704 | 365 | 0.592 / 0.518 | 6.18 | +0.0028 | PASS | — | 54 / z 0.62 |
| t24_plus_us_live(betonline,betrivers) | 1704 | 365 | 0.592 / 0.518 | 6.18 | +0.0028 | PASS | — | 54 / z 0.62 |
| t24_plus_all_us+us2 | 1679 | 368 | 0.588 / 0.521 | 5.53 | +0.0030 | PASS | — | 54 / z 0.9 |
| t6_only_current_books | 2370 | 534 | 0.586 / 0.517 | 6.79 | +0.0016 | PASS | — | 185 / z 0.52 |
| t6_only_all_books | 2344 | 534 | 0.583 / 0.518 | 6.28 | +0.0018 | PASS | — | 186 / z 0.88 |
| t24_else_t6_current_books | 2293 | 534 | 0.595 / 0.516 | 7.59 | +0.0025 | PASS | 589 / z 4.45 / CLV +0.0014 | 166 / z 0.17 |
| t24_else_t6_plus_us_live | 2293 | 534 | 0.595 / 0.516 | 7.59 | +0.0025 | PASS | 589 / z 4.45 / CLV +0.0014 | 166 / z 0.17 |
| t24_else_t6_all_books | 2245 | 531 | 0.591 / 0.518 | 6.97 | +0.0028 | PASS | 566 / z 4.36 / CLV +0.0021 | 166 / z 0.59 |
| t24_else_t6_per_player_current_books | 2388 | 536 | 0.595 / 0.517 | 7.68 | +0.0025 | PASS | 684 / z 4.6 / CLV +0.0016 | 185 / z 0.21 |
| t24_else_t6_per_player_plus_us_live | 2388 | 536 | 0.595 / 0.517 | 7.68 | +0.0025 | PASS | 684 / z 4.6 / CLV +0.0016 | 185 / z 0.21 |
| t24_else_t6_per_player_all_books | 2338 | 533 | 0.590 / 0.518 | 7.02 | +0.0028 | PASS | 659 / z 4.4 / CLV +0.0024 | 186 / z 0.81 |

### player_tackles_assists (Under)

| scenario | test bets | games | win / BE | z | CLV | gate | T-6h-fallback-only (test) | 2026 holdout n / z |
|---|---|---|---|---|---|---|---|---|
| baseline_t24_current_books | 3078 | 610 | 0.561 / 0.529 | 3.54 | +0.0015 | PASS | — | 78 / z 1.05 |
| t24_plus_us_live(betonline,betrivers) | 3233 | 632 | 0.561 / 0.530 | 3.54 | +0.0011 | PASS | — | 79 / z 0.88 |
| t24_plus_all_us+us2 | 3973 | 775 | 0.564 / 0.533 | 3.96 | +0.0014 | PASS | — | 80 / z 0.75 |
| t6_only_current_books | 4003 | 796 | 0.557 / 0.529 | 3.59 | +0.0008 | PASS | — | 252 / z 0.59 |
| t6_only_all_books | 4475 | 806 | 0.560 / 0.532 | 3.72 | +0.0006 | PASS | — | 266 / z 0.62 |
| t24_else_t6_current_books | 3840 | 798 | 0.562 / 0.529 | 4.07 | +0.0012 | PASS | 762 / z 2.03 / CLV -0.0003 | 227 / z 0.87 |
| t24_else_t6_plus_us_live | 3757 | 763 | 0.562 / 0.530 | 3.96 | +0.0012 | PASS | 524 / z 1.81 / CLV +0.0017 | 238 / z 0.62 |
| t24_else_t6_all_books | 4032 | 797 | 0.566 / 0.533 | 4.23 | +0.0014 | PASS | 59 / z 2.48 / CLV +0.0052 | 240 / z 0.8 |
| t24_else_t6_per_player_current_books | 4014 | 799 | 0.560 / 0.529 | 3.92 | +0.0013 | PASS | 936 / z 1.7 / CLV +0.0003 | 249 / z 0.93 |
| t24_else_t6_per_player_plus_us_live | 4002 | 793 | 0.561 / 0.530 | 3.93 | +0.0013 | PASS | 775 / z 1.68 / CLV +0.0022 | 263 / z 0.64 |
| t24_else_t6_per_player_all_books | 4442 | 805 | 0.564 / 0.533 | 4.07 | +0.0013 | PASS | 478 / z 0.94 / CLV +0.0009 | 267 / z 0.91 |
Game coverage 2023-25 (games with any priced line), using `coverage_games_2023_25` in the json:
- solo: T-24h 372 games, T-24h-or-T-6h 549, close 551.
- T+A: T-24h 618 games (current books), 791 (all books), T-24h-or-T-6h 814 (all books), close 820.

**Decision (pre-stated gate):**
- Extra books at T-24h pass for both layers. Solo: z 5.53, CLV +0.0030. T+A: z 3.96, CLV +0.0014,
  with T-24h games going from 610 to 775.
- Per-game T-6h fallback (price at T-6h only when the game has no T-24h line from any layer book)
  with all books passes overall and on the fallback-only subset. Solo: overall z 6.97, CLV +0.0028;
  fallback-only 566 bets, z 4.36, CLV +0.0021. T+A: overall z 4.23, CLV +0.0014; fallback-only 59
  bets, z 2.48, CLV +0.0052. The T+A fallback-only sample is small: about 9 variants were looked at,
  and a Bonferroni z would be ~2.54.
- Rejected: per-player fallback for T+A. The fallback-only subset failed (z 0.94 to 1.70), as did
  per-game fallback with current books only (CLV -0.0003).
- 2026 holdout (weeks 1-5): positive CLV, but the fallback-only subsets are not significant (solo
  112 bets z 0.10, T+A 160 bets z 0.44). Track `price_snapshot == "t6"` picks separately.
- bet365: shadow only (`quotes[...]["bet365"]`), never used for pricing or grading.

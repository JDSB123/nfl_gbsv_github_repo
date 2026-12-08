# ADR: Picks follow the projected score (2026-12-08)

## Status

Accepted. This is an owner decision. It reverses the moneyline side rule recorded in
`docs/audits/STATS_REVALIDATION_2026-10-23.md` ("Board vs card moneyline side").

## Context

DAL @ SEA, Mon 2026-12-07: the board projected SEA 27.4 to DAL 21.7, yet the card headline
was "Dallas Cowboys ML +229" (+1.8 pp raw, fire 1, research only).

Since 2026-10-23 the moneyline side has been the value side: the team whose model win
probability beats the displayed price's no-vig probability. That rule can name a team the
projected score says loses. The owner rejected that. A displayed pick must never contradict
the predicted score.

Full-game spread and total, and every 1H/1Q market, already took their side from the
projection. Only the full-game moneyline differed, in three places: the board side rule, the
full-game moneyline fields, and the pick card. The card also picks whichever side has the
larger value edge in every market.

## Decision

The side of every market is the side the predicted score favours:

- **Moneyline:** the projected winner (sign of the predicted margin).
- **Spread, total and team totals:** the projection against the displayed line (unchanged).

Only that side can be rated or picked, and its own edge decides the outcome:

- **Positive edge:** rated, and a pick per the usual fire and live thresholds.
- **Edge at or below 0:** not rated, and the card is a PASS. This happens when the projected
  winner is priced past its win chance.

The other side is never named. Changes by component:

- **`board_sides`:** the moneyline side is the projected winner. An edge-based side that
  disagrees with the projection is replaced, and the original is kept as
  `*_overridden_edge_side` for audit. Fire ratings run last and rate the published side, so
  they follow automatically.
- **`board_preview_segments`:** in `align_fg_win_probs`, the full-game
  `moneyline_best_edge_side` and its fire take an edge only on the projected winner, as
  1H/1Q already did.
- **`picks._score_row`:** the `score_side` from the predicted score is the only side a cell
  can take.

## Consequences

- No pick contradicts the predicted score. A DAL @ SEA-type row now shows the moneyline as
  SEA, unrated ("no positive edge at this price"), and the card shows a PASS.
- Some underdog moneyline value plays are no longer surfaced. That is the intended trade.
  The value edges are still published (`home_ml_edge_prob`, `away_ml_edge_prob`) for
  research.
- Board and card agree again: both use the projected winner, where previously both used the
  value side.

## Evidence

- `tests/unit/test_board_sides.py`: projected winner whatever the price; an edge side
  against the score is replaced.
- `tests/unit/test_board_card_win_prob_parity.py`: the full-game moneyline never names the
  projected loser.
- `tests/unit/test_picks.py`: a projected winner priced past its chance is a PASS on that
  side.

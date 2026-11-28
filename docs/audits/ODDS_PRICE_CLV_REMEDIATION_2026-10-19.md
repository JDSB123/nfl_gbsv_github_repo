# Odds, price, grading and CLV correction

Review base: `37ec66b30f41466c429b65a74c95a136396c6e73`.
Concurrent ledger changes from main `53e11dd4f32f8845d92ea78d02eaaba40e429324`
were reconciled while preserving the quote and grading corrections below.

This note records source changes and local validation. Deployment and live-data
verification are separate release gates. Statistical model coefficients and staking
unlocks were not changed by this correction.

## Quote identity and board/card agreement

`pricing/snapshots.py` now requires both sides of a bookmaker market to share its
provider, provider event, provider timestamp, availability time, and raw-response
identity. Opposite spread lines must sum to zero; total lines must match. A newer
one-sided or malformed snapshot cannot borrow an older opposite side. Ambiguous
prices or raw responses are unavailable rather than resolved by input order.

The market-consensus, prediction, closing-line and segment-preview paths use that
selector. Descriptive consensus freshness uses the oldest contributing book.
One-sided raw quotes can remain visible, but they do not establish a no-vig
probability or a price edge by assuming bookmaker juice.

The production card retains the board's statistics-derived score projection and
uses the board's exact market-specific bookmaker, line, two prices, and timestamp.
It blocks a missing or superseded board quote instead of repricing that projection
at a different consensus line. `selected_price_source=displayed_book_offer` and
`selected_price_is_executable=true` identify a recorded bookmaker offer at its
stated observation time; descriptive consensus prices are labeled separately.
The board must be rebuilt after rollout to populate this per-market provenance.

## Selected-side grading and comparable CLV

Prediction publication persists canonical selection side, observation ID, raw
payload reference, provider event and quote timestamp. Grading uses that side for
away spreads/moneylines and Under totals/team totals. Closing attachment retains
the original bookmaker and selected side and requires a complete pre-kickoff
pair inside the closing window.

Positive points CLV means a better entry line:

| Selection | Entry | Close | Points CLV |
| --- | ---: | ---: | ---: |
| Home spread | -3 | -4 | +1 |
| Away spread | +4 | +3 | +1 |
| Over | 44 | 45 | +1 |
| Under | 45 | 44 | +1 |

Probability CLV is closing minus opening selected-side no-vig probability and
requires the same line at both timestamps. A moved line can produce points CLV
without producing a comparable probability CLV. Beat-close rate uses only
probability-comparable records. Aggregate ROI weights each settled result by its
own stake and excludes pending stakes from that calculation.

Repeated publication now preserves one frozen entry per game/segment/market,
independent of publish time or a later displayed book. A later board quote can
provide a provisional close only for the original side/book and actual quote
time within the closing window. A newer one-sided publish invalidates provisional
CLV. A valid later observation close replaces the provisional value and cannot
be overwritten by another board publication. Both local and blob duplicate
publication update every eligible record in a batch.

Legacy summary deduplication keeps the earliest entry. It can inherit validated
closing evidence only for the same selection/book and recomputes CLV against that
entry. It inherits a graded result only for the same side, book, line, and entry
price; a later different bet contract cannot donate its win or ROI.

Records without a persisted selection side are retained with an explicit source
reconstruction reason. Current metrics require
`grading_method=selected_side_v2` or `clv_method=same_book_two_sided_v2` as
applicable; unverified legacy fields do not enter the corrected aggregates.

## Player props and historical migration

These retained research modules are no longer part of the default game board;
see `GAME_PLAYER_STAT_SCOPE_2026-10-19.md`. When invoked explicitly, receiving
yards, solo tackles, and tackles plus assists publish an actual
two-sided bookmaker offer. Descriptive medians aggregate implied probabilities,
avoiding the discontinuity between negative and positive American odds. Both
entry sides are retained. CLV matches the frozen book, player, side, and line to
the closing pair, so a change in bookmaker membership cannot manufacture CLV.
Changed lines, missing pairs, post-kickoff captures, mismatched known provider
events, and provider timestamps outside the closing window are unavailable.

Fresh captures persist both Over and Under, normalized American prices, capture
time, per-book provider timestamps, provider event ID and a source-payload hash.
If research prop capture is explicitly enabled, scheduled capture requests Odds
API props inside the three-hour closing window as well as the existing entry
windows and forced checkpoints. All prop-capture settings now default to false;
ordinary cadence outside those windows does not request props even with opt-in.

Pricing version 3 archives the old ledger at
`props/<layer>/audit/ledger_<season>_pricing_v<previous>.json`, retains superseded
future picks under `superseded_v<previous>`, and permits only unstarted games to be
repriced. Started entries keep their frozen prices. Legacy CLV is preserved as
`legacy_clv`; current tracker metrics exclude unvalidated legacy pricing/CLV.
Historical performance claims therefore remain labeled legacy and require
revalidation under these corrected price and comparison rules.

### Point-in-time prop history

Receiving-yards pricing now filters to strictly earlier `(season, week)` records
before player-name, team, minimum-history, and EWMA calculations. Target-week
rows with missing or different game IDs and future transfer/name-collision rows
cannot affect an earlier target. The independent review reproduced a future row
changing a synthetic prior projection from 30.00 to 81.75 before this correction.

Solo-tackles ambiguity checks now use the same strictly prior rows as its EWMA.
Tackles-plus-assists retains its prior-week state filter and applies the target
week cutoff to ESPN identity, nflverse ID enrichment, and ambiguity checks.
Pending identity backfills use a cache keyed by that cutoff. Appending future
name collisions therefore cannot remove an earlier pick or change its identity.
Frozen historical entries and statistical distribution assets remain unchanged;
these checks do not establish a revised historical performance result.

## Executed checks

- 130 targeted tests passed across quote integrity, card pricing, all three prop
  layers, ledger, blob persistence, selected-side grading and publication.
- The subsequent focused run below passed 52 tests, including HTTP-mocked real
  scheduled capture that persists both sides for all three closing prop layers,
  a non-closing cadence case, and the disabled-feature case.
- The final concurrent-main reconciliation run passed 100 tests covering the
  adapted dedupe suite, provisional-close invalidation, observation replacement,
  blob duplicate refresh, selected-side grading, quote integrity and scheduled
  props capture.
- Strict mypy and Ruff passed the changed source paths. The review regressions
  use real typed schedule records and persisted audit storage.
- A subsequent prop temporal-history run passed 71 tests across all three prop
  layers, pricing migration, and quote integrity, including seven new cases for
  future/target-row exclusion, minimum history, name collisions, actual publication
  and pending identity backfill. Strict mypy and Ruff passed the three prop modules
  and the new `test_review_prop_temporal.py` regression file.

```bash
.venv/bin/pytest tests/unit/test_review_odds_integrity.py \
  tests/unit/test_review_scheduled_props.py tests/unit/test_scheduled_odds.py -q
```

```bash
.venv/bin/pytest tests/unit/test_review_prop_temporal.py \
  tests/unit/test_rec_yds_over.py tests/unit/test_rec_yds_over_pricing.py \
  tests/unit/test_solo_tackles_under.py tests/unit/test_tackles_assists_under.py \
  tests/unit/test_review_odds_integrity.py -q --disable-warnings
```

The tests use explicitly synthetic, test-only fixtures. They establish quote,
calculation, persistence and gating behavior; they do not establish predictive
profitability or substitute for release verification against fresh provider data.

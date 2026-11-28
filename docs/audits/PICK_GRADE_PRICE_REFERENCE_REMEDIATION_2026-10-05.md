# Pick-grade price-reference remediation — 2026-10-05

## Verdict

Realized research-pick grading now uses a contemporaneous price reference already
preserved on the pick card instead of silently settling every non-moneyline card at
an arbitrary `-110`. The retained price is explicitly treated as a
consensus-derived reference, not as proof of an executable single-book wager.

This corrects evaluation accounting only. It does not promote any model, alter
market-quality gates, or change the hard `PASS` staking policy.

## Defect

`_score_row()` persisted `selected_price` and
`selected_price_source=median_consensus_book_price_at_line_used` for every
scored cell. `grade_pick()` ignored that field for spread, total, and team-total
leans, assigning `DEFAULT_ASSUMED_PRICE_AMERICAN = -110` instead. As a result,
realized unit summaries discarded available pre-event price-reference evidence.

## Remediation

- Added validated American-price parsing for serialized card values.
- `grade_pick()` now uses `selected_price` first when present.
- Consensus-derived prices remain `price_assumed=true`; they are never labelled
  as an executed sportsbook price.
- Legacy stored moneyline prices remain the only non-assumed fallback.
- The `-110` default remains an explicit last resort.
- Every `PickGrade` now exposes `price_source`.
- Summary output separates `units_stored_moneyline_price`,
  `units_consensus_price_reference`, and `units_default_assumption`, while
  retaining the legacy aggregate `units_assumed_price`.

## Evidence

The existing local cards contained 157 raw leans, including non-moneyline leans
with recorded `median_consensus_book_price_at_line_used` values such as `-116`,
`-107`, and `-101`. The corrected read-only grading report produced:

| Measure | Result |
| --- | --- |
| Deduplicated leans | 113 |
| Graded (including pushes) | 104 |
| Wins / losses / pushes | 52 / 49 / 3 |
| Ungraded | 9 (no realized scores) |
| Unit total | -4.1292 |
| Stored-moneyline price units | -1.8241 |
| Consensus-price-reference units | +3.4222 |
| Default `-110` assumption units | -5.7273 |
| Price-source counts | 10 stored-moneyline, 17 consensus-reference, 86 default-assumption |

These are research accounting outputs, not a profitability or executable-price
claim. The model remains `PASS` and `DEGRADED_RESEARCH_ONLY`.

| Validation | Result |
| --- | --- |
| Focused grading and pick-card tests | 32 passed |
| Full test suite | 360 passed; 84.75% coverage |
| Ruff | passed |
| mypy | passed; 124 source files |
| Secret scan | passed; 0 findings |
| Azure DevOps deployment | Run 3276 succeeded for commit `860dc41` |
| Authenticated post-deployment check | Health alive; 15 unique cells; predictions and dashboard NFL API available; `PASS` preserved |

## Reproducibility

```text
uv run gbsv-nfl reports grade-picks
uv run python -m pytest --no-cov tests/unit/test_pick_grading.py tests/unit/test_picks.py
uv run ruff check .
uv run mypy
uv run python -m pytest
uv run python scripts/secret_scan.py
```

## Remaining constraints

- A consensus-derived price is still not a claimed single-book fill.
- Cards without a selected reference remain explicitly priced at the documented
  `-110` fallback for research accounting.
- This correction does not establish a market edge or qualify any target for
  promotion; existing CLV and market-relative gates remain mandatory.

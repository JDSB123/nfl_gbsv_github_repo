# Current-week depth QB reconciliation (2026-11-01)

Production feature health at 19:56 UTC flagged the one canonical game
`nfl-abaa61d1-18f9-5033-be3f-be6f4dc9e7d9`, with:
`PHI: projected QB conflicts with current depth QB1`.

The stale scheduled quarterback name was still being used in the forecast
rather than the depth QB1, even though the model correctly blocked its
research edge. A current depth mismatch is a source disagreement, not a
mathematical probability edge.

Fix: for **the current report week only**, when a depth-chart QB1 is
different from the scheduled QB and not listed unavailable:
- use depth QB1's name and newly resolved QB identity in the score projection;
- never retain the stale scheduled QB's GSIS ID;
- preserve `qb_overrides` with the exact source disagreement;
- **retain** a `qb_blockers` research gate until independently confirmed
  pregame lineup evidence exists.

If depth QB1 is unavailable, keep the original name but continue blocking
model research edges; do not silently substitute another QB.

This never hardcodes the Eagles, alters historical model coefficients,
invent pregame injury data, or promotes staking (always PASS). Tests use
isolated synthetic names and call the production prediction path.

Validation: `uv run pytest tests/unit/test_stats_joint.py -q`,
`uv run ruff check .`, `uv run mypy`, and the normal PR CI.

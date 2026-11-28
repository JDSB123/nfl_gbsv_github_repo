# NFL model and feature review — 2026-10-05

## Verdict

The repository preserves the required 15 NFL segment-market cells and has useful
out-of-fold score-calibration evidence, but it does **not** demonstrate a betting
edge. Staking remains `PASS`. The reviewed 2026-10-05 artifact predates the
remediations recorded here and must not be relabeled as a point-in-time-safe or
fully coherent replacement artifact. No retraining, provider call, publication, or
cloud action was performed during this review.

Machine-readable companion: `MODEL_AND_FEATURE_REVIEW_2026-10-05.json`.

## Scope and evidence method

Reviewed the 15-cell taxonomy, feature builder, dataset construction, independent
and joint walk-forward paths, promotion gates, direct quote pricing, pick-card
serving, CLV, grading, contracts, tests, and the latest local artifacts:

- `data/pipeline/2026-10-05/{features,predictions,model_quality,pipeline_run,clv_report}.json`
- `data/pipeline/2026-10-03/pick_grades.json`
- source under `src/gbsv_nfl` and focused leakage/unit tests.

The reviewed pipeline contains 20,685 prediction rows: 1,379 rows for each of
15 targets, with no duplicate `(game_id, target)` rows. This is structural evidence
only; it does not promote any target.

## Model inventory

> Routing corrected 2026-10-06 to match current production (`bakeoff.PRODUCTION_VARIANTS`).
> The 1H/1Q joint-moneyline routes shown in the original draft were withdrawn by
> `MODEL_ARTIFACT_POLICY_REMEDIATION_2026-10-05` and the 2026-10-06 immutable-replay
> bake-off; **all 15 cells run `independent:curated_ridge`**.

| Segment | Moneyline | Spread | Total | Away team total | Home team total |
| --- | --- | --- | --- | --- | --- |
| FG | Independent curated Ridge (logistic stub) | Independent curated Ridge | Independent curated Ridge | Independent curated Ridge | Independent curated Ridge |
| 1H | Independent curated Ridge (logistic stub) | Independent curated Ridge | Independent curated Ridge | Independent curated Ridge | Independent curated Ridge |
| 1Q | Independent curated Ridge (logistic stub) | Independent curated Ridge | Independent curated Ridge | Independent curated Ridge | Independent curated Ridge |

The bivariate score model is mathematically coherent inside a single invocation:
$\mu_{home}+\mu_{away}=\mu_{total}$ and
$\mu_{home}-\mu_{away}=\mu_{spread}$. Its use for a single target does not make
the complete served segment coherent. The prior FG partial-joint routing is removed
by [ADR_SEGMENT_LEVEL_JOINT_MODEL_ADOPTION.md](../decisions/ADR_SEGMENT_LEVEL_JOINT_MODEL_ADOPTION.md).

## Feature inventory and eligibility

| Family | Status | Notes |
| --- | --- | --- |
| Core context | Active | `rest_diff`, divisional flag, and short-week flag. |
| Market anchors | Active when available | Captured two-sided consensus is preferred. Schedule close is historical-label only; missing upcoming consensus stays missing. |
| Rolling team performance | Active selectively | Curated learners use the 3-game EPA subset; broader rolling EPA/CPOE, split EPA, turnover, margin, H2H, and segment-scoring fields remain available for audited full-feature experiments, not automatically useful. |
| Injury, venue, travel, weather | Active selectively | Curated models use prior-week injury counts, travel, roof/weather, and team skill where present. Weather already had local-ingestion availability protection. |
| QB/coach/referee schedule identities | Diagnostic only | Current nflverse schedule snapshots lack field-level historical publication timing. Their derived continuity/tendency columns are retained for audit but excluded from all pre-event learner inputs and legacy serving rows. |
| Labels | Labels only | Final and 1Q/1H PBP scores are never pregame features. |

Feature availability is now evaluated at an explicit `feature_as_of_utc`: an odds
observation must be non-live, provider-produced by that time, locally ingested by
that time, and both timestamps must precede kickoff. This prevents a late backfill
with an old provider timestamp from entering a historical replay.

## Review findings and disposition

| ID | Severity | Finding | Disposition |
| --- | --- | --- | --- |
| PIT-1 | High | Point-in-time odds filters used provider time but not local ingestion time. | Fixed with one reusable predicate across features, anchors, consensus, cells, prediction board, sharp/square, and CLV. Tests cover late-ingested historical quotes. |
| PIT-2 | High | QB/coach/referee-derived fields could enter the full-Ridge path even though their schedule source lacks field-level historical availability time. | Fixed by feature-policy quarantine, model-family versioning, a legacy-artifact serving block, and full-Ridge tests. |
| PIT-3 | High | A scheduled row could use a non-timestamped nflverse schedule close as a current anchor. | Fixed: fallback is available only on rows with final scores; otherwise direct captured consensus is required. |
| COH-1 | High | FG team totals were joint while FG moneyline/spread/total were independent. In the reviewed artifact the maximum total-mean mismatch was 15.9895 and margin-mean mismatch was 6.4642 points. | Fixed by removing the two FG joint overrides and accepting segment-level joint policy. |
| VAL-1 | High | Regression promotion establishes score skill versus fold training mean, not market edge; a 3% raw edge could emit `LEAN`. | Fixed: regression candidates retain probabilities and direct quote diagnostics, but emit `DATA_QUALITY_BLOCK` rather than `LEAN` until market-relative evidence exists. |
| PROV-1 | Medium | Historical segment-line fields lack source/book/timestamp provenance in the model frame. | Open; preserve provenance before any market-relative segment-line evaluation. |
| EVAL-1 | High | No target meets the forward CLV rule. | Open evidence state, not a code defect; no gate was weakened. |

## Latest artifact evidence (pre-remediation)

The 2026-10-05 `model_quality.json` reports six stubs: FG moneyline, 1H total,
and 1Q spread, total, away team total, and home team total. Candidate regression
targets passed only the training-mean/paired-MSE gate. FG moneyline had
`skill_vs_market = -0.00415`; 1H and 1Q moneyline had small positive market
skill of approximately $0.00490$ and $0.01202$, respectively. No CLV-gate
decision applied.

The same run's CLV report scored 1,004 games: 263 beat the close (26.20%), with
mean signed CLV $-0.001202$. FG moneyline had 264 scored games but a negative
BCa lower 95% bound and 19.70% beat-close rate. FG away team total had positive
mean signed CLV but only 54 games and a 46.30% beat-close rate. Neither is a pass.

Read-only grading of five Sep 27–28 pick cards yielded 54 deduplicated leans at
23–31–0 (42.6%) and −10.32 units. On the emitted side, model log loss was 0.736
versus 0.706 for the no-vig market, and Brier score was 0.271 versus 0.256. This
supports the hard `PASS` policy and the regression-lean block.

## Rejected false positives

- Every pick card does contain all 15 cells; unavailable cells are explicit.
- The joint model can predict unlabeled upcoming rows; its concern was output
  routing, not inability to forecast.
- The consensus modal-line tie-break is deterministic.
- Relevant stochastic learners use fixed seeds.
- A provider capability matrix already exists; it was not missing.

## Remaining work

1. Run an audited `weekly-dry-run` before publishing an artifact produced by the
   revised model/feature policy; do not backfill or fabricate availability.
2. Require source-level publication timestamps before restoring schedule-derived
   QB, coach, or referee identity features.
3. Design a pre-registered, market-relative validation method for regression
   models; training-mean skill is not betting evidence.
4. Add provenance for historical segment-line inputs before using them in an edge
   claim.

## Reproducibility

- `uv run python -m pytest --no-cov tests/leakage/test_point_in_time.py tests/leakage/test_point_in_time_guards.py tests/unit/test_market_quotes.py tests/unit/test_clv.py tests/unit/test_build_dataset.py tests/unit/test_models.py tests/unit/test_learners_bakeoff.py tests/unit/test_picks.py tests/unit/test_prediction_board.py`
- `uv run ruff check .`
- `uv run mypy`
- `uv run python -m pytest`
- `uv run python scripts/secret_scan.py`

## Validation result

Validation after the final remediation changes passed without retraining, provider
requests, cloud actions, or artifact regeneration:

- Focused point-in-time, feature-policy, routing, pick-card, and board suite:
   100 passed in 7.55 seconds.
- Full local gate: Ruff passed; mypy reported no issues in 121 source files;
   pytest reported 344 passed in 87.70 seconds with 85.33% coverage (80% required);
   the secret scan reported `secret_scan_findings=0`.

These checks validate the remediation controls and contracts only. They do not
replace the pre-remediation artifact or establish post-remediation model skill.
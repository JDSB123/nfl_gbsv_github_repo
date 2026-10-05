# Model artifact policy remediation — 2026-10-05

## Verdict

The serving path now fails closed for any prediction artifact that was produced
under an unknown pre-event input policy or an obsolete model-variant route. The
legacy 2026-10-05 artifact is retained for audit but cannot be used as current
model evidence. A fresh 2026-10-05 artifact was then generated under the active
policy, published through the approved allowlist, and verified through the
deployed public diagnostics route.

## Defect

The saved 2026-10-05 pipeline artifact contains 20,685 predictions but no
`model_input_policy_version` or row-level `model_variant`. Its `home_win_1q`
full-feature route was selected before the point-in-time policy quarantine.
The source code subsequently excluded schedule-derived QB, coach, and referee
continuity/tendency inputs, but the old artifact could still expose numerical
model diagnostics.

## Remediation

- Added `MODEL_INPUT_POLICY_VERSION = pre_event_inputs_v1` in
  [feature_policy.py](../../src/gbsv_nfl/models/feature_policy.py).
- Every new baseline and joint-model prediction now carries the input-policy
  version.
- `weekly-dry-run` stamps each row with its target-specific `model_variant` and
  stamps `model_quality.json` plus `pipeline_run.json` with the policy version;
  the pipeline manifest also records the full variant map.
- The pick-card builder rejects missing/mismatched policy versions, missing or
  mismatched variants, and unsafe feature columns with `DATA_QUALITY_BLOCK`.
- Public diagnostics retain the audit reason but redact probabilities,
  distributions, and artifact line values for incompatible rows.
- The 1H/1Q joint-moneyline production overrides were withdrawn because their
  selection evidence predates the active policy and segment-anchor remediation.
  The current-policy bake-off evaluated all 15 targets and supplied no route
  change; all 15 therefore retain `independent:curated_ridge`.

## Evidence

| Check | Result |
| --- | --- |
| Latest legacy pipeline artifact | 20,685 rows; no policy-version or row-level variant metadata |
| Latest legacy `home_win_1q` signature | Contains the quarantined schedule-identity fields and missingness indicators |
| Current offline replay | 15 prediction files; zero known unverified schedule-identity model inputs |
| Fresh current-policy pipeline artifact | 20,653 rows; all rows use `pre_event_inputs_v1`, match the active target variant, and contain zero known unverified model inputs |
| Fresh artifact provenance | 0 ingestion errors; 0 source gaps |
| Artifact publication | 6 allowlisted blobs published: current pipeline JSON artifacts, `predictions/latest.json`, and the approved odds snapshot |
| Azure DevOps deployment | Run 3268 succeeded for commit `59a8e09` |
| Live diagnostics | 30 available model diagnostics, all reporting `pre_event_inputs_v1`; run id `pipeline-2026-10-05`; `DEGRADED_RESEARCH_ONLY`; hard `PASS` |
| Current-policy target bake-off | 63 eligible route evaluations across all 15 targets; policy version `pre_event_inputs_v1`; zero recommended route changes |
| Active model routing after bake-off | All 15 targets retain `independent:curated_ridge`; no joint or full-feature route was reactivated |
| Full test suite | 358 passed; 84.72% coverage |
| Ruff | passed |
| mypy | passed; 124 source files |
| Secret scan | passed; 0 findings |

The current source policy does not retroactively validate the legacy artifact.
The exact legacy values are therefore not shown as usable model evidence after
this change.

## Reproducibility

Full local validation:

```text
uv run ruff check .
uv run mypy
uv run python -m pytest
uv run python scripts/secret_scan.py
```

Fresh artifact generation, publication, and authenticated deployment verification:

```text
uv run gbsv-nfl pipeline weekly-dry-run --season 2026
uv run gbsv-nfl pipeline publish
bash scripts/ado/verify_postdeploy.sh
```

Current-policy route evaluation:

```text
uv run gbsv-nfl models bakeoff --pipeline-dir data/pipeline/2026-10-05 --max-workers 0
```

## Remaining required evidence

1. Repeat the target-specific bake-off after any material input-policy,
  target-anchor, or learner change before reactivating a joint or full-feature
  route.
2. Retain `PASS` and the existing CLV/market-relative gates; no model has earned
   a change to staking policy.

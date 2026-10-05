# Model artifact policy remediation — 2026-10-05

## Verdict

The serving path now fails closed for any prediction artifact that was produced
under an unknown pre-event input policy or an obsolete model-variant route. The
legacy 2026-10-05 artifact is retained for audit but cannot be used as current
model evidence. This remediation made no provider request, did not retrain a
model, and did not replace production data artifacts.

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
  All 15 targets now use `independent:curated_ridge` pending a new,
  policy-versioned bake-off.

## Evidence

| Check | Result |
| --- | --- |
| Latest legacy pipeline artifact | 20,685 rows; no policy-version or row-level variant metadata |
| Latest legacy `home_win_1q` signature | Contains the quarantined schedule-identity fields and missingness indicators |
| Current offline replay | 15 prediction files; zero known unverified schedule-identity model inputs |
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

Artifact-policy inspection:

```text
/workspace/.venv/bin/python - <<'PY'
import json
from collections import Counter

rows = json.loads(open('data/pipeline/2026-10-05/predictions.json').read())
print(len(rows), Counter(row.get('model_input_policy_version') for row in rows))
print(Counter(row.get('model_variant') for row in rows))
PY
```

## Remaining required evidence

1. Run a current-policy, target-specific bake-off before reactivating any joint
   or full-feature route.
2. Generate a fresh audited pipeline artifact before treating model estimates as
   current dashboard evidence. This operation can invoke paid providers, so it
   remains intentionally unperformed here.
3. Retain `PASS` and the existing CLV/market-relative gates; no model has earned
   a change to staking policy.

# Model Quality Revalidation Blockers (Nov 8, 2026)

## Issue
`model_quality.json` reports "unknown/ratings reloaded with no metrics" instead of real validation metrics (last seen Nov 1: home_win logloss .6140 vs market .6129 on 3094 games).

## Investigation

### Available Tools
1. `scripts/evaluate_model_quality.py` - evaluates existing predictions from `data/pipeline/<date>/predictions.json`
2. `gbsv-nfl weekly-dry-run` - regenerates predictions with walk-forward validation
3. Model metrics computed in `src/gbsv_nfl/models/quality.py`

### Root Cause Options
1. **No predictions file**: `data/pipeline/<date>/predictions.json` missing or empty
2. **No labeled data**: predictions lack `actual` field (requires game results)
3. **Computation failure**: exception during metric calculation (now logged via validation_status)
4. **QB-ID change impact**: predictions regenerated but quality not recomputed

### Blockers for Offline Revalidation

**BLOCKER 1: No local environment setup**
- `uv` command not available
- `.venv` not created
- Dependencies not installed
- Cannot run `uv run gbsv-nfl` commands

**BLOCKER 2: No access to data directory**
- `data/pipeline/` is gitignored (not in repo)
- Cannot inspect what predictions exist locally
- Cannot verify if labels (game results) are available

**BLOCKER 3: No production artifact access**
- Cannot read Azure blob `predictions/latest.json`
- Cannot read actual Nov 8 `model_quality.json` that shows the issue
- Cannot verify if issue is already resolved by QB-ID fix

**BLOCKER 4: Revalidation requires historical games with results**
- Walk-forward validation needs completed games for labels
- Future games (Nov 12+) have no results yet
- Cannot generate metrics for incomplete season

### Diagnostic Commands (blocked by environment)

```bash
# Check if predictions exist and have labels
ls -la data/pipeline/*/predictions.json
cat data/pipeline/$(ls -t data/pipeline/ | head -1)/predictions.json | jq 'length'
cat data/pipeline/$(ls -t data/pipeline/ | head -1)/predictions.json | jq '[.[] | select(.actual != null)] | length'

# Check quality file
cat data/pipeline/$(ls -t data/pipeline/ | head -1)/model_quality.json

# Run evaluation on existing
python scripts/evaluate_model_quality.py

# Regenerate with walk-forward (requires schedule + results + features)
uv run gbsv-nfl weekly-dry-run --season 2026 --as-of 2026-11-08
```

## Resolution Path

### Option A: Production Access (Recommended)
1. SSH/access to deployed Azure Function environment
2. Read `azstw4mvyt43ca5us/gbsv-nfl-data/pipeline/<recent-date>/model_quality.json`
3. Verify `validation_status` field shows real error vs empty metrics
4. If "no_labeled_rows", wait for more games to complete
5. If "metric_computation_failed", check error details

### Option B: CI Pipeline Verification
1. Merge PR, let CI run full test suite
2. Deploy stage will run weekly-dry-run with stored odds (no paid capture)
3. Postdeploy verification checks quality file structure
4. Review pipeline logs for quality computation

### Option C: Local Setup (Time-consuming)
1. Install `uv`: `curl -LsSf https://astral.sh/uv/install.sh | sh`
2. Run `pwsh -File scripts/bootstrap_local.ps1` (requires PowerShell)
3. Create `.env` from `.env.example` (requires provider API keys)
4. Run `uv run gbsv-nfl doctor` to verify setup
5. Then run revalidation commands

## Added Diagnostics

Enhanced `src/gbsv_nfl/models/quality.py` with:
- `validation_status` field: "computed", "no_labeled_rows", "no_scored_rows", or "metric_computation_failed: ErrorType"
- `validation_error` field with exception details
- Try-except blocks around metric computation

Next quality file will explicitly report why metrics are unavailable instead of silent None values.

## Recommendation

**Wait for CI/deployment** - the pipeline will:
1. Run full test suite (verifies code correctness)
2. Deploy if tests pass
3. Rebuild board from stored odds (no paid capture)
4. Generate new quality file with enhanced diagnostics
5. Report exact status via validation_status

If quality file still shows no metrics after deployment, check validation_status for root cause.

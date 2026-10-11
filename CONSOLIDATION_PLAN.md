# PR #484 Consolidation Plan

Once PR #484 merges to main, perform these steps:

## 1. Rebase
```bash
git fetch origin main
git rebase origin/main
```

## 2. Consolidate Odds Capture

### Remove Duplicate Timer
- **Delete**: `odds_capture_timer` function from `function_app.py` (lines added in this PR)
- **Keep**: PR #484's scheduled odds timer (already has proper schedule)

### Consolidate Manual Endpoint
- **Keep**: ONE `/api/odds/capture` POST endpoint
- **Ensure**: It uses the same `run_odds_capture_with_idempotency()` from `src/gbsv_nfl/pipeline/timers.py`
- **Verify**: Lock scope, idempotency key, force parameter all match

## 3. Test After Consolidation
```bash
# Full CI suite
uv sync --frozen --all-groups && echo "EXIT: $?"
uv run ruff check . && echo "EXIT: $?"
uv run mypy && echo "EXIT: $?"
uv run python -m pytest && echo "EXIT: $?"
uv run python scripts/secret_scan.py && echo "EXIT: $?"
uv run python -m compileall -q function_app.py src && echo "EXIT: $?"
```

## 4. Commit and Push
```bash
git add -A
git commit -m "feat: consolidate with PR #484 odds capture timer and endpoint"
git push -u origin cursor/prod-deploy-pipeline-264b
```

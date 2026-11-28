# Model Pipeline Operations Design

## Overview

The model pipeline runs on two schedules with different operational modes to optimize for Azure Functions Flex Consumption resource constraints.

## Resource Constraints (Azure Functions Flex Consumption FC1)

- **Memory**: 2048 MB (2 GB)
- **Timeout**: 30 minutes (HTTP-triggered), unlimited (timer-triggered)
- **Instance limit**: 40 concurrent

## Training vs Prediction

### Training (Expensive)
- **Time**: ~10-15 minutes
- **Memory**: ~1.5-2 GB peak
- **Operation**: Build dataset (4+ seasons), train 15 models, compute quality metrics
- **Risk**: Approaches Flex Consumption memory/time limits
- **Schedule**: Daily slot ONLY (Tue/Sat 3 AM UTC)

### Prediction (Fast)
- **Time**: ~1-2 minutes
- **Memory**: ~200-500 MB
- **Operation**: Load pre-trained models, predict on current games, publish board
- **Risk**: Minimal
- **Schedule**: Every kickoff window (90 min before games)

## Operational Modes

### Daily Window (Tue/Sat 3 AM UTC ±30 min)
```python
train_models=True
```
- Fetch schedule
- Check odds freshness (read stored, don't capture)
- Fetch weather (budget-limited)
- Build full dataset (all seasons)
- **Train** all 15 models from scratch
- Compute quality metrics and promotions
- Generate predictions
- Publish artifacts and board

### Kickoff Window (90 min before games)
```python
train_models=False
```
- Fetch schedule
- Check odds freshness (read stored, don't capture)
- Fetch weather (budget-limited)
- Build dataset (current season only)
- **Load** pre-trained models (serialized from last daily run)
- Generate predictions only
- Publish artifacts and board

**Note**: Predict-only mode with model loading is not yet implemented. Current fallback runs full training, which will be optimized post-merge.

## Odds Capture Integration

### Anti-Pattern (Avoided)
The model pipeline does **NOT** capture odds directly. This would:
- Duplicate the odds-capture timer
- Burn provider quota unnecessarily
- Create race conditions

### Correct Pattern
1. **Odds-capture timer** runs every 4 hours, captures fresh odds under lock/idempotency
2. **Model pipeline** reads latest stored odds from `ObservationStore`
3. If odds are stale (>4 hours), pipeline logs warning and proceeds with available data
4. Operator can manually trigger `/api/odds/capture?force=true` if needed

### Freshness Check
```python
def check_odds_freshness(obs_store, now_utc, freshness_hours=4):
    cutoff = now_utc - timedelta(hours=freshness_hours)
    recent = obs_store.between_utc(cutoff, now_utc)
    return len(recent) > 0
```

## Weather Budget

### Current (Pre-PR#501)
- Hard-coded limit: 3 games per run
- Provider: Virtual Crossing only

### Post-PR#501
- Settings-based: `settings.weather_venue_limit` (default: unlimited)
- Fallback: Open-Meteo when Virtual Crossing unavailable or over budget
- Environment variable: `GBSV_NFL_WEATHER_VENUE_LIMIT`

## Concurrency Control

### Distributed Locks
- **Scope**: `model-pipeline:{YYYY-MM-DD-HH-MM}`
- **Duration**: 900 seconds (15 minutes)
- **Provider**: Azure Blob Storage lease

### Idempotency
- **Key**: `model_pipeline_key(season, run_date, train_min_season, weather_limit)`
- **Storage**: Blob container `idempotency/model-pipeline/{date}/{hash}.json`
- **Local fallback**: `{data_dir}/.idempotency-cache/...`

## Monitoring

### Application Insights Metrics
- `model_pipeline_timer_fired` (count)
- `model_pipeline_executed` (count, dimensions: window_type, train_models)
- `model_pipeline_duration_ms` (histogram)
- `model_pipeline_memory_mb` (gauge, peak)
- `odds_freshness_stale` (count, alert threshold)

### Health Checks
- `/api/health`: Reports model pipeline last-run timestamp, odds freshness, weather budget status
- `/api/predictions`: Includes `model_version`, `run_id`, `model_quality` metadata

## Failure Modes & Recovery

### Odds Stale
- **Symptom**: `check_odds_freshness()` returns False
- **Impact**: Predictions use outdated market context
- **Recovery**: Manual trigger `/api/odds/capture?force=true`
- **Alert**: Application Insights custom metric `odds_freshness_stale`

### Training Timeout
- **Symptom**: Daily window exceeds 30 min (HTTP) or approaches memory limit
- **Impact**: No new trained models, kickoff windows use stale models
- **Recovery**: 
  1. Move training to Azure Container Apps Job (larger VM, longer timeout)
  2. Serialize trained models to blob storage
  3. Model pipeline loads from blob instead of training
- **Alert**: Function execution duration >25 min

### Weather Provider Down
- **Symptom**: Virtual Crossing API unavailable
- **Impact**: Missing weather features for prediction
- **Recovery** (Post-PR#501): Automatic fallback to Open-Meteo
- **Current**: Log error, proceed without weather data

## Future Optimizations

### 1. Container Apps Training Job
For daily training that exceeds Function limits:
- Deploy Container Apps Job (4 GB memory, 60 min timeout)
- Trigger: Azure Function timer → Container Apps Job invoke
- Output: Serialize trained models to blob storage
- Function: Load models, predict, publish

### 2. Incremental Training
- Train only on new data (graded games since last run)
- Cache intermediate feature computations
- Reduce training time from 15 min → 3-5 min

### 3. Model Versioning
- Store models with semantic versions: `v1.26.{build_id}`
- Prediction artifacts reference model version
- Rollback: point to previous model version blob

## Testing

### Unit Tests
```bash
pytest tests/unit/test_model_pipeline.py -v
```

### Integration Tests
```bash
# Daily window (training)
pytest tests/integration/test_model_pipeline.py::test_daily_window_trains_models -v

# Kickoff window (predict-only)
pytest tests/integration/test_model_pipeline.py::test_kickoff_window_predicts_only -v

# Odds freshness check
pytest tests/integration/test_model_pipeline.py::test_stale_odds_warning -v
```

### Manual Testing
```bash
# Trigger daily training window
curl -X POST "https://<function-app>.azurewebsites.net/api/pipeline/model?window=daily&force=true" \
  -H "x-functions-key: $FUNCTION_KEY"

# Trigger kickoff prediction
curl -X POST "https://<function-app>.azurewebsites.net/api/pipeline/model?window=kickoff&force=true" \
  -H "x-functions-key: $FUNCTION_KEY"
```

## Deployment Checklist

- [ ] Verify Flex Consumption plan: 2048 MB memory, 40 max instances
- [ ] Configure Application Insights custom metrics dashboard
- [ ] Set up alerts: odds_freshness_stale, training_timeout, memory_threshold
- [ ] Test daily training window (Tue/Sat 3 AM)
- [ ] Test kickoff prediction window (90 min before first game)
- [ ] Verify idempotency: run same window twice, second returns cached result
- [ ] Verify concurrency: run manual trigger during timer, get 409 Conflict
- [ ] Monitor first production run: memory usage, execution time, artifacts written

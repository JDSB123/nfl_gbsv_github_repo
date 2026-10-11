# Apples-to-Apples Evaluation: 2015+ vs 2022+ Training

**Generated:** 2026-10-11

## Methodology

- **Test Period:** 2022-2025 walk-forward
- **Comparison:** Strict paired analysis on identical game_ids
- **Targets:** home_win (ML), home_cover (spread), over (total)
- **Learner:** curated_ridge

## Key Fixes

1. **MAE Calculation:** Now uses `outcome_actual` (actual total points / margin) instead of binary outcome
2. **Market Baseline:** Added closing line vs actual MAE for comparison
3. **Paired Test Set:** Restricted to intersection of game_ids
4. **Over-Bias:** Mean predicted total - mean closing total by season

## HOME_WIN

**Paired Test Games:** 1105

### Overall Metrics

| Metric | 2015+ | 2022+ | Δ |
|--------|-------|-------|---|
| Brier Score | 0.2089 | 0.2099 | +0.0010 |
| Log Loss | 0.6050 | 0.6071 | +0.0021 |
| Accuracy | 67.8% | 67.8% | +0.0% |

## HOME_COVER

**Paired Test Games:** 1107

### Overall Metrics

| Metric | 2015+ | 2022+ | Δ |
|--------|-------|-------|---|
| Model MAE | 9.903 | 9.945 | +0.042 |
| Market MAE | 13.994 | 13.994 | +0.000 |
| Beat Market % | 68.3% | 68.0% | -0.3pp |

### By Season

#### 2015+ Training

| Season | Model MAE | Market MAE | Beat Market % |
|--------|-----------|------------|---------------|
| 2022 | 8.903 | 12.817 | 70.6% |
| 2023 | 10.333 | 14.177 | 66.7% |
| 2024 | 10.277 | 14.447 | 70.2% |
| 2025 | 9.982 | 14.396 | 66.0% |

#### 2022+ Training

| Season | Model MAE | Market MAE | Beat Market % |
|--------|-----------|------------|---------------|
| 2022 | 9.086 | 12.817 | 69.4% |
| 2023 | 10.343 | 14.177 | 67.4% |
| 2024 | 10.263 | 14.447 | 69.5% |
| 2025 | 9.989 | 14.396 | 66.0% |

## OVER

**Paired Test Games:** 1107

### Overall Metrics

| Metric | 2015+ | 2022+ | Δ |
|--------|-------|-------|---|
| Model MAE | 10.536 | 10.556 | +0.020 |
| Market MAE | 10.142 | 10.142 | +0.000 |
| Beat Market % | 45.1% | 44.9% | -0.2pp |
| Mean Pred Total | 45.07 | 44.86 | -0.21 |
| Mean Close Total | 44.14 | 44.14 | +0.00 |
| Mean Actual Total | 45.01 | 45.01 | +0.00 |
| Over-Bias vs Market | +0.93 | +0.72 | -0.21 |
| Pred Over Rate | 64.1% | 61.8% | -2.3% |
| Actual Over Rate | 49.1% | 49.1% | +0.0% |

### By Season

#### 2015+ Training

| Season | Model MAE | Market MAE | Beat Market % | Mean Pred | Mean Close | Mean Actual | Over-Bias |
|--------|-----------|------------|---------------|-----------|------------|-------------|-----------|
| 2022 | 10.496 | 10.218 | 42.5% | 44.59 | 44.04 | 44.19 | +0.55 |
| 2023 | 10.670 | 10.168 | 44.6% | 43.72 | 43.13 | 43.80 | +0.60 |
| 2024 | 10.046 | 9.768 | 47.7% | 45.85 | 44.48 | 46.02 | +1.37 |
| 2025 | 10.925 | 10.423 | 45.3% | 46.05 | 44.88 | 45.96 | +1.17 |

#### 2022+ Training

| Season | Model MAE | Market MAE | Beat Market % | Mean Pred | Mean Close | Mean Actual | Over-Bias |
|--------|-----------|------------|---------------|-----------|------------|-------------|-----------|
| 2022 | 10.548 | 10.218 | 42.5% | 43.72 | 44.04 | 44.19 | -0.32 |
| 2023 | 10.672 | 10.168 | 44.9% | 43.68 | 43.13 | 43.80 | +0.56 |
| 2024 | 10.064 | 9.768 | 47.4% | 45.83 | 44.48 | 46.02 | +1.35 |
| 2025 | 10.938 | 10.423 | 44.6% | 46.06 | 44.88 | 45.96 | +1.18 |


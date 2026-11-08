#!/usr/bin/env python3
"""
Compute validation metrics on archived pregame predictions from Nov 1 snapshot.

SCOPE: 43 pregame predictions archived, 31 with outcomes in Nov 1 features snapshot,
12 excluded (games kicked off Nov 1 or later, no outcome in Nov 1 snapshot).

To evaluate all 43, provide features with outcomes through Nov 3+.
"""
import csv
import gzip
import json
from math import log

# Load pregame predictions
with open('nfl_offline_validation_20261108/tracking/sa_pregame_predictions.json') as f:
    pregame = json.load(f)

# Load game metadata from features (has kickoff times, outcomes)
features_nov1 = []
features_path = 'nfl_offline_validation_20261108/pipeline/features_game_meta_2026-11-01.csv.gz'
with gzip.open(features_path, 'rt') as f:
    reader = csv.DictReader(f)
    features_nov1 = list(reader)

print(f"Loaded {len(pregame)} pregame predictions")
print(f"Loaded {len(features_nov1)} feature rows (Nov 1)")
print()

# Build game lookup by game_id
game_meta = {row['game_id']: row for row in features_nov1}

# Validate and compute metrics
results = []
excluded = []

for game_id, pred in pregame.items():
    if game_id not in game_meta:
        excluded.append({'game_id': game_id, 'reason': 'game_id not in features'})
        continue
    
    meta = game_meta[game_id]
    
    # Check for outcome
    if not meta.get('home_score') or not meta.get('away_score'):
        excluded.append({'game_id': game_id, 'reason': 'missing outcome'})
        continue
    
    try:
        home_score = float(meta['home_score'])
        away_score = float(meta['away_score'])
    except (ValueError, TypeError):
        excluded.append({'game_id': game_id, 'reason': 'invalid score'})
        continue
    
    # Compute actual outcomes
    actual_win = 1 if home_score > away_score else 0
    actual_margin = home_score - away_score
    actual_total = home_score + away_score
    
    # Get predictions
    prob = pred.get('home_win_prob')
    pred_margin = pred.get('predicted_margin')
    pred_total = pred.get('predicted_total')
    
    if prob is None:
        excluded.append({'game_id': game_id, 'reason': 'missing home_win_prob'})
        continue
    
    # Compute metrics
    result = {
        'game_id': game_id,
        'season': meta.get('season'),
        'week': meta.get('week'),
        'home': meta.get('home_team_id'),
        'away': meta.get('away_team_id'),
        'kickoff_time': meta.get('kickoff_utc'),
        'home_score': home_score,
        'away_score': away_score,
        'actual_win': actual_win,
        'actual_margin': actual_margin,
        'actual_total': actual_total,
        'home_win_prob': prob,
        'predicted_margin': pred_margin,
        'predicted_total': pred_total,
        'source_run': pred.get('source_run'),
    }
    
    # Brier score: (prob - actual)^2
    result['brier'] = (prob - actual_win) ** 2
    
    # Log loss: -[actual*log(prob) + (1-actual)*log(1-prob)]
    eps = 1e-15  # Avoid log(0)
    p_clipped = max(eps, min(1 - eps, prob))
    result['logloss'] = -(actual_win * log(p_clipped) + (1 - actual_win) * log(1 - p_clipped))
    
    # Margin error (if predicted)
    if pred_margin is not None:
        result['margin_error'] = abs(pred_margin - actual_margin)
    
    # Total error (if predicted)
    if pred_total is not None:
        result['total_error'] = abs(pred_total - actual_total)
    
    results.append(result)

print(f"Valid predictions: {len(results)}")
print(f"Excluded: {len(excluded)}")
print()

# Check for duplicates
game_ids = [r['game_id'] for r in results]
if len(game_ids) != len(set(game_ids)):
    print("WARNING: Duplicate game_ids found")
    from collections import Counter
    dupes = [gid for gid, count in Counter(game_ids).items() if count > 1]
    print(f"Duplicates: {dupes}")
else:
    print("No duplicates found ✓")
print()

# Compute aggregate metrics
n = len(results)
if n == 0:
    print("ERROR: No valid predictions to evaluate")
    exit(1)

# Classification metrics (home_win)
correct = sum(1 for r in results if (r['home_win_prob'] > 0.5) == (r['actual_win'] == 1))
accuracy = correct / n
mean_brier = sum(r['brier'] for r in results) / n
mean_logloss = sum(r['logloss'] for r in results) / n

# Regression metrics (margin/total, if available)
margin_results = [r for r in results if r.get('margin_error') is not None]
total_results = [r for r in results if r.get('total_error') is not None]

margin_mae = (
    sum(r['margin_error'] for r in margin_results) / len(margin_results)
    if margin_results
    else None
)
total_mae = (
    sum(r['total_error'] for r in total_results) / len(total_results)
    if total_results
    else None
)

# Report
print("=" * 60)
print("ARCHIVED PREGAME VALIDATION METRICS")
print("=" * 60)
print(f"Coverage: {n}/122 completed games (43 archived, 79 beyond 7-day retention)")
kickoff_times = [r['kickoff_time'] for r in results if r.get('kickoff_time')]
if kickoff_times:
    print(f"Date range: {min(kickoff_times)} to {max(kickoff_times)}")
print()
print("CLASSIFICATION (home_win_prob):")
print(f"  Accuracy: {accuracy:.4f} ({correct}/{n})")
print(f"  Brier Score: {mean_brier:.4f}")
print(f"  Log Loss: {mean_logloss:.4f}")
print()
if margin_mae is not None:
    print("REGRESSION (predicted_margin):")
    print(f"  MAE: {margin_mae:.2f} ({len(margin_results)} games with margin predictions)")
    print()
if total_mae is not None:
    print("REGRESSION (predicted_total):")
    print(f"  MAE: {total_mae:.2f} ({len(total_results)} games with total predictions)")
    print()

# Exclusions
if excluded:
    print(f"EXCLUSIONS ({len(excluded)}):")
    from collections import Counter
    reasons = Counter(e['reason'] for e in excluded)
    for reason, count in reasons.most_common():
        print(f"  {reason}: {count}")
    print()

# Write results
with open('pregame_validation_results.json', 'w') as f:
    json.dump({
        'summary': {
            'coverage': f'{n}/122',
            'valid_predictions': n,
            'excluded': len(excluded),
            'date_range': {
                'min': min(
                    (r.get('kickoff_time') for r in results if r.get('kickoff_time')),
                    default=None,
                ),
                'max': max(
                    (r.get('kickoff_time') for r in results if r.get('kickoff_time')),
                    default=None,
                ),
            },
            'metrics': {
                'classification': {
                    'accuracy': accuracy,
                    'brier_score': mean_brier,
                    'log_loss': mean_logloss,
                },
                'regression_margin': {
                    'mae': margin_mae,
                    'n': len(margin_results),
                } if margin_mae is not None else None,
                'regression_total': {
                    'mae': total_mae,
                    'n': len(total_results),
                } if total_mae is not None else None,
            }
        },
        'per_game_results': results,
        'exclusions': excluded,
    }, f, indent=2)

print("Results written to: pregame_validation_results.json")
print("=" * 60)

#!/usr/bin/env python3
"""
Recompute pregame validation metrics with Nov 8 nflverse final outcomes.

Join on season/week/home_team/away_team, verify timestamp < kickoff each row.
Report 43 vs evaluated count and missing game IDs with reasons.
"""
import csv
import gzip
import json
from datetime import datetime
from math import log

# Load pregame predictions (43)
with open('nfl_offline_validation_20261108/tracking/sa_pregame_predictions.json') as f:
    pregame = json.load(f)

print(f"Pregame predictions archived: {len(pregame)}")

# Load nflverse games (through Nov 8+)
with gzip.open('nfl_offline_validation_20261108/results/nflverse_games_6e06ea51.csv.gz', 'rt') as f:
    reader = csv.DictReader(f)
    nflverse_games = list(reader)

print(f"Nflverse games loaded: {len(nflverse_games)}")

# Team abbreviation mapping (features → nflverse)
TEAM_MAPPING = {
    'LAR': 'LA',  # Rams
    # Add more if needed
}

def normalize_team(team_id):
    """Normalize team abbreviation for nflverse join."""
    return TEAM_MAPPING.get(team_id, team_id)

# Build lookup by (season, week, home, away)
nflverse_lookup = {}
for row in nflverse_games:
    if row.get('season') and row.get('week') and row.get('home_team') and row.get('away_team'):
        key = (row['season'], row['week'], row['home_team'], row['away_team'])
        nflverse_lookup[key] = row

print(f"Nflverse lookup keys: {len(nflverse_lookup)}")

# Load features for prediction timestamps and team IDs
features_path = 'nfl_offline_validation_20261108/pipeline/features_game_meta_2026-11-01.csv.gz'
with gzip.open(features_path, 'rt') as f:
    reader = csv.DictReader(f)
    features = {row['game_id']: row for row in reader}

# Evaluate each prediction
results = []
excluded = []

for game_id, pred in pregame.items():
    # Get feature row for metadata
    if game_id not in features:
        excluded.append({
            'game_id': game_id,
            'reason': 'game_id not in features metadata',
        })
        continue
    
    meta = features[game_id]
    season = meta.get('season')
    week = meta.get('week')
    home_team = meta.get('home_team_id')
    away_team = meta.get('away_team_id')
    kickoff_utc = meta.get('kickoff_utc')
    feature_as_of = meta.get('feature_as_of_utc')
    
    # Parse prediction archived_at or use source_run timestamp
    pred_timestamp = None
    if 'archived_at' in pred:
        pred_timestamp = pred['archived_at']
    elif 'source_run' in pred:
        # Extract timestamp from path like "predictions/.../run=20261018T201659Z/..."
        import re
        match = re.search(r'run=(\d{8}T\d{6}Z)', pred['source_run'])
        if match:
            ts_str = match.group(1)
            dt = datetime.strptime(ts_str, '%Y%m%dT%H%M%SZ')
            pred_timestamp = dt.strftime('%Y-%m-%dT%H:%M:%SZ')
    
    # Verify prediction timestamp < kickoff
    if pred_timestamp and kickoff_utc:
        try:
            pred_dt = datetime.fromisoformat(pred_timestamp.replace('Z', '+00:00'))
            kick_dt = datetime.fromisoformat(kickoff_utc)
            if pred_dt >= kick_dt:
                excluded.append({
                    'game_id': game_id,
                    'reason': f'prediction timestamp >= kickoff: {pred_timestamp} >= {kickoff_utc}',
                })
                continue
        except Exception as e:
            excluded.append({
                'game_id': game_id,
                'reason': f'timestamp parse error: {e}',
            })
            continue
    
    # Join with nflverse outcomes
    if not all([season, week, home_team, away_team]):
        excluded.append({
            'game_id': game_id,
            'reason': 'missing season/week/team identifiers',
        })
        continue
    
    # Normalize team abbreviations for nflverse join
    home_team_nfl = normalize_team(home_team)
    away_team_nfl = normalize_team(away_team)
    
    key = (season, week, home_team_nfl, away_team_nfl)
    if key not in nflverse_lookup:
        excluded.append({
            'game_id': game_id,
            'reason': f'no nflverse outcome for {season} W{week} {away_team}@{home_team}',
        })
        continue
    
    outcome = nflverse_lookup[key]
    
    # Verify outcome has scores
    if not outcome.get('home_score') or not outcome.get('away_score'):
        excluded.append({
            'game_id': game_id,
            'reason': f'nflverse outcome missing scores for {season} W{week}',
        })
        continue
    
    try:
        home_score = float(outcome['home_score'])
        away_score = float(outcome['away_score'])
    except (ValueError, TypeError):
        excluded.append({
            'game_id': game_id,
            'reason': 'invalid score values in nflverse outcome',
        })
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
        excluded.append({
            'game_id': game_id,
            'reason': 'missing home_win_prob in prediction',
        })
        continue
    
    # Compute metrics
    result = {
        'game_id': game_id,
        'season': season,
        'week': week,
        'home': home_team,
        'away': away_team,
        'kickoff_utc': kickoff_utc,
        'prediction_timestamp': pred_timestamp,
        'home_score': home_score,
        'away_score': away_score,
        'actual_win': actual_win,
        'actual_margin': actual_margin,
        'actual_total': actual_total,
        'home_win_prob': prob,
        'predicted_margin': pred_margin,
        'predicted_total': pred_total,
        'source_run': pred.get('source_run'),
        'nflverse_gameday': outcome.get('gameday'),
    }
    
    # Brier score
    result['brier'] = (prob - actual_win) ** 2
    
    # Log loss
    eps = 1e-15
    p_clipped = max(eps, min(1 - eps, prob))
    result['logloss'] = -(actual_win * log(p_clipped) + (1 - actual_win) * log(1 - p_clipped))
    
    # Margin/total errors
    if pred_margin is not None:
        result['margin_error'] = abs(pred_margin - actual_margin)
    if pred_total is not None:
        result['total_error'] = abs(pred_total - actual_total)
    
    results.append(result)

print(f"\nValid predictions evaluated: {len(results)}")
print(f"Excluded: {len(excluded)}")

# Check for duplicates
game_ids = [r['game_id'] for r in results]
if len(game_ids) != len(set(game_ids)):
    print("WARNING: Duplicate game_ids")
    from collections import Counter
    dupes = [gid for gid, count in Counter(game_ids).items() if count > 1]
    print(f"Duplicates: {dupes}")
else:
    print("No duplicates ✓")

if len(results) == 0:
    print("\nERROR: No valid predictions")
    exit(1)

# Compute aggregate metrics
n = len(results)
correct = sum(1 for r in results if (r['home_win_prob'] > 0.5) == (r['actual_win'] == 1))
accuracy = correct / n
mean_brier = sum(r['brier'] for r in results) / n
mean_logloss = sum(r['logloss'] for r in results) / n

margin_results = [r for r in results if r.get('margin_error') is not None]
total_results = [r for r in results if r.get('total_error') is not None]

margin_mae = (
    sum(r['margin_error'] for r in margin_results) / len(margin_results)
    if margin_results else None
)
total_mae = (
    sum(r['total_error'] for r in total_results) / len(total_results)
    if total_results else None
)

# Date range
kickoffs = [r['kickoff_utc'] for r in results if r.get('kickoff_utc')]
pred_timestamps = [r['prediction_timestamp'] for r in results if r.get('prediction_timestamp')]

print("\n" + "=" * 70)
print("PREGAME VALIDATION METRICS (Nov 8 Nflverse Outcomes)")
print("=" * 70)
print("Archived predictions: 43")
print(f"Evaluated: {n}")
print(f"Excluded: {len(excluded)}")
print(f"Coverage: {n}/43 archived predictions")
print()
if kickoffs:
    print(f"Kickoff range: {min(kickoffs)} to {max(kickoffs)}")
if pred_timestamps:
    print(f"Prediction timestamp range: {min(pred_timestamps)} to {max(pred_timestamps)}")
print()
print("CLASSIFICATION (home_win_prob):")
print(f"  Accuracy: {accuracy:.4f} ({correct}/{n})")
print(f"  Brier Score: {mean_brier:.4f}")
print(f"  Log Loss: {mean_logloss:.4f}")
print()
if margin_mae is not None:
    print("REGRESSION (predicted_margin):")
    print(f"  MAE: {margin_mae:.2f} ({len(margin_results)} predictions)")
print()
if total_mae is not None:
    print("REGRESSION (predicted_total):")
    print(f"  MAE: {total_mae:.2f} ({len(total_results)} predictions)")
print()

if excluded:
    print(f"EXCLUSIONS ({len(excluded)}):")
    from collections import Counter
    reasons = Counter(e['reason'] for e in excluded)
    for reason, count in reasons.most_common():
        print(f"  {reason}: {count}")
    print()
    print("Excluded game IDs:")
    for exc in excluded[:10]:
        print(f"  {exc['game_id']}: {exc['reason']}")
    if len(excluded) > 10:
        print(f"  ... and {len(excluded) - 10} more")
    print()

# Write results
output = {
    'summary': {
        'archived_predictions': 43,
        'evaluated': n,
        'excluded': len(excluded),
        'coverage': f'{n}/43',
        'kickoff_range': {
            'min': min(kickoffs) if kickoffs else None,
            'max': max(kickoffs) if kickoffs else None,
        },
        'prediction_timestamp_range': {
            'min': min(pred_timestamps) if pred_timestamps else None,
            'max': max(pred_timestamps) if pred_timestamps else None,
        },
        'nflverse_data_source': 'nflverse_games_6e06ea51.csv.gz (1999-2027)',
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
        },
        'limitations': [
            'Small sample: 43 archived predictions (high variance)',
            'Selection bias: archive retention policy may not be random',
            'No claim of profitability or market-beating performance',
            'Timestamp verification: prediction < kickoff checked per row',
        ],
    },
    'per_game_results': results,
    'exclusions': excluded,
}

with open('pregame_validation_nov8.json', 'w') as f:
    json.dump(output, f, indent=2)

print("Results written to: pregame_validation_nov8.json")
print("=" * 70)

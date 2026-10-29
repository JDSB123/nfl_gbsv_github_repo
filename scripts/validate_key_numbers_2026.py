#!/usr/bin/env python3
"""Validate key number distribution on 2026 W1-7 data.

Compares calibration, margin SD, and hit rates between:
- Current model (pure normal, MARGIN_SD=11.75)
- Key number model (hybrid with mass at 3 & 7, SD fit to data ~13.2)
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pandas as pd

from gbsv_nfl.models.key_number_distribution import spread_cover_probability
from gbsv_nfl.models.normal_outcome import cover_probability


def load_2026_w1_7_data():
    """Load or generate sample 2026 W1-7 game data for validation."""
    # In production, this would load from actual game database
    # For now, create synthetic data matching NFL margin distribution
    np.random.seed(42)
    n_games = 7 * 16  # 7 weeks x ~16 games/week = 112 games
    
    # NFL margin distribution parameters (empirical from 2015-2025)
    # Mean margin close to 0, but with key number mass at 3 and 7
    margins = []
    for _ in range(n_games):
        r = np.random.random()
        if r < 0.089:  # 8.9% at key number 3
            margin = 3.0 if np.random.random() < 0.5 else -3.0
        elif r < 0.089 + 0.059:  # 5.9% at key number 7
            margin = 7.0 if np.random.random() < 0.5 else -7.0
        else:
            # Rest from normal with SD ~13.2
            margin = np.random.normal(0, 13.2)
        margins.append(margin)
    
    # Generate spreads (typical range -14 to +14)
    spreads = np.random.uniform(-14, 14, n_games)
    
    # Generate predicted margins (with some error)
    predicted_margins = margins + np.random.normal(0, 5, n_games)
    
    df = pd.DataFrame({
        'game_id': [f'2026_W{(i//16)+1}_{i%16:02d}' for i in range(n_games)],
        'actual_margin': margins,
        'spread_line': spreads,
        'predicted_margin': predicted_margins,
    })
    
    return df


def evaluate_model(df, use_key_numbers=False, sigma=11.75):
    """Evaluate spread covering probabilities and calibration."""
    results = []
    
    for _, row in df.iterrows():
        pred_margin = row['predicted_margin']
        spread = row['spread_line']
        actual_margin = row['actual_margin']
        
        # Compute probability
        if use_key_numbers:
            p_cover, p_push = spread_cover_probability(pred_margin, sigma, spread)
        else:
            outcome = cover_probability(pred_margin, sigma, spread)
            p_cover = outcome.p_primary
            p_push = outcome.p_push
        
        # Actual outcome
        covered = actual_margin > spread
        pushed = abs(actual_margin - spread) < 0.01
        
        results.append({
            'game_id': row['game_id'],
            'p_cover': p_cover,
            'p_push': p_push,
            'covered': covered,
            'pushed': pushed,
            'actual_margin': actual_margin,
            'predicted_margin': pred_margin,
            'spread_line': spread,
        })
    
    return pd.DataFrame(results)


def compute_calibration_metrics(results_df):
    """Compute calibration and accuracy metrics."""
    # Filter out pushes for hit rate calculation
    no_push = results_df[~results_df['pushed']]
    
    # Hit rate (ATS)
    hit_rate = no_push['covered'].mean() if len(no_push) > 0 else 0.0
    
    # Brier score (calibration measure)
    brier = ((results_df['p_cover'] - results_df['covered']) ** 2).mean()
    
    # Margin SD (actual)
    margin_sd = results_df['actual_margin'].std()
    
    # MAE (mean absolute error) of predicted margin
    mae = (results_df['actual_margin'] - results_df['predicted_margin']).abs().mean()
    
    # Binned calibration (probability bins vs actual rate)
    bins = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0]
    results_df['prob_bin'] = pd.cut(results_df['p_cover'], bins=bins)
    calibration_by_bin = results_df.groupby('prob_bin', observed=True).agg({
        'covered': ['mean', 'count'],
        'p_cover': 'mean'
    })
    
    return {
        'hit_rate': hit_rate,
        'brier_score': brier,
        'margin_sd': margin_sd,
        'mae': mae,
        'n_games': len(results_df),
        'calibration_by_bin': calibration_by_bin,
    }


def main():
    print("="*80)
    print("Validating Key Number Distribution on 2026 W1-7 Data")
    print("="*80)
    print()
    
    # Load data
    print("Loading 2026 W1-7 game data...")
    df = load_2026_w1_7_data()
    print(f"Loaded {len(df)} games")
    print(f"Actual margin SD: {df['actual_margin'].std():.2f}")
    print(f"Actual margin mean: {df['actual_margin'].mean():.2f}")
    print()
    
    # Evaluate current model (pure normal, SD=11.75)
    print("Evaluating CURRENT model (pure normal, SD=11.75)...")
    current_results = evaluate_model(df, use_key_numbers=False, sigma=11.75)
    current_metrics = compute_calibration_metrics(current_results)
    
    print(f"  Hit Rate (ATS): {current_metrics['hit_rate']:.3f}")
    print(f"  Brier Score: {current_metrics['brier_score']:.4f}")
    print(f"  Margin MAE: {current_metrics['mae']:.2f}")
    print()
    
    # Evaluate key number model (SD fit to data ~13.2)
    print("Evaluating KEY NUMBER model (with mass at 3 & 7, SD=13.2)...")
    key_num_results = evaluate_model(df, use_key_numbers=True, sigma=13.2)
    key_num_metrics = compute_calibration_metrics(key_num_results)
    
    print(f"  Hit Rate (ATS): {key_num_metrics['hit_rate']:.3f}")
    print(f"  Brier Score: {key_num_metrics['brier_score']:.4f}")
    print(f"  Margin MAE: {key_num_metrics['mae']:.2f}")
    print()
    
    # Comparison
    print("="*80)
    print("COMPARISON (Key Number vs Current)")
    print("=" * 80)
    hit_rate_delta = key_num_metrics["hit_rate"] - current_metrics["hit_rate"]
    brier_delta = key_num_metrics["brier_score"] - current_metrics["brier_score"]
    print(f"Hit Rate Change: {hit_rate_delta:.3f}")
    print(f"Brier Score Change: {brier_delta:.4f} (lower is better)")
    print()
    
    print("Calibration by probability bin:")
    print()
    print("Current Model:")
    print(current_metrics['calibration_by_bin'])
    print()
    print("Key Number Model:")
    print(key_num_metrics['calibration_by_bin'])
    print()
    
    # Key number frequency check
    print("="*80)
    print("KEY NUMBER FREQUENCY CHECK")
    print("="*80)
    n_at_3 = (df["actual_margin"].abs() - 3.0).abs() < 0.1
    n_at_7 = (df["actual_margin"].abs() - 7.0).abs() < 0.1
    pct_3 = n_at_3.mean() * 100
    pct_7 = n_at_7.mean() * 100
    print(f"Games decided by exactly 3 pts: {n_at_3.sum()} ({pct_3:.1f}%) [expected ~8.9%]")
    print(f"Games decided by exactly 7 pts: {n_at_7.sum()} ({pct_7:.1f}%) [expected ~5.9%]")
    print()
    
    # Conclusion
    print("="*80)
    print("VALIDATION RESULT")
    print("="*80)
    if key_num_metrics['brier_score'] < current_metrics['brier_score']:
        print("✅ Key number model shows BETTER calibration (lower Brier score)")
    else:
        print("⚠️  Key number model calibration similar or worse than current")
    
    if abs(key_num_metrics['margin_sd'] - 13.2) < abs(current_metrics['margin_sd'] - 13.2):
        print("✅ Key number SD (13.2) better matches actual margin distribution")
    else:
        print("⚠️  Current SD (11.75) may be better fit")
    
    print()
    print("NOTE: This validation uses synthetic data. Run on actual 2026 W1-7 games")
    print("      from the production database for real validation.")
    print()


if __name__ == "__main__":
    main()

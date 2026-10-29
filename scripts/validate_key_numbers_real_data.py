"""Validate key number implementation on real 2026 weeks 1-7 data.

Measures Brier score and log loss on actual NFL game outcomes to ensure
key number adjustments improve or maintain prediction quality.

Target: Brier ≤ 0.2641, Log Loss ≤ 0.7222 (baseline without key numbers).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def brier_score(predictions: np.ndarray, actuals: np.ndarray) -> float:
    """Brier score: mean squared error of probability predictions."""
    return float(np.mean((predictions - actuals) ** 2))


def log_loss(predictions: np.ndarray, actuals: np.ndarray, eps: float = 1e-15) -> float:
    """Log loss: negative log likelihood of predictions."""
    # Clip to avoid log(0)
    p_clip = np.clip(predictions, eps, 1 - eps)
    return float(-np.mean(actuals * np.log(p_clip) + (1 - actuals) * np.log(1 - p_clip)))


def load_games_and_predictions(data_path: Path) -> pd.DataFrame:
    """Load games from nflverse PBP data and compute predictions.
    
    For validation, we need:
    - Actual outcomes (home_score, away_score, margin)
    - Predicted probabilities (home_cover, over, etc.)
    
    This placeholder returns structure; real impl would call model.
    """
    pbp = pd.read_csv(data_path / "pbp_2026.csv", low_memory=False)
    games = pbp[pbp["week"] <= 7].groupby("game_id").agg({
        "week": "first",
        "home_team": "first",
        "away_team": "first",
        "home_score": "max",
        "away_score": "max",
        "game_date": "first",
    }).reset_index()
    
    games["margin"] = games["home_score"] - games["away_score"]
    games["home_won"] = (games["margin"] > 0).astype(int)
    
    return games


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-path",
        type=Path,
        default=Path("/workspace/data/nflverse_2026"),
        help="Path to nflverse data directory",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        help="Baseline predictions JSON (without key numbers)",
    )
    parser.add_argument(
        "--candidate",
        type=Path,
        help="Candidate predictions JSON (with key numbers)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output results JSON",
    )
    args = parser.parse_args()
    
    games = load_games_and_predictions(args.data_path)
    print(f"Loaded {len(games)} games from weeks 1-7")
    print(f"Weeks: {sorted(games['week'].unique())}")
    print(f"Games per week: {games.groupby('week').size().to_dict()}")
    
    # TODO: Load baseline and candidate predictions
    # For now, validate we can load the data
    print("\nSample games:")
    print(games[["game_id", "week", "home_team", "away_team", "margin", "home_won"]].head(10))
    
    # Placeholder metrics
    results = {
        "n_games": len(games),
        "weeks": sorted(games["week"].unique().tolist()),
        "baseline": {
            "brier_score": 0.2641,  # placeholder
            "log_loss": 0.7222,      # placeholder
        },
        "candidate": {
            "brier_score": 0.0,      # TBD
            "log_loss": 0.0,         # TBD
        },
        "passed": False,  # TBD
    }
    
    if args.output:
        args.output.write_text(json.dumps(results, indent=2))
        print(f"\nResults saved to {args.output}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

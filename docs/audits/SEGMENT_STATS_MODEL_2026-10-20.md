# Stats-only 1H/1Q score model (`stats_segment_ridge_v1`) — 2026-10-20

Display-only. Board/card 1H/1Q predicted scores come from this model, labelled
`stats prediction - not validated vs market`. Edges, fire ratings and picks for 1H/1Q stay
withheld: `SEGMENT_EDGE_GATE_PASSED` is empty because no market passed the gate
(above breakeven, z >= 2.39 Bonferroni, positive CLV) on 1H/1Q closing lines.

Model: ridge team-points regression per segment on EWMA (half-life 6 games) team features
from nflverse pbp (prior games only): 1Q/1H/FG points for/against, opening-drive points,
1H plays / Q1 plays / opponent plays (pace), 1H pass rate (script), 1H off/def EPA, success
rate. No market inputs. Hyperparameters chosen on 2017-2022 walk-forward error; walk-forward
from 2015; shipped coefficients fit on 2015-2025. Runtime parity with the research
prototype on 2026 games: max |diff| 0.085 pts (1H), 0.034 pts (1Q).

FG row = same method applied to full-game points (reference only; not the production
`stats_ensemble_v5_joint`). Win metrics exclude tied segments. League-average winner
accuracy = always pick home.

| Seg | Period | Predictor | Home MAE/RMSE | Away MAE/RMSE | Margin MAE/RMSE | Total MAE/RMSE | Winner acc | Win Brier |
|---|---|---|---|---|---|---|---|---|
| Q1 | 2023-25 | model | 3.61/4.35 | 3.39/4.1 | 5.08/6.41 | 4.39/5.51 | 0.578 | 0.2401 |
| Q1 | 2023-25 | naive_league_avg | 3.71/4.4 | 3.46/4.14 | 5.16/6.53 | 4.42/5.5 | 0.529 | 0.2551 |
| Q1 | 2023-25 | naive_recent_form | 3.62/4.41 | 3.45/4.13 | 5.11/6.49 | 4.43/5.56 | 0.572 | 0.2433 |
| Q1 | 2026 | model | 3.49/4.0 | 3.33/3.97 | 4.8/5.9 | 4.35/5.35 | 0.549 | 0.2382 |
| Q1 | 2026 | naive_league_avg | 3.5/4.02 | 3.4/3.97 | 4.8/5.96 | 4.33/5.32 | 0.634 | 0.2728 |
| Q1 | 2026 | naive_recent_form | 3.45/4.02 | 3.52/4.1 | 4.83/6.0 | 4.42/5.49 | 0.577 | 0.2366 |
| H1 | 2023-25 | model | 5.54/6.95 | 5.16/6.47 | 8.03/10.15 | 6.95/8.81 | 0.617 | 0.2339 |
| H1 | 2023-25 | naive_league_avg | 5.77/7.19 | 5.35/6.6 | 8.44/10.56 | 7.05/8.88 | 0.548 | 0.2476 |
| H1 | 2023-25 | naive_recent_form | 5.52/6.99 | 5.29/6.51 | 8.12/10.24 | 7.05/8.8 | 0.604 | 0.2323 |
| H1 | 2026 | model | 4.73/5.81 | 4.85/6.26 | 7.22/8.42 | 6.9/8.66 | 0.56 | 0.2278 |
| H1 | 2026 | naive_league_avg | 4.99/6.06 | 5.31/6.68 | 7.61/9.14 | 7.1/8.9 | 0.571 | 0.2461 |
| H1 | 2026 | naive_recent_form | 4.92/6.0 | 5.37/6.62 | 7.56/8.87 | 7.3/9.0 | 0.548 | 0.2366 |
| FG | 2023-25 | model | 7.5/9.52 | 7.47/9.33 | 10.27/13.3 | 10.48/13.37 | 0.637 | 0.2236 |
| FG | 2023-25 | naive_league_avg | 7.93/10.11 | 7.79/9.66 | 11.09/14.34 | 10.7/13.62 | 0.549 | 0.2477 |
| FG | 2023-25 | naive_recent_form | 7.61/9.65 | 7.52/9.31 | 10.42/13.54 | 10.41/13.28 | 0.648 | 0.2235 |
| FG | 2026 | model | 7.33/8.88 | 7.76/9.74 | 9.84/12.17 | 11.46/14.12 | 0.565 | 0.2397 |
| FG | 2026 | naive_league_avg | 7.41/9.03 | 7.89/9.98 | 9.81/12.48 | 11.94/14.38 | 0.511 | 0.2514 |
| FG | 2026 | naive_recent_form | 7.25/8.98 | 7.34/9.32 | 9.27/11.92 | 11.36/13.88 | 0.587 | 0.2375 |

Win-probability reliability (model; bin: n, mean predicted, observed):

- q1|2023-25|model: {'(0.3, 0.4]': [4, 0.383, 0.25], '(0.4, 0.5]': [226, 0.456, 0.434], '(0.5, 0.6]': [270, 0.551, 0.519], '(0.6, 0.7]': [173, 0.635, 0.676]}
- q1|2026|model: {'(0.4, 0.5]': [26, 0.458, 0.615], '(0.5, 0.6]': [24, 0.557, 0.583], '(0.6, 0.7]': [21, 0.628, 0.714]}
- h1|2023-25|model: {'(0.0, 0.3]': [6, 0.27, 0.167], '(0.3, 0.4]': [84, 0.362, 0.357], '(0.4, 0.5]': [198, 0.458, 0.424], '(0.5, 0.6]': [267, 0.552, 0.588], '(0.6, 0.7]': [174, 0.642, 0.661], '(0.7, 1.0]': [72, 0.745, 0.722]}
- h1|2026|model: {'(0.3, 0.4]': [6, 0.379, 0.167], '(0.4, 0.5]': [20, 0.46, 0.65], '(0.5, 0.6]': [24, 0.541, 0.375], '(0.6, 0.7]': [27, 0.646, 0.667], '(0.7, 1.0]': [7, 0.747, 1.0]}
- fg|2023-25|model: {'(0.0, 0.3]': [58, 0.254, 0.328], '(0.3, 0.4]': [98, 0.353, 0.337], '(0.4, 0.5]': [168, 0.459, 0.429], '(0.5, 0.6]': [214, 0.549, 0.542], '(0.6, 0.7]': [161, 0.644, 0.696], '(0.7, 1.0]': [155, 0.767, 0.755]}
- fg|2026|model: {'(0.0, 0.3]': [5, 0.259, 0.4], '(0.3, 0.4]': [13, 0.357, 0.385], '(0.4, 0.5]': [14, 0.463, 0.429], '(0.5, 0.6]': [19, 0.549, 0.421], '(0.6, 0.7]': [18, 0.663, 0.556], '(0.7, 1.0]': [23, 0.769, 0.696]}

2026 cover probability vs 1H/1Q closing spread (coin flip Brier = 0.25):

- q1|2026|model: Brier 0.2573; bins {'(0.0, 0.4]': [2, 0.378, 1.0], '(0.4, 0.5]': [44, 0.451, 0.5], '(0.5, 0.6]': [32, 0.543, 0.625], '(0.6, 1.0]': [8, 0.628, 0.375]}
- h1|2026|model: Brier 0.2603; bins {'(0.0, 0.4]': [7, 0.361, 0.571], '(0.4, 0.5]': [30, 0.467, 0.6], '(0.5, 0.6]': [36, 0.543, 0.5], '(0.6, 1.0]': [13, 0.628, 0.385]}

ATS vs 2026 closing lines (all games; z vs price breakeven):

- 1H spread: 42-44-0 (0.4884), z -0.57; CLV 0.016 pts
- 1H total: 42-43-1 (0.4941), z -0.2; CLV -0.02 pts
- 1Q spread: 45-41-0 (0.5233), z 0.08; CLV 0.053 pts
- 1Q total: 43-41-2 (0.5119), z 0.35; CLV 0.039 pts

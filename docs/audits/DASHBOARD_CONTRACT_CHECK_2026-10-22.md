# NFL output vs front-door dashboard contract (2026-10-22)

Consumer: `Early-Stage-Sport-Ventures-dashboardv2` (owned by Dashboard GBSV), Front Door
`gbsv-frontdoor-prod` -> `www.greenbiersportventures.com/api/trigger/nfl`
(`azure-functions/ModelTrigger/football-fetch.js`). It reads `GET /api/nfl/fetch` (stored
card, never a capture) and the board blob `predictions/latest.json`; per game it uses
`entry.preview` (`boardCellPreview`), falling back to `entry.prediction.ensemble`.

## Fields used by the dashboard vs published (NE @ CHI, board 20261022T201500Z)
| Dashboard reads | Published | NE @ CHI |
|---|---|---|
| predicted_home_score / predicted_away_score | yes (FG, 1H, 1Q) | 23.2 / 24.8 |
| home_cover_prob, home_cover_edge_prob, best_edge_side, fire_rating | yes | 0.3346, -0.1475, away_cover, 5 |
| home_win_prob, home_ml_edge_prob | yes | 0.4427, -0.149 |
| moneyline_best_edge_side, moneyline_fire_rating (FG) | **missing at FG** (present in 1H/1Q) | fixed in this PR: away_ml, 5 |
| over/under_prob, over/under_edge_prob | yes | 0.426/0.574, -0.0934/+0.0934 |
| {away,home}_team_total_{over,under}_{prob,edge_prob}, _fire_rating | yes | NE TT over +0.0211 (2), CHI TT under +0.1774 (5) |

## Dashboard-side gaps (not ours; for Dashboard GBSV)
- Spread and moneyline rows always render the **home** side (`home_cover_*`, `home_win_prob`,
  fire only when the best side is home). NE @ CHI shows "CHI -3, 33.5%, edge -14.8%, fire 0"
  and "CHI ML 44.3%, edge -14.9%, fire 0" although the model's picks are NE +3
  (`away_cover_prob` 0.6339, edge +0.1475, fire 5) and NE ML (`away_ml_edge_prob` +0.149).
  Use `best_edge_side` / `away_cover_*` / `moneyline_best_edge_side` / `away_ml_edge_prob`.
- Contract docs still name `/api/nfl/predictions/latest` (route does not exist) and say
  `GET /fetch/nfl` in places; `/fetch/nfl` is POST-only. The code correctly uses
  `GET /api/nfl/fetch`.

# stats_ensemble_v5_joint (joint stats-only margin + v3 totals)

Market lines are never inputs.

## Model
- Margin = ridge stack (alpha=1, weights fit on walk-forward OOF 2018-22) of
  - elastic net (alpha=1, l1_ratio=0.5) over 86 stats features (27 nonzero) incl. opponent-adjusted,
    recency-weighted (lambda 15, tau 6 weeks, 60-week lookback) unit matchups from nflverse pbp, and
  - v4 linear stack (Elo, Massey, off/def ridge, Poisson GLM, pbp EPA/SR, QB EPA, injuries, snap continuity).
  - Stack: -0.509 + 0.212 * enet + 0.807 * v4. GBM from research is excluded (no sklearn at runtime).
- Total = v3 totals ridge (alpha=100): off/def + Poisson totals, EPA/SR totals, weather, QB change,
  division, QB EPA sum, snap continuity.
- Coefficients serialized in `models/stats_joint_coefs.py`.

## Research (single 2023-25 test vs close)
| | Margin MAE | Total MAE |
|---|---|---|
| close | 9.786 | 10.12 |
| v4 | 10.128 | - |
| joint (this) | 10.105 | 10.309 |
2026 holdout: margin 9.824 (close 9.821), total 11.076 (close 10.564). Betting gate not passed.

## Production parity (84 games: 2023 wk10, 2024 wk14, 2025 wk5/12, 2026 wk5/6)
Production `predict(..., joint=...)` fed from the same nflverse files vs research predictions:
mean |margin diff| 0.06, 82/84 within 0.3 pts; totals mean |diff| 0.04.
The 2 larger diffs (0.67-0.71, ATL with Michael Penix Jr.) come from a research name-key bug that mapped every
"Jr." QB to one key; production strips the suffix (correct). Small known diffs: QBR trailing (~0.4-0.6
QBR pts, negligible weight), depth-chart changes (research had none for 2025+ due to a group filter
bug; production uses the 2026 snapshot offense group), Elo starts 2 seasons back (research: 2015).

## Runtime
Sources: pbp (season-2..season), ESPN QBR, NGS passing, depth charts, snap counts, injuries.
Aggregates are cached in process memory and blob `cache/stats_joint/*.json.gz` (6 h TTL current
season; completed seasons kept). Cold build ~10 s (download + parse); warm ~0 s; predict <0.2 s/week.
Any missing pbp/unit source falls back to v4 -> v3 -> v2; missing QBR/NGS/depth use neutral
values and are listed in `components.joint.missing_sources`.

# PBP Efficiency and Dashboard Score-Projection Audit — 2026-10-05

## Decision

- **PBP efficiency is integrated as a leakage-safe, raw-backed challenger feature family.**
- **It is not promoted to the active model routes.** The immutable replay bake-off retained
  `independent:curated_ridge` for all 15 cells.
- **The dashboard must not display a numeric score forecast from the present independent routes.**
  Diagnostics now emit an explicit unavailable score-projection state instead of reconciling
  unrelated model means.
- Staking remains hard `PASS`.

## Implemented PBP inputs

Source: immutable nflverse PBP payloads normalized by
[src/gbsv_nfl/providers/nflverse_pbp.py](../../src/gbsv_nfl/providers/nflverse_pbp.py).

For each completed game, the normalizer retains these team-side primitives:

1. red-zone opportunities;
2. red-zone touchdowns;
3. third-down attempts and conversions;
4. fourth-down attempts and conversions.

A red-zone opportunity is one unique offensive drive with a scrimmage down from 1 through 4 and
`yardline_100` from 0 through 20, inclusive. A touchdown counts only for that possession team on
an already qualifying red-zone drive. Third- and fourth-down counts use the provider's explicit
converted/failed flags; penalties and administrative plays are not inferred into attempts.

[src/gbsv_nfl/features/schedule_strength.py](../../src/gbsv_nfl/features/schedule_strength.py)
turns those primitives into twelve home/away offensive and defensive-allowed rates. Every value is
pooled across the most recent five same-season completed games strictly before the target week:

$$
\mathrm{rate} = \frac{\sum \mathrm{conversions\ or\ touchdowns}}
{\sum \mathrm{attempts\ or\ red\text{-}zone\ opportunities}}
$$

Missing PBP, insufficient history, and zero denominators remain null. Same-week and target-game
PBP are excluded. This is covered by PBP parsing, schedule-strength, and point-in-time leakage
tests.

## Immutable replay evidence

Replay artifact: `data/replays/2026-10-05-pbp-efficiency-r1/backtest_report.json`

| Property | Result |
| --- | --- |
| Mode | `offline_immutable_raw_walk_forward_backtest` |
| Status | `evaluation_only_not_promoted` |
| As-of timestamp | `2026-10-05T23:59:59+00:00` |
| Seasons | 2022–2026 |
| Feature rows | 1,411 |
| Source gaps | 0 |
| PBP rate columns | 12 |
| Non-null count per PBP rate | 816–821 rows |
| Promotion eligibility | false (offline replay is evaluation-only) |

The replay validates SHA-256 references for schedule, team stats, injury, and PBP raw payloads
before normalization. PBP payloads are stored with the expected outer raw-store compression around
the provider's gzip response; replay handles this through the standard source loader.

## Candidate evaluation

### Full PBP bake-off

Artifact: `data/replays/2026-10-05-pbp-efficiency-r1/pbp_efficiency_bakeoff.json`

- 81 independent/joint work units, current point-in-time policy, identical chronological folds.
- Every verdict was **keep `independent:curated_ridge`**. There were zero route changes.
- The PBP challenger was not forced into production merely because the source values exist.

Selected evidence:

| Target | Curated skill | PBP challenger skill | Outcome |
| --- | ---: | ---: | --- |
| FG moneyline | -0.00416 vs no-vig market | -0.00451 | PBP worse; both stub |
| 1H moneyline | +0.01337 vs no-vig market | +0.01565 | PBP still blocked: negative skill vs constant and only 22 market rows |
| 1Q moneyline | +0.01314 vs no-vig market | +0.01824 | PBP still blocked: negative skill vs constant and only 20 market rows |
| FG spread | +0.07064 vs training mean | +0.05943 | Curated retained |
| FG total | +0.01347 vs training mean | +0.00889 | Curated retained |
| FG away team total | +0.02718 vs training mean | +0.01780 | Curated retained |
| FG home team total | +0.04441 vs training mean | +0.03737 | Curated retained |

### Core-context classifier check

During evaluation, the moneyline curated allow-list was found to omit the already-approved core
schedule fields `rest_diff`, `div_game`, and `short_week`. A separately named
`core_context_ridge` challenger now tests those fields; this is **not** a silent production change.

Artifact: `data/replays/2026-10-05-pbp-efficiency-r1/core_context_pbp_moneyline_bakeoff.json`

| Target | Curated skill | Core-context skill | PBP plus core skill | Decision |
| --- | ---: | ---: | ---: | --- |
| FG moneyline | -0.00416 | -0.00567 | -0.00621 | retain curated |
| 1H moneyline | +0.01337 | +0.01852 | +0.02154 | retain curated; quality gates still fail |
| 1Q moneyline | +0.01314 | +0.01199 | +0.01718 | retain curated; quality gates still fail |

The classifier now records an explicit fold skip when no eligible point-in-time inputs remain,
rather than surfacing the estimator's opaque “at least one array or dtype is required” failure.

## Named-signal consumption matrix

| Signal | Raw-backed / feature-built | Current curated production input | Challenger-only / deferred status |
| --- | --- | --- | --- |
| Prior-week QB and skill injuries | Yes | Yes, both classification and regression routes | Same-week injuries deferred: no verified row publication time |
| EPA, CPOE, prior margins | Yes | Selected curated EPA inputs; regression also uses core schedule inputs | Richer rolling/split-EPA variants remain research candidates |
| Market anchors | Yes | Yes | Missing direct segment anchors remain null; no FG substitution |
| Weather and travel | Yes | Yes | Missing forecasts remain null |
| Venue/roof/surface | Yes | Not in current curated lists | Artifact-visible / research only |
| H2H | Yes | Not in the current curated allow-lists | Artifact-visible / research only |
| Red-zone TD rate | Yes | No | `pbp_augmented_ridge` candidate only |
| Third-/fourth-down conversion rate | Yes | No | `pbp_augmented_ridge` candidate only |
| Turnovers, explosive / pace / success rate | Partially available / not fully built | No | Not promoted; require separate PIT-safe experiment |

This table distinguishes source availability, feature construction, and actual active-model
consumption. A feature present in `features.json` is not represented as production use unless the
active learner's explicit input list includes it.

## Dashboard score-projection safety

[src/gbsv_nfl/evaluation/picks.py](../../src/gbsv_nfl/evaluation/picks.py) now adds
`model_diagnostics.games[].score_projection`.

A segment is numeric only if all five active cells originate from the same current
`joint:<learner>` route, share valid equal `joint_score` metadata, pass current input-policy and
variant checks, and have candidate quality without blockers. Otherwise it returns:

- `available: false` and `coherent: false`;
- `source_status` explaining the block;
- the fixed user-facing unavailable reason;
- null home, away, total, and margin expectations.

The active current-policy map has all 15 cells on independent curated routes. Therefore, it
correctly produces **no score forecast** until a compatible whole-segment joint model has been
selected through a future bake-off and emitted in a fresh artifact. Independent spread, total,
team-total, and moneyline means are never rounded into a fake final score.

The safe public diagnostic also exposes the PBP family as
`pbp_efficiency_prior_five_completed_games`, making its historical window explicit without
publishing raw PBP player identifiers or target-game play data.

## Reproducibility

```text
gbsv-nfl models offline-backtest \
  --manifest data/replays/2026-10-05-offline-raw-replay.manifest.json \
  --output-dir data/replays/2026-10-05-pbp-efficiency-r1 \
  --min-season 2022 --max-season 2026 \
  --as-of-utc 2026-10-05T23:59:59+00:00

gbsv-nfl models bakeoff \
  --pipeline-dir data/replays/2026-10-05-pbp-efficiency-r1 \
  --learners curated_ridge,pbp_augmented_ridge,lasso_select_ridge,full_ridge,gbm_full \
  --max-workers 8 \
  --out data/replays/2026-10-05-pbp-efficiency-r1/pbp_efficiency_bakeoff.json

gbsv-nfl models bakeoff \
  --pipeline-dir data/replays/2026-10-05-pbp-efficiency-r1 \
  --learners curated_ridge,core_context_ridge,pbp_augmented_ridge \
  --no-joint --max-workers 3 \
  --out data/replays/2026-10-05-pbp-efficiency-r1/core_context_pbp_moneyline_bakeoff.json
```

The companion machine-readable audit is
[pbp_efficiency_and_score_projection_2026-10-05.json](pbp_efficiency_and_score_projection_2026-10-05.json).

## Validation state

Focused tests, Ruff, and strict mypy passed after the implementation. Full local gates and secret
scan must remain green before this patch is committed or published. No deployment or route
promotion is justified by this audit alone.

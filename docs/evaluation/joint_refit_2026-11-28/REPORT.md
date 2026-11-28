# Joint model refit, now in the repo (2026-11-28)

**What this is.** The live board model (`stats_ensemble_v5_joint`, "Stack A") serves
coefficients whose fitter, `/workspace/prediction_board/prod_joint_fit.py`, was never in this
repo. Those coefficients are v4, elastic net, stack, v3 total and the Platt slopes. This change
adds a fitter you can run from the repo, shows that it reproduces the original protocol, and
records the evidence.

**Production is unchanged.** `stats_joint_coefs.py` and `STACK_MARGIN_AVAIL` keep their values.
On the 2023-25 holdout the refit is no better than the committed coefficients (see the decision
below).

## Reproduce

```bash
bash scripts/fit/run_joint_refit.sh                 # fetch (~256 MB) + replay (~3 min on 4 CPUs) + fit
# or, with the replay tables already built:
uv run python scripts/fit/fit_joint.py --bt .cache/bt --games .cache/nflverse/games.csv \
    --out docs/evaluation/joint_refit_2026-11-28
```

| Step | Code | Output |
| --- | --- | --- |
| nflverse inputs (games, pbp 2014-25, snaps, injuries, QBR, NGS) | `scripts/fit/fetch_nflverse_cache.py` | `nflverse_manifest.json` (URL, bytes, sha256) |
| Week-by-week replay of production `predict`, data strictly before each week | `scripts/research/score_gap/backtest_joint.py SEASON --mode sched` | `bt_sched_<season>.csv` (sha256 in `results.json`) |
| Refit and one-time test | `src/gbsv_nfl/models/joint_refit.py`, `scripts/fit/fit_joint.py` | `coefficients.json`, `results.json` |

The upstream nflverse files are mutable (`master` and release assets). The sha256 values in the
manifest make any drift detectable, but they do not pin the files. The replay is deterministic:
a second run of 2023 gave a byte-identical table.

## Protocol (as documented in `stats_joint_coefs`)

| Step | Setting |
| --- | --- |
| Train / test seasons | 2016-2022 train; 2023-2025 test, scored once |
| Walk-forward folds | 2018-22, expanding: the fold for season Y is fit on train seasons < Y |
| v4 | ridge alpha=100, 9 inputs |
| Elastic net | alpha=1, l1_ratio=0.5, over all 52 joint features the production path emits |
| Stack | ridge alpha=1 on out-of-fold [elastic net, v4] |
| v3 total | ridge alpha=100, 12 inputs |
| Calibration | slope-only Platt `sigmoid(a * edge / sd)`, sd 11.75 / 13.5, on out-of-fold edges of the served projection (stack + the production QB-value adjustment) vs the close, pushes excluded |

**Standardization.** The penalties apply to z-scored inputs, and the coefficients are then
expressed on the raw scale.
- A raw-scale penalty does not reproduce production. It shrinks the small-variance success-rate
  and EPA inputs to almost nothing: v4 `sr` comes out at 0.30 against 39.6 committed.
- The standardized fit lands close to production on every block (next section).

**Closing lines are not model inputs.** `spread_line` and `total_line` come from nflverse
`games.csv` and are joined only for calibration and evaluation. The hyperparameters are the
ones documented for the original fit; the pre-registered grid (`joint_space.json`) was not
re-searched.

## Results (2023-25, 855 games)

### Replaying the committed coefficients matches the documented numbers

| MAE, points | Documented (stats_joint_coefs) | Replayed here |
| --- | --- | --- |
| Margin, stacked | 10.105 | 10.103 |
| Margin, v4 | 10.128 | 10.124 |
| Margin, closing line | 9.786 | 9.786 |
| Total, v3 | 10.309 | 10.310 |
| Total, closing line | 10.12 | 10.120 |

So the test set and features are the same as in the original evaluation, give or take
rounding. That holds even though QB identities now join on GSIS ids (`gsis_or_unique_name_v2`).

### Refit vs committed

| MAE, points | Refit | Committed | Close |
| --- | --- | --- | --- |
| Margin, served (stack + QB adjust) | **10.076** | 10.092 | **9.786** |
| Margin, stacked | 10.091 | 10.103 | |
| Margin, v4 | 10.105 | 10.124 | |
| Total, served | 10.349 | **10.318** | **10.120** |
| Total, v3 | 10.339 | 10.310 | |

By season (served margin; refit / committed / close):
- 2023: 10.258 / 10.278 / 9.984
- 2024: 9.847 / 9.874 / 9.704
- 2025: 10.124 / 10.123 / 9.670

The closing line beats both fits in every season. The two fits differ by 0.02-0.03 points,
which is well inside season-to-season noise.

### Coefficients (full diff in `results.json` → `coefficient_diff`)

| Block | Refit vs committed |
| --- | --- |
| Stack | enet 0.216 / 0.212; v4 0.784 / 0.807; intercept -0.557 / -0.509 |
| v4 | Same signs and similar sizes for all 9 inputs, e.g. sr 36.1 / 39.6, qb_epa 12.2 / 10.6, continuity 5.85 / 5.73, injury -1.14 / -1.18 |
| Elastic net | 25 nonzero, all among the committed 27. Dropped: `depth_chg_s` (no 2016-25 depth data in the replay) and `qb_a` (committed 0.001). Same signs throughout. |
| v3 total | Most terms are close. The intercept (18.5 / 25.8) and `sr_t` (-5.2 / +3.4) moved because `cold` is now gated to 0 in production (train/serve skew) and is collinear with the `epa_t`/`sr_t` pair. |
| Cover slope a | 0.191 / 0.314 |
| Over slope a | 0.177 / 0.033 |

The remaining differences have four likely sources:
- GSIS-based QB identity joins.
- 52 emitted candidate features against 86 in the research grid.
- `cold` gated off.
- nflverse data revisions since the original fit.

### Calibration: no information beyond the close

| | n | Base rate | Log loss, refit cal | Log loss, committed cal | Coin | Edge-sign hit rate |
| --- | --- | --- | --- | --- | --- | --- |
| Cover, 2018-22 out-of-fold | 1339 | | 0.6929 | | 0.6931 | 50.6% |
| Cover, 2023-25, committed projection | 836 | 50.8% | 0.6935 | 0.6940 | 0.6931 | 49.0% |
| Cover, 2023-25, refit projection | 836 | 50.8% | 0.6935 | 0.6940 | 0.6931 | 49.9% |
| Over, 2018-22 out-of-fold | 1357 | | 0.6929 | | 0.6931 | 50.6% |
| Over, 2023-25, committed projection | 848 | 50.7% | 0.6931 | 0.6931 | 0.6931 | 50.0% |

Out of sample, neither the refit slope nor the committed slope beats a coin flip on log loss.
The side the model favours against the close wins 49-50% of the time. That does not cover
-110 juice (52.4% to break even).

## Decision

1. **Keep the committed production coefficients.** Neither the margin gain (-0.016) nor the
   totals loss (+0.031) is material, and switching would change live numbers without evidence.
   The refit coefficients are kept in `coefficients.json` as a candidate.
2. **The fitter is now the source of truth for any future refit.** A future coefficient change
   must come from `scripts/fit/run_joint_refit.sh`, with its `results.json` committed next to it.
3. **The calibration result backs the market-anchored board probabilities** (PR #4). The stats
   projection moves a price only slightly away from the no-vig market. A follow-up should
   consider shrinking both Platt slopes toward 0. Edges against the close should not be
   presented as betting value.

## Caveats

- **`sched` mode uses the actual starting QB** from nflverse schedules. Live, the projected
  starter is used, so these results are mildly optimistic around surprise QB changes. `blind` and
  `pregame` modes are available in the replay script.
- **Stack layer is in-sample.** The stack is fit on the pooled 2018-22 out-of-fold predictions,
  so the out-of-fold calibration edges are in-sample for that one layer. This matches the
  original protocol.
- **QB-adjust delta is fixed.** The production QB-value adjustment (`stats_qb_adjust`) is applied
  as the delta recorded in the replay. Its own coefficients are not refit here.
- **Other fitters are still missing.** The segment models (`segment_score_coefs`,
  `SEGMENT_PARAMS`/`SEGMENT_CALIBRATION`) and `stats_qb_adjust` still have no in-repo fitter.

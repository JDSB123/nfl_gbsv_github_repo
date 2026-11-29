# Joint model refit, now in the repo (2026-11-28)

**What this is.** The live board model (`stats_ensemble_v5_joint`, "Stack A") serves
coefficients whose fitter, `/workspace/prediction_board/prod_joint_fit.py`, was never in this
repo. Those coefficients are v4, elastic net, stack, v3 total and the Platt slopes. This change
adds a fitter you can run from the repo, shows that it reproduces the original protocol, and
evaluates it on point-in-time inputs.

**Production is unchanged.** `stats_joint_coefs.py` and `STACK_MARGIN_AVAIL` keep their values.
On the 2023-25 holdout the refit is no better than the committed coefficients (see the decision
below).

## Reproduce

```bash
bash scripts/fit/run_joint_refit.sh   # fetch (~256 MB) + replay both modes (~3 min each on 4 CPUs) + fit
# or, with the replay tables already built:
uv run python scripts/fit/fit_joint.py --mode pregame --bt .cache/bt_pregame \
    --games .cache/nflverse/games.csv --manifest .cache/nflverse/manifest.json \
    --out docs/evaluation/joint_refit_2026-11-28/pregame
```

| Step | Code | Output |
| --- | --- | --- |
| nflverse inputs (games, pbp 2014-25, snaps, injuries, QBR, NGS) | `scripts/fit/fetch_nflverse_cache.py` | `<mode>/nflverse_manifest.json` (URL, bytes, sha256) |
| Week-by-week replay of production `predict`, data strictly before each week | `scripts/research/score_gap/backtest_joint.py SEASON --mode MODE` | `bt_<mode>_<season>.csv` (sha256 in `results.json`) |
| Refit and one-time test | `src/gbsv_nfl/models/joint_refit.py`, `scripts/fit/fit_joint.py` | `<mode>/coefficients.json`, `<mode>/results.json` |

**The input data can change upstream.** The nflverse files are mutable (`master` and release
assets). The manifest's sha256 values make drift detectable, but they do not pin the files.

**The pipeline refuses to fit bad inputs.**
- **Coverage.** Each season's replay must cover exactly that season's completed games in
  `games.csv` (2016-25: 267-285 per season, 2,761 games in total).
- **Outcomes.** Every replay game must match exactly one outcome row.
- **Atomic writes.** Downloads, replay tables and the published artifact directory are written
  to unique temp names and renamed into place, so an interrupted run leaves nothing partial.
- **Deterministic replay.** A second run of 2023 gave a byte-identical table.

### Replay modes

| Mode | Target-week QB | Game-day weather | Used for |
| --- | --- | --- | --- |
| **`pregame`** (primary) | Last starter, replaced only if listed Out/Doubtful on that week's nflverse injury report | none (no archived forecasts) | Point-in-time evaluation |
| `sched` | Actual starter (nflverse schedule) | Observed temperature and wind | Reproducing the original research protocol only; it uses hindsight inputs |

**Injury reports.** In both modes the injury rows come from the target week's final nflverse
report, the same source the live board uses for the current week. Those statuses are published
before kickoff, usually on Friday (Saturday for Monday games). The files carry no publication
timestamp, though, so a status changed after the final report would not be caught.

## Protocol (as documented in `stats_joint_coefs`)

| Step | Setting |
| --- | --- |
| Train / test seasons | 2016-2022 train; 2023-2025 test, scored once |
| Walk-forward folds | 2018-22, expanding: the fold for season Y is fit on train seasons < Y |
| v4 | ridge alpha=100, 9 inputs |
| Elastic net | alpha=1, l1_ratio=0.5, over all 52 joint features the production path emits |
| Stack | ridge alpha=1 on out-of-fold [elastic net, v4] |
| v3 total | ridge alpha=100, 12 inputs |
| Served projection | the production QB-value adjustment (`stats_qb_adjust`, affine: margin × 0.954 + 6.23 × QB-value diff; total × 0.407 + QB sum and backup terms) applied to each refit base |
| Cover calibration | slope-only Platt `sigmoid(a * edge / sd)`, sd 11.75, on the served margin vs the close, pushes excluded. The stack is **nested walk-forward**: the stack for fold Y is fit on the out-of-fold rows of folds < Y, so no calibration edge is in-sample. That uses 2019-22, 1,105 games before pushes. |
| Over calibration | the same form, sd 13.5, on 2018-22 out-of-fold served totals (no stack layer involved) |

**Standardization.** Every penalty applies to z-scored inputs (population sd), and the
coefficients are then expressed on the raw scale.
- A raw-scale penalty does not reproduce production. It shrinks the small-variance success-rate
  and EPA inputs to almost nothing: v4 `sr` comes out at 0.30 against 39.6 committed.

**Closing lines are not model inputs.** `spread_line` and `total_line` come from nflverse
`games.csv` and are joined only for calibration and evaluation. The hyperparameters are the
ones documented for the original fit; the pre-registered grid (`joint_space.json`) was not
re-searched.

## Results (2023-25, 855 games)

### 1. Reproduction (`sched`): the committed coefficients match the documented numbers

| MAE, points | Documented (stats_joint_coefs) | Replayed here |
| --- | --- | --- |
| Margin, stacked | 10.105 | 10.103 |
| Margin, v4 | 10.128 | 10.124 |
| Margin, closing line | 9.786 | 9.786 |
| Total, v3 | 10.309 | 10.310 |
| Total, closing line | 10.12 | 10.120 |

So the test set and features are the same as in the original evaluation, give or take
rounding. That holds even though QB identities now join on GSIS ids (`gsis_or_unique_name_v2`).
The `sched` refit also lands close to the committed coefficients:
- **Stack:** enet 0.216 / 0.212 committed, v4 0.784 / 0.807.
- **v4:** all 9 terms with the same sign (e.g. sr 36.1 / 39.6).
- **Elastic net:** 25 nonzero terms, all among the committed 27, with the same signs.

### 2. Point-in-time (`pregame`): refit vs committed

| MAE, points | Refit | Committed | Close |
| --- | --- | --- | --- |
| Margin, served | 10.171 | 10.187 | **9.786** |
| Margin, stacked | 10.150 | 10.152 | |
| Margin, v4 | 10.171 | 10.176 | |
| Total, served | 10.326 | 10.342 | **10.120** |
| Total, v3 | 10.331 | 10.364 | |

- **Hindsight inputs flattered the old evaluation.** With point-in-time inputs the served
  margin error of the committed coefficients rises from 10.092 (`sched`) to 10.187. Only the
  hindsight `sched` replay reproduces the documented 10.105.
- **Refit vs committed is within noise.** The refit is 0.016 points better on both margin and
  total.
- **The close wins everywhere.** The closing line beats both fits on both markets in every mode.

Coefficients from the `pregame` refit against the committed values (full diff in
`pregame/results.json` → `coefficient_diff`):

| Block | Refit / committed |
| --- | --- |
| Stack | enet 0.246 / 0.212; v4 0.769 / 0.807 |
| v4 | sr 37.4 / 39.6; qb_epa 7.53 / 10.56; continuity 6.25 / 5.73 |
| Elastic net | 25 nonzero terms. Dropped: `depth_chg_s` (no 2016-25 depth charts in the replay, so it is constant 0) and `qb_a` (committed 0.001). |
| v3 total | The intercept (21.7 / 25.8) and the `epa_t`/`sr_t` split moved because `cold` is now gated to 0 in production (train/serve skew). |

The remaining differences have four likely sources:
- GSIS-based QB identity joins.
- 52 emitted candidate features against 86 in the research grid.
- `cold` gated off.
- nflverse data revisions since the original fit.

### 3. Calibration: no information beyond the close

| 2023-25, point-in-time | n | Log loss, refit slope | Log loss, committed slope | Coin | Edge-sign hit rate |
| --- | --- | --- | --- | --- | --- |
| Cover, refit projection | 836 | 0.6936 | 0.6942 | 0.6931 | 49.6% |
| Cover, committed projection | 836 | 0.6936 | 0.6942 | 0.6931 | 49.4% |
| Over, refit projection | 848 | 0.6929 | 0.6931 | 0.6931 | 49.8% |
| Over, committed projection | 848 | 0.6929 | 0.6931 | 0.6931 | 50.4% |

**The fitted slopes are unstable:**

| Slope | Committed | Refit, `pregame` | Refit, `sched` |
| --- | --- | --- | --- |
| Cover a | 0.314 | 0.198 | 0.136 |
| Over a | 0.033 | 0.188 | 0.409 |

That instability is itself a sign there is no stable signal. Out of sample, the side the model
favours against the close wins 49-50% of the time, which does not cover -110 juice (52.4% to
break even). The over log loss of 0.6929 is a gain of 0.0002 over a coin flip.

## Decision

1. **Keep the committed production coefficients.** A 0.016-point gain on point-in-time inputs
   is not material, and switching would change live numbers without evidence. The refit sets are
   kept in `pregame/coefficients.json` and `sched/coefficients.json` as candidates only.
2. **The fitter is now the source of truth for any future refit.** Any change must come from
   `scripts/fit/run_joint_refit.sh` on `pregame` inputs, with its `results.json` committed.
3. **The calibration result backs the market-anchored board probabilities** (PR #4). The stats
   projection moves a price only slightly away from the no-vig market. A follow-up should
   consider shrinking both Platt slopes toward 0. Edges against the close must not be presented
   as betting value.

## Caveats

- **Point-in-time starters are approximated.** `pregame` approximates the projected starter
  (last starter, depth proxied by dropbacks over the previous ~26 schedule weeks) instead of
  replaying archived projections. Live, the board uses nflverse's projected starter, so its
  inputs sit between `pregame` and `sched`.
- **No archived forecasts.** `pregame` drops weather entirely. Live, the board uses forecasts,
  so the wind term is under-exercised here.
- **QB-adjust coefficients are fixed here.** The QB-value adjustment is applied with the
  production coefficients. Its stacks are refit separately, see below.
- **The other fitters now live in a sibling pipeline.** `segment_score_coefs`, `SEGMENT_PARAMS`,
  the fittable part of `SEGMENT_CALIBRATION` and the `stats_qb_adjust` stacks are refit by
  `scripts/fit/run_segment_qb_refit.sh`, which reads this pipeline's replay tables. Results are
  in `docs/evaluation/segment_qb_refit_2026-11-29/`. 1H/1Q spread and total calibration (and the
  1H/1Q moneyline calibration that reuses them) still cannot be refit: no archived 1H/1Q
  closing lines exist in the repo or in nflverse.

# Model identity correction and architecture confirmation

Review base: `37ec66b30f41466c429b65a74c95a136396c6e73`.

## Corrected behavior

- PBP aggregates preserve the provider's GSIS passer ID and combine aliases of the
  same ID within a team/week. Distinct IDs remain distinct even when names match.
- Schedule GSIS IDs reach `GameRow` and the live joint model. An injury override
  clears the replaced starter's ID before resolving the replacement.
- `QbIdentityIndex` prioritizes GSIS IDs, then exact full names or unique initial
  aliases. A shared surname is never a join key. Ambiguous names remain unresolved.
- QB EPA, recency weighting, backup counts, starter-change flags, and the fallback
  team QB feature use the same identity rules. Feature construction excludes future
  QB observations. Serving metadata reports how identity resolved and whether prior
  trailing EPA observations were available.
- QBR uses full-name keys; cross-team lookup cannot combine unrelated quarterbacks
  by surname. PBP and QBR aggregate cache namespaces were incremented so old
  identity-stripped aggregates are rebuilt.
- QBR chooses a team/name history only from rows eligible at the prediction's
  as-of week. A future row at a new team cannot suppress the player's eligible
  cross-team history. Historical starter-change flags use a chronological identity
  prefix; later names, IDs, or targets cannot rewrite earlier Elo input flags.
  When several target weeks are supplied, later target identities cannot alter an
  earlier target's flag. The live joint model retains its current-week identity
  context for current target features.
- An ID-only target can recover its uniquely documented full name from the same
  identity index before consulting supplied injury records. A matching injury
  replacement clears the original ID. Unknown IDs, initial-only names, and IDs
  with conflicting full names do not borrow a previous starter's name or injury.
- Requesting `elastic_net` now constructs `ElasticNetCV`; `gbm_full` is an explicit
  separate dispatch branch. No production learner selection or fitted weight was
  changed.

## What drives the displayed predictions

The board and current pick card use the same stats-derived score projection.
`evaluation/stats_card_source.py` overlays all card targets with the board projection
and does not fall back to the market-input candidate model if that projection is
missing.

| Component | Model/input role |
| --- | --- |
| Elo v2 | Team-strength rating using completed results and schedule/QB context |
| Massey | Recency-weighted ridge fit of team strength to completed margins |
| Offense/defense ridge | Separate team scoring and opponent allowance effects |
| Poisson GLM | Regularized attack/defense scoring component |
| PBP and availability | Opponent-adjusted EPA, success rates, unit rates, QB value, injuries and continuity |
| Joint margin | Serialized ElasticNet over stats features, stacked with the v4 stats margin |
| Joint total | Serialized totals ridge followed by the QB-value adjustment |
| 1H and 1Q | Historical shares of the FG home/away score, with segment residual dispersion |
| Price comparison | Normal score probabilities at the actual quoted line, compared with sportsbook prices |

The current display's segment scores are not 15 independently fitted score models.
The 1H home/away shares are `0.5244 / 0.4866`; 1Q shares are `0.2052 / 0.1861`.
The model's means do not change when market lines or prices change; its priced
probabilities and edges can change.

After reconciling the incoming market-leakage changes, the card derives moneyline
probability directly from the displayed score margin and residual dispersion. It
does not copy a stored or market-blended `home_win_prob`. The board's full-game
preview still exposes the ensemble's seeded Monte Carlo win probability. Segment
pricing uses the analytic normal calculation; the retained segment Monte Carlo
and Platt helpers are not the current display path.

The retained training/candidate path is different: all 15 configured variants are
`independent:curated_ridge`: 12 continuous RidgeCV targets and three moneyline
logistic classifiers. Continuous targets use market/context RidgeCV;
moneylines use logistic regression with a direct market anchor and a subsequent
20% model / 80% no-vig-market blend. That path's projection is not the current
board/card score source. Its quality and feature metadata remain explicitly labelled
as artifact provenance. They do not validate the statistics projection. The overlay
now reports `stats_identity_revalidation_stub` and `REQUIRES_REVALIDATION`; it cannot
inherit an actionable label or a forward-CLV promotion from a different model.
Statistics forecasts remain visible as research projections, with their calculated
prices and edges, while recommendations are blocked until matching validation exists.

The statistics-source check also refuses finite score values from a non-statistics
model. Pricing retains the exact board line, bookmaker, prices and timestamp, and
requires that offer to match the current complete bookmaker snapshot. Incoming
changes that only matched the displayed line do not replace those stricter checks.

## Model-artifact compatibility and remaining validation

The original static joint and QB coefficients remain unchanged. Their historical
reported MAE/ATS results predate this identity fix and must not be presented as a
validation of the corrected feature pipeline. The joint output now says
`coefficient_validation=requires_revalidation_after_identity_fix` and records
`qb_identity_version=gsis_or_unique_name_v2`.

The committed EW total-recalibration residual seed was generated under
`surname_v1`. It is incompatible with the corrected inputs and is not applied to
new predictions. The output reports `UNAVAILABLE_INCOMPATIBLE_QB_IDENTITY` and a
zero offset. The residuals remain available for provenance; they are not silently
relabelled. Applying a replacement requires matching identity-version metadata.

Model/feature source changes alter `model_code_fingerprint()`, invalidating cached
candidate artifacts. Provider aggregate version changes separately invalidate the
PBP and QBR source caches.

### Executed checks

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/pytest \
  tests/unit/test_review_model_identity.py tests/unit/test_learners_bakeoff.py \
  tests/unit/test_stats_joint.py tests/unit/test_stats_qb_adjust.py \
  tests/unit/test_total_recal.py tests/unit/test_elo_v2.py -q
```

Result: **63 passed**. Regression cases include Josh/Kyle Allen, Daniel/Mac Jones,
identical names with different IDs, ambiguous initials, aliases, missing identity,
future-row exclusion, backup counts, an injury replacement's ID, aggregate cache
versions, estimator identity, residual-seed compatibility, market perturbation,
and absence of a card fallback to the market-input model.

The independent follow-up review reproduced and corrected the QBR temporal lookup,
historical starter-flag instability, and ID-only injury-override cases above.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/pytest \
  tests/unit/test_review_identity_temporal.py \
  tests/unit/test_review_model_identity.py tests/unit/test_stats_joint.py \
  tests/unit/test_stats_qb_adjust.py tests/unit/test_stats_ensemble.py \
  tests/unit/test_elo_v2.py -q --disable-warnings
```

Result: **42 passed**, including seven new regression cases. Strict mypy passed
for the three modified model source files and the new regression file; Ruff
formatting and lint checks also passed. These checks validate the corrected
identity behavior, not the predictive performance of the unchanged coefficients.

### Historical replay prerequisites

```bash
.venv/bin/python scripts/research/score_gap/backtest_joint.py 2025 \
  --mode pregame --check-inputs
```

The executed preflight returned `UNAVAILABLE` with nine missing required local
inputs: schedules, three seasons of PBP, two seasons of snap counts, injuries,
weekly QBR, and NGS passing. No historical performance rerun is claimed.

Set `NFLVERSE_CACHE` to the directory containing `games.csv`,
`pbp_{season}.csv.gz`, `snap_counts_{season}.csv`, `injuries_{season}.csv`, and
`ngs_passing.csv.gz`; set `NFLVERSE_EXTRA` to the directory containing
`qbr_week_level.csv.gz`. Then run, for example:

```bash
.venv/bin/python scripts/research/score_gap/backtest_joint.py 2025 \
  --mode pregame --max-week 2 --out /tmp/nfl_identity_replay
```

Omit `--max-week` for a full-season replay. The script now propagates schedule IDs
for completed history, clears target IDs in blind/pregame mode, and records the
identity and recalibration status alongside predictions. Historical `pregame`
mode omits target-game observed weather; it does not replay the live forecast
adapter without archived forecasts issued before each kickoff.

The original static fitting programs referenced by the coefficient modules
(`prod_joint_fit.py` and `qbinj/fitprod.py`) are not tracked in this repository and
were not available locally. A weight refit must reproduce their training-only
selection and feature standardization, regenerate walk-forward predictions under
the corrected identities, and evaluate on a separately fixed forward period.
Reusing old reported performance or fitting new coefficients to the evaluation
period would not complete that validation.

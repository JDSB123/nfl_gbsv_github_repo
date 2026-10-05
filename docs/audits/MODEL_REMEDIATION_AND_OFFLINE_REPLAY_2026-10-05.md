# NFL model remediation and offline replay — 2026-10-05

## Verdict

The model code now prevents full-game moneyline prices from acting as 1H/1Q market
baselines, preserves direct segment-line provenance, and has a reproducible,
network-free walk-forward replay path. A fresh 2022–2026 replay was executed from
hash-verified local raw inputs. It is **evaluation only**: it does not promote a
model, relax a gate, emit a `LEAN`/`BET`, deploy, push, or contact a provider.

The replay confirms that the hard `PASS` / regression `DATA_QUALITY_BLOCK` posture
must remain. FG moneyline did not beat its no-vig market baseline; 1H and 1Q
moneyline lack the required depth of matching direct segment quotes; several
continuous targets fail their strict paired-MSE gate. Nominal regression candidates
remain score-skill candidates only and are not market-edge evidence.

## Remediations

| ID | Status | Control |
| --- | --- | --- |
| `SEGMENT-ML-ANCHOR` | Implemented | `home_win`, `home_win_1h`, and `home_win_1q` select `market_home_prob_novig`, `_1h`, and `_1q` respectively. A segment target cannot substitute the FG probability. |
| `SEGMENT-ML-FALLBACK` | Implemented | Missing matching direct market anchor produces model-only `p_calibrated`; no 0.5 market proxy is invented. |
| `SEGMENT-LINE-PROVENANCE` | Implemented | Direct lines preserve bookmaker keys, observation IDs, provider timestamp, and local ingestion timestamp. Schedule closes remain `schedule_close` with no fabricated direct-quote metadata. |
| `FG-TOTAL-SOURCE` | Implemented | Attaching direct total diagnostics no longer overwrites an existing schedule-close source with null. |
| `REGRESSION-SIGMA` | Implemented | A fold with residual sigma at or below $10^{-6}$ is skipped as degenerate rather than raising during normal-distribution pricing. |
| `OFFLINE-REPLAY` | Implemented | The dataset builder accepts injected fetchers. The replay loader requires explicit raw payload references, validates decompressed SHA-256 values, and normalizes through the provider parsers without HTTP clients. |

The resulting contracts are documented in [GAME_FEATURES.md](../data_contracts/GAME_FEATURES.md) and [MODEL_OUTPUTS.md](../data_contracts/MODEL_OUTPUTS.md).

## Reproducible evidence

The manifest is intentionally explicit rather than selecting the newest file:

- Manifest: `data/replays/2026-10-05-offline-raw-replay.manifest.json`
- Result directory: `data/replays/2026-10-05-offline-raw-replay-r3`
- Result report: `data/replays/2026-10-05-offline-raw-replay-r3/backtest_report.json`
- Feature artifact: `data/replays/2026-10-05-offline-raw-replay-r3/features.json`

The manifest pins all 20 source payloads for seasons 2022–2026: schedule, team-week
stats, injury reports, and PBP period boxes. The result report additionally records
hashes of the local odds and weather SQLite inputs. It records no source gaps and
contains 1,411 feature rows. Odds retain strict provider and local-ingestion timing.
The non-odds raw snapshots enforce chronological prior-event selection, but their
2026 snapshot dates do not prove row-level historical local availability for every
older source value. The replay is therefore not eligible for promotion even if a
score-quality gate happens to pass.

The replay command was:

`uv run gbsv-nfl models offline-backtest --manifest data/replays/2026-10-05-offline-raw-replay.manifest.json --output-dir data/replays/2026-10-05-offline-raw-replay-r3 --min-season 2022 --max-season 2026 --as-of-utc 2026-10-05T23:59:59+00:00`

It produced all 15 target artifacts through chronological walk-forward folds. The
command rejects a naive cutoff, an incomplete/ambiguous manifest, a provider swap,
a raw-path traversal, a hash mismatch, a season-range mismatch, or an existing output
directory. It does not instantiate a live provider adapter in replay mode.

## Backtest results

### Moneyline

| Target | Labeled rows | Matching direct market rows | Outcome |
| --- | ---: | ---: | --- |
| FG `home_win` | 1,167 | 1,167 | Stub: log loss $0.60978$ vs market $0.60726$; market skill $-0.00416$. |
| 1H `home_win_1h` | 1,069 | 22 | Stub: training-rate skill $-0.02738$ and fewer than 100 matching direct market rows. |
| 1Q `home_win_1q` | 899 | 20 | Stub: training-rate skill $-0.04438$ and fewer than 100 matching direct market rows. |

The 1H/1Q figures are now meaningful segment-specific checks: they do not inherit FG
market prices. Their scarce direct prices are a data-availability limitation, not a
reason to borrow full-game consensus.

### Continuous outcomes

All 12 regression targets have 1,169 scored out-of-fold rows. Full-game spread and
total each price 1,371 rows: 264 direct-provenance-complete quotes and 1,107 explicit
schedule closes. The corrected total artifact reports the same source distribution as
the spread artifact, proving that historical schedule close provenance is retained.

| Target | Score-quality result | Market/provenance interpretation |
| --- | --- | --- |
| FG spread | Candidate score model; RMSE skill 7.06%, lower paired-MSE bound 18.55 | 264 direct / 1,107 schedule-close lines; no market-edge claim. |
| FG total | Stub; lower paired-MSE bound −0.97 | 264 direct / 1,107 schedule-close lines. |
| FG away team total | Candidate score model; lower paired-MSE bound 1.20 | 26 direct lines only; no derived line. |
| FG home team total | Candidate score model; lower paired-MSE bound 4.75 | 26 direct lines only; no derived line. |
| 1H spread | Candidate score model; lower paired-MSE bound 4.26 | 28 direct lines only. |
| 1H total | Stub; lower paired-MSE bound −0.78 | 28 direct lines only. |
| 1H away team total | Stub; lower paired-MSE bound −0.33 | 26 direct lines only. |
| 1H home team total | Candidate score model; lower paired-MSE bound 1.24 | 26 direct lines only. |
| 1Q spread | Stub; lower paired-MSE bound −0.25 | 28 direct lines only. |
| 1Q total | Stub; negative RMSE skill and lower paired-MSE bound −0.73 | 28 direct lines only. |
| 1Q away team total | Stub; negative RMSE skill and lower paired-MSE bound −0.59 | 22 direct lines only. |
| 1Q home team total | Stub; lower paired-MSE bound −0.17 | 22 direct lines only. |

A `candidate_v2_ridgecv_market_anchor` result means only that the pre-existing
training-mean score gate passed. It is not a promotion and cannot enable an action
because the required prospective, market-relative validation and CLV evidence do not
exist.

## Remaining restrictions

1. Do not use the replay to rewrite historical quote availability: `feature_as_of_utc`
   still requires both provider and local ingestion timestamps before kickoff.
2. Do not use a schedule close as a current quote, direct quote, same-book CLV input,
   or evidence of a market edge.
3. Do not promote regression targets from training-mean score skill. Add a
   pre-registered market-relative validation design before changing serving policy.
4. Keep staking `PASS`; this replay produces no authorization to stake or publish.
5. A future production artifact must be generated through an audited collection path
   with fresh explicit evidence. This offline replay is a local reproducibility and
   model-evaluation artifact, not a production deployment.
6. Do not represent this replay as source-availability-certified for historical
   schedule, stats, injury, or PBP rows. Preserve that distinction until the source
   records row-level historical publication and local-ingestion times.

## Validation

Focused tests passed for model anchors, line provenance, offline replay, dataset
construction, joint learner behavior, and team-total models. The final local gates
also passed: Ruff, mypy (124 source files), 352 pytest tests in 93.92 seconds with
84.29% coverage (80% required), and the secret scan with zero findings.

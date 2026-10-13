# stats_ensemble_v2 tuning (2026-10-12)

Market lines never used as inputs. Pre-registered search space (search_space.json) tuned on 2016–2022 walk-forward (2015 warm-up); 2023–2025 evaluated once; 2026 wk1–5 reported separately.
Configs tried: 554 (484 component + 70 stack/variance).

| Eval | n | Margin MAE | Close MAE | Total MAE | Close total MAE | Win log-loss | SU acc | ATS | Totals |
|---|---|---|---|---|---|---|---|---|---|
| before_2023_2025 | 855 | 10.262 | 9.786 | 10.349 | 10.12 | 0.635 | 64.0% | 392/836 46.9% z-3.18 CLV -0.366 | 431/848 50.8% z-0.91 CLV -0.322 |
| after_2023_2025 | 855 | 10.193 | 9.786 | 10.373 | 10.12 | 0.6312 | 65.6% | 403/836 48.2% z-2.42 CLV -0.377 | 427/848 50.3% z-1.18 CLV -0.202 |
| before_2026 | 78 | 9.798 | 9.821 | 11.226 | 10.564 | 0.6367 | 62.3% | 36/72 50.0% z-0.4 CLV nan | 34/78 43.6% z-1.55 CLV nan |
| after_2026 | 78 | 9.964 | 9.821 | 11.039 | 10.564 | 0.6358 | 61.0% | 37/72 51.4% z-0.17 CLV nan | 39/78 50.0% z-0.42 CLV nan |

Best component config: {"elo": {"K": 20, "hfa": 35, "rev": 0.5, "mov": 1, "qb": 60}, "massey": {"lam": 5, "tau": 10}, "offdef": {"lam": 5, "tau": 10}, "poisson": {"lam": 100, "tau": 8}, "epa_epa": {"lam": 5, "tau": 20}, "epa_sr": {"lam": 5, "tau": 20}}

Stack: {"margin": {"cv_mae": 10.05, "features": "components", "alpha": 100, "coef": {"intercept": 1.71, "elo": 2.341, "massey": 0.92, "od_m": 0.645, "po_m": 0.936, "epa_m": -0.279, "sr_m": 1.267}}, "total": {"cv_mae": 10.84, "features": "components+adj", "alpha": 100, "coef": {"intercept": 45.876, "od_t": 0.731, "po_t": 1.274, "epa_t": 0.853, "sr_t": 0.345, "wind": -0.921, "cold": -0.323, "dome": 0.997, "qb_h": -1.229, "qb_a": -0.168, "div": -0.564}}, "sd_margin": 11.75, "sd_total": 13.5}

Production subset (no QB names / pbp in prod: Elo w/o QB adj, decayed Massey, off/def ridge, Poisson GLM) margin MAE 2023-25: 10.227 (v1-style before: 10.262). Totals stack subset was worse on holdout (10.408 vs 10.349) so prod totals path is unchanged.

Gate (>52.4%, z>=2, +CLV): NOT passed in any market/bucket. Staking remains PASS.
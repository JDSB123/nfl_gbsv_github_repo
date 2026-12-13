# Versioned live prediction confidence evidence

Confidence reports now retain verified pregame publication, immutable release identity,
coefficient version, model ID and probability method. Strict cohorts only include
explicitly market-independent predictions with known provenance, and never mix
releases or probability methods. Legacy or incomplete provenance remains visible
separately, not promoted to current model evidence.

FG, 1H and 1Q reports show empirical calibration gaps, Brier and log loss against a
constant 0.5 benchmark, and nominal Wilson 95% intervals for decisive favorite outcomes.
Ties remain half outcomes in the probability metrics and are excluded from Wilson
intervals. The intervals assume independent games and are not predictive score ranges.

This is descriptive, genuine out-of-sample evidence, not a newly fitted probability
calibration. No numeric reliability grade, scoring coefficient, market-edge threshold
or staking policy is changed. Existing frozen predictions are not reconstructed.

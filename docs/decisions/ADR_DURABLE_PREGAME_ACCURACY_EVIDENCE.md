# Durable pregame accuracy evidence

The live accuracy tracker previously depended on full-board archives that are subject to
retention. This change adds a compact archive under accuracy_archive/season=... after the
latest board upload succeeds. It includes only score projections for games within 24 hours
whose actual publication time is strictly pre-kickoff. The tracker prefers this evidence
over legacy full-board archives and never synthesizes a missing prediction. Existing
frozen rows are preserved. Reports separate verified-publication samples and include
log loss, probability sample size, model grouping and an explicit tie policy.

The archive is for FG accuracy evidence; it does not establish 1H/1Q market skill or
change model coefficients, market validation, or staking gates. Confirm the storage
lifecycle and production capture telemetry after deployment. Historical forecasts
already deleted by retention cannot be recreated as live evidence.

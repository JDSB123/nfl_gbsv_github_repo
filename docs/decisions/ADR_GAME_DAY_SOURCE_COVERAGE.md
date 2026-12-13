# Game-day statistical coverage and confidence contract

2026-12-13. The public board now attaches `prediction.source_coverage` to each score
projection. It compares each team's latest completed **prior** week with actual
current-season play-by-play and snap-count rows. Bye weeks are handled per team.
Future or same-week rows cannot certify prior-week coverage. Rest days are exposed
as model inputs. This is a coverage check, not a guarantee of complete source rows or
provider update time. Existing weather and injury fields remain available.

The ESPN injury fallback may only fill the current report week; it must never label
the current injury report as a future week's report.

Each preview segment has `prediction_confidence` with the existing stats-only home-win
estimate, input coverage status and an explicit unestablished reliability grade.
Fire is an estimated market edge, not a validated confidence score. No model weights,
staking permissions or validation gates have been changed. A reliability grade requires
new held-out evaluation by segment and market, including calibration and sample size.

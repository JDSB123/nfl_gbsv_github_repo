# Current-season form and team-level availability

The board now publishes recent_form for each matchup, with last 3, 5 and 8 actual
completed prior-week games in the current season. Each window reports points for,
points against, margin, PBP offense and defense-allowed EPA/play and success rate,
play counts and coverage. Missing or ambiguous PBP is not imputed. The diagnostics
are candidate features, not fitted score inputs. Existing recency-weighted model
coefficients remain unchanged pending leakage-controlled evaluation.

Injury reports are checked per team and exact target week. ESPN supplements missing
current-week teams even if another team's nflverse report exists. No report rows
does not establish that a team is healthy. Weather freshness distinguishes indoor
and outside-forecast-window games from genuinely unknown freshness.

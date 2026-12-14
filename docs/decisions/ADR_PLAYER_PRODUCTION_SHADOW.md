# Player production shadow experiment

Use existing nflverse PBP cache to derive identified receiver/rusher production,
target and rush concentration, and identified defensive tackle involvements.
These are player-based score-model candidate features, not props. The defensive
counts deliberately exclude turnovers and count each player at most once per
scrimmage play; they are not official tackles. No active roster or injury
adjustment is inferred. Features require five completed prior-week same-season
games with both teams' player evidence; absent schema or incomplete windows
remain missing. Use fixed training/test/holdout splits and the existing ridge
residual research fitter. No serving weights or promotion gates change.

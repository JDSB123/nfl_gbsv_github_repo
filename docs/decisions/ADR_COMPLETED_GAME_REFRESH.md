# Completed-game statistical refresh and provenance

2026-12-13: schedule finals advanced during the Sunday slate before PBP/snap
coverage did. Reduce the current-season PBP, segment PBP and snap-cache TTL
from six hours to one hour. Provider publication is independent of retrieval:
a successful refresh cannot guarantee that the provider has released the new
game. Historical aggregate reuse is unchanged.

For the production full-game ensemble, require current-season PBP matchup,
QB, QBR and snap rows to match completed schedule team-weeks. Keep historical
rows. This prevents unfinished current-week games from entering projections
for future weeks. The existing weekly model cutoff and fitted coefficients are
unchanged. NGS lacks team identifiers in its normalized rows; this restriction
does not extend to NGS or certify partial game rows from a final team's feed.

Source coverage logs include separate PBP/snap team counts and an explicit
freshness status, distinct from the model feature-presence health result.

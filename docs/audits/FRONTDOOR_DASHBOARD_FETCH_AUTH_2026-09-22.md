# Front Door Dashboard Fetch Authentication Repair — 2026-09-22

## Symptom

Browser requests to `https://www.greenbiersportventures.com/api/nfl/fetch` returned HTTP 401.

## Executable diagnosis

- `GET https://www.greenbiersportventures.com/api/nfl` → HTTP 200.
- `GET https://www.greenbiersportventures.com/api/nfl/picks?...` → HTTP 200.
- `GET https://www.greenbiersportventures.com/api/nfl/fetch?...` → HTTP 401.
- The same `/api/nfl/fetch` request sent directly to the Function App → HTTP 401.

Therefore Front Door path routing was healthy. The failure was the Function authorization boundary:
`api/nfl/fetch` inherited `AuthLevel.FUNCTION`, and browser JavaScript correctly had no
`x-functions-key`.

## Security decision

The Function key is not exposed to browser code and Front Door does not inject it. Making paid
capture anonymous would allow unauthenticated callers to spend provider quota.

Routes are now intentionally split:

- `GET|POST /fetch/nfl` — Function-key protected, operator-authorized paid capture.
- `GET|POST /api/nfl/fetch` — anonymous, read-only dashboard fetch of stored picks; delegates to the
  same fail-closed/degraded research-card path as `/api/nfl/picks` and never invokes capture.

The existing Front Door route `/api/nfl` and `/api/nfl/*` already targets the NFL Function origin,
so no Front Door infrastructure mutation was required.

## Expected verification

After deployment:

- public domain `/api/nfl/fetch?season=2026&lookahead_hours=120` returns HTTP 200;
- payload remains `staking_policy=PASS`;
- readiness blockers remain explicit;
- no capture metadata or provider-quota spending occurs on this public route;
- authenticated direct `/fetch/nfl` remains the only paid refresh path.

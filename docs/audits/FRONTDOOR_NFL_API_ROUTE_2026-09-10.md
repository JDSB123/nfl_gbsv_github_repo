# Front Door NFL API Route - 2026-09-10

## Scope

Investigated and updated the shared production Azure Front Door routing for the dashboard-safe NFL API path.

## Findings

- `https://azfnw4mvyt43ca5us.azurewebsites.net/api/nfl` returns HTTP 200 from the NFL Function App.
- `https://www.greenbiersportventures.com/api/nfl` initially returned HTTP 404 from the shared orchestrator route, then returned HTTP 200 after Front Door route updates propagated.
- DNS for `www.greenbiersportventures.com` resolves through Azure Front Door endpoint `gbsv-endpoint-prod-ekcqbdfya3a8a9dt.z03.azurefd.net`.
- The existing Front Door `/api/*` route sends traffic to shared origin group `og-orchestrator-api`, not the NFL Function App.
- The shared orchestrator remains healthy at `https://www.greenbiersportventures.com/api/health`.

## Front Door Changes

Applied through Azure Resource Manager using `azd` authentication:

- Created origin group `og-nfl-api`.
- Created origin `origin-nfl-functions` targeting `azfnw4mvyt43ca5us.azurewebsites.net`.
- Created route `route-nfl-api` with patterns `/api/nfl` and `/api/nfl/*`.
- Replaced the broad `/api/*` route name from `route-orchestrator-api` to `route-z-orchestrator-api` with equivalent settings so the specific NFL route appears before the API catch-all in the route list.
- Added Front Door rule `RouteApiNflToNflFunctions` in `UrlRewriteRules` as an origin override for `/api/nfl`.

## Verification

Commands run:

```text
curl https://azfnw4mvyt43ca5us.azurewebsites.net/api/nfl
curl https://www.greenbiersportventures.com/api/nfl
curl https://www.greenbiersportventures.com/api/health
```

Final observed results after Front Door propagation:

- Direct Function App `/api/nfl`: HTTP 200, `status=AVAILABLE`, `staking_policy=PASS`.
- Custom domain `/api/nfl`: HTTP 200, `status=AVAILABLE`, `staking_policy=PASS`, `run_id=20260910T195737Z`.
- Custom domain `/api/health`: HTTP 200, shared orchestrator health response.
- Custom domain `/fetch/nfl`: HTTP 404; paid production capture remains on the Function App endpoint and should not be called by dashboards.

## Operational Guidance

- Browser dashboards must not call `/fetch/nfl`; that route is the paid operator refresh path.
- Browser dashboards should read `https://www.greenbiersportventures.com/api/nfl` or same-origin `/api/nfl`.

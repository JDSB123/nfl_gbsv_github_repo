# Front Door NFL API Route - 2026-09-10

## Scope

Investigated and updated the shared production Azure Front Door routing for the dashboard-safe NFL API path.

## Findings

- `https://azfnw4mvyt43ca5us.azurewebsites.net/api/nfl` returns HTTP 200 from the NFL Function App.
- `https://www.greenbiersportventures.com/api/nfl` returned HTTP 404 before and after the Function App route deployment.
- DNS for `www.greenbiersportventures.com` resolves through Azure Front Door endpoint `gbsv-endpoint-prod-ekcqbdfya3a8a9dt.z03.azurefd.net`.
- The existing Front Door `/api/*` route sends traffic to shared origin group `og-orchestrator-api`, not the NFL Function App.
- The shared orchestrator remains healthy at `https://www.greenbiersportventures.com/api/health`.

## Front Door Changes

Applied through Azure Resource Manager using `azd` authentication:

- Created origin group `og-nfl-api`.
- Created origin `origin-nfl-functions` targeting `azfnw4mvyt43ca5us.azurewebsites.net`.
- Created route `route-nfl-api` with patterns `/api/nfl` and `/api/nfl/*`.
- Replaced the broad `/api/*` route name from `route-orchestrator-api` to `route-z-orchestrator-api` with equivalent settings so the specific NFL route appears before the API catch-all in the route list.
- Added Front Door rule `RouteApiNflToNflFunctions` in `UrlRewriteRules` as a diagnostic/override attempt for `/api/nfl`.

## Verification

Commands run:

```text
curl https://azfnw4mvyt43ca5us.azurewebsites.net/api/nfl
curl https://www.greenbiersportventures.com/api/nfl
curl https://www.greenbiersportventures.com/api/health
```

Observed results after the Front Door changes:

- Direct Function App `/api/nfl`: HTTP 200, `status=AVAILABLE`, `staking_policy=PASS`.
- Custom domain `/api/nfl`: HTTP 404, still showing the shared orchestrator Application Insights context.
- Custom domain `/api/health`: HTTP 200, shared orchestrator health response.

## Operational Guidance

- Browser dashboards must not call `/fetch/nfl`; that route is the paid operator refresh path.
- Until Front Door data-plane routing is corrected or propagated, browser dashboards should read the direct Function endpoint `https://azfnw4mvyt43ca5us.azurewebsites.net/api/nfl`.
- The desired final browser URL remains `https://www.greenbiersportventures.com/api/nfl`.
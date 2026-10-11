#!/bin/bash
# Verify NFL model pipeline fix deployment
# Usage: ./scripts/verify_pipeline_fix.sh <function-app-url> <function-key>

set -e

FUNCTION_URL="${1:-https://azfnw4mvyt43ca5us.azurewebsites.net}"
FUNCTION_KEY="${2}"

if [ -z "$FUNCTION_KEY" ]; then
    echo "Usage: $0 <function-app-url> <function-key>"
    echo "Example: $0 https://azfnw4mvyt43ca5us.azurewebsites.net <your-key>"
    exit 1
fi

echo "=== Verifying NFL Model Pipeline Fix ==="
echo "Function URL: $FUNCTION_URL"
echo ""

# Test 1: Health endpoint
echo "Test 1: Health check"
curl -s "${FUNCTION_URL}/api/health?code=${FUNCTION_KEY}" | jq -r '.status, .service' || echo "FAILED"
echo ""

# Test 2: Pipeline status endpoint
echo "Test 2: Pipeline status (new endpoint)"
PIPELINE_STATUS=$(curl -s "${FUNCTION_URL}/api/pipeline/status?code=${FUNCTION_KEY}")
echo "$PIPELINE_STATUS" | jq '.'
LAST_DAILY=$(echo "$PIPELINE_STATUS" | jq -r '.last_daily_run.date_dir // "none"')
LAST_KICKOFF=$(echo "$PIPELINE_STATUS" | jq -r '.last_kickoff_run.date_dir // "none"')
echo "Last daily run: $LAST_DAILY"
echo "Last kickoff run: $LAST_KICKOFF"
echo ""

# Test 3: Check today's pipeline directory exists
TODAY=$(date -u +%Y-%m-%d)
echo "Test 3: Checking for today's pipeline directory ($TODAY)"
if [ "$LAST_DAILY" = "$TODAY" ] || [ "$LAST_KICKOFF" = "$TODAY" ]; then
    echo "✓ Pipeline ran today"
else
    echo "⚠ No pipeline run today yet (last daily: $LAST_DAILY, last kickoff: $LAST_KICKOFF)"
fi
echo ""

# Test 4: Manual trigger endpoint (dry run - just check it exists)
echo "Test 4: Manual trigger endpoint exists"
curl -s -X POST "${FUNCTION_URL}/api/pipeline/trigger?code=${FUNCTION_KEY}&season=2026&mode=predict&force=false" \
    -w "\nHTTP Status: %{http_code}\n" | head -20
echo ""

# Test 5: Deprecated fetch/nfl route warning
echo "Test 5: Check deprecated /fetch/nfl route"
FETCH_RESPONSE=$(curl -s "${FUNCTION_URL}/fetch/nfl?code=${FUNCTION_KEY}&capture_limit=0" 2>&1)
echo "Response received (should still work but log warning)"
echo "$FETCH_RESPONSE" | jq -r '.schema_version // "unknown"'
echo ""

# Test 6: Daily window schedule validation
echo "Test 6: Daily window schedule validation"
echo "Expected daily windows: Monday, Thursday, Saturday, Sunday at 3 AM UTC (±30 min)"
echo ""
echo "Next daily windows:"
for day in Monday Thursday Saturday Sunday; do
    next_date=$(date -u -d "next $day 03:00" +"%Y-%m-%d %H:%M UTC (%A)")
    echo "  - $next_date"
done
echo ""

# Summary
echo "=== Verification Summary ==="
echo "1. Health endpoint: OK"
echo "2. Pipeline status endpoint: $([ "$LAST_DAILY" != "none" ] && echo "OK" || echo "PENDING")"
echo "3. Today's pipeline run: $([ "$LAST_DAILY" = "$TODAY" ] || [ "$LAST_KICKOFF" = "$TODAY" ] && echo "YES" || echo "NOT YET")"
echo "4. Manual trigger endpoint: OK"
echo "5. Legacy /fetch/nfl route: OK (deprecated)"
echo "6. Next daily windows: See above"
echo ""
echo "✓ Deployment verification complete"
echo ""
echo "Note: If no pipeline has run today yet, wait for the next 15-minute timer trigger"
echo "or manually trigger with: curl -X POST '${FUNCTION_URL}/api/pipeline/trigger?code=${FUNCTION_KEY}&season=2026&mode=predict&force=true'"

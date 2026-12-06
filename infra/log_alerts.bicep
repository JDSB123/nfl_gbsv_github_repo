// Log alerts on the NFL Log Analytics workspace -> one email action group.
// Created 2026-10-19 (owner-approved) with az CLI; this file is the source of truth and
// is idempotent against those exact names. Not wired into resources.bicep because CI
// deploys with AZD_SKIP_PROVISION=true. Applied on every deploy by the `batch` job of
// .github/workflows/deploy.yml (step "Apply Log Analytics alert rules (Bicep)", right after
// deploy_batch_jobs.sh; kill switch: repository variable NFL_ALERTS_DEPLOY_ENABLED=false).
// CI compiles it. Manual equivalent:
//   az deployment group create -g nfl_gbsv_v1.26_az_rg -f infra/log_alerts.bicep

param location string = resourceGroup().location
param workspaceName string = 'azlogw4mvyt43ca5us'
param alertEmail string = 'jb@greenbiercapital.com'
param tags object = {
  app: 'gbsv-nfl'
  costCenter: 'gbsv'
  environment: 'dev'
  owner: 'jb@greenbiercapital.com'
  workload: 'nfl-predictions'
}

resource workspace 'Microsoft.OperationalInsights/workspaces@2022-10-01' existing = {
  name: workspaceName
}

// Odds store capacity (docs/decisions/ADR_ODDS_RETENTION.md): the free-offer database is capped
// at 32 GB and every odds pull fails once it is full. Page at 90% used.
param sqlServerName string = 'azsqlw4mvyt43ca5us'
param sqlDatabaseName string = 'gbsv-nfl-observations'

resource sqlServer 'Microsoft.Sql/servers@2021-11-01' existing = {
  name: sqlServerName
}

resource oddsDatabase 'Microsoft.Sql/servers/databases@2021-11-01' existing = {
  parent: sqlServer
  name: sqlDatabaseName
}

resource actionGroup 'Microsoft.Insights/actionGroups@2023-01-01' = {
  name: 'nfl-gbsv-alerts'
  location: 'global'
  tags: tags
  properties: {
    groupShortName: 'nflgbsv'
    enabled: true
    emailReceivers: [
      { name: 'jb-email', emailAddress: alertEmail, useCommonAlertSchema: false }
    ]
  }
}

var rules = [
  {
    name: 'nfl-gbsv-feature-health-alert'
    severity: 2
    description: 'Board run logged FEATURE_HEALTH_ALERT (feature_health guard tripped)'
    query: 'AppTraces | where Message has \'FEATURE_HEALTH_ALERT\''
  }
  {
    name: 'nfl-gbsv-timer-failures'
    severity: 1
    description: 'A timer-triggered function execution failed (model_pipeline_timer, picks_snapshot_timer, scheduled_odds_ingestion)'
    query: 'AppRequests | where Name endswith \'_timer\' or Name == \'scheduled_odds_ingestion\' | where Success == false'
  }
  {
    name: 'nfl-gbsv-oom-exit137'
    severity: 1
    description: 'Worker killed with exit 137 / OOM'
    query: 'union AppExceptions, AppTraces | extend m = coalesce(OuterMessage, Message) | where m has \'exited with code 137\' or m has \'OOMKilled\' or m has \'MemoryError\' or m has \'out of memory\''
  }
  {
    // 2026-11-02: scoring ticks went from 18-157 s to 35-44 min (inline retrain) and
    // the singleton timer silently skipped ticks before MNF. Alert on either signal.
    name: 'nfl-gbsv-model-run-slow'
    severity: 2
    description: 'Model timer run exceeded its duration budget (scoring > 10 min or train > 55 min)'
    query: 'union (AppTraces | where Message has \'MODEL_RUN_SLOW\'), (AppRequests | where (Name == \'model_pipeline_timer\' and DurationMs > 600000) or (Name == \'model_train_timer\' and DurationMs > 3300000))'
  }
  // Model lifecycle (docs/decisions/ADR_MODEL_LIFECYCLE.md). The daily model_health_timer logs
  // one MODEL_HEALTH: line, at WARNING when it has a breach (never sampled out).
  {
    name: 'nfl-gbsv-model-health-breach'
    severity: 2
    description: 'Daily model health breach (fire status suspended, calibration worse than the market, freshness or grading) or the health run failed'
    query: 'AppTraces | where (Message has \'MODEL_HEALTH:\' and Message has \'status=BREACH\') or Message has \'MODEL_HEALTH_FAILED\''
  }
  {
    // The refit runs in the train Container Apps Job; its logs reach AppTraces because the
    // jobs export every log (GBSV_NFL_OTEL_EXPORT_ALL_LOGS=true).
    name: 'nfl-gbsv-model-refit-failed'
    severity: 2
    description: 'Weekly shadow coefficient refit failed (MODEL_REFIT_FAILED or BATCH_JOB_FAILED kind=refit)'
    query: 'AppTraces | where Message has \'MODEL_REFIT_FAILED\' or (Message has \'BATCH_JOB_FAILED\' and Message has \'kind=refit\')'
  }
  {
    name: 'nfl-gbsv-stale-board-odds'
    severity: 1
    description: 'Model health found no board, a board older than 8 h, or quotes older than 26 h with a game inside 7 days'
    query: 'AppTraces | where Message has \'MODEL_HEALTH:\' and (Message has \'STALE_BOARD\' or Message has \'STALE_ODDS\' or Message has \'NO_BOARD\')'
  }
  {
    name: 'nfl-gbsv-ledger-grading-failed'
    severity: 2
    description: 'Ledger grading failed (post-game enrichment or 1H/1Q period grading) or model health found ungraded finals / an unreadable ledger'
    query: 'AppTraces | where Message has \'POST_GAME_ENRICHMENT_TIMER failed\' or Message has \'Period grading failed\' or Message has \'Period grading scan failed\' or (Message has \'MODEL_HEALTH:\' and (Message has \'FG_GRADING_LAG\' or Message has \'PERIOD_GRADING_LAG\' or Message has \'LEDGER_UNAVAILABLE\'))'
  }
]

resource logAlerts 'Microsoft.Insights/scheduledQueryRules@2023-03-15-preview' = [for r in rules: {
  name: r.name
  location: location
  tags: tags
  properties: {
    description: r.description
    severity: r.severity
    enabled: true
    autoMitigate: false
    checkWorkspaceAlertsStorageConfigured: false
    skipQueryValidation: false
    evaluationFrequency: 'PT15M'
    windowSize: 'PT15M'
    scopes: [ workspace.id ]
    criteria: {
      allOf: [
        {
          query: r.query
          timeAggregation: 'Count'
          operator: 'GreaterThan'
          threshold: 0
          failingPeriods: { numberOfEvaluationPeriods: 1, minFailingPeriodsToAlert: 1 }
        }
      ]
    }
    actions: { actionGroups: [ actionGroup.id ] }
  }
}]

resource oddsStorageAlert 'Microsoft.Insights/metricAlerts@2018-03-01' = {
  name: 'nfl-gbsv-odds-db-storage-90pct'
  location: 'global'
  tags: tags
  properties: {
    description: 'Odds SQL database data space used is above 90% of its max size; run the odds retention (docs/runbooks/ODDS_RETENTION.md) before inserts fail'
    severity: 1
    enabled: true
    scopes: [ oddsDatabase.id ]
    evaluationFrequency: 'PT1H'
    windowSize: 'PT1H'
    criteria: {
      'odata.type': 'Microsoft.Azure.Monitor.SingleResourceMultipleMetricCriteria'
      allOf: [
        {
          name: 'StoragePercent'
          metricName: 'storage_percent'
          metricNamespace: 'Microsoft.Sql/servers/databases'
          operator: 'GreaterThan'
          threshold: 90
          timeAggregation: 'Maximum'
          criterionType: 'StaticThresholdCriterion'
        }
      ]
    }
    actions: [ { actionGroupId: actionGroup.id } ]
  }
}

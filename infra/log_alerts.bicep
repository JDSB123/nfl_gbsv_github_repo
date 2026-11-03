// Log alerts on the NFL Log Analytics workspace -> one email action group.
// Created 2026-10-19 (owner-approved) with az CLI; this file is the source of truth and
// is idempotent against those exact names. Not wired into resources.bicep because CI
// deploys with AZD_SKIP_PROVISION=true. Apply with:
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

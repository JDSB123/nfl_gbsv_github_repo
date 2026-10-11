@description('Application Insights resource ID for metric alert scoping')
param applicationInsightsId string

@description('Function App resource ID for metric alert scoping')
param functionAppId string

@description('Action Group resource ID for alert notifications')
param actionGroupId string

@description('Azure region for alert resources')
param location string

@description('Resource tags inherited from main deployment')
param tags object

// Alert: Failed requests spike
resource failedRequestsAlert 'Microsoft.Insights/metricAlerts@2018-03-01' = {
  name: 'nfl-gbsv-failed-requests'
  location: 'global'
  tags: tags
  properties: {
    description: 'Triggers when HTTP 5xx responses exceed threshold'
    severity: 2
    enabled: true
    scopes: [
      functionAppId
    ]
    evaluationFrequency: 'PT5M'
    windowSize: 'PT15M'
    criteria: {
      'odata.type': 'Microsoft.Azure.Monitor.SingleResourceMultipleMetricCriteria'
      allOf: [
        {
          name: 'FailedRequestsCondition'
          metricName: 'Http5xx'
          metricNamespace: 'Microsoft.Web/sites'
          operator: 'GreaterThan'
          threshold: 5
          timeAggregation: 'Total'
          criterionType: 'StaticThresholdCriterion'
        }
      ]
    }
    actions: [
      {
        actionGroupId: actionGroupId
      }
    ]
  }
}

// Alert: Exception spike
resource exceptionSpikeAlert 'Microsoft.Insights/metricAlerts@2018-03-01' = {
  name: 'nfl-gbsv-exception-spike'
  location: 'global'
  tags: tags
  properties: {
    description: 'Triggers when unhandled exceptions exceed threshold'
    severity: 2
    enabled: true
    scopes: [
      applicationInsightsId
    ]
    evaluationFrequency: 'PT5M'
    windowSize: 'PT15M'
    criteria: {
      'odata.type': 'Microsoft.Azure.Monitor.SingleResourceMultipleMetricCriteria'
      allOf: [
        {
          name: 'ExceptionCondition'
          metricName: 'exceptions/count'
          metricNamespace: 'microsoft.insights/components'
          operator: 'GreaterThan'
          threshold: 10
          timeAggregation: 'Count'
          criterionType: 'StaticThresholdCriterion'
        }
      ]
    }
    actions: [
      {
        actionGroupId: actionGroupId
      }
    ]
  }
}

// Alert: Function execution failures (query-based for Flex Consumption compatibility)
// Flex Consumption does not emit FunctionExecutionUnits metric, so we use App Insights failed requests
resource functionFailuresAlert 'Microsoft.Insights/scheduledQueryRules@2023-03-15-preview' = {
  name: 'nfl-gbsv-function-failures'
  location: location
  tags: tags
  properties: {
    displayName: 'NFL GBSV Function Execution Failures'
    description: 'Triggers when function requests fail (HTTP 5xx or exceptions)'
    severity: 2
    enabled: true
    evaluationFrequency: 'PT5M'
    scopes: [
      applicationInsightsId
    ]
    windowSize: 'PT15M'
    criteria: {
      allOf: [
        {
          query: '''
            union requests, exceptions
            | where timestamp > ago(15m)
            | where success == false or isnotempty(outerMessage)
            | summarize FailureCount = count()
            '''
          timeAggregation: 'Count'
          operator: 'GreaterThan'
          threshold: 5
          failingPeriods: {
            numberOfEvaluationPeriods: 1
            minFailingPeriodsToAlert: 1
          }
        }
      ]
    }
    actions: {
      actionGroups: [
        actionGroupId
      ]
    }
  }
}

// Alert: Stale odds data (custom metric query-based alert)
// This uses a Log Analytics query to detect when the most recent odds observation
// is older than 24 hours
resource staleOddsAlert 'Microsoft.Insights/scheduledQueryRules@2023-03-15-preview' = {
  name: 'nfl-gbsv-stale-odds'
  location: location
  tags: tags
  properties: {
    displayName: 'NFL GBSV Stale Odds Alert'
    description: 'Triggers when odds observations are older than 24 hours'
    severity: 3
    enabled: true
    evaluationFrequency: 'PT1H'
    scopes: [
      applicationInsightsId
    ]
    windowSize: 'PT1H'
    criteria: {
      allOf: [
        {
          query: '''
            traces
            | where message contains "HTTP dependency" and message contains "the-odds-api"
            | summarize LastObservation = max(timestamp)
            | extend HoursSinceLastOdds = datetime_diff('hour', now(), LastObservation)
            | where HoursSinceLastOdds > 24
            '''
          timeAggregation: 'Count'
          operator: 'GreaterThan'
          threshold: 0
          failingPeriods: {
            numberOfEvaluationPeriods: 1
            minFailingPeriodsToAlert: 1
          }
        }
      ]
    }
    actions: {
      actionGroups: [
        actionGroupId
      ]
    }
  }
}

// Alert: Low quota remaining for The Odds API
// Uses custom dimensions logged by the telemetry module
resource lowQuotaAlert 'Microsoft.Insights/scheduledQueryRules@2023-03-15-preview' = {
  name: 'nfl-gbsv-low-quota'
  location: location
  tags: tags
  properties: {
    displayName: 'NFL GBSV Low Quota Alert'
    description: 'Triggers when The Odds API requests remaining falls below threshold'
    severity: 3
    enabled: true
    evaluationFrequency: 'PT15M'
    scopes: [
      applicationInsightsId
    ]
    windowSize: 'PT15M'
    criteria: {
      allOf: [
        {
          query: '''
            traces
            | where message contains "quota_metric"
            | where customDimensions.provider == "the_odds_api"
            | where customDimensions.metric == "requests_remaining"
            | extend remaining = toint(customDimensions.value)
            | summarize MinRemaining = min(remaining)
            | where MinRemaining < 500
            '''
          timeAggregation: 'Count'
          operator: 'GreaterThan'
          threshold: 0
          failingPeriods: {
            numberOfEvaluationPeriods: 1
            minFailingPeriodsToAlert: 1
          }
        }
      ]
    }
    actions: {
      actionGroups: [
        actionGroupId
      ]
    }
  }
}

output failedRequestsAlertId string = failedRequestsAlert.id
output exceptionSpikeAlertId string = exceptionSpikeAlert.id
output functionFailuresAlertId string = functionFailuresAlert.id
output staleOddsAlertId string = staleOddsAlert.id
output lowQuotaAlertId string = lowQuotaAlert.id

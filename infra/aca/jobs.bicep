// NFL batch Container Apps Jobs: model runs and training / weekly refit (manual trigger;
// started by the Functions timers: model/train when NFL_BATCH_RUNNER=aca, refit weekly). Owner-approved 2026-11-25.
// Functions keep every timer and the API; the jobs run the same timer bodies, under
// the same blob leases (model-pipeline / model-train) and write the same status blobs.
targetScope = 'resourceGroup'

param location string = resourceGroup().location
@minLength(5)
param resourceToken string = 'w4mvyt43ca5us'
@description('Full image reference, e.g. azcr<token>.azurecr.io/nfl-batch:<commit sha>.')
param image string
@description('Commit SHA baked into the image (reported in job logs).')
param sourceRevision string
@description('Stack B rollback switch (docs/decisions/ADR_RETIRE_STACK_B.md). Must match the Function App setting GBSV_NFL_STACK_B_ENABLED: the jobs run the timer bodies with their own environment.')
@allowed([ 'false', 'true' ])
param stackBEnabled string = 'false'
param tags object = {
  application: 'gbsv-nfl'
  costCenter: 'gbsv'
  workload: 'nfl-predictions'
  owner: 'jb@greenbiercapital.com'
  environment: 'dev'
  version: '1.26'
  'managed-by': 'azd-bicep'
  repository: 'nfl_gbsv_AZDO'
  'data-classification': 'confidential'
  component: 'nfl-batch'
}

var jobsOperatorRoleId = 'b9a307c4-5aa3-4b52-ba60-2b17c136cd7b'
var kvUri = 'https://azkv${resourceToken}${environment().suffixes.keyvaultDns}'

resource identity 'Microsoft.ManagedIdentity/userAssignedIdentities@2023-01-31' existing = {
  name: 'azid${resourceToken}'
}
resource logAnalytics 'Microsoft.OperationalInsights/workspaces@2023-09-01' existing = {
  name: 'azlog${resourceToken}'
}
resource appInsights 'Microsoft.Insights/components@2020-02-02' existing = {
  name: 'azai${resourceToken}'
}
resource registry 'Microsoft.ContainerRegistry/registries@2023-07-01' existing = {
  name: 'azcr${resourceToken}'
}

// Consumption-only environment (no workload profiles, no VNet): billed per job second.
resource managedEnv 'Microsoft.App/managedEnvironments@2024-03-01' = {
  name: 'azcae${resourceToken}'
  location: location
  tags: tags
  properties: {
    appLogsConfiguration: {
      destination: 'log-analytics'
      logAnalyticsConfiguration: {
        customerId: logAnalytics.properties.customerId
        sharedKey: logAnalytics.listKeys().primarySharedKey
      }
    }
    zoneRedundant: false
  }
}

var commonSecrets = [
  { name: 'the-odds-api-key', keyVaultUrl: '${kvUri}/secrets/the-odds-api-key', identity: identity.id }
  { name: 'virtual-crossing-api-key', keyVaultUrl: '${kvUri}/secrets/virtual-crossing-api-key', identity: identity.id }
  { name: 'betsapi-token', keyVaultUrl: '${kvUri}/secrets/betsapi-token', identity: identity.id }
  { name: 'sql-server-name', keyVaultUrl: '${kvUri}/secrets/sql-server-name', identity: identity.id }
  { name: 'sql-database-name', keyVaultUrl: '${kvUri}/secrets/sql-database-name', identity: identity.id }
  { name: 'appinsights-connection-string', value: appInsights.properties.ConnectionString }
]

// Mirrors the Function App settings the batch code reads (names only; secrets via KV).
var commonEnv = [
  { name: 'AZURE_CLIENT_ID', value: identity.properties.clientId }
  { name: 'AzureWebJobsStorage__accountName', value: 'azst${resourceToken}' }
  { name: 'AzureWebJobsStorage__clientId', value: identity.properties.clientId }
  { name: 'AzureWebJobsStorage__credential', value: 'managedidentity' }
  { name: 'APPLICATIONINSIGHTS_CONNECTION_STRING', secretRef: 'appinsights-connection-string' }
  { name: 'APPLICATIONINSIGHTS_AUTHENTICATION_STRING', value: 'ClientId=${identity.properties.clientId};Authorization=AAD' }
  { name: 'GBSV_NFL_BLOB_CONTAINER', value: 'gbsv-nfl-data' }
  { name: 'GBSV_NFL_DATA_DIR', value: '/tmp/gbsv-nfl-data' }
  { name: 'GBSV_NFL_ENV', value: 'dev' }
  { name: 'GBSV_NFL_ENABLE_BOARD_TIMER', value: 'false' }
  { name: 'GBSV_NFL_ENABLE_DATA_UPLOAD', value: 'false' }
  { name: 'KEY_VAULT_NAME', value: 'azkv${resourceToken}' }
  { name: 'PACE_BETSAPI_ENABLED', value: 'true' }
  { name: 'SCHEDULED_ODDS_INGESTION_ENABLED', value: 'true' }
  { name: 'STORE_BACKEND', value: 'sql' }
  { name: 'THE_ODDS_API_KEY', secretRef: 'the-odds-api-key' }
  { name: 'VIRTUAL_CROSSING_API_KEY', secretRef: 'virtual-crossing-api-key' }
  { name: 'BETSAPI_TOKEN', secretRef: 'betsapi-token' }
  { name: 'SQL_SERVER_NAME', secretRef: 'sql-server-name' }
  { name: 'SQL_DATABASE_NAME', secretRef: 'sql-database-name' }
  { name: 'GBSV_NFL_SOURCE_REVISION', value: sourceRevision }
  { name: 'GBSV_NFL_STACK_B_ENABLED', value: stackBEnabled }
  // Inside a job the body runs in-process; never re-dispatch to ACA from a job.
  { name: 'NFL_BATCH_RUNNER', value: 'function' }
  // No Functions host here: export every log so AppTraces alerts keep working.
  { name: 'GBSV_NFL_OTEL_EXPORT_ALL_LOGS', value: 'true' }
]

// The train job runs the weekly shadow coefficient refit (batch kind 'refit', started by the
// Functions model_refit_timer) while Stack B is retired. With the Stack B rollback switch on it
// runs 'train' again, exactly as before (the refit timer then starts nothing).
// docs/decisions/ADR_MODEL_LIFECYCLE.md.
var trainRunKind = stackBEnabled == 'true' ? 'train' : 'refit'

var jobSpecs = [
  { name: 'azcaj-model-${resourceToken}', kind: 'model', cpu: json('1.0'), memory: '2Gi', timeout: 3600, runKind: 'model', retries: 1 }
  { name: 'azcaj-train-${resourceToken}', kind: 'train', cpu: json('2.0'), memory: '4Gi', timeout: 10800, runKind: trainRunKind, retries: 0 }
]

// Per-kind env. Training may use the 3 h job timeout (owner-approved 2026-11-25 11:52 PM
// ET): 170 min train budget leaves 10 min to checkpoint and publish before the replica
// timeout. The Functions default stays 40 min (GBSV_NFL_TRAIN_BUDGET_MINUTES unset).
// refit: shadow mode. GBSV_NFL_REFIT_AUTO_PROMOTE stays 'false' (pre-registered default):
// a candidate is written to models/registry and never served until promoted explicitly.
var kindEnv = {
  model: []
  train: [ { name: 'GBSV_NFL_TRAIN_BUDGET_MINUTES', value: '170' } ]
  refit: [
    { name: 'GBSV_NFL_REFIT_AUTO_PROMOTE', value: 'false' }
    { name: 'GBSV_NFL_REFIT_WORKERS', value: '2' }
  ]
}

resource jobs 'Microsoft.App/jobs@2024-03-01' = [for spec in jobSpecs: {
  name: spec.name
  location: location
  tags: tags
  identity: {
    type: 'UserAssigned'
    userAssignedIdentities: {
      '${identity.id}': {}
    }
  }
  properties: {
    environmentId: managedEnv.id
    configuration: {
      triggerType: 'Manual'
      replicaTimeout: spec.timeout
      // The 15-minute model job retries one replica: the platform intermittently marks an
      // execution BackoffLimitExceeded ~60 s after start (before the container even runs;
      // 4 times in 10 days to 2026-12-02) while the container later exits 0, and with no retry
      // the next timer tick reported it as a failed job (sev-1 nfl-gbsv-timer-failures). A
      // duplicate replica is harmless: the model-pipeline lease makes it exit 0 (lock_held).
      // The 3 h train/refit job never retries automatically.
      replicaRetryLimit: spec.retries
      manualTriggerConfig: {
        parallelism: 1
        replicaCompletionCount: 1
      }
      registries: [
        {
          server: registry.properties.loginServer
          identity: identity.id
        }
      ]
      secrets: commonSecrets
    }
    template: {
      containers: [
        {
          name: 'nfl-batch'
          image: image
          command: [ 'python', '-m', 'gbsv_nfl.batch_job' ]
          args: [ spec.runKind ]
          resources: {
            cpu: spec.cpu
            memory: spec.memory
          }
          env: concat(commonEnv, [
            { name: 'NFL_BATCH_JOB_KIND', value: spec.runKind }
            { name: 'OTEL_SERVICE_NAME', value: 'nfl-batch-${spec.runKind}' }
          ], kindEnv[spec.runKind])
        }
      ]
    }
  }
}]

// The Functions identity starts executions and reads their status.
resource jobsOperator 'Microsoft.Authorization/roleAssignments@2022-04-01' = [for (spec, i) in jobSpecs: {
  name: guid(jobs[i].id, identity.id, jobsOperatorRoleId)
  scope: jobs[i]
  properties: {
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', jobsOperatorRoleId)
    principalId: identity.properties.principalId
    principalType: 'ServicePrincipal'
  }
}]

output environmentName string = managedEnv.name
output modelJobName string = jobs[0].name
output trainJobName string = jobs[1].name

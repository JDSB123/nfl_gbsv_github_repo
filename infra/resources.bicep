@description('Azure region for the contained workload.')
param location string = resourceGroup().location

@description('Governance and workload tags inherited from the resource group deployment.')
param tags object

@description('Pinned resource token to prevent creating duplicate resources.')
param resourceToken string

@description('Existing action group resource ID for alert notifications.')
param alertActionGroupId string
var functionAppName = 'azfn${resourceToken}'
var deploymentContainerName = 'app-package-${resourceToken}'
var storageBlobDataOwnerRoleId = 'b7e6dc6d-f1e8-4753-8033-0f276bb0955b'
var storageQueueDataContributorRoleId = '974c5e8b-45b9-4653-ba55-5f855dd0fb88'
var storageTableDataContributorRoleId = '0a9a7e1f-b9d0-4cc4-a60d-0319b160aaa3'
// Host AzureWebJobsStorage health check (azure.functions.webjobs.storage) reads
// service-level properties; without this it reports AuthorizationPermissionMismatch.
var storageAccountContributorRoleId = '17d1049b-9a84-46fb-8f53-869881c3d3ab'
var monitoringMetricsPublisherRoleId = '3913510d-42f4-4e42-8a64-420c390055eb'
var keyVaultSecretsUserRoleId = '4633458b-17de-408a-b874-0445c86b69e6'

resource logAnalytics 'Microsoft.OperationalInsights/workspaces@2023-09-01' = {
  name: 'azlog${resourceToken}'
  location: location
  tags: tags
  properties: {
    retentionInDays: 30
    features: {
      searchVersion: 1
    }
    sku: {
      name: 'PerGB2018'
    }
  }
}

resource applicationInsights 'Microsoft.Insights/components@2020-02-02' = {
  name: 'azai${resourceToken}'
  location: location
  kind: 'web'
  tags: tags
  properties: {
    Application_Type: 'web'
    WorkspaceResourceId: logAnalytics.id
    DisableLocalAuth: true
  }
}

resource storage 'Microsoft.Storage/storageAccounts@2023-05-01' = {
  name: 'azst${resourceToken}'
  location: location
  kind: 'StorageV2'
  sku: {
    name: 'Standard_LRS'
  }
  tags: tags
  properties: {
    accessTier: 'Hot'
    allowBlobPublicAccess: false
    allowSharedKeyAccess: false
    defaultToOAuthAuthentication: true
    dnsEndpointType: 'Standard'
    minimumTlsVersion: 'TLS1_2'
    networkAcls: {
      bypass: 'AzureServices'
      defaultAction: 'Allow'
    }
    publicNetworkAccess: 'Enabled'
  }
  resource blobServices 'blobServices' = {
    name: 'default'
    properties: {
      deleteRetentionPolicy: {
        enabled: true
        days: 7
      }
      isVersioningEnabled: true
    }
    resource deploymentContainer 'containers' = {
      name: deploymentContainerName
      properties: {
        publicAccess: 'None'
      }
    }
    resource dataContainer 'containers' = {
      name: 'gbsv-nfl-data'
      properties: {
        publicAccess: 'None'
      }
    }
  }
}

resource identity 'Microsoft.ManagedIdentity/userAssignedIdentities@2023-01-31' = {
  name: 'azid${resourceToken}'
  location: location
  tags: tags
}

resource keyVault 'Microsoft.KeyVault/vaults@2023-07-01' = {
  name: 'azkv${resourceToken}'
  location: location
  tags: tags
  properties: {
    tenantId: tenant().tenantId
    sku: {
      family: 'A'
      name: 'standard'
    }
    enableRbacAuthorization: true
    enablePurgeProtection: true
    enableSoftDelete: true
    publicNetworkAccess: 'Enabled'
    networkAcls: {
      bypass: 'AzureServices'
      defaultAction: 'Allow'
    }
  }
}

resource roleAssignmentBlobOwner 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(storage.id, identity.id, storageBlobDataOwnerRoleId)
  scope: storage
  properties: {
    roleDefinitionId: subscriptionResourceId(
      'Microsoft.Authorization/roleDefinitions',
      storageBlobDataOwnerRoleId
    )
    principalId: identity.properties.principalId
    principalType: 'ServicePrincipal'
  }
}

// Removed: roleAssignmentBlobContributor is redundant with roleAssignmentBlobOwner
// Storage Blob Data Owner already includes all Contributor permissions

resource roleAssignmentQueueContributor 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(storage.id, identity.id, storageQueueDataContributorRoleId)
  scope: storage
  properties: {
    roleDefinitionId: subscriptionResourceId(
      'Microsoft.Authorization/roleDefinitions',
      storageQueueDataContributorRoleId
    )
    principalId: identity.properties.principalId
    principalType: 'ServicePrincipal'
  }
}

resource roleAssignmentStorageAccountContributor 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(storage.id, identity.id, storageAccountContributorRoleId)
  scope: storage
  properties: {
    roleDefinitionId: subscriptionResourceId(
      'Microsoft.Authorization/roleDefinitions',
      storageAccountContributorRoleId
    )
    principalId: identity.properties.principalId
    principalType: 'ServicePrincipal'
  }
}

resource roleAssignmentTableContributor 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(storage.id, identity.id, storageTableDataContributorRoleId)
  scope: storage
  properties: {
    roleDefinitionId: subscriptionResourceId(
      'Microsoft.Authorization/roleDefinitions',
      storageTableDataContributorRoleId
    )
    principalId: identity.properties.principalId
    principalType: 'ServicePrincipal'
  }
}

resource roleAssignmentMonitoring 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(applicationInsights.id, identity.id, monitoringMetricsPublisherRoleId)
  scope: applicationInsights
  properties: {
    roleDefinitionId: subscriptionResourceId(
      'Microsoft.Authorization/roleDefinitions',
      monitoringMetricsPublisherRoleId
    )
    principalId: identity.properties.principalId
    principalType: 'ServicePrincipal'
  }
}

resource roleAssignmentKeyVault 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(keyVault.id, identity.id, keyVaultSecretsUserRoleId)
  scope: keyVault
  properties: {
    roleDefinitionId: subscriptionResourceId(
      'Microsoft.Authorization/roleDefinitions',
      keyVaultSecretsUserRoleId
    )
    principalId: identity.properties.principalId
    principalType: 'ServicePrincipal'
  }
}

resource plan 'Microsoft.Web/serverfarms@2024-04-01' = {
  name: 'azpln${resourceToken}'
  location: location
  kind: 'functionapp'
  tags: tags
  sku: {
    tier: 'FlexConsumption'
    name: 'FC1'
  }
  properties: {
    reserved: true
  }
}

resource functionApp 'Microsoft.Web/sites@2024-04-01' = {
  name: functionAppName
  location: location
  kind: 'functionapp,linux'
  tags: union(tags, {
    'azd-service-name': 'api'
  })
  identity: {
    type: 'UserAssigned'
    userAssignedIdentities: {
      '${identity.id}': {}
    }
  }
  properties: {
    keyVaultReferenceIdentity: identity.id
    serverFarmId: plan.id
    httpsOnly: true
    siteConfig: {
      minTlsVersion: '1.2'
      ftpsState: 'Disabled'
    }
    functionAppConfig: {
      deployment: {
        storage: {
          type: 'blobContainer'
          value: '${storage.properties.primaryEndpoints.blob}${deploymentContainerName}'
          authentication: {
            type: 'UserAssignedIdentity'
            userAssignedIdentityResourceId: identity.id
          }
        }
      }
      scaleAndConcurrency: {
        maximumInstanceCount: 40
        instanceMemoryMB: 2048
      }
      runtime: {
        name: 'python'
        version: '3.14'
      }
    }
  }
  resource appSettings 'config' = {
    name: 'appsettings'
    properties: union(
      // Preserve existing settings by reading current config
      list('${functionApp.id}/config/appsettings', '2024-04-01').properties,
      // Overlay our managed settings (these take precedence)
      {
        AzureWebJobsStorage__accountName: storage.name
        AzureWebJobsStorage__credential: 'managedidentity'
        AzureWebJobsStorage__clientId: identity.properties.clientId
        APPLICATIONINSIGHTS_AUTHENTICATION_STRING: 'ClientId=${identity.properties.clientId};Authorization=AAD'
        APPLICATIONINSIGHTS_CONNECTION_STRING: applicationInsights.properties.ConnectionString
        PYTHONPATH: '/home/site/wwwroot/src'
        GBSV_NFL_ENV: tags.environment
        GBSV_NFL_DATA_DIR: '/tmp/gbsv-nfl-data'
        GBSV_NFL_BLOB_CONTAINER: 'gbsv-nfl-data'
        GBSV_NFL_ENABLE_BOARD_TIMER: 'false'
        GBSV_NFL_ENABLE_DATA_UPLOAD: 'false'
        SCHEDULED_ODDS_INGESTION_ENABLED: 'true'
        HOSTED_PICKS_MIN_FULL_15_GROUPS: '0'
        HOSTED_PICKS_REQUIRED_1Q_TARGETS: 'home_win_1q,home_cover_1q'
        HOSTED_PICKS_REQUIRED_1H_TARGETS: 'home_win_1h,home_cover_1h'
        KEY_VAULT_NAME: keyVault.name
        THE_ODDS_API_KEY: '@Microsoft.KeyVault(SecretUri=${keyVault.properties.vaultUri}secrets/the-odds-api-key/)'
        VIRTUAL_CROSSING_API_KEY: '@Microsoft.KeyVault(SecretUri=${keyVault.properties.vaultUri}secrets/virtual-crossing-api-key/)'
        STORE_BACKEND: 'sql'  // sqlite | dual | sql (verified 2026-10-13: SQL board 51s)
        SQL_SERVER_NAME: '@Microsoft.KeyVault(SecretUri=${keyVault.properties.vaultUri}secrets/sql-server-name/)'
        SQL_DATABASE_NAME: '@Microsoft.KeyVault(SecretUri=${keyVault.properties.vaultUri}secrets/sql-database-name/)'
        // BetsAPI configuration (preserve existing live settings)
        BETSAPI_TOKEN: '@Microsoft.KeyVault(SecretUri=${keyVault.properties.vaultUri}secrets/betsapi-token/)'
        PACE_BETSAPI_ENABLED: 'true'
      }
    )
  }
  dependsOn: [
    roleAssignmentBlobOwner
    roleAssignmentQueueContributor
    roleAssignmentTableContributor
    roleAssignmentStorageAccountContributor
    roleAssignmentMonitoring
    roleAssignmentKeyVault
  ]
}

resource functionDiagnostics 'Microsoft.Insights/diagnosticSettings@2021-05-01-preview' = {
  name: 'azdiag${resourceToken}'
  scope: functionApp
  properties: {
    workspaceId: logAnalytics.id
    logs: [
      {
        categoryGroup: 'allLogs'
        enabled: true
      }
    ]
    metrics: [
      {
        category: 'AllMetrics'
        enabled: true
      }
    ]
  }
}

// Deploy alert rules using the existing shared action group
module alerts 'alerts.bicep' = {
  name: 'nfl-gbsv-alerts-${resourceToken}'
  params: {
    applicationInsightsId: applicationInsights.id
    functionAppId: functionApp.id
    actionGroupId: alertActionGroupId
    location: location
    tags: tags
  }
}

// SQL Database for observation store migration (ALREADY DEPLOYED)
// Server: azsqlw4mvyt43ca5us, DB: gbsv-nfl-observations
// Entra admin: jb@greenbiercapital.com
// Function App connects as user-assigned identity azidw4mvyt43ca5us
// Key Vault secrets: sql-server-name, sql-database-name

// Reference existing SQL server (no changes to deployed resources)
resource sqlServer 'Microsoft.Sql/servers@2023-08-01-preview' existing = {
  name: 'azsqlw4mvyt43ca5us'
}

// Reference existing SQL database (no changes to deployed resources)
resource sqlDatabase 'Microsoft.Sql/servers/databases@2023-08-01-preview' existing = {
  parent: sqlServer
  name: 'gbsv-nfl-observations'
}

// Key Vault secrets for SQL connection (already deployed, included for reference)
resource sqlServerNameSecret 'Microsoft.KeyVault/vaults/secrets@2023-07-01' existing = {
  parent: keyVault
  name: 'sql-server-name'
}

resource sqlDatabaseNameSecret 'Microsoft.KeyVault/vaults/secrets@2023-07-01' existing = {
  parent: keyVault
  name: 'sql-database-name'
}

output functionAppName string = functionApp.name
output keyVaultName string = keyVault.name
output applicationInsightsName string = applicationInsights.name
output managedIdentityName string = identity.name
output storageAccountName string = storage.name
output actionGroupId string = alertActionGroupId
output sqlServerName string = sqlServer.name
output sqlDatabaseName string = sqlDatabase.name

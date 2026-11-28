// NFL batch image registry (Basic). Deployed by pipeline 12 before the image build.
// Owner-approved 2026-11-25 (Container Apps move for training and model runs).
targetScope = 'resourceGroup'

param location string = resourceGroup().location
@description('Pinned suffix shared with the live NFL stack (azfn/azst/azid<token>).')
@minLength(5)
param resourceToken string = 'w4mvyt43ca5us'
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

var acrPullRoleId = '7f951dda-4ed3-4680-a7ca-43fe172d538d'

// Existing workload identity (Functions + jobs): KV Secrets User, Blob Data Owner, SQL user.
resource identity 'Microsoft.ManagedIdentity/userAssignedIdentities@2023-01-31' existing = {
  name: 'azid${resourceToken}'
}

resource registry 'Microsoft.ContainerRegistry/registries@2023-07-01' = {
  name: 'azcr${resourceToken}'
  location: location
  tags: tags
  sku: {
    name: 'Basic'
  }
  properties: {
    adminUserEnabled: false
    publicNetworkAccess: 'Enabled'
  }
}

resource identityAcrPull 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(registry.id, identity.id, acrPullRoleId)
  scope: registry
  properties: {
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', acrPullRoleId)
    principalId: identity.properties.principalId
    principalType: 'ServicePrincipal'
  }
}

output registryName string = registry.name
output loginServer string = registry.properties.loginServer

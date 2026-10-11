targetScope = 'subscription'

@minLength(1)
@maxLength(64)
@description('Stable azd environment name used for deterministic resource names.')
param environmentName string

@allowed([
  'centralus'
  'eastus'
  'eastus2'
  'southcentralus'
])
@description('Subscription-policy-compliant Azure region.')
param location string = 'centralus'

@description('Dedicated resource group for all resource-group-capable workload assets.')
param resourceGroupName string = 'nfl_gbsv_v1.26_az_rg'

@description('Override for the name suffix to pin resource names to the live production stack.')
param resourceToken string = 'w4mvyt43ca5us'

@description('Explicit guard to prevent accidental creation of a second resource group or stack.')
param allowNewResourceGroup bool = false

@description('Existing action group resource ID for alert notifications. If empty, a new one is created.')
param alertActionGroupId string = '/subscriptions/3a1a4a94-45a5-4f7c-8ada-97978221052c/resourceGroups/dashboard-gbsv-main-rg/providers/Microsoft.Insights/actionGroups/FrontDoor-OnCall'

@description('Governance tag values required by subscription policy.')
param costCenter string = 'gbsv'
param workload string = 'nfl-predictions'
param owner string = 'jb@greenbiercapital.com'
param environment string = 'dev'

var _guardRg = (!allowNewResourceGroup && resourceGroupName != 'nfl_gbsv_v1.26_az_rg') 
  ? error('Refusing to create a new NFL stack. The live production RG is nfl_gbsv_v1.26_az_rg. Set allowNewResourceGroup=true to override.') 
  : true
var tags = {
  costCenter: costCenter
  workload: workload
  owner: owner
  environment: environment
  application: 'gbsv-nfl'
  version: '1.26'
  'managed-by': 'azd-bicep'
  repository: 'nfl_gbsv_AZDO'
  'data-classification': 'confidential'
  'azd-env-name': environmentName
}

resource rg 'Microsoft.Resources/resourceGroups@2024-03-01' = {
  name: resourceGroupName
  location: location
  tags: tags
}

module workloadResources 'resources.bicep' = {
  name: 'nfl-gbsv-${resourceToken}'
  scope: rg
  params: {
    environmentName: environmentName
    location: location
    tags: tags
    resourceToken: resourceToken
    alertActionGroupId: alertActionGroupId
  }
}

output AZURE_LOCATION string = location
output AZURE_RESOURCE_GROUP string = rg.name
output AZURE_SUBSCRIPTION_ID string = subscription().subscriptionId
output AZURE_TENANT_ID string = tenant().tenantId
output SERVICE_API_NAME string = workloadResources.outputs.functionAppName
output AZURE_FUNCTION_NAME string = workloadResources.outputs.functionAppName
output KEY_VAULT_NAME string = workloadResources.outputs.keyVaultName
output APPLICATIONINSIGHTS_NAME string = workloadResources.outputs.applicationInsightsName
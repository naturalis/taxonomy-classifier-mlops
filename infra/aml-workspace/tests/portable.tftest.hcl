mock_provider "azurerm" {
  mock_data "azurerm_client_config" {
    defaults = {
      tenant_id = "00000000-0000-0000-0000-000000000000"
    }
  }
  mock_data "azurerm_storage_account" {
    defaults = {
      id   = "/subscriptions/00000000-0000-0000-0000-000000000000/resourceGroups/consumer-rg/providers/Microsoft.Storage/storageAccounts/consumerdata"
      name = "consumerdata"
    }
  }
}
mock_provider "azapi" {}
mock_provider "random" {}

variables {
  subscription_id                 = "00000000-0000-0000-0000-000000000000"
  platform_admin_group_object_ids = ["00000000-0000-4000-8000-000000000001"]
  ml_engineer_group_object_ids    = ["00000000-0000-4000-8000-000000000002"]
  data_scientist_group_object_ids = ["00000000-0000-4000-8000-000000000003"]
}

run "external_storage_is_optional" {
  command = plan

  assert {
    condition     = length(data.azurerm_storage_account.projectdata) == 0 && length(azapi_resource.datastores) == 0
    error_message = "Fresh deployments must not use external storage accounts or datastores by default."
  }
}

run "consumer_storage_can_be_configured" {
  command = plan

  variables {
    projectdata_storage_accounts = [{
      projectdata_storage_account_name        = "consumerdata"
      projectdata_storage_resource_group_name = "consumer-rg"
    }]
    datastore_definitions = [{
      datastore_name  = "projectdata"
      filesystem_name = "reference"
      storage_account = "consumerdata"
    }]
  }

  assert {
    condition     = length(data.azurerm_storage_account.projectdata) == 1 && length(azapi_resource.datastores) == 1
    error_message = "Explicit consumer storage and datastore must be included in the plan."
  }
}

run "datastore_requires_configured_account" {
  command = plan

  variables {
    datastore_definitions = [{
      datastore_name  = "projectdata"
      filesystem_name = "reference"
      storage_account = "missingaccount"
    }]
  }

  expect_failures = [var.datastore_definitions]
}

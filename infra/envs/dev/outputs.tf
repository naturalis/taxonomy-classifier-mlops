output "resource_group_name" {
  description = "Resource group name"
  value       = module.aml_workspace.resource_group_name
}

output "ml_workspace_name" {
  description = "Azure ML workspace name"
  value       = module.aml_workspace.ml_workspace_name
}

output "ml_storage_account_name" {
  description = "Azure ML workspace storage account name"
  value       = module.aml_workspace.ml_storage_account_name
}

output "ml_container_registry_name" {
  description = "Azure Container Registry attached to the workspace"
  value       = module.aml_workspace.ml_container_registry_name
}

output "key_vault_name" {
  description = "Key Vault name"
  value       = module.aml_workspace.key_vault_name
}

output "aml_compute_clusters" {
  description = "Azure ML compute clusters created"
  value       = module.aml_workspace.aml_compute_clusters
}

output "datastore_names" {
  description = "AML datastore names created"
  value       = module.aml_workspace.datastore_names
}

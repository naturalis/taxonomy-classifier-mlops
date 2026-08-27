# Dev environment root: provisions an Azure ML workspace and dependencies via the
# reusable aml-workspace module. Non-forwarded module inputs use their module defaults.

module "aml_workspace" {
  source = "../../modules/aml-workspace"

  subscription_id     = var.subscription_id
  environment         = var.environment
  location            = var.location
  name_prefix         = var.name_prefix
  project             = var.project
  resource_group_name = var.resource_group_name

  platform_admin_group_object_ids = var.platform_admin_group_object_ids
  ml_engineer_group_object_ids    = var.ml_engineer_group_object_ids
  data_scientist_group_object_ids = var.data_scientist_group_object_ids

  aml_compute_clusters         = var.aml_compute_clusters
  external_data_storage_accounts = var.external_data_storage_accounts
  datastore_definitions        = var.datastore_definitions
}

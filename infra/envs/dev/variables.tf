# Root variables for the dev environment. These are forwarded to the aml-workspace module;
# validation of shapes and values lives in the module. Fill values via dev.tfvars (gitignored).

variable "subscription_id" {
  description = "Azure subscription ID where resources are created."
  type        = string
}

variable "environment" {
  description = "Environment name (2-6 lowercase alphanumeric characters)."
  type        = string
  default     = "dev"
}

variable "location" {
  description = "Azure region for resources."
  type        = string
  default     = "swedencentral"
}

variable "name_prefix" {
  description = "Short prefix for generated resource names."
  type        = string
  default     = "taxmlops"
}

variable "project" {
  description = "Project tag applied to all resources."
  type        = string
  default     = "taxonomy-classifier-mlops"
}

variable "resource_group_name" {
  description = "Optional resource group name; generated from name_prefix/environment when null."
  type        = string
  default     = null
}

variable "platform_admin_group_object_ids" {
  description = "Entra ID group object IDs granted platform-admin roles."
  type        = list(string)
}

variable "ml_engineer_group_object_ids" {
  description = "Entra ID group object IDs granted ML-engineer roles."
  type        = list(string)
}

variable "data_scientist_group_object_ids" {
  description = "Entra ID group object IDs granted data-scientist roles."
  type        = list(string)
}

variable "aml_compute_clusters" {
  description = "Azure ML compute clusters to create, keyed by Terraform identifier."
  type = map(object({
    name                     = string
    vm_size                  = string
    vm_priority              = string
    min_instances            = number
    max_instances            = number
    scale_down_idle_duration = string
  }))
  default = {}
}

variable "projectdata_storage_accounts" {
  description = "Pre-existing storage accounts to attach as datastores (consumer-supplied)."
  type = list(object({
    projectdata_storage_account_name        = string
    projectdata_storage_resource_group_name = string
  }))
  default = []
}

variable "datastore_definitions" {
  description = "AML datastore definitions targeting an attached storage account."
  type = list(object({
    datastore_name  = string
    filesystem_name = string
    storage_account = string
  }))
  default = []
}

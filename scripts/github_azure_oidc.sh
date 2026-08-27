#!/usr/bin/env bash
# Creates GitHub/Entra/OIDC resources using Azure CLI and GitHub CLI.
# Usage:
#   scripts/github_azure_oidc.sh [ENV_FILE]
# Example:
#   scripts/github_azure_oidc.sh .env.dev

set -euo pipefail

ENV_FILE="${1:-.env.dev}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [[ ! -f "$ENV_FILE" ]]; then
  echo "Missing env file '${ENV_FILE}'. Usage: $0 [ENV_FILE] (default: .env.dev)" >&2
  exit 1
fi

set -a
# shellcheck disable=SC1090
source "$ENV_FILE"
set +a

: "${SUBSCRIPTION_ID:?Missing SUBSCRIPTION_ID in ${ENV_FILE}}"
: "${GITHUB_OWNER:?Missing GITHUB_OWNER in ${ENV_FILE}}"
: "${GITHUB_REPOSITORY:?Missing GITHUB_REPOSITORY in ${ENV_FILE}}"
: "${BRANCHES:?Missing BRANCHES in ${ENV_FILE}}"
: "${ENVIRONMENT:?Missing ENVIRONMENT in ${ENV_FILE}}"
: "${APPLICATION_DISPLAY_NAME:?Missing APPLICATION_DISPLAY_NAME in ${ENV_FILE}}"
INCLUDE_PULL_REQUEST_SUBJECT="${INCLUDE_PULL_REQUEST_SUBJECT:-false}"
SECRET_SCOPE="${SECRET_SCOPE:-environment}"

if [[ "$SECRET_SCOPE" != "repo" && "$SECRET_SCOPE" != "environment" ]]; then
  echo "SECRET_SCOPE must be 'repo' or 'environment'." >&2
  exit 1
fi

az account set --subscription "$SUBSCRIPTION_ID"

APP_OBJECT_ID="${APP_OBJECT_ID:-}"
if [[ -z "$APP_OBJECT_ID" ]]; then
  APP_OBJECT_ID=$(az ad app list --display-name "$APPLICATION_DISPLAY_NAME" --query "[0].id" -o tsv)
fi

if [[ -z "$APP_OBJECT_ID" ]]; then
  APP_OBJECT_ID=$(az ad app create --display-name "$APPLICATION_DISPLAY_NAME" --query id -o tsv)
fi

APP_CLIENT_ID=$(az ad app show --id "$APP_OBJECT_ID" --query appId -o tsv)

SP_OBJECT_ID=$(az ad sp list --filter "appId eq '${APP_CLIENT_ID}'" --query "[0].id" -o tsv)
if [[ -z "$SP_OBJECT_ID" ]]; then
  az ad sp create --id "$APP_CLIENT_ID" >/dev/null
  SP_OBJECT_ID=$(az ad sp show --id "$APP_CLIENT_ID" --query id -o tsv)
fi

if [[ -n "$APPLICATION_DISPLAY_NAME" ]]; then
  SP_NAME_IN_USE=$(az ad sp list --display-name "$APPLICATION_DISPLAY_NAME" --query "[0].id" -o tsv)
  if [[ -z "$SP_NAME_IN_USE" || "$SP_NAME_IN_USE" == "$SP_OBJECT_ID" ]]; then
    az ad sp update --id "$SP_OBJECT_ID" --set displayName="$APPLICATION_DISPLAY_NAME" >/dev/null
  else
    echo "Service principal name '${APPLICATION_DISPLAY_NAME}' is already in use; leaving display name unchanged." >&2
  fi
fi

az role assignment create \
  --assignee-object-id "$SP_OBJECT_ID" \
  --assignee-principal-type ServicePrincipal \
  --role "Contributor" \
  --scope "/subscriptions/${SUBSCRIPTION_ID}" \
  --output none || true

TENANT_ID=$(az account show --query tenantId -o tsv)

existing_subjects=$(az ad app federated-credential list --id "$APP_OBJECT_ID" --query "[].subject" -o tsv || true)

create_federated_credential() {
  local name="$1"
  local subject="$2"
  local payload_file

  if echo "$existing_subjects" | grep -Fxq "$subject"; then
    return 0
  fi

  payload_file=$(mktemp)
  cat >"$payload_file" <<EOF
{
  "name": "${name}",
  "issuer": "https://token.actions.githubusercontent.com",
  "subject": "${subject}",
  "audiences": ["api://AzureADTokenExchange"]
}
EOF

  az ad app federated-credential create \
    --id "$APP_OBJECT_ID" \
    --parameters "@$payload_file" \
    --output none

  rm -f "$payload_file"
}

counter=1
IFS="," read -r -a branch_list <<<"$BRANCHES"
for branch in "${branch_list[@]}"; do
  branch="${branch//[[:space:]]/}"
  if [[ -z "$branch" ]]; then
    continue
  fi
  subject="repo:${GITHUB_OWNER}/${GITHUB_REPOSITORY}:ref:refs/heads/${branch}"
  name=$(printf "github-oidc-%03d" "$counter")
  create_federated_credential "$name" "$subject"
  counter=$((counter + 1))
done

IFS="," read -r -a env_list <<<"$ENVIRONMENT"
for env in "${env_list[@]}"; do
  env="${env//[[:space:]]/}"
  if [[ -z "$env" ]]; then
    continue
  fi
  subject="repo:${GITHUB_OWNER}/${GITHUB_REPOSITORY}:environment:${env}"
  name=$(printf "github-oidc-%03d" "$counter")
  create_federated_credential "$name" "$subject"
  counter=$((counter + 1))
done

if [[ "$INCLUDE_PULL_REQUEST_SUBJECT" == "true" ]]; then
  subject="repo:${GITHUB_OWNER}/${GITHUB_REPOSITORY}:pull_request"
  name=$(printf "github-oidc-%03d" "$counter")
  create_federated_credential "$name" "$subject"
fi

set_secret() {
  local scope="$1"
  local env="$2"
  local name="$3"
  local value="$4"

  if [[ "$scope" == "repo" ]]; then
    gh secret set "$name" \
      --repo "${GITHUB_OWNER}/${GITHUB_REPOSITORY}" \
      --body "$value" >/dev/null
  else
    gh secret set "$name" \
      --repo "${GITHUB_OWNER}/${GITHUB_REPOSITORY}" \
      --env "$env" \
      --body "$value" >/dev/null
  fi
}

for env in "${env_list[@]}"; do
  env="${env//[[:space:]]/}"
  if [[ -z "$env" ]]; then
    continue
  fi

  gh api -X PUT "/repos/${GITHUB_OWNER}/${GITHUB_REPOSITORY}/environments/${env}" \
    -H "Accept: application/vnd.github+json" \
    --input - >/dev/null <<EOF
{
  "deployment_branch_policy": {
    "protected_branches": false,
    "custom_branch_policies": true
  }
}
EOF

  existing_policies=$(gh api "/repos/${GITHUB_OWNER}/${GITHUB_REPOSITORY}/environments/${env}/deployment-branch-policies" \
    --jq '.branch_policies // [] | .[].name' 2>/dev/null || true)

  for branch in "${branch_list[@]}"; do
    branch="${branch//[[:space:]]/}"
    if [[ -z "$branch" ]]; then
      continue
    fi
    if ! echo "$existing_policies" | grep -Fxq "$branch"; then
      if ! gh api -X POST "/repos/${GITHUB_OWNER}/${GITHUB_REPOSITORY}/environments/${env}/deployment-branch-policies" \
        -f name="$branch" >/dev/null 2>&1; then
        echo "Failed to set deployment branch policy for env '${env}'." >&2
      fi
    fi
  done

  if [[ "$SECRET_SCOPE" == "repo" ]]; then
    set_secret "repo" "" "AZURE_CLIENT_ID" "$APP_CLIENT_ID"
    set_secret "repo" "" "AZURE_TENANT_ID" "$TENANT_ID"
    set_secret "repo" "" "AZURE_SUBSCRIPTION_ID" "$SUBSCRIPTION_ID"
  else
    set_secret "environment" "$env" "AZURE_CLIENT_ID" "$APP_CLIENT_ID"
    set_secret "environment" "$env" "AZURE_TENANT_ID" "$TENANT_ID"
    set_secret "environment" "$env" "AZURE_SUBSCRIPTION_ID" "$SUBSCRIPTION_ID"
  fi
done

echo "Done. App client id: ${APP_CLIENT_ID}"

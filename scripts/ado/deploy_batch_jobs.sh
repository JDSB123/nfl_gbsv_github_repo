#!/usr/bin/env bash
# Build the NFL batch image from the CI-validated release package and roll the two
# Container Apps Jobs (model runs, training) to it. Idempotent; runs on main after
# the Function App release is verified, so jobs and Functions share one revision.
#
# Dark by design: the jobs are manual-trigger and only start when the Functions
# setting NFL_BATCH_RUNNER=aca (default: function = in-process, unchanged).
set -euo pipefail

: "${AZURE_RESOURCE_GROUP:?AZURE_RESOURCE_GROUP must be set}"
: "${DEPLOYMENT_COMMIT_SHA:?DEPLOYMENT_COMMIT_SHA must be set}"
: "${FUNCTION_PACKAGE:?FUNCTION_PACKAGE must be set}"

allowed_rg="nfl_gbsv_v1.26_az_rg"
if [[ "$AZURE_RESOURCE_GROUP" != "$allowed_rg" ]]; then
  echo "ERROR: refusing to deploy batch jobs to '$AZURE_RESOURCE_GROUP'." >&2
  exit 1
fi
if [[ ! "$DEPLOYMENT_COMMIT_SHA" =~ ^[0-9a-f]{40}$ ]]; then
  echo "ERROR: DEPLOYMENT_COMMIT_SHA must be a full commit SHA." >&2
  exit 1
fi

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/../.." && pwd)"
token="${NFL_RESOURCE_TOKEN:-w4mvyt43ca5us}"
registry="azcr${token}"
repository="nfl-batch"

echo "Deploying registry (Basic) ..."
az deployment group create \
  --resource-group "$AZURE_RESOURCE_GROUP" \
  --name "nfl-aca-registry" \
  --template-file "$repo_root/infra/aca/registry.bicep" \
  --parameters resourceToken="$token" \
  --only-show-errors --output none

login_server="$(az acr show -n "$registry" --query loginServer -o tsv)"
image="${login_server}/${repository}:${DEPLOYMENT_COMMIT_SHA}"

if az acr manifest show-metadata --registry "$registry" \
    --name "${repository}:${DEPLOYMENT_COMMIT_SHA}" --only-show-errors >/dev/null 2>&1; then
  echo "Image ${repository}:${DEPLOYMENT_COMMIT_SHA} already in ${registry}; skipping build."
else
  context="$(mktemp -d)"
  trap 'rm -rf "$context"' EXIT
  # Exactly the validated runtime files plus release_manifest.json.
  python3 -m zipfile -e "$FUNCTION_PACKAGE" "$context"
  cp "$repo_root/infra/aca/Dockerfile" "$context/Dockerfile"
  echo "Building ${image} in ACR ..."
  az acr build \
    --registry "$registry" \
    --image "${repository}:${DEPLOYMENT_COMMIT_SHA}" \
    --platform linux/amd64 \
    --build-arg "SOURCE_REVISION=${DEPLOYMENT_COMMIT_SHA}" \
    --file "$context/Dockerfile" \
    --only-show-errors \
    "$context"
fi

# Stack B rollback switch for the jobs (ADR_RETIRE_STACK_B). Keep it equal to the
# Function App setting GBSV_NFL_STACK_B_ENABLED; anything but "true" means off.
stack_b_enabled="false"
if [[ "${GBSV_NFL_STACK_B_ENABLED:-}" == "true" ]]; then
  stack_b_enabled="true"
fi
echo "Deploying Container Apps environment and jobs on ${image} (stack B enabled: ${stack_b_enabled}) ..."
az deployment group create \
  --resource-group "$AZURE_RESOURCE_GROUP" \
  --name "nfl-aca-jobs" \
  --template-file "$repo_root/infra/aca/jobs.bicep" \
  --parameters resourceToken="$token" image="$image" sourceRevision="$DEPLOYMENT_COMMIT_SHA" \
    stackBEnabled="$stack_b_enabled" \
  --only-show-errors --output none

for kind in model train; do
  job="azcaj-${kind}-${token}"
  actual="$(az containerapp job show -g "$AZURE_RESOURCE_GROUP" -n "$job" \
    --query 'properties.template.containers[0].image' -o tsv)"
  if [[ "$actual" != "$image" ]]; then
    echo "ERROR: ${job} image is '${actual}', expected '${image}'." >&2
    exit 1
  fi
  echo "${job}: ${actual}"
done

# Keep the Basic registry small: retain the newest 10 tags.
az acr repository show-tags --name "$registry" --repository "$repository" \
  --orderby time_desc --query '[10:]' -o tsv --only-show-errors 2>/dev/null \
  | while read -r old_tag; do
      [[ -n "$old_tag" ]] || continue
      az acr repository delete --name "$registry" --image "${repository}:${old_tag}" \
        --yes --only-show-errors --output none || true
    done
echo "Batch jobs on ${DEPLOYMENT_COMMIT_SHA}."

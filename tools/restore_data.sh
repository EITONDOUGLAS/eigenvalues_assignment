#!/usr/bin/env bash
# Download the datasets and the large supply-chain model from this repo's Releases.
# Usage: bash tools/restore_data.sh
set -euo pipefail

# ---- edit these two lines after publishing the release -----------------------
REPO="YOUR_GITHUB_USER/Data-Analytics-Portfolio"
TAG="v1.0-data"
# -----------------------------------------------------------------------------

cd "$(dirname "$0")/.."
BASE="https://github.com/${REPO}/releases/download/${TAG}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

declare -A ASSETS=(
  [data-00-health.zip]="00-health-cardiovascular"
  [data-01-retail.zip]="01-retail-rfm-churn"
  [data-02-telecom.zip]="02-telecom-churn"
  [data-03-hr.zip]="03-hr-attrition"
  [data-04-fraud.zip]="04-finance-fraud"
  [data-05-marketing.zip]="05-marketing-campaign"
  [data-06-energy.zip]="06-energy-consumption"
  [data-07-education.zip]="07-education-dropout"
  [data-08-supplychain.zip]="08-supplychain-demand"
)

for asset in "${!ASSETS[@]}"; do
  project="${ASSETS[$asset]}"
  echo "==> $asset -> $project/data/"
  curl -fL --retry 3 -o "$TMP/$asset" "$BASE/$asset"
  unzip -oq "$TMP/$asset" -d "$project"
done

echo "==> demand_bundle.joblib -> 08-supplychain-demand/models/"
curl -fL --retry 3 -o "08-supplychain-demand/models/demand_bundle.joblib" \
  "$BASE/demand_bundle.joblib"

echo
echo "All data restored. Run a project with:"
echo "  streamlit run 00-health-cardiovascular/app.py"

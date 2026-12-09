#!/usr/bin/env bash
# Build the GitHub Release assets (run from anywhere).
# Output: /tmp/portfolio_release_assets/
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-/tmp/portfolio_release_assets}"
mkdir -p "$OUT"
cd "$ROOT"

declare -A ASSETS=(
  [data-00-health.zip]="00-health-cardiovascular/data"
  [data-01-retail.zip]="01-retail-rfm-churn/data"
  [data-02-telecom.zip]="02-telecom-churn/data"
  [data-03-hr.zip]="03-hr-attrition/data"
  [data-04-fraud.zip]="04-finance-fraud/data"
  [data-05-marketing.zip]="05-marketing-campaign/data"
  [data-06-energy.zip]="06-energy-consumption/data"
  [data-07-education.zip]="07-education-dropout/data"
  [data-08-supplychain.zip]="08-supplychain-demand/data"
)

for asset in "${!ASSETS[@]}"; do
  dir="${ASSETS[$asset]}"
  echo "==> $asset  ($dir)"
  ( cd "$(dirname "$dir")" && zip -qr "$OUT/$asset" "$(basename "$dir")" )
done

cp "08-supplychain-demand/models/demand_bundle.joblib" "$OUT/demand_bundle.joblib"

echo
ls -lh "$OUT"
echo "Upload everything in $OUT as assets of the v1.0-data release, then run tools/restore_data.sh"

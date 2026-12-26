#!/usr/bin/env bash
# Download the public IMaTS-McGill dataset and copy its processed files into Dataset/Data/.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp="$(mktemp -d)"
git clone --depth 1 https://github.com/IMaTS-McGill/Vehicle-CO2-emissions.git "$tmp/ds"
mkdir -p Dataset/Data
cp -R "$tmp/ds/Processed Data/." Dataset/Data/
rm -rf "$tmp"
echo "Copied $(find Dataset/Data -name '*.csv' | wc -l | tr -d ' ') CSV files into Dataset/Data/"

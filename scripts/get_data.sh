#!/usr/bin/env bash
# Downloads the 500 BSDS500 images (train 200, val 100, test 200) into data/.
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p data
tmp_dir="$(mktemp -d)"
trap 'rm -rf "${tmp_dir}"' EXIT

git clone --depth 1 https://github.com/BIDS/BSDS500 "${tmp_dir}/BSDS500"
for split in train test val; do
  cp "${tmp_dir}/BSDS500/BSDS500/data/images/${split}"/*.jpg data/
done
echo "data/ now holds $(ls data/*.jpg | wc -l | tr -d ' ') JPEG images"

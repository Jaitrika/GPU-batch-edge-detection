#!/usr/bin/env bash
# Fetches the data if missing, builds, and records proof of execution in
# results/: nvidia-smi, a full run per backend, a --verify run and samples.
set -euo pipefail
cd "$(dirname "$0")"

if ! ls data/*.jpg > /dev/null 2>&1; then
  scripts/get_data.sh
fi

make
mkdir -p results/samples output

nvidia-smi | tee results/nvidia_smi.txt

for backend in cuda npp; do
  bin/edge_batch --input data --output "output/${backend}" \
    --backend "${backend}" --csv "results/timings_${backend}.csv" \
    2>&1 | tee "results/run_${backend}.log"
done

bin/edge_batch --input data --output output/verify --verify \
  --csv results/timings_verify.csv 2>&1 | tee results/run_verify.log

# Five input/output pairs (first five images by name).
for path in $(ls data/*.jpg | head -n 5); do
  name="$(basename "${path}" .jpg)"
  cp "${path}" "results/samples/${name}.jpg"
  cp "output/cuda/${name}.png" "results/samples/${name}_edges_cuda.png"
  cp "output/npp/${name}.png" "results/samples/${name}_edges_npp.png"
done

echo "Done. Logs, timings and samples are in results/."

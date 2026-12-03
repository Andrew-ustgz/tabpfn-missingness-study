#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TABPFN_DISABLE_TELEMETRY=1 MPLBACKEND=Agg
mkdir -p results/extensions
trap 'code=$?; printf "{\"exit_code\":%s}\n" "$code" > results/extensions/pipeline_exit.json' EXIT
.env/bin/python -m pip freeze > results/extensions/requirements.lock.txt
.env/bin/python -u run_extensions.py

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TABPFN_DISABLE_TELEMETRY=1 MPLBACKEND=Agg
trap 'code=$?; printf "{\"exit_code\":%s}\n" "$code" > results/pipeline_exit.json' EXIT
mkdir -p results
nvidia-smi -q > results/gpu_hpc.txt
.env/bin/python -m pip freeze > requirements-hpc.lock.txt
printf 'DEVELOPMENT_STARTED\n'
.env/bin/python -u run_experiments.py --stage development
printf 'DEVELOPMENT_PASSED_MAIN_STARTED\n'
.env/bin/python -u run_experiments.py --stage main
.env/bin/python -u summarize_results.py
printf 'ALL_EXPERIMENTS_AND_REPORT_COMPLETE\n'

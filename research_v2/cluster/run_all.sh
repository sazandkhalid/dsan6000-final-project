#!/bin/bash
# Run ON the main instance after start_cluster.sh. Stops at the first failure.
set -eo pipefail
cd "$(dirname "$0")/../src"
mkdir -p ../logs/v2
PY="${PY:-$HOME/acled-venv/bin/python}"
run() { local log=$1; shift; echo "$(date +%T) start $log"; "$PY" -u "$@" > "../logs/v2/$log.log" 2>&1; echo "$(date +%T) done $log"; }
run features build_features.py
for c in 2 4 6; do run "scaling_$c" scaling.py "$c" 1; done
run tune tune.py
run experiments experiments.py
run mlflow mlflow_log.py
echo ALL DONE

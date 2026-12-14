#!/bin/bash
# Warm end-to-end A/B matrix (sequential: one GPU process at a time).
# Safe to re-run: scenarios with a result JSON in benchmarks/results are skipped.
# Usage: bash benchmarks/run_e2e_warm_matrix.sh
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 1
PY="${PYTHON:-python3}"
# Dev machine keeps vendored MLX/mflux in .deps; on a clean install set
# PYTHONPATH=. explicitly (and pip install mflux==0.24.0) to override.
export PYTHONPATH="${PYTHONPATH:-.deps:.}"
export TQDM_DISABLE=1
RESDIR="$ROOT/benchmarks/results"
mkdir -p "$RESDIR"

run() {
  backend=$1; scenario=$2; mode=$3
  out="$RESDIR/e2e_${backend}_${scenario}.json"
  if [ -f "$out" ]; then echo "SKIP $backend $scenario (already done)"; return; fi
  echo "===== $(date '+%H:%M:%S') START $backend/$scenario ====="
  $PY benchmarks/bench_e2e_warm.py --backend "$backend" --mode "$mode" \
      --scenarios "$scenario" --warmup 2 --runs 2 --out "$out" \
      2>&1 | tee "/tmp/e2e_${backend}_${scenario}.log"
  echo "===== $(date '+%H:%M:%S') DONE  $backend/$scenario ====="
}

# Tier A: anchor + edit + multi-reference + 2048 T2I (1536 T2I skipped by request)
run megaqwen t2i1024 all
run mflux    t2i1024 t2i
run megaqwen edit1x1024 all
run mflux    edit1x1024 edit
run megaqwen edit3x1024 all
run mflux    edit3x1024 edit
run megaqwen t2i2048 all
run mflux    t2i2048 t2i

# Tier B: 2048 edit with one / multiple reference images
run megaqwen edit1x2048 all
run mflux    edit1x2048 edit
run megaqwen edit3x2048 all
run mflux    edit3x2048 edit

echo "===== ALL DONE $(date '+%H:%M:%S') ====="

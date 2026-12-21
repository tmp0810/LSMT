#!/bin/bash
# Reproduce the 3DGS compression table: 4 scenes x {GHAP, exact MW2, LSMT G/G1D/B/B1D}, 10% of the Gaussians.
# Run from the repository root:   GS_REPO=/path/to/GHAP DATA=data/tandt_db bash experiments/gs_compression/reproduce.sh
# Set COMPRESS_ONLY=1 to skip fine-tuning (no 3DGS code base or images needed); METHODS / SCENES to run a subset.
set -e
HERE=experiments/gs_compression
OUT=${OUT:-results/gs_compression}
DATA=${DATA:-data/tandt_db}
mkdir -p "$OUT"
declare -A SRC=([truck]=tandt/truck [train]=tandt/train [playroom]=db/playroom [drjohnson]=db/drjohnson)

for s in ${SCENES:-truck train playroom drjohnson}; do
  IN=$HERE/pretrained/$s/point_cloud.ply
  run() {  # name, compress args...
    local name=$1; shift
    [ -f "$OUT/${s}_$name.ply" ] || python -m experiments.gs_compression.compress --input "$IN" --output "$OUT/${s}_$name.ply" "$@"
    if [ -z "$COMPRESS_ONLY" ] && [ ! -f "$OUT/${s}_${name}_ft/result.json" ]; then
      python -m experiments.gs_compression.finetune_eval --gs_repo "$GS_REPO" -s "$DATA/${SRC[$s]}" \
        --ply "$OUT/${s}_$name.ply" -m "$OUT/${s}_${name}_ft" --render_views 0 10 20
    fi
  }
  for m in ${METHODS:-lsmt_Mix lsmt_SMix lsmt_B lsmt_B1D exact ghap}; do
    case $m in
      lsmt_*) run $m --plan lifted --projection ${m#lsmt_} --level 0 ;;
      exact)  run exact --plan exact --level 10 ;;
      ghap)   run ghap --plan ghap --level 10 --ghap_repo "$GS_REPO" ;;
    esac
  done
done
python -m experiments.gs_compression.make_report --results "$OUT"

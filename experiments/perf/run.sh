#!/usr/bin/env bash
# Forward step-time sweep of Section 4 (Figure 3) on one GPU machine: every grid of each form on every
# multi-GPU world size the machine has (2, 4, 8), hydrostatic N<=960 also on one GPU; 100 steps, median
# of steps 21-100 (sweep.sh = job_gpu_sweep.sbatch without SLURM), one process per cell (REPS=1), one
# shared compile cache.  Rerunning resumes: cells with benchmark_timing.json are skipped.
# ARMS="forward" (default), "grad" or "forward grad": grad adds the gradient cost (Figure 4) of each
# hydrostatic grid (grad.sh) on the same bound inputs and caches; grad alone measures only hydrostatic grids.
# Inputs: the prepared stage-1 inputs of grid N are $PERF_WORK/outputs/data/prep_N<N> (one directory for both
# forms) or prep_N<N>_<h|nh>; see README.md for their preparation.
# Environment: ARMS, FORMS ("h nh"), GRIDS, WORLDS (default from the GPU count), SINGLE_MAX (960), REPS (1).
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd -P)
. "$K/env.sh" || exit 2
cd "$LIVE" || exit 2
D=$LIVE/outputs/data
PREFIX=pp${MODEL_COMMIT:0:7}
mkdir -p "$PERF_OUT/forward" "$PERF_ROOT/_not_uploaded/hycom"
[ -e "$PERF_ROOT/_not_uploaded/gebco_2026_n45_s-10_w95_e160.nc" ] || : > "$PERF_ROOT/_not_uploaded/gebco_2026_n45_s-10_w95_e160.nc"
exec 9>"$PERF_OUT/run.lock"; flock -n 9 || { echo "run.sh already running for $MODEL_COMMIT"; exit 0; }
ngpu=$(python3 -c 'import torch; print(torch.cuda.device_count())')
WORLDS=${WORLDS-$(for w in 2 4 8; do [ "$w" -le "$ngpu" ] && printf '%s ' $w; done)}
ARMS=${ARMS:-forward}
[ "$ARMS" = grad ] && FORMS=h
echo "RUN_START $(date -Is) model=$MODEL commit=$MODEL_COMMIT gpus=$ngpu worlds='$WORLDS' forms='${FORMS:-h nh}' arms='$ARMS'"
first=1
for form in ${FORMS:-h nh}; do
  name=hydrostatic; [ "$form" = nh ] && name=nonhydrostatic
  for N in ${GRIDS:-160 240 320 480 640 800 960 1120 1280 1320}; do
    src=prep_N${N}_${form}; [ -d "$D/$src" ] || src=prep_N$N
    [ -d "$D/$src/_pipeline_meta/model_input" ] || { echo "SKIP N$N $form: no prepared input $D/$src"; continue; }
    rid=${PREFIX}_N${N}_${form}
    rm -rf "${D:?}/${rid:?}"
    python3 "$K/bind.py" "$D/$src" "$D/$rid" "$PERF_CASES/iv_bench${N}_${form}.yaml" \
      || { echo "binding $rid from $src failed"; continue; }
    # Gradient first: sweep.sh drops the bound grid when its cells are done.
    [[ " $ARMS " == *" grad "* ]] && [ "$form" = h ] && WORLDS="$WORLDS" bash "$K/grad.sh" "$N" "$rid"
    if [[ " $ARMS " == *" forward "* ]]; then
      single=""; [ "$form" = h ] && [ "$N" -le "${SINGLE_MAX:-960}" ] && single=$N
      HYDRO=$name CASES_DIR=$PERF_CASES READINGS_ROOT=$PERF_OUT/forward READINGS_DIR=readings_$form RUN_PREFIX=$PREFIX \
        RUN_TAG=$(hostname | tail -c 9)-$form REPS=${REPS:-1} MAIN=$N SINGLE=$single WORLDS="$WORLDS" \
        PERF_PLATFORM=$first bash "$K/sweep.sh"
      first=0
    fi
  done
done
echo "RUN_END $(date -Is)"

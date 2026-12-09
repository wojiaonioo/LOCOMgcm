#!/usr/bin/env bash
# Gradient cost (Figure 4) of one bound hydrostatic grid on one, two and four GPUs; run.sh calls it for
# every hydrostatic grid when ARMS contains grad:  grad.sh <N> <bound run name under outputs/data>.
# Per cell grad_cost.py runs forward_fast, then value_grad (100 steps, a checkpoint every step, two
# windows, the second is the reading), with the switches arm_env.py derives from the accelerator registry.
# Readings: $PERF_OUT/gradient/n<N>-w<w>/{forward_fast,value_grad}/; a cell with DONE is skipped on rerun.
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd -P)
N=$1 rid=$2
OUT=$PERF_OUT/gradient
# Checkpoint store budget per rank, world:N:device_bytes:host_bytes.  The rows follow the measured
# footprint: working memory about 1240 B and checkpoints 64.3 B per cell and step, so a rank keeps
# min(its 100 checkpoints, about 65 GB less its working memory) on the device and the rest, at least
# 20 GB, in host memory (one-GPU N960 runs out of device memory).
CELLS=${GRAD_CELLS-"1:160:24e9:20e9 1:240:40e9:20e9 1:320:54e9:30e9 1:480:38e9:125e9 1:640:24e9:225e9 1:800:4e9:380e9 2:160:12e9:20e9 2:240:22e9:20e9 2:320:36e9:20e9 2:480:53e9:40e9 2:640:49e9:85e9 2:800:40e9:160e9 2:960:12e9:265e9 2:1120:8e9:370e9 4:160:6e9:20e9 4:240:10e9:20e9 4:320:17e9:20e9 4:480:37e9:20e9 4:640:54e9:20e9 4:800:47e9:55e9 4:960:39e9:105e9 4:1120:30e9:160e9 4:1280:19e9:230e9 4:1320:16e9:245e9"}
# Host checkpoints are page-locked and count against the container's memory limit; about 10 GB per
# rank more is the process itself (one-GPU N640: 221.3 GB peak for 212.5 GB of checkpoints).
limit=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null || echo max)
mkdir -p "$OUT"
for cell in $CELLS; do
  IFS=: read -r w n dev host <<<"$cell"
  [ "$n" = "$N" ] && [[ " $WORLDS 1 " == *" $w "* ]] || continue
  # GRAD_STEPS (default 100) shortens both modes' windows for grids whose 100 checkpoints do not fit.
  steps=${GRAD_STEPS:-100} id=n$N-w$w sfx=""; [ "$steps" = 100 ] || sfx=-s$steps; id=$id$sfx
  failed=$OUT/failed_w$w$sfx
  if [ -f "$OUT/$id/DONE" ]; then echo "SKIP $id $(cat "$OUT/$id/DONE")"; continue; fi
  # One world's cells run in ascending N; after a failure the larger grids of that world are skipped.
  if [ -f "$failed" ] && [ "$N" -gt "$(cat "$failed")" ]; then
    echo "SKIP $id: w$w failed at N$(cat "$failed")"; continue
  fi
  if [ "$limit" != max ] && awk "BEGIN{exit !($w * ($host + 10e9) > $limit)}"; then
    echo "SKIP $id: $w ranks x (host $host + 10e9) exceed the memory limit $limit"; continue
  fi
  rm -rf "${OUT:?}/${id:?}"; mkdir -p "$OUT/$id"
  echo "CELL_START $id $(date -Is) budgets=$dev/$host"
  rcs=""
  for mode in forward_fast value_grad; do
    arm=$OUT/$id/$mode/arm.sh start=$(date +%s)
    mkdir -p "$OUT/$id/$mode"
    python3 "$K/arm_env.py" $mode --world "$w" --model "$MODEL" > "$arm" 2> "$arm.err" \
      || { echo "arm_env $mode --world $w failed"; cat "$arm.err"; exit 7; }
    (
      set -a; source "$arm"; set +a
      [ "$w" = 1 ] && unset LOCOMGCM_NPX LOCOMGCM_NPY
      export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MAX_JOBS=4
      export TORCHINDUCTOR_CACHE_DIR=$PERF_SHARED_CACHE/inductor TORCH_EXTENSIONS_DIR=$PERF_SHARED_CACHE/extensions
      args=($mode --case "${PERF_CASES:-$MODEL/experiments/configs/cases/bench}/iv_bench${N}_h.yaml" --run-dir "$LIVE/outputs/data/$rid" --arm "$arm"
            --out-dir "$OUT/$id/$mode" --device-bytes "$dev" --host-bytes "$host" --steps "$steps")
      if [ "$w" -gt 1 ]; then
        python3 -m torch.distributed.run --standalone --nproc_per_node="$w" "$K/grad_cost.py" "${args[@]}"
      else
        python3 "$K/grad_cost.py" "${args[@]}"
      fi
    ) > "$OUT/$id/$mode/arm.log" 2>&1
    rc=$?; rcs="$rcs $mode=$rc"
    echo "ARM_END $id $mode rc=$rc seconds=$(( $(date +%s) - start )) $(date -Is)"
    [ "$rc" = 0 ] || grep -v "^LOCOMGCM_ACCEL\|^\[W" "$OUT/$id/$mode/arm.log" | tail -12
    grep -h "^HITS" "$OUT/$id/$mode/arm.log" | tail -1 | cut -c1-300
  done
  echo "rcs=$rcs" > "$OUT/$id/DONE"
  [[ "$rcs" == *"value_grad=0"* ]] || echo "$N" > "$failed"
  echo "CELL_END $id $rcs $(date -Is)"
done

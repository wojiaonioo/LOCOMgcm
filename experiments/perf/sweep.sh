#!/usr/bin/env bash
# Forward step-time sweep of Section 4 (Figure 3) without SLURM: the protocol of job_gpu_sweep.sbatch,
# run by run.sh.  Protocol: up to 3 fresh processes per cell (REPS); 100 steps, the median of the CUDA-event
# times of steps 21-100; the reading is benchmark_timing.json; running out of device memory writes OOM.txt
# and ends the cell's remaining repetitions; a hard failure of the first repetition skips the rest.
# derive_arm.py derives the all-on switch set from the accelerator registry, then
# LOCOMGCM_COMPILE_FULLGRAPH=0, and on one GPU LOCOMGCM_COMPILE_DYNAMIC=0.
#
# Differences from job_gpu_sweep.sbatch (no SLURM):
#   * cwd and input root are $LIVE (the work directory); the model is $MODEL, first on PYTHONPATH with
#     PYTHONSAFEPATH=1 (env.sh);
#   * readings go to $READINGS_ROOT/<READINGS_DIR> (default $PERF_OUT/forward/readings_<h|nh>), the
#     tag $RUN_TAG replaces the SLURM job id in log, switch-file and platform file names and in meta.txt;
#   * the platform record adds the cgroup memory and CPU limits, /dev/shm and the model commit
#     (PERF_PLATFORM=0 skips it);
#   * torchrun's master port starts at PERF_PORT_BASE+1;
#   * one Inductor cache and one extension directory for every cell ($PERF_SHARED_CACHE), kept across grids
#     and runs, so only the first cell of each kind compiles cold;
#   * env.txt also lists TORCH_EXTENSIONS_DIR, TORCHINDUCTOR_CACHE_DIR, CUDA_VISIBLE_DEVICES;
#   * prep_grid only checks the inputs bound by run.sh (no stage 1 preparation here);
#   * MAIN and SINGLE default to "160 960"; WORLDS (default "2 4") lists the multi-GPU world sizes; steps
#     stay 100, which the timing artifact requires.
set -uo pipefail

LIVE=${LIVE:?env.sh sets LIVE}
R=$LIVE
K=$(cd "$(dirname "$0")" && pwd -P)
HYDRO=${HYDRO:-hydrostatic}
RUN_PREFIX=${RUN_PREFIX:-pperf}
RUN_TAG=${RUN_TAG:-manual}
case "$RUN_PREFIX" in
  *[!A-Za-z0-9._-]*) echo "RUN_PREFIX must be a single run-name component" >&2; exit 2 ;;
esac
case "$HYDRO" in
  hydrostatic)    SUFFIX=h ;;
  nonhydrostatic) SUFFIX=nh ;;
  *) echo "HYDRO must be hydrostatic or nonhydrostatic: $HYDRO"; exit 1 ;;
esac
W=${READINGS_ROOT:-$PERF_OUT/forward}
EV=$W/${READINGS_DIR:-readings_$SUFFIX}; LOG=$EV/_logs; mkdir -p "$EV" "$LOG"
exec > >(tee -a "$LOG/sweep_${RUN_TAG}.out") 2>&1
CASES=${CASES_DIR:?CASES_DIR (the cases/ directory of this kit)}
DERIVE=$K/derive_arm.py
D=${DATA_ROOT:-$LIVE/outputs/data}
CACHE_ROOT=${PERF_CACHE_ROOT:-$W/_cache}
cd "$R" || { echo "cwd unavailable: $R"; exit 1; }
[ -f "${MODEL:-}/locomgcm/runner.py" ] || { echo "MODEL=${MODEL:-} is not a LOCOMgcm checkout"; exit 1; }
[ -f "$DERIVE" ] || { echo "missing $DERIVE"; exit 1; }
[ -d "$CASES" ] || { echo "missing $CASES"; exit 1; }

# -- switch files (two, kept with the run tag) ------------------------------------------------------
ARMD=$EV/_arms_${RUN_TAG}; mkdir -p "$ARMD"
# Clear inherited model switches; the path table, the external paths and the provenance are not switches.
clear_switches() {
  for v in $(env | grep -o '^LOCOMGCM_[A-Z0-9_]*' || true); do
    case $v in LOCOMGCM_ROOT|LOCOMGCM_PATHS|LOCOMGCM_PROVENANCE_*|LOCOMGCM_ERA5_DIR|LOCOMGCM_HYCOM_DIR|LOCOMGCM_GEBCO_FILE) ;;
      *) unset "$v" ;; esac
  done
}
clear_switches
CASE_TMPL="iv_bench%s_$SUFFIX"
RID_TMPL="${RUN_PREFIX}_N%s_$SUFFIX"
for dist in multi single; do
  python3 "$DERIVE" --grid latlon --hydro "$HYDRO" --dist "$dist" 2>"$ARMD/derive_$dist.err" \
    | grep -E '^(export |#)' > "$ARMD/arm_$dist.sh"
  [ "$(grep -c '^export' "$ARMD/arm_$dist.sh")" -ge 10 ] || { echo "derive_arm --dist $dist failed"; cat "$ARMD/derive_$dist.err"; exit 7; }
done

# -- platform record ---------------------------------------------------------------------------------
PLAT=$EV/_platform_${RUN_TAG}.txt
if [ "${PERF_PLATFORM:-1}" = 1 ]; then
{
  echo "node=$(hostname) job=$RUN_TAG date=$(date -Is) tree=$R"
  echo "model=$MODEL commit=${LOCOMGCM_PROVENANCE_COMMIT:-?} dirty=${LOCOMGCM_PROVENANCE_DIRTY:-?} cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-unset}"
  echo "hydro=$HYDRO case_tmpl=$CASE_TMPL rid_tmpl=$RID_TMPL readings=$EV"
  lscpu | grep -E "Model name|^CPU\(s\)|Socket\(s\)|Core\(s\) per socket|NUMA node\(s\)|Thread"
  free -g | head -2
  echo "--- cgroup ---"
  for f in /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory.high /sys/fs/cgroup/memory.swap.max /sys/fs/cgroup/cpu.max \
           /sys/fs/cgroup/memory/memory.limit_in_bytes /sys/fs/cgroup/cpu/cpu.cfs_quota_us /sys/fs/cgroup/cpu/cpu.cfs_period_us; do
    [ -r "$f" ] && echo "$f $(cat "$f")"
  done
  echo "nproc=$(nproc)"; df -h /dev/shm | tail -1
  nvidia-smi --query-gpu=index,name,memory.total,driver_version,pcie.link.gen.max,pcie.link.width.max --format=csv
  nvidia-smi topo -m 2>/dev/null | head -8
  python3 -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda,'nccl',torch.cuda.nccl.version())"
  grep -E "PRETTY_NAME" /etc/os-release
  echo "--- fs ---"; df -h "$LIVE" | tail -1
} > "$PLAT" 2>&1
cat "$PLAT"
fi

PORT=${PERF_PORT_BASE:-29800}
next_port() { PORT=$((PORT + 1)); echo $PORT; }
# One Inductor cache and one extension directory for every cell, kept across grids and runs, so only the
# first cell of each kind compiles cold.
cell_caches() { echo "${PERF_SHARED_CACHE:-$CACHE_ROOT}/inductor ${PERF_SHARED_CACHE:-$CACHE_ROOT}/extensions"; }

# run_one <world> <N> <tag>  -> output in $EV/<tag>/; returns 0 with a reading, 2 out of device memory, 1 hard failure
run_one() {
  local world=$1 N=$2 tag=$3
  local rid cfg keep
  rid=$(printf "$RID_TMPL" "$N"); cfg=$CASES/$(printf "$CASE_TMPL" "$N").yaml; keep=$EV/$tag
  local dist=multi; [ "$world" = 1 ] && dist=single
  mkdir -p "$keep"
  local log=$keep/stage2.log port; port=$(next_port)
  find "$D/$rid" -name benchmark_timing.json -delete 2>/dev/null
  rm -f "$D/$rid/_pipeline_meta/stage2_torch_run"/stage2_stdout*.log 2>/dev/null
  local t0; t0=$(date +%s.%N)
  (
    cd "$R"
    clear_switches
    unset LOCOMGCM_TIMING_ARTIFACT TORCH_LOGS TORCHDYNAMO_VERBOSE
    # shellcheck disable=SC1090
    source "$ARMD/arm_$dist.sh"
    export LOCOMGCM_COMPILE_FULLGRAPH=0                       # partitioned graphs, the production default
    [ "$world" = 1 ] && export LOCOMGCM_COMPILE_DYNAMIC=0     # static shapes, the one-GPU production default
    export LOCOMGCM_COMPILE_TARGET=model_step LOCOMGCM_NPX=$world LOCOMGCM_NPY=1
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    read -r TORCHINDUCTOR_CACHE_DIR TORCH_EXTENSIONS_DIR <<<"$(cell_caches "$rid" "$world")"
    export TORCHINDUCTOR_CACHE_DIR TORCH_EXTENSIONS_DIR
    export LOCOMGCM_TIMING_ARTIFACT=1
    env | grep -E '^(LOCOMGCM_|PYTORCH_CUDA|TORCH_EXTENSIONS_DIR|TORCHINDUCTOR_CACHE_DIR|CUDA_VISIBLE_DEVICES)' | sort > "$keep/env.txt"
    timeout --signal=KILL 7200 torchrun --nproc_per_node="$world" --nnodes=1 --master_port="$port" \
      -m experiments.pipeline_v2.run_pipeline \
      --config "$cfg" --run-id "$rid" --output "$D/" \
      --set "run.experiment_name=$rid" --set run.device=cuda \
      --set "time.steps=100" --stages 2
  ) > "$log" 2>&1
  local rc=$?; local t1; t1=$(date +%s.%N)
  cp "$D/$rid/_pipeline_meta/stage2_torch_run"/stage2_stdout*.log "$keep/" 2>/dev/null
  grep -h 'LOCOMGCM_ACCEL' "$log" | grep -o '"environment":"[A-Z0-9_]*"\|"ignition_state":"[a-z-]*"' \
    | paste - - | sort | uniq -c > "$keep/ignition.txt" 2>/dev/null
  local art; art=$(find "$D/$rid" -name benchmark_timing.json 2>/dev/null | head -1)
  [ -n "$art" ] && { cp "$art" "$keep/benchmark_timing.json"; rm -f "$art"; }
  local breaks=NA graphs=NA warm=NA first=NA warmup=NA
  if [ -s "$keep/benchmark_timing.json" ]; then
    read -r breaks graphs warm first warmup <<<"$(python3 - "$keep/benchmark_timing.json" <<'PY' 2>/dev/null
import json,sys
d=json.load(open(sys.argv[1])); c=d.get("switch_inventory",{}).get("compile",{})
s=d.get("samples",[]); wb=d.get("protocol",{}).get("warmup_boundary",20)
first=s[0]["cuda_event_seconds"] if s else "NA"
warmup=sum(x["cuda_event_seconds"] for x in s[:wb]) if s else "NA"
print(*("NA" if c.get(k) is None else c[k] for k in ("graph_break","unique_graphs","eager_warmup_steps")), first, warmup)
PY
)"
    breaks=${breaks:-NA}; graphs=${graphs:-NA}; warm=${warm:-NA}; first=${first:-NA}; warmup=${warmup:-NA}
  fi
  printf 'rc=%s\nwall_s=%s\nworld=%s\nN=%s\nhydro=%s\nsteps=100\nnode=%s\njob=%s\ngraph_break=%s\nunique_graphs=%s\neager_warmup_steps=%s\nfirst_advance_s=%s\nwarmup_total_s=%s\n' \
    "$rc" "$(awk "BEGIN{print $t1 - $t0}")" "$world" "$N" "$HYDRO" "$(hostname)" "$RUN_TAG" \
    "$breaks" "$graphs" "$warm" "$first" "$warmup" > "$keep/meta.txt"
  if [ -s "$keep/benchmark_timing.json" ]; then
    python3 - "$keep/benchmark_timing.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1])); t=d["timing"]; c=d.get("switch_inventory",{}).get("compile",{}); s=d.get("samples",[])
print(f"    median {t['median_cuda_event_seconds']*1000:9.2f} ms/step  first step {s[0]['cuda_event_seconds'] if s else float('nan'):7.1f} s"
      f"  peak_alloc={d.get('memory_record',{}).get('device_peak_allocated_bytes','?')}"
      f"  pin_schedule={c.get('pin_schedule','?')} fullgraph={c.get('fullgraph','?')} dynamic={c.get('dynamic','?')}"
      f"  breaks={c.get('graph_break','?')} graphs={c.get('unique_graphs','?')}")
PY
    return 0
  fi
  if grep -qE "OutOfMemoryError|CUDA out of memory" "$log"; then
    grep -m3 -E "OutOfMemoryError|CUDA out of memory" "$log" > "$keep/OOM.txt"
    echo "    out of device memory (capacity reading)"; return 2
  fi
  echo "    no timing artifact rc=$rc"; grep -n -m1 -A6 'torch._dynamo.exc\|Traceback\|Error' "$log" | head -12; return 1
}

prep_grid() {
  local N=$1 rid cfg
  rid=$(printf "$RID_TMPL" "$N"); cfg=$CASES/$(printf "$CASE_TMPL" "$N").yaml
  [ -f "$cfg" ] || { echo "missing case $cfg"; return 1; }
  [ -d "$D/$rid/_pipeline_meta/model_input" ] && return 0
  echo "  no bound input $D/$rid (run.sh binds it first)"; return 1
}

drop_grid() {
  local N=$1 rid; rid=$(printf "$RID_TMPL" "$N")
  rm -rf "${D:?}/${rid:?}"
}

# sweep_grid <world> <N>: up to REPS repetitions; returns 0 with at least one reading, 2 out of device memory, 1 hard failure
sweep_grid() {
  local world=$1 N=$2 got=1 rep rc tag
  for rep in 1 2 3; do
    [ "$rep" -le "$REPS" ] || break
    tag="w${world}_N${N}_r${rep}"
    if [ -s "$EV/$tag/benchmark_timing.json" ]; then echo "  [have] $tag"; got=0; continue; fi
    if [ -s "$EV/$tag/OOM.txt" ]; then echo "  [have OOM] $tag"; return 2; fi
    echo "  -- $tag $(date +%H:%M:%S) --"
    run_one "$world" "$N" "$tag"; rc=$?
    [ "$rc" = 0 ] && got=0
    [ "$rc" = 2 ] && return 2
    [ "$rc" = 1 ] && [ "$got" = 1 ] && return 1
  done
  return $got
}

REPS=${REPS:-3}
# `${x-default}`: an explicitly empty value skips that part.
MAIN=${MAIN-"160 960"}
SINGLE=${SINGLE-"160 960"}
in_list() { case " $2 " in *" $1 "*) return 0;; *) return 1;; esac; }

echo "=== perf sweep ($HYDRO) start $(date -Is) tree=$R tag=$RUN_TAG gpus=${CUDA_VISIBLE_DEVICES:-unset} ==="
for N in $MAIN; do
  echo; echo "################ N=$N $(date +%H:%M:%S) ################"
  prep_grid "$N" || continue
  in_list "$N" "$SINGLE" && sweep_grid 1 "$N"
  for w in ${WORLDS-2 4}; do sweep_grid "$w" "$N"; done
  du -sh "$D/$(printf "$RID_TMPL" "$N")" 2>/dev/null; drop_grid "$N"
done

echo; echo "=== perf sweep ($HYDRO) done $(date -Is) ==="
ls "$EV" | tr '\n' ' '; echo

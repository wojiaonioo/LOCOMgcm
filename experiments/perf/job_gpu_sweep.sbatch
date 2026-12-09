#!/usr/bin/env bash
# LOCOMgcm step time against grid size on one and two GPUs (hydrostatic or nonhydrostatic), SLURM version
# of the forward sweep of Section 4; sweep.sh is the same protocol without SLURM.
#
#   * cases: cases/iv_bench<N>_{h,nh}.yaml of this kit (CASES_DIR selects another directory);
#   * the first step (with compilation) and the warm-up seconds are recorded separately in meta.txt; the
#     steady-state median excludes them;
#   * readings go to $PERF_WORK/readings/sweep/readings_<h|nh>/.
# Protocol: 3 fresh processes per cell; 100 steps, the median of the CUDA-event times of steps 21-100; the
#   reading is the artifact benchmark_timing.json, not the exit code; running out of device memory writes
#   OOM.txt and ends the cell's remaining repetitions (a capacity reading); a hard failure of the first
#   repetition (no artifact and no out-of-memory) skips the rest.
# Switches: derive_arm.py derives the all-on set from the accelerator registry, then
#   LOCOMGCM_COMPILE_FULLGRAPH=0 (partitioned graphs, the production default), and on one GPU
#   LOCOMGCM_COMPILE_DYNAMIC=0 (static shapes, the production default).  Nonhydrostatic: HYDRO=nonhydrostatic.
# Submission (resources on the command line; set LOCOMGCM_ROOT, PERF_WORK and the external paths of env.sh):
#   sbatch -p <gpu partition> --gres=gpu:2 --exclusive -c 24 --mem=480G --time=10:00:00 \
#     --export=ALL,HYDRO=hydrostatic experiments/perf/job_gpu_sweep.sbatch
# When remeasuring, set both READINGS_DIR and RUN_PREFIX: the first separates readings and logs, the second
# run directories and compile caches.
set -uo pipefail

K=${PERF_KIT:-${SLURM_SUBMIT_DIR:-$PWD}/experiments/perf}
[ -f "$K/env.sh" ] || K=$(cd "$(dirname "$0")" && pwd -P)
. "$K/env.sh" || exit 2
R=$LIVE
HYDRO=${HYDRO:-hydrostatic}
RUN_PREFIX=${RUN_PREFIX:-pperf}
case "$RUN_PREFIX" in
  *[!A-Za-z0-9._-]*) echo "RUN_PREFIX must be a single run-name component" >&2; exit 2 ;;
esac
case "$HYDRO" in
  hydrostatic)    SUFFIX=h ;;
  nonhydrostatic) SUFFIX=nh ;;
  *) echo "HYDRO must be hydrostatic or nonhydrostatic: $HYDRO"; exit 1 ;;
esac
W=$LIVE/readings/sweep
EV=$W/${READINGS_DIR:-readings_$SUFFIX}; LOG=$EV/_logs; mkdir -p "$EV" "$LOG"
exec > >(tee -a "$LOG/sweep_${SLURM_JOB_ID:-manual}.out") 2>&1
CASES=${CASES_DIR:-${PERF_CASES:-$MODEL/experiments/configs/cases/bench}}
DERIVE=$K/derive_arm.py
D=$LIVE/outputs/data
mkdir -p "$PERF_ROOT/_not_uploaded/hycom"
[ -e "$PERF_ROOT/_not_uploaded/gebco_2026_n45_s-10_w95_e160.nc" ] || : > "$PERF_ROOT/_not_uploaded/gebco_2026_n45_s-10_w95_e160.nc"
cd "$R" || { echo "cwd unavailable: $R"; exit 1; }
[ -f "${MODEL:-}/locomgcm/runner.py" ] || { echo "MODEL=${MODEL:-} is not a LOCOMgcm checkout"; exit 1; }
[ -f "$DERIVE" ] || { echo "missing $DERIVE"; exit 1; }
[ -d "$CASES" ] || { echo "missing $CASES"; exit 1; }

# -- switch files (two, kept with the job id) --------------------------------------------------------
ARMD=$EV/_arms_${SLURM_JOB_ID:-manual}; mkdir -p "$ARMD"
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
PLAT=$EV/_platform_${SLURM_JOB_ID:-manual}.txt
{
  echo "node=$(hostname) job=${SLURM_JOB_ID:-none} date=$(date -Is) tree=$R"
  echo "model=$MODEL commit=${LOCOMGCM_PROVENANCE_COMMIT:-?}"
  echo "hydro=$HYDRO case_tmpl=$CASE_TMPL rid_tmpl=$RID_TMPL readings=$EV"
  lscpu | grep -E "Model name|^CPU\(s\)|Socket\(s\)|Core\(s\) per socket|NUMA node\(s\)|Thread"
  free -g | head -2
  nvidia-smi --query-gpu=index,name,memory.total,driver_version,pcie.link.gen.max,pcie.link.width.max --format=csv
  nvidia-smi topo -m 2>/dev/null | head -6
  python3 -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda,'nccl',torch.cuda.nccl.version())"
  grep -E "PRETTY_NAME" /etc/os-release
  echo "--- fs ---"; df -h "$LIVE" | tail -1
} > "$PLAT" 2>&1
cat "$PLAT"

PORT=29800
next_port() { PORT=$((PORT + 1)); echo $PORT; }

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
    # One Inductor cache per (run, world), removed by drop_grid: repetition 1 compiles cold, repetitions 2
    # and 3 start from a warm cache (Dynamo tracing only); cold compile seconds come only from repetition 1.
    # SHARED_CACHE: when set, every cell shares this one cache directory and it is kept, so first-step
    # seconds are not cold-compile readings; unset, every cell compiles cold.
    export TORCHINDUCTOR_CACHE_DIR=${SHARED_CACHE:-$LIVE/outputs/inductor_${rid}_w${world}}
    export LOCOMGCM_TIMING_ARTIFACT=1
    env | grep -E '^(LOCOMGCM_|PYTORCH_CUDA)' | sort > "$keep/env.txt"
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
    "$rc" "$(echo "$t1 - $t0" | bc)" "$world" "$N" "$HYDRO" "$(hostname)" "${SLURM_JOB_ID:-none}" \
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

# Stage 1a and 1b of the pipeline prepare the inputs of grid N from HYCOM, ERA5 and GEBCO (real paths needed).
prep_grid() {
  local N=$1 rid cfg
  rid=$(printf "$RID_TMPL" "$N"); cfg=$CASES/$(printf "$CASE_TMPL" "$N").yaml
  [ -f "$cfg" ] || { echo "missing case $cfg"; return 1; }
  [ -d "$D/$rid/_pipeline_meta/model_input" ] && return 0
  echo "  -- prep N=$N $(date +%H:%M:%S) --"
  rm -rf "${D:?}/${rid:?}"
  timeout --signal=KILL 5400 python3 -m experiments.pipeline_v2.run_pipeline \
    --config "$cfg" --run-id "$rid" --output "$D/" \
    --set "run.experiment_name=$rid" --set run.device=cuda \
    --set "time.steps=100" --stages 1a,1b > "$LOG/prep_N${N}.txt" 2>&1
  [ -d "$D/$rid/_pipeline_meta/model_input" ] || { echo "  prep N=$N failed"; tail -12 "$LOG/prep_N${N}.txt"; rm -rf "${D:?}/${rid:?}"; return 1; }
}

drop_grid() {
  local N=$1 rid; rid=$(printf "$RID_TMPL" "$N")
  rm -rf "${D:?}/${rid:?}"
  [ -n "${SHARED_CACHE:-}" ] || rm -rf "$LIVE/outputs/inductor_${rid}_w1" "$LIVE/outputs/inductor_${rid}_w2"
}

# sweep_grid <world> <N>: 3 repetitions; returns 0 with at least one reading, 2 out of device memory, 1 hard failure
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
MAIN=${MAIN-"160 240 320 480 640 800 960 1120 1280 1320"}
SINGLE=${SINGLE-"160 240 320 480 640 800 960"}
in_list() { case " $2 " in *" $1 "*) return 0;; *) return 1;; esac; }

echo "=== perf sweep ($HYDRO) start $(date -Is) tree=$R ==="
for N in $MAIN; do
  echo; echo "################ N=$N $(date +%H:%M:%S) ################"
  prep_grid "$N" || continue
  in_list "$N" "$SINGLE" && sweep_grid 1 "$N"
  sweep_grid 2 "$N"
  du -sh "$D/$(printf "$RID_TMPL" "$N")" 2>/dev/null; drop_grid "$N"
done

echo; echo "=== perf sweep ($HYDRO) done $(date -Is) ==="
ls "$EV" | tr '\n' ' '; echo

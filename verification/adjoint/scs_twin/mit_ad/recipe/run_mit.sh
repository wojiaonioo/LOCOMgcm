#!/usr/bin/env bash
# Stage and run one MITgcm run of the comparison, then write RUN_DIR/j.json.
#   run_mit.sh NAME EXE STEPS XX [KEEP]
#   EXE   adfwd  forward executable of the adjoint build ($MA_WORK/build_ad/build/mitgcmuv)
#         adj    Tapenade adjoint of the same build (mitgcmuv_tap_adj)
#         n0     the twin's own forward rebuilt ($MA_WORK/build_n0/build/mitgcmuv), twin namelists
#   STEPS 432 (the three-day window of Table 1) or 144
#   XX    init                 doInitXX=.TRUE. (zero controls; adjoint runs)
#         zero                 doInitXX=.FALSE., xx files of zeros (forward base runs)
#         SEED:SIGNED_H        doInitXX=.FALSE., xx = SIGNED_H * d(SEED) (perturbed runs)
#         none                 n0 (no adjoint packages)
#   KEEP  keep (default) or slim: slim deletes the snapshot and xx files after j.json is written
# The input set is $MA_WORK/input (mit_adjoint_tools.py stage-input); MA_INPUT and MA_RUNS select another
# input set and run directory.  Namelist edits are made with exact-line checks; every staged file is
# listed against the input in RUN_DIR/provenance.txt.
set -euo pipefail
: "${SLURM_JOB_ID:?Model runs require a compute allocation}"
here=$(cd "$(dirname "$0")" && pwd)
source "$here/env.sh"
name=${1:?name}; mode=${2:?exe}; steps=${3:?steps}; xx=${4:?xx}; keep=${5:-keep}
case "$mode" in
  adfwd) exe=mitgcmuv;         exe_path=$MA_WORK/build_ad/build/mitgcmuv ;;
  adj)   exe=mitgcmuv_tap_adj; exe_path=$MA_WORK/build_ad/build/mitgcmuv_tap_adj ;;
  n0)    exe=mitgcmuv;         exe_path=$MA_WORK/build_n0/build/mitgcmuv ;;
  *) echo "exe must be adfwd, adj or n0"; exit 2 ;;
esac
[ -x "$exe_path" ] || { echo "missing $exe_path"; exit 2; }
inp=${MA_INPUT:-$MA_WORK/input}
rd=${MA_RUNS:-$MA_WORK/runs}/$name
[ ! -e "$rd" ] || { echo "Refuse to overwrite $rd"; exit 2; }
mkdir -p "$rd"
for f in "$inp"/*; do
  b=$(basename "$f")
  case "$b" in
    *.bin|*.meta) ln -s "$(readlink -f "$f")" "$rd/$b" ;;
    stage_input.json) ;;
    *) cp "$f" "$rd/$b" ;;
  esac
done
ln -s "$exe_path" "$rd/$exe"

endt=$((steps * 600))
edit() {  # edit FILE OLD NEW: replace one exact line, which must occur once
  [ "$(grep -cxF -- "$2" "$1")" = 1 ] || { echo "$1: line '$2' not found once"; exit 2; }
  awk -v o="$2" -v n="$3" '$0 == o {print n; next} {print}' "$1" > "$1.tmp" && mv "$1.tmp" "$1"
}
edit "$rd/data" ' endTime=691200.0,' " endTime=${endt}.0,"
edit "$rd/data" ' dumpFreq=21600.0,' " dumpFreq=${endt}.0,"
if [ "$mode" != n0 ]; then
  # MITgcm refuses the implicit vertical advection of momentum in an adjoint build.
  edit "$rd/data" ' momImplVertAdv=.TRUE.,' ' momImplVertAdv=.FALSE.,'
  # awk -v turns the two-character \n into newlines
  edit "$rd/data.pkg" ' useDiagnostics=.TRUE.,' ' useDiagnostics=.FALSE.,\n useCTRL=.TRUE.,\n useAUTODIFF=.TRUE.,\n useGrdchk=.FALSE.,'
  # Adjoint namelists of ../runtime/adjoint/; forward runs read the control files instead of zero controls.
  for f in data.ctrl data.cost data.optim data.autodiff; do cp "$MA_HERE/runtime/adjoint/$f" "$rd/$f"; done
  case "$xx" in init) ;; *) edit "$rd/data.ctrl" ' doInitXX=.TRUE.,' ' doInitXX=.FALSE.,' ;; esac
  "$MA_PY" -c "import numpy as np,sys; np.ones((41,152,160),'>f8').tofile(sys.argv[1])" "$rd/ones_64b.bin"
  case "$xx" in
    init) ;;
    # control files on the grid of a run of this configuration (same mesh)
    zero) "$MA_PY" "$here/mit_adjoint_tools.py" write-xx "$MA_GRID_RUN" 0 0.0 "$rd" ;;
    *:*)  "$MA_PY" "$here/mit_adjoint_tools.py" write-xx "$MA_GRID_RUN" "${xx%%:*}" "${xx#*:}" "$rd" ;;
    *) echo "bad XX $xx"; exit 2 ;;
  esac
else
  [ "$xx" = none ] || { echo "n0 takes XX=none"; exit 2; }
fi

{
  echo "run_name  $name"; echo "slurm_job $SLURM_JOB_ID"; echo "host      $(hostname)"
  echo "mode      $mode ($exe)  steps $steps  xx $xx"; echo "exe_path  $exe_path"
  echo "mit_tree  $MA_MIT_ROOT at $(git -C "$MA_MIT_ROOT" rev-parse HEAD)"; ls -l "$exe_path"
  echo "--- data against the input ---"; diff "$inp/data" "$rd/data" || true
  echo "--- data.pkg against the input ---"; diff "$inp/data.pkg" "$rd/data.pkg" || true
  echo "--- staged names ---"; ls -l "$rd"
} > "$rd/provenance.txt" 2>&1

cd "$rd"
[ -z "${MITGCM_MPI_ENV:-}" ] || source "$MITGCM_MPI_ENV"
t0=$(date +%s.%N)
# peak summed RSS of the ranks (SLURM accounting misses the mpirun children), sampled every 5 s
# (the ranks of this run: own processes named like the executable, first 15 characters as in comm, whose cwd is $rd)
( set +e +o pipefail; peak=0
  while :; do
    r=0
    for p in $(pgrep -u "$(id -u)" -x "${exe:0:15}"); do
      [ "$(readlink "/proc/$p/cwd" 2>/dev/null)" = "$rd" ] || continue
      v=$(awk '/^VmRSS:/ {print $2}' "/proc/$p/status" 2>/dev/null); r=$((r + ${v:-0}))
    done
    [ "$r" -gt "$peak" ] && { peak=$r; echo "$peak" > rss_peak_kb.txt; }
    sleep 5
  done ) &
sampler=$!
set +e
"$MA_MPIRUN" -np "$MA_NPROCS" --oversubscribe --bind-to core --map-by core "./$exe" > run.out 2> mpirun.err
rc=$?
kill "$sampler" 2>/dev/null; wait "$sampler" 2>/dev/null
set -e
t1=$(date +%s.%N)
printf 'mpirun_rc %s\nwall_seconds %s\n' "$rc" "$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.1f", b-a}')" > timing.txt
status=FAILED
grep -q 'PROGRAM MAIN: Execution ended Normally' STDOUT.0000 2>/dev/null && status=OK
echo "[$name] mpirun rc=$rc status=$status wall=$(sed -n 's/^wall_seconds //p' timing.txt) s"
[ "$status" = OK ] || { tail -30 STDOUT.0000 2>/dev/null || true; tail -10 STDERR.0000 2>/dev/null || true; tail -10 mpirun.err || true; }
"$MA_PY" "$here/mit_adjoint_tools.py" j "$rd" "$steps" "$status" || true
if [ "$keep" = slim ]; then
  rm -f "$rd"/[TSUVW].*.data "$rd"/[TSUVW].*.meta "$rd"/Eta.*.data "$rd"/Eta.*.meta "$rd"/PH*.0*.data \
        "$rd"/PH*.0*.meta "$rd"/xx_*.data "$rd"/ones_64b.bin
fi
[ "$status" = OK ]

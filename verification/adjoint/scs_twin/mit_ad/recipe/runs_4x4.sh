#!/usr/bin/env bash
# Runs of the 4 x 4 reference build for the three-day twin window starting 2021-12-27 (432 steps):
# fwd_base, forward cost check against the 5x8 fwd_base, forward field comparison, then the adjoint.
# Requires build_4x4.sh and the 5x8 runs fwd_base and its input set (see ../README.md).
#   bash recipe/runs_4x4.sh            (inside a compute allocation)
set -uo pipefail
: "${SLURM_JOB_ID:?needs a compute allocation}"
here=$(cd "$(dirname "$0")" && pwd)
export MA_LAYOUT=4x4
source "$here/env.sh"
MA_PAIR_PY=${MA_PAIR_PY:-$here/pair_tools.py}
log() { echo "=== $(date -Is) $*"; }

case_=C1 steps=432 inp=$MA_R2/input ref=$MA_R2/runs/fwd_base
export MA_INPUT=$inp MA_RUNS=$MA_WORK/$case_/runs
chk=$MA_WORK/$case_/check
mkdir -p "$MA_RUNS" "$chk"
log "$case_ fwd_base steps=$steps input=$inp"
bash "$here/run_mit.sh" fwd_base adfwd "$steps" zero keep || { echo "CONFIGURATION_FAILURE $case_ fwd_base"; exit 4; }
"$MA_PY" "$MA_PAIR_PY" jgate "$MA_RUNS/fwd_base/j.json" "$ref/j.json" "$chk/jgate.json"
jgate_rc=$?
"$MA_PY" "$here/mit_adjoint_tools.py" cmp-runs "$MA_RUNS/fwd_base" "$ref" "$steps" "$chk/fwd_4x4_vs_5x8.json"
rm -f "${MA_RUNS:?}"/fwd_base/[TSUVW].*.data "${MA_RUNS:?}"/fwd_base/Eta.*.data "${MA_RUNS:?}"/fwd_base/PH*.0*.data \
      "${MA_RUNS:?}"/fwd_base/xx_*.data "${MA_RUNS:?}"/fwd_base/ones_64b.bin
if [ "$jgate_rc" != 0 ]; then
  echo "JGATE_FAIL $case_ (see $chk/jgate.json)"
  echo "STOP: the 4x4 forward J differs from the 5x8 J"; exit 5
fi
log "$case_ adj steps=$steps"
bash "$here/run_mit.sh" adj adj "$steps" init slim
echo "$case_ adj rc=$? wall $(sed -n 's/^wall_seconds //p' "$MA_RUNS/adj/timing.txt") s peak_rss_kb $(cat "$MA_RUNS/adj/rss_peak_kb.txt" 2>/dev/null)"
log "runs done"

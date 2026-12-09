#!/usr/bin/env bash
# One window of the native adjoint: build and run a window of N steps (N = 3600 for the 50-day
# comparison of Table A4).  The window length cannot be a runtime setting: the cost window
# (CS32_COST_WINDOW.h) is a compile-time constant, so every window length builds its own executable,
# which also checks whether the binomial checkpointing holds at that length.
#
# The cost averages iterations 1..N, matching the LOCOMgcm driver's objective over every step of the
# window, so the two objectives are the same quantity.
#   run_mit_rung.sh STEPS OUTPUT_ROOT
set -euo pipefail
: "${SLURM_JOB_ID:?compute allocation required}"
here=$(cd "$(dirname "$0")" && pwd)
source "$here/paths.sh"
steps=${1:?usage: run_mit_rung.sh STEPS OUTPUT_ROOT}
root=${2:?usage: run_mit_rung.sh STEPS OUTPUT_ROOT}
mkdir -p "$root"; root=$(cd "$root" && pwd)
py=$CS32_PYTHON

out=$root/w$steps
bash "$here/build.sh" "$out" 1 "$steps"
echo "BINOMIAL in generated adjoint: $(grep -c 'ADBINOMIAL' "$out/build/the_main_loop_b.f" || true)"

run=$out/run
"$py" "$here/setup_run.py" --build "$out/build" --out "$run" \
  --grid-dir "$CS32_GRID_DIR" --ocean-dir "$CS32_INPUT_DIR" --mit-ad-root "$CS32_MIT_ROOT" \
  --steps "$steps" --adjoint

source "$here/env.sh"
(cd "$run" && /usr/bin/time -v ./mitgcmuv_tap_adj > stdout.txt 2> resource.txt) || echo "run exited $?"

echo "===== window $steps ====="
grep -c 'Execution ended Normally' "$run/stdout.txt" 2>/dev/null |
  sed 's/^/ended-normally: /' || echo 'ended-normally: 0'
grep -aE 'global fc *=' "$run/stdout.txt" 2>/dev/null | tail -2 || true
grep -E 'Maximum resident|Elapsed \(wall' "$run/resource.txt" 2>/dev/null | tr -s ' ' || true
# Report non-finite adjoint output rather than assuming the native run is healthy because it exited.
"$py" - "$run" <<'EOP' || true
import sys, pathlib, numpy as np
run = pathlib.Path(sys.argv[1])
for f in sorted(run.glob('adxx_*.data')):
    a = np.fromfile(f, dtype='>f8')          # MITgcm writes big-endian
    finite = np.isfinite(a)
    print(f'{f.name}: n={a.size} nan={int(np.isnan(a).sum())} '
          f'inf={int(np.isinf(a).sum())} '
          f'max_abs_finite={float(np.abs(a[finite]).max()) if finite.any() else None}')
EOP

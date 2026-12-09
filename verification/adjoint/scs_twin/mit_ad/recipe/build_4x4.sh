#!/usr/bin/env bash
# Reference build of Table 1: the 5x8 adjoint build's code/ and optfile with 4 x 4 tiles in SIZE.h,
# genmake2 -mpi -tap as build.sh.  Requires the 5x8 build of build.sh.  Gate G1 at the end: only
# SIZE.h differs (four lines), the optfile and the compile flags are identical.
#   bash recipe/build_4x4.sh            (inside a compute allocation)
set -euo pipefail
: "${SLURM_JOB_ID:?Build requires a compute allocation}"
here=$(cd "$(dirname "$0")" && pwd)
export MA_LAYOUT=4x4
source "$here/env.sh"
echo "build job=$SLURM_JOB_ID node=$(hostname) start=$(date -Is)"
pin=$(git -C "$MA_MIT_ROOT" rev-parse HEAD)
[ "$pin" = "$MA_MIT_PIN" ] || { echo "$MA_MIT_ROOT is at $pin, expected $MA_MIT_PIN"; exit 2; }
r2=$MA_R2/build_ad
ad=$MA_WORK/build_ad
[ ! -e "$ad" ] || { echo "Refuse to overwrite $ad"; exit 2; }
mkdir -p "$ad/build"
cp -a "$r2/code" "$ad/code"
cp -a "$r2/optfile" "$ad/optfile"

edit() {  # edit FILE OLD NEW: replace one exact line, which must occur once
  [ "$(grep -cxF -- "$2" "$1")" = 1 ] || { echo "$1: line '$2' not found once"; exit 2; }
  awk -v o="$2" -v n="$3" '$0 == o {print n; next} {print}' "$1" > "$1.tmp" && mv "$1.tmp" "$1"
}
s=$ad/code/SIZE.h
edit "$s" '     &           sNx =   32,' '     &           sNx =   40,'
edit "$s" '     &           sNy =   19,' '     &           sNy =   38,'
edit "$s" '     &           nPx =    5,' '     &           nPx =    4,'
edit "$s" '     &           nPy =    8,' '     &           nPy =    4,'

g1=ok
{
  echo "host      $(hostname)"; echo "slurm_job $SLURM_JOB_ID"; echo "mit_tree  $MA_MIT_ROOT at $pin"
  echo "code      copy of $r2/code, SIZE.h edited"; echo "optfile   copy of $r2/optfile"
  ifx --version 2>&1 | head -1 || true
  tapenade -version 2>&1 | head -3 || true
  echo "--- diff -r 5x8 code/ new code/ ---"; diff -r "$r2/code" "$ad/code" || true
  echo "--- optfile ---"; cmp "$r2/optfile" "$ad/optfile" && echo "optfile identical"
} > "$ad/identity.txt" 2>&1
# G1: only SIZE.h differs, by exactly four changed lines; optfile identical
# (diff exits 1 when files differ, so its output is captured before testing it under pipefail)
dq=$(diff -rq "$r2/code" "$ad/code" || true)
ds=$(diff "$r2/code/SIZE.h" "$ad/code/SIZE.h" || true)
[ "$(printf '%s\n' "$dq" | wc -l)" = 1 ] && [[ "$dq" == *"/code/SIZE.h and "*"/code/SIZE.h differ" ]] || g1=fail
[ "$(printf '%s\n' "$ds" | grep -c '^>')" = 4 ] || g1=fail
cmp -s "$r2/optfile" "$ad/optfile" || g1=fail
[ "$g1" = ok ] || { echo "G1_FAIL before make (see $ad/identity.txt)"; cat "$ad/identity.txt"; exit 7; }

cd "$ad/build"
set +e
"$MA_MIT_ROOT/tools/genmake2" -rootdir "$MA_MIT_ROOT" -mods "$ad/code" -of "$ad/optfile" -mpi -tap > genmake.log 2>&1
rc=$?; echo "genmake2 rc=$rc"
[ $rc -eq 0 ] || { tail -30 genmake.log; exit 3; }
make depend > depend.log 2>&1
rc=$?; echo "make depend rc=$rc"
[ $rc -eq 0 ] || { tail -30 depend.log; exit 4; }
for f in SIZE.h ini_pressure.F ini_fields.F initialise_varia.F cost_tile.F cost_test.F mom_vecinv.F; do
  cmp "$ad/code/$f" "$f" || { echo "FATAL: build/$f is not code/$f"; exit 4; }
done
make -j8 > forward_build.log 2>&1
rc=$?; echo "make forward rc=$rc $(date -Is)"
[ -f mitgcmuv ] || { tail -40 forward_build.log; exit 5; }
make tap_adj > adjoint_build.log 2>&1
rc=$?; echo "make tap_adj rc=$rc $(date -Is)"
set -e
[ -f mitgcmuv_tap_adj ] || { grep -n -i -E "error|undefined reference" adjoint_build.log | head -20; tail -40 adjoint_build.log; exit 6; }
# G1: compile flags of the two builds
for v in FFLAGS FOPTIM DEFINES CFLAGS; do
  a=$(grep -m1 "^$v *=" "$r2/build/Makefile"); b=$(grep -m1 "^$v *=" Makefile)
  echo "$b" >> "$ad/identity.txt"
  [ "$a" = "$b" ] || { echo "G1_FAIL: $v differs: 5x8 '$a' new '$b'"; g1=fail; }
done
grep -n "TAPENADE_FLAGS\|-head" Makefile | head -5 > "$ad/tapenade_head.txt" || true
diff "$r2/tapenade_head.txt" "$ad/tapenade_head.txt" >> "$ad/identity.txt" 2>&1 && echo "tapenade head identical" >> "$ad/identity.txt"
[ "$g1" = ok ] || exit 7
ls -l mitgcmuv mitgcmuv_tap_adj
echo "G1_PASS BUILD_COMPLETE_ADJ $ad $(date -Is)"

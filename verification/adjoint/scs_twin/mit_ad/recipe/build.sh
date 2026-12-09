#!/usr/bin/env bash
# Two builds on the twin runs' MITgcm tree (27256b2d), 5 x 8 processes:
#   $MA_WORK/build_ad   adjoint build: mitgcmuv (forward) and mitgcmuv_tap_adj (Tapenade)
#   $MA_WORK/build_n0   the twin's own forward (its code/ and packages.conf as they are, genmake2 -mpi),
#                       which measures how far the adjoint build's forward departs from the twin forward
# usage (inside a compute allocation):  bash recipe/build.sh
set -euo pipefail
: "${SLURM_JOB_ID:?Build requires a compute allocation}"
here=$(cd "$(dirname "$0")" && pwd)
source "$here/env.sh"
echo "job=$SLURM_JOB_ID node=$(hostname) start=$(date -Is)"
pin=$(git -C "$MA_MIT_ROOT" rev-parse HEAD)
[ "$pin" = "$MA_MIT_PIN" ] || { echo "$MA_MIT_ROOT is at $pin, expected $MA_MIT_PIN"; exit 2; }
mkdir -p "$MA_WORK"

# ---------------------------------------------------------------- adjoint build
ad=$MA_WORK/build_ad
[ ! -e "$ad" ] || { echo "Refuse to overwrite $ad"; exit 2; }
mkdir -p "$ad/code" "$ad/build"
cp -L "$MA_TWIN_CODE/SIZE.h" "$MA_TWIN_CODE/CPP_OPTIONS.h" "$MA_TWIN_CODE/EXF_OPTIONS.h" \
      "$MA_TWIN_CODE/OBCS_OPTIONS.h" "$ad/code/"
# The twin code/ disables the explicit vertical-shear term; restore the upstream guard, so that the
# explicit vertical advection of momentum exists in the adjoint build.
hack='IF ( .FALSE. .AND. .NOT. momImplVertAdv ) THEN'
[ "$(grep -cF "$hack" "$MA_TWIN_CODE/mom_vecinv.F")" = 1 ] || { echo "mom_vecinv.F guard not found once"; exit 2; }
sed 's/IF ( \.FALSE\. \.AND\. \.NOT\. momImplVertAdv ) THEN/IF ( .NOT. momImplVertAdv ) THEN/' \
    "$MA_TWIN_CODE/mom_vecinv.F" > "$ad/code/mom_vecinv.F"
"$MA_PY" "$here/make_tree_edits.py" "$MA_MIT_ROOT" "$ad/code"
cp "$MA_HERE/adjoint_code/COST_OPTIONS.h" "$MA_HERE/adjoint_code/cost_test.F" "$MA_HERE/adjoint_code/cost_tile.F" \
   "$MA_HERE/adjoint_code/TWIN_COST_BOX.h" "$ad/code/"
cp "$MA_HERE/adjoint_code/packages.conf.txt" "$ad/code/packages.conf"
# Tapenade's stack spills to files beyond ADSTACK_MAX_SPACES 1 MiB blocks; the cap is raised through
# the C compiler.  The default optfile of the public repository already carries this line.
if grep -q 'DADSTACK_MAX_SPACES=200000' "$MA_OPTFILE"; then
  cp "$MA_OPTFILE" "$ad/optfile"
else
  sed -e 's|^CFLAGS=\(.*\)$|CFLAGS=\1\nCFLAGS="$CFLAGS -DADSTACK_MAX_SPACES=200000"|' "$MA_OPTFILE" > "$ad/optfile"
fi
grep -q 'DADSTACK_MAX_SPACES=200000' "$ad/optfile"
{
  echo "host      $(hostname)"; echo "slurm_job $SLURM_JOB_ID"; echo "mit_tree  $MA_MIT_ROOT at $pin"
  echo "twin_code $MA_TWIN_CODE"; echo "optfile   $MA_OPTFILE (with -DADSTACK_MAX_SPACES=200000)"
  ifx --version 2>&1 | head -1 || true
  tapenade -version 2>&1 | head -3 || true
  java -version 2>&1 | head -1 || true
  echo "--- code/ ---"; ls -l "$ad/code"
  echo "--- code/ against the twin code/ ---"
  for f in SIZE.h CPP_OPTIONS.h EXF_OPTIONS.h OBCS_OPTIONS.h; do cmp "$MA_TWIN_CODE/$f" "$ad/code/$f" && echo "same $f"; done
  diff "$MA_TWIN_CODE/mom_vecinv.F" "$ad/code/mom_vecinv.F" || true
  echo "--- twin packages.conf ---"; cat "$MA_TWIN_CODE/packages.conf"
  echo "--- optfile against the reference optfile ---"; diff "$MA_OPTFILE" "$ad/optfile" || true
} > "$ad/identity.txt" 2>&1

# ---------------------------------------------------------------- twin forward rebuild (N0)
n0=$MA_WORK/build_n0
[ ! -e "$n0" ] || { echo "Refuse to overwrite $n0"; exit 2; }
mkdir -p "$n0/code" "$n0/build"
cp -L "$MA_TWIN_CODE/"* "$n0/code/"
{
  echo "host $(hostname) slurm_job $SLURM_JOB_ID tree $MA_MIT_ROOT at $pin optfile $MA_OPTFILE"
  echo "--- code/ (copy of $MA_TWIN_CODE) ---"; ls -l "$n0/code"
} > "$n0/identity.txt" 2>&1

# ---------------------------------------------------------------- make
build_n0() {
  cd "$n0/build"
  "$MA_MIT_ROOT/tools/genmake2" -rootdir "$MA_MIT_ROOT" -mods "$n0/code" -of "$MA_OPTFILE" -mpi > genmake.log 2>&1 \
    && make depend > depend.log 2>&1 && make -j8 > forward_build.log 2>&1
  echo "n0 make rc=$? $(date -Is)"
  ls -l "$n0/build/mitgcmuv" || true
}
build_n0 > "$n0/build.out" 2>&1 &
pid_n0=$!

cd "$ad/build"
set +e
"$MA_MIT_ROOT/tools/genmake2" -rootdir "$MA_MIT_ROOT" -mods "$ad/code" -of "$ad/optfile" -mpi -tap > genmake.log 2>&1
rc=$?; echo "ad genmake2 rc=$rc"
[ $rc -eq 0 ] || { tail -30 genmake.log; exit 3; }
grep -q 'DADSTACK_MAX_SPACES=200000' Makefile || { echo 'FATAL: ADSTACK_MAX_SPACES not in Makefile'; exit 3; }
make depend > depend.log 2>&1
rc=$?; echo "ad make depend rc=$rc"
[ $rc -eq 0 ] || { tail -30 depend.log; exit 4; }
for f in ini_pressure.F ini_fields.F initialise_varia.F cost_tile.F cost_test.F mom_vecinv.F; do
  cmp "$ad/code/$f" "$f" || { echo "FATAL: build/$f is not code/$f"; exit 4; }
done
make -j8 > forward_build.log 2>&1
rc=$?; echo "ad make forward rc=$rc $(date -Is)"
[ -f mitgcmuv ] || { tail -40 forward_build.log; exit 5; }
make tap_adj > adjoint_build.log 2>&1
rc=$?; echo "ad make tap_adj rc=$rc $(date -Is)"
grep -n "TAPENADE_FLAGS\|-head" Makefile | head -5 > "$ad/tapenade_head.txt" || true
wait "$pid_n0"
cat "$n0/build.out"
set -e
{ grep -m1 '^FFLAGS *=' Makefile; grep -m1 '^FOPTIM *=' Makefile; grep -m1 '^DEFINES *=' Makefile; grep -m1 '^CFLAGS *=' Makefile
  echo "--- n0 ---"; grep -m1 '^FFLAGS *=' "$n0/build/Makefile"; grep -m1 '^FOPTIM *=' "$n0/build/Makefile"
  grep -m1 '^DEFINES *=' "$n0/build/Makefile"; grep -m1 '^CFLAGS *=' "$n0/build/Makefile"; } >> "$ad/identity.txt" 2>&1
[ -x "$n0/build/mitgcmuv" ] || echo "N0_BUILD_FAILED (see $n0/build)"
if [ -f mitgcmuv_tap_adj ]; then
  ls -l mitgcmuv mitgcmuv_tap_adj
  echo "BUILD_COMPLETE_ADJ $ad $(date -Is)"
else
  echo "BUILD_FORWARD_ONLY $ad (tap_adj failed, see adjoint_build.log)"
  grep -n -i -E "error|undefined reference" adjoint_build.log | head -20
  tail -40 adjoint_build.log
  exit 6
fi

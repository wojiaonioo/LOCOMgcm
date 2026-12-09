#!/usr/bin/env bash
# Build MITgcm (checkpoint69m) for an N x N x 90 benchmark grid and nPx x nPy process layout.
#
#   MITGCM_ROOT=/path/to/MITgcm CODE_DIR=/path/to/mitgcm/code BUILD_DIR=/path/to/build \
#       bash mitgcm_build.sh N NPX NPY
#
# CODE_DIR is the mitgcm/code directory exported by stage 1c of experiments.pipeline_v2.run_pipeline
# for experiments/configs/cases/bench/iv_bench<N>_{h,nh}.yaml.
# Optional: MITGCM_OPTFILE (default: $MITGCM_ROOT/tools/build_options/linux_amd64_ifort+impi),
# MITGCM_ENV_SETUP (file sourced before compiling), MAKE_JOBS (default: 8).
set -euo pipefail
usage() { sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; }
case "${1:-}" in -h|--help) usage; exit 0 ;; esac
[ $# -eq 3 ] || { usage >&2; exit 64; }

N=$1; nPx=$2; nPy=$3
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
: "${MITGCM_ROOT:?set MITGCM_ROOT to the MITgcm checkout}"
: "${CODE_DIR:?set CODE_DIR to the exported mitgcm/code directory}"
: "${BUILD_DIR:?set BUILD_DIR to the build output directory}"
if [ -n "${MITGCM_ENV_SETUP:-}" ]; then
  set +u
  # shellcheck disable=SC1090
  source "$MITGCM_ENV_SETUP"
  set -u
fi
OPTFILE=${MITGCM_OPTFILE:-$MITGCM_ROOT/tools/build_options/linux_amd64_ifort+impi}
JOBS=${MAKE_JOBS:-8}

mkdir -p "$BUILD_DIR/code_mods"
cp "$CODE_DIR"/*.h "$BUILD_DIR/code_mods/" 2>/dev/null || true
cp "$CODE_DIR"/*.F "$BUILD_DIR/code_mods/" 2>/dev/null || true
cp "$CODE_DIR/packages.conf" "$BUILD_DIR/code_mods/"
bash "$HERE/mitgcm_mksize.sh" "$N" "$nPx" "$nPy" "$BUILD_DIR/code_mods/SIZE.h"

cd "$BUILD_DIR"
"$MITGCM_ROOT/tools/genmake2" -mods="$BUILD_DIR/code_mods" -mpi -of "$OPTFILE" -rootdir="$MITGCM_ROOT" > genmake2.log 2>&1
make depend > make_depend.log 2>&1
make -j"$JOBS" > make.log 2>&1
echo "Built $BUILD_DIR/mitgcmuv (N=$N ${nPx}x${nPy}=$((nPx * nPy)) ranks)"

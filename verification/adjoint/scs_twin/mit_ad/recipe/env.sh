#!/usr/bin/env bash
# Toolchain and locations of the MITgcm adjoint comparison of the twin configuration (Table 1).
# Source only inside a compute allocation.  Set before sourcing:
#   MITGCM_ROOT        MITgcm checkout at 27256b2d6ae1005c94d4ba4253f5cff6a5df4e5c
#   LOCOMGCM_ROOT      public LOCOMgcm checkout; its optfile
#                      verification/adjoint/scs_h/mit_ad/optfile (ifx + OpenMPI 4.1.5) is the default
#   MITGCM_OPTFILE     optional, another optfile
#   TWIN_INPUT_DIR     MITgcm input set of the test window starting 2021-12-27: the binaries listed in
#                      ../README.md and the namelists of ../runtime/
#   TWIN_BKG_NPZ       background state of that window (x_bkg_t0_w20211227n0dt600su5d.npz)
#   TWIN_AD_WORK       output root; the 5x8 build and runs go to 5x8/, the 4x4 ones to 4x4/
#   TAPENADE_HOME      Tapenade 3.16;  JAVA_HOME  Java 21
#   MITGCM_ENV_SETUP   optional file sourced first (compiler, MPI and NetCDF environment)
#   MITGCM_MPIRUN      optional, the mpirun of the MPI the optfile links (default: mpirun)
#   MITGCM_MPI_ENV     optional file sourced before mpirun (core binding and transport settings)
#   MA_PY              optional, Python with numpy (default: python3)
#   MA_LAYOUT          5x8 (default) or 4x4; build_4x4.sh and runs_4x4.sh set 4x4
twinad_env_options=$-
set +eu
[ -z "${MITGCM_ENV_SETUP:-}" ] || source "$MITGCM_ENV_SETUP"
case "$twinad_env_options" in *e*) set -e;; esac
case "$twinad_env_options" in *u*) set -u;; esac
: "${TAPENADE_HOME:?set TAPENADE_HOME to the Tapenade 3.16 installation}"
: "${JAVA_HOME:?set JAVA_HOME to a Java 21 runtime}"
export JAVA_HOME TAPENADE_HOME
export PATH="$JAVA_HOME/bin:$TAPENADE_HOME/bin:$PATH"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

MA_HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MA_MIT_ROOT=${MITGCM_ROOT:?set MITGCM_ROOT to the MITgcm checkout}
MA_MIT_PIN=27256b2d6ae1005c94d4ba4253f5cff6a5df4e5c
MA_OPTFILE=${MITGCM_OPTFILE:-${LOCOMGCM_ROOT:-$MA_HERE/../../..}/verification/adjoint/scs_h/mit_ad/optfile}
# The twin's MITgcm code/ (this directory's code/) and input set.
MA_TWIN_CODE=$MA_HERE/code
MA_TWIN_INPUT=${TWIN_INPUT_DIR:?set TWIN_INPUT_DIR}
MA_BKG_NPZ=${TWIN_BKG_NPZ:?set TWIN_BKG_NPZ}
MA_ROOT=${TWIN_AD_WORK:?set TWIN_AD_WORK}
case "${MA_LAYOUT:-5x8}" in
  5x8) MA_WORK=$MA_ROOT/5x8; MA_NPROCS=40 ;;
  4x4) MA_R2=$MA_ROOT/5x8; MA_WORK=$MA_ROOT/4x4; MA_NPROCS=16 ;;
  *) echo "MA_LAYOUT must be 5x8 or 4x4"; return 2 2>/dev/null || exit 2 ;;
esac
# Grid files (hFacC.data, RAC.data, DRF.data) of a run of this configuration, for the control files.
MA_GRID_RUN=${MA_GRID_RUN:-$MA_ROOT/5x8/runs/n0_432}
MA_MPIRUN=${MITGCM_MPIRUN:-mpirun}
MA_PY=${MA_PY:-python3}
export MA_HERE MA_MIT_ROOT MA_MIT_PIN MA_OPTFILE MA_TWIN_CODE MA_TWIN_INPUT MA_BKG_NPZ MA_ROOT MA_WORK \
       MA_NPROCS MA_GRID_RUN MA_MPIRUN MA_PY
[ -z "${MA_R2:-}" ] || export MA_R2

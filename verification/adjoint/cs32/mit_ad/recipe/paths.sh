#!/usr/bin/env bash
# Locations used by the cs32 adjoint recipe. Set them before invoking a runner.
#   LOCOMGCM_ROOT            checkout of the public LOCOMgcm repository; its
#                            verification/adjoint/cs32/mit_ad/ holds the code/ sources, optfile and runtime namelists
#   MITGCM_AD_ROOT           MITgcm-AD v2 checkout at checkpoint68u (commit fca39df4c845ea6916974c9b570af4de00638bc7)
#   LOCOMGCM_CS32_GRID_DIR   directory with grid_cs32.face001.bin to grid_cs32.face006.bin
#                            (MITgcm verification/tutorial_held_suarez_cs/input)
#   LOCOMGCM_CS32_INPUT_DIR  directory with lev_T_cs_15k.bin, lev_S_cs_15k.bin, bathy_Hmin50.bin,
#                            trenberth_taux.bin, trenberth_tauy.bin (MITgcm verification/global_ocean.cs32x15/input)
#   CS32_PYTHON              Python with numpy (default: python3 on PATH)
#   CS32_OPTFILE             build options (default: the optfile of the public repository)
CS32_LOCOMGCM_ROOT=${LOCOMGCM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}
CS32_MIT_ROOT=${MITGCM_AD_ROOT:?set MITGCM_AD_ROOT to the MITgcm-AD v2 checkout}
CS32_GRID_DIR=${LOCOMGCM_CS32_GRID_DIR:?set LOCOMGCM_CS32_GRID_DIR}
CS32_INPUT_DIR=${LOCOMGCM_CS32_INPUT_DIR:?set LOCOMGCM_CS32_INPUT_DIR}
CS32_PYTHON=${CS32_PYTHON:-$(command -v python3)}
CS32_CODE=$CS32_LOCOMGCM_ROOT/verification/adjoint/cs32/mit_ad/code
CS32_OPTFILE=${CS32_OPTFILE:-$CS32_LOCOMGCM_ROOT/verification/adjoint/cs32/mit_ad/optfile}
export CS32_LOCOMGCM_ROOT CS32_MIT_ROOT CS32_GRID_DIR CS32_INPUT_DIR CS32_PYTHON CS32_CODE CS32_OPTFILE

#!/usr/bin/env bash
# Stage the MITgcm verification inputs for the global cubed-sphere experiment (cs32x15).
#
#   cs32_stage.sh MITGCM_ROOT GRID_OUT INPUT_OUT
#
# Copies the six grid files from verification/tutorial_held_suarez_cs/input into GRID_OUT
# (LOCOMGCM_CS32_GRID_DIR) and the five ocean/forcing files from
# verification/global_ocean.cs32x15/input into INPUT_OUT (LOCOMGCM_CS32_INPUT_DIR).
set -euo pipefail
usage() { sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'; }
case "${1:-}" in -h|--help) usage; exit 0 ;; esac
[ $# -eq 3 ] || { usage >&2; exit 64; }

mit_root=$(realpath "$1")
grid_out=$2
input_out=$3
mkdir -p "$grid_out" "$input_out"

for i in 1 2 3 4 5 6; do
  cp -L "$mit_root/verification/tutorial_held_suarez_cs/input/grid_cs32.face00${i}.bin" "$grid_out/"
done
for name in lev_T_cs_15k.bin lev_S_cs_15k.bin bathy_Hmin50.bin trenberth_taux.bin trenberth_tauy.bin; do
  cp -L "$mit_root/verification/global_ocean.cs32x15/input/$name" "$input_out/"
done
echo "Staged cs32 inputs: grid=$grid_out ocean=$input_out"

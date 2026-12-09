#!/usr/bin/env bash
# GLORYS12V1 daily means (Copernicus Marine product GLOBAL_MULTIYEAR_PHY_001_030,
# https://doi.org/10.48670/moi-00021) with the copernicusmarine toolbox, box 97-131E, 0-32N, variables thetao, so,
# uo, vo, zos.  Needs a Copernicus Marine account (copernicusmarine login stores the credentials).
#
#   day OUT_DIR YYYY-MM-DD ...    single days, all levels (to 5800 m): the initial state of the truth branch of a
#                                 twin window at its spin-up start -> OUT_DIR/glorys_P1D_YYYYMMDD.nc
#   month OUT_DIR YYYY-MM ...     every day of a month, levels to 1062.5 m (the first level below 1000 m): the
#                                 GLORYS side of the background error statistics -> OUT_DIR/glorys_P1D_YYYYMM.nc
#
# Days up to 2021-06-30 come from the multiyear dataset cmems_mod_glo_phy_my_0.083deg_P1D-m, later days from its
# interim continuation cmems_mod_glo_phy_myint_0.083deg_P1D-m; GLORYS_DATASET overrides the choice.
# A file already present is skipped.
set -euo pipefail
usage() { sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; }
case "${1:-}" in -h|--help) usage; exit 0 ;; esac
[ $# -ge 3 ] || { usage >&2; exit 64; }
kind=$1 out=$2
shift 2
CM=${COPERNICUSMARINE:-copernicusmarine}
VARS=(--variable thetao --variable so --variable uo --variable vo --variable zos)
dataset() {   # first day of the request
  if [ -n "${GLORYS_DATASET:-}" ]; then echo "$GLORYS_DATASET"
  elif [[ "$1" > "2021-06-30" ]]; then echo cmems_mod_glo_phy_myint_0.083deg_P1D-m
  else echo cmems_mod_glo_phy_my_0.083deg_P1D-m; fi
}
get() {   # start end max-depth file
  [ -s "$out/$4" ] && { echo "$4 present"; return; }
  mkdir -p "$out"
  "$CM" subset --dataset-id "$(dataset "$1")" "${VARS[@]}" \
    --minimum-longitude 97 --maximum-longitude 131 --minimum-latitude 0 --maximum-latitude 32 \
    --minimum-depth 0 --maximum-depth "$3" --start-datetime "${1}T00:00:00" --end-datetime "${2}T00:00:00" \
    --output-directory "$out" --output-filename "part_$4" --overwrite --disable-progress-bar
  mv "$out/part_$4" "$out/$4"
  echo "$4 $(stat -c %s "$out/$4") bytes"
}
case $kind in
  day)
    for d in "$@"; do get "$d" "$d" 5800 "glorys_P1D_${d//-/}.nc"; done ;;
  month)
    for m in "$@"; do get "$m-01" "$(date -d "$m-01 +1 month -1 day" +%F)" 1062.5 "glorys_P1D_${m//-/}.nc"; done ;;
  *) usage >&2; exit 64 ;;
esac

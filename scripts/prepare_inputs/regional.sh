#!/usr/bin/env bash
# LOCOMgcm and MITgcm inputs of a regional forward comparison from the raw data (stages 1a, 1b and 1c of the
# LOCOMgcm pipeline, on the CPU).
#
#   regional.sh CONFIG OUT_DIR RUN_ID
#
# CONFIG is configs/regional_160/scs_paper_h160.yaml (160 x 152 x 90), configs/regional_960/scs_paper_h960.yaml
# (960 x 912 x 90, MITgcm on 5 x 8 processes) or configs/regional_960/scs_paper_h960_mit10x8.yaml (the same with
# MITgcm on 10 x 8 processes).  LOCOMGCM_SOURCE is the root of a LOCOMgcm checkout and LOCOMGCM_PATHS names the
# external-paths file with hycom_dir (daily files of hycom_fetch.py, water_temp not converted), era5_dir
# (era5_fetch.py) and gebco_file (gebco_crop.py).  The inputs land in OUT_DIR/RUN_ID: _pipeline_meta/model_input
# and _pipeline_meta/torch_inputs for LOCOMgcm, mitgcm/code and mitgcm/input for MITgcm (compare them with the
# files under configs/regional_*/mitgcm).  Stage 3 of experiments.pipeline_v2.run_pipeline then builds and runs MITgcm.
set -euo pipefail
usage() { sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; }
case "${1:-}" in -h|--help) usage; exit 0 ;; esac
[ $# -eq 3 ] || { usage >&2; exit 64; }
: "${LOCOMGCM_PATHS:?set LOCOMGCM_PATHS to the external-paths file}"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
config=$(realpath "$1")
mkdir -p "$2"
out=$(realpath "$2")
python -m experiments.pipeline_v2.run_pipeline --config "$config" --run-id "$3" --set "run.experiment_name=$3" --set run.device=cpu \
  --output "$out" --stages 1a,1b,1c

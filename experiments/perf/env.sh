# Environment of the timing kit (forward step time and gradient cost of Section 4). Sourced by run.sh.
# Set before running:
#   LOCOMGCM_ROOT   checkout of the public LOCOMgcm repository
#   PERF_WORK       work directory: prepared inputs under outputs/data/, readings under readings/
# Optional: CONDA_ENV (Python environment with PyTorch and CUDA, prepended to PATH), CUDA_HOME,
#   MODEL_COMMIT (recorded with the readings; default: git HEAD of LOCOMGCM_ROOT), PERF_ROOT, PERF_OUT,
#   PERF_SHARED_CACHE (compile cache shared by all cells).
# External inputs: the timed runs read the prepared inputs (outputs/data/<run>/_pipeline_meta) and the ERA5
# wind files at run time; LOCOMGCM_ERA5_DIR names the ERA5 directory.  The loader also checks that the
# declared HYCOM directory and GEBCO file exist, so unless LOCOMGCM_HYCOM_DIR and LOCOMGCM_GEBCO_FILE are
# set, run.sh creates an empty directory and an empty file in their place (the timed runs do not read them;
# preparing inputs needs the real ones).  paths.toml is the same table as a file (LOCOMGCM_PATHS).
KIT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
: "${LOCOMGCM_ROOT:=$(cd "$KIT/../.." && pwd -P)}"
: "${PERF_WORK:?set PERF_WORK to the work directory}"
MODEL=$(cd "$LOCOMGCM_ROOT" && pwd -P)
LIVE=$(cd "$PERF_WORK" && pwd -P)
: "${MODEL_COMMIT:=$(git -C "$MODEL" rev-parse HEAD 2>/dev/null || echo unknown)}"
: "${PERF_ROOT:=$LIVE/readings}"
: "${PERF_OUT:=$PERF_ROOT/${MODEL_COMMIT:0:7}}"                # readings per model commit
: "${PERF_SHARED_CACHE:=$PERF_ROOT/_shared_cache}"               # one compile cache for every cell and commit
[ -n "${LOCOMGCM_PATHS:-}" ] || : "${LOCOMGCM_ERA5_DIR:?set LOCOMGCM_ERA5_DIR (or LOCOMGCM_PATHS)}"
: "${LOCOMGCM_HYCOM_DIR:=$PERF_ROOT/_not_uploaded/hycom}"
: "${LOCOMGCM_GEBCO_FILE:=$PERF_ROOT/_not_uploaded/gebco_2026_n45_s-10_w95_e160.nc}"
export LIVE MODEL MODEL_COMMIT PERF_ROOT PERF_OUT PERF_SHARED_CACHE LOCOMGCM_HYCOM_DIR LOCOMGCM_GEBCO_FILE
[ -z "${LOCOMGCM_ERA5_DIR:-}" ] || export LOCOMGCM_ERA5_DIR
[ -z "${LOCOMGCM_PATHS:-}" ] || export LOCOMGCM_PATHS
[ -z "${CONDA_ENV:-}" ] || export PATH=$CONDA_ENV/bin:$PATH
if [ -n "${CUDA_HOME:-}" ]; then
  export CUDA_HOME PATH=$CUDA_HOME/bin:$PATH
  # CUDA extensions built by the toolkit's nvcc link its libcudart.
  export LD_LIBRARY_PATH=$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
unset LOCOMGCM_COMPILE_CACHE_ROOT
# `-m experiments.pipeline_v2.run_pipeline` loads the model's driver: model first on the path, safe-path mode.
export PYTHONSAFEPATH=1 PYTHONPATH=$MODEL
export LOCOMGCM_PROVENANCE_COMMIT=$MODEL_COMMIT LOCOMGCM_PROVENANCE_DIRTY=0

: "${PERF_CASES:=$MODEL/experiments/configs/cases/bench}"
export PERF_CASES

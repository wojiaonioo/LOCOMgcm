# Timing and gradient-cost benchmarks

This directory holds the drivers for the forward step-time sweep (hydrostatic and nonhydrostatic
on N x N x 90 grids, N = 160 to 2400) and the gradient-cost measurements on one to four GPUs,
together with helper scripts for building the MITgcm CPU reference runs on the same grids.

Case configurations live in `experiments/configs/cases/bench/iv_bench<N>_{h,nh}.yaml`.

## Contents

- `run.sh`: binds prepared stage-1 inputs and runs the forward sweep (`ARMS=forward`), the
  gradient cost (`ARMS=grad`), or both (`ARMS="forward grad"`).
- `sweep.sh`, `job_gpu_sweep.sbatch`: forward timing protocol (100 steps, median of steps 21 to
  100 after warm-up).
- `grad.sh`, `grad_cost.py`: gradient-cost protocol (`forward_fast` and `value_grad` windows).
- `arm_env.py`, `derive_arm.py`: derives accelerator switch sets from `locomgcm.accel.registry`.
- `bind.py`, `env.sh`, `paths.toml`, `era5_head.py`, `p2p_bw.py`: input binding and host helpers.
- `mitgcm_mksize.sh`, `mitgcm_build.sh`, `mitgcm_nh960_data`: MITgcm `SIZE.h` generator, build
  script (MITgcm checkpoint69m with Intel Fortran / Intel MPI `linux_amd64_ifort+impi`), and the
  nonhydrostatic N = 960 `data` namelist (100 steps, output suppressed via `dumpFreq`).

## Commands

Prepare stage-1 inputs for grid N:

```bash
export PERF_WORK=/path/to/work
python3 -m experiments.pipeline_v2.run_pipeline \
    --config experiments/configs/cases/bench/iv_bench960_h.yaml \
    --run-id prep_N960 --output "$PERF_WORK/outputs/data" \
    --set run.experiment_name=prep_N960 --set run.device=cuda --set time.steps=100 --stages 1a,1b
```

Run the GPU forward sweep and gradient-cost benchmarks:

```bash
bash experiments/perf/run.sh
ARMS=grad bash experiments/perf/run.sh
GRIDS="1600 1920 2240 2400" bash experiments/perf/run.sh
```

Export MITgcm inputs with `--stages 1a,1b,1c` and build MITgcm for an `nPx x nPy` layout:

```bash
MITGCM_ROOT=/path/to/MITgcm CODE_DIR="$PERF_WORK/outputs/data/prep_N960/mitgcm/code" \
    BUILD_DIR="$PERF_WORK/mit_build/N960_p768" bash experiments/perf/mitgcm_build.sh 960 24 32
```

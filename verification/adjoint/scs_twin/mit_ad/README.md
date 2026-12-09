# MITgcm Tapenade adjoint of the twin configuration

This directory holds the MITgcm Tapenade adjoint build sources, namelists and run scripts for the
South China Sea twin configuration (160 x 152 x 41 cells, KPP, open boundaries, 600 s step) on
MITgcm commit `27256b2d6ae1005c94d4ba4253f5cff6a5df4e5c`, built for 5 x 8 and 4 x 4 process layouts.

The cost function is the volume-mean potential temperature of the upper 100 m of a central South
China Sea box (0-based cells i 64..101, j 56..93, k 0..9) at step 432 (three days), and the
controls are initial temperature and salinity at all ocean points. Vertical momentum advection is
explicit (`momImplVertAdv = .FALSE.`) because MITgcm's adjoint build refuses the implicit form.

## Contents

- `code/`: MITgcm `code/` of the twin configuration (`SIZE.h`, `CPP_OPTIONS.h`, `EXF_OPTIONS.h`,
  `OBCS_OPTIONS.h`, `packages.conf`, `mom_vecinv.F`).
- `adjoint_code/`: Tapenade adjoint cost/control overrides (`COST_OPTIONS.h`, `TWIN_COST_BOX.h`,
  `cost_test.F`, `cost_tile.F`, `packages.conf.txt`).
- `runtime/`: MITgcm namelists (`data`, `data.pkg`, `data.obcs`, `data.exf`, `data.kpp`,
  `data.cal`, `data.diagnostics`, `eedata`) and `runtime/adjoint/` (`data.ctrl`, `data.cost`,
  `data.optim`, `data.autodiff`).
- `recipe/`: `build.sh`, `build_4x4.sh`, `make_tree_edits.py`, `run_mit.sh`, `runs_4x4.sh`,
  `mit_adjoint_tools.py`, `pair_tools.py`, `env.sh`.
- `build_record/`: `tree_edits.diff`, `tapenade_head.txt`, `identity.txt`.

## Commands

Inside a compute allocation (at least 40 cores), set `MITGCM_ROOT`, `TWIN_INPUT_DIR`,
`TWIN_BKG_NPZ`, `TWIN_AD_WORK`, `TAPENADE_HOME` and `JAVA_HOME`, then run from this directory:

```bash
cp runtime/data* runtime/eedata "$TWIN_INPUT_DIR/"
bash recipe/build.sh
python3 recipe/mit_adjoint_tools.py stage-input "$TWIN_BKG_NPZ" "$TWIN_INPUT_DIR" "$TWIN_AD_WORK/5x8/input"
bash recipe/run_mit.sh n0_432 n0 432 none
bash recipe/run_mit.sh fwd_base adfwd 432 zero
bash recipe/run_mit.sh adj_432 adj 432 init
bash recipe/build_4x4.sh
bash recipe/runs_4x4.sh
```

The matching LOCOMgcm gradient is computed by `python -m experiments.da_twin.box_gradient` with
`experiments/configs/cases/da_twin/scs_twin_explicit_mom.yaml`.

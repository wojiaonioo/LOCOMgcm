# Cubed-sphere gradient comparison (cs32x15)

This directory holds the LOCOMgcm drivers of the global cubed-sphere configuration (six faces of
32 x 32 columns, 15 levels, 1200 s step, 50-day window = 3600 steps):

- `case_cs32x15.py`: builds the cs32x15 case from MITgcm's verification grid and input files
  (`LOCOMGCM_CS32_GRID_DIR` and `LOCOMGCM_CS32_INPUT_DIR`; see `scripts/prepare_inputs/cs32_stage.sh`).
- `section_gradcheck.py`: integrates the window, evaluates the mean section transport (face 0,
  native u face 16, rows 0 to 31) and its gradient with respect to initial temperature, salinity,
  u and v (plus wind stress and bottom drag), and checks directional derivatives against central
  differences.
- `run_case.py`: forward integration with state dumps on one or multiple ranks.
- `compare_runs.py`: bitwise comparison of two `run_case.py` output directories.

The MITgcm Tapenade adjoint build sources, optfile, namelists and build/run recipe are in
`verification/adjoint/cs32/mit_ad/`.

## Commands

Run from the repository root:

```bash
source verification/adjoint/cs32/mit_ad/recipe/model.env
python -m experiments.cube_harness.section_gradcheck --steps 3600 --device cuda \
    --controls temp,salt,u,v --directions 1 --out outputs/cs32_grad
```

To build and run the MITgcm Tapenade adjoint on a compute node:

```bash
bash verification/adjoint/cs32/mit_ad/recipe/run_mit_rung.sh 3600 outputs/cs32_mit_ad
```

# Input-preparation scripts

Scripts for fetching and preparing the public source products used by the regional, cubed-sphere
and twin experiments (HYCOM GOFS 3.1, ERA5, GEBCO 2026 Grid, GLORYS12V1 and MITgcm verification
inputs). Every script accepts `--help`.

| Script | Purpose |
|---|---|
| `hycom_fetch.py` | Fetch HYCOM GOFS 3.1 records via NCSS and assemble daily NetCDF files |
| `hycom_theta.py` | Convert HYCOM in-situ temperature to potential temperature (UNESCO 1983) for twin windows |
| `era5_fetch.py` | Download yearly ERA5 single-level files from the Copernicus Climate Data Store (`cdsapi`) |
| `era5_window.py` | Extract the ERA5 directory of one twin window |
| `gebco_crop.py` | Crop the western Pacific / South China Sea subset (10S to 45N, 95E to 160E) from GEBCO 2026 |
| `glorys_fetch.sh` | Download GLORYS12V1 daily or monthly files (`copernicusmarine`) |
| `regional.sh` | Run pipeline stages 1a, 1b and 1c for a regional forward comparison |
| `cs32_stage.sh` | Stage MITgcm verification grid and ocean input files for the cubed-sphere experiment |
| `twin_mesh.py` | Build the closed-basin bathymetry mesh of a twin grid |
| `twin_window.py` | Prepare background, truth trajectory and synthetic observations of a twin window |
| `b_std.py` | Compute background-error standard deviations (`experiments/da_twin/b_std.json`) |
| `paths.toml.example` | Example `LOCOMGCM_PATHS` file |

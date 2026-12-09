#!/usr/bin/env python3
"""ERA5 hourly data on single levels, six-hourly records of whole years, from the Copernicus Climate Data Store.

Writes ERA5_DIR/<year>/era5_<name>_<year>.nc, the layout the era5_netcdf source and the run-time wind reader of
LOCOMgcm read (external key era5_dir):

    name    ERA5 variable                 netCDF variable
    u10     10m_u_component_of_wind       u10
    v10     10m_v_component_of_wind       v10
    atemp   2m_temperature                t2m
    msl     mean_sea_level_pressure       msl

The runs used yearly global files of 0.25 degree at 00, 06, 12 and 18 UTC (1460 records, 1464 in leap years);
LOCOMgcm and the MITgcm export read only the 10 m wind, the preparation also reads t2m and msl.  --area N W S E
downloads a box instead of the globe.

Needs the cdsapi package and a CDS account with its key in ~/.cdsapirc, and the ERA5 licence accepted on the CDS
web page of the dataset.  A file already present is skipped.
usage: era5_fetch.py ERA5_DIR YEAR [YEAR ...] [--names u10 v10 atemp msl] [--area N W S E]
"""
from __future__ import annotations

import argparse
from pathlib import Path

VARIABLES = {"u10": "10m_u_component_of_wind", "v10": "10m_v_component_of_wind",
             "atemp": "2m_temperature", "msl": "mean_sea_level_pressure"}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("era5_dir", type=Path)
    p.add_argument("years", nargs="+", type=int)
    p.add_argument("--names", nargs="+", default=list(VARIABLES), choices=list(VARIABLES))
    p.add_argument("--area", nargs=4, type=float, metavar=("N", "W", "S", "E"))
    a = p.parse_args()
    import cdsapi
    client = cdsapi.Client()
    for year in a.years:
        for name in a.names:
            out = a.era5_dir / str(year) / f"era5_{name}_{year}.nc"
            if out.exists():
                print(out, "present")
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            request = {"product_type": ["reanalysis"], "variable": [VARIABLES[name]], "year": [str(year)],
                       "month": [f"{m:02d}" for m in range(1, 13)], "day": [f"{d:02d}" for d in range(1, 32)],
                       "time": ["00:00", "06:00", "12:00", "18:00"], "data_format": "netcdf",
                       "download_format": "unarchived"}
            if a.area:
                request["area"] = list(a.area)
            part = out.with_suffix(".nc.part")
            client.retrieve("reanalysis-era5-single-levels", request, str(part))
            part.replace(out)
            print(out, out.stat().st_size, "bytes", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""ERA5 directory for the preparation (stage 1a) of one twin case.

The stage-1a ERA5 reader merges every era5_*.nc below its directory with xr.merge(compat="override"): a variable
found in two yearly files is taken from the first one only, so a case that starts in a later year, or crosses a
year boundary, gets empty records from a directory holding several years.  The twin runs therefore gave stage 1a
a directory with only the files it needs:

  - a case within one year: links to that year's files, OUT/<year>/era5_<name>_<year>.nc;
  - a case crossing a year boundary: one file per variable spanning the case, the yearly files concatenated
    along valid_time from START 00 UTC to END 18 UTC and cut to latitude -10..40 and longitude 90..140, with
    variables, coordinates, attributes and dtypes kept; every record is checked against its yearly file.

START and END are the first and last days of the case (run.start_date and run.start_date + time.days).  Point
sources.era5.path of that case at OUT.  The run-time wind reader of LOCOMgcm reads the yearly files directly.
usage: era5_window.py ERA5_DIR OUT START END   (dates as YYYY-MM-DD)
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("era5_dir", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("start")
    p.add_argument("end")
    a = p.parse_args()
    import numpy as np
    import pandas as pd
    import xarray as xr
    start, end = pd.Timestamp(a.start), pd.Timestamp(a.end) + pd.Timedelta(hours=18)
    years = range(start.year, end.year + 1)
    names = sorted({f.name.split("_")[1] for f in (a.era5_dir / str(start.year)).glob(f"era5_*_{start.year}.nc")})
    if not names:
        raise SystemExit(f"no era5_<name>_{start.year}.nc in {a.era5_dir / str(start.year)}")
    if len(years) == 1:
        d = a.out / str(start.year)
        d.mkdir(parents=True, exist_ok=True)
        for n in names:
            link = d / f"era5_{n}_{start.year}.nc"
            if not link.exists():
                link.symlink_to((a.era5_dir / str(start.year) / link.name).resolve())
        print("ERA5_WINDOW links", d, names)
        return
    a.out.mkdir(parents=True, exist_ok=True)
    for n in names:
        parts = []
        for y in years:
            ds = xr.open_dataset(a.era5_dir / str(y) / f"era5_{n}_{y}.nc")
            ds = ds.sel(valid_time=slice(max(start, pd.Timestamp(f"{y}-01-01")), min(end, pd.Timestamp(f"{y}-12-31T23:59"))),
                        latitude=slice(40, -10), longitude=slice(90, 140))
            parts.append(ds)
        cat = xr.concat(parts, dim="valid_time", data_vars="minimal", coords="minimal", compat="override", join="exact")
        t = pd.to_datetime(cat["valid_time"].values)
        step = np.unique(np.diff(t.values).astype("timedelta64[s]"))
        if not (t.is_monotonic_increasing and t.is_unique and step.size == 1 and t[0] == start and t[-1] == end):
            raise SystemExit(f"{n}: time axis {t[0]} .. {t[-1]}, steps {step}")
        var = [k for k in cat.data_vars if cat[k].dims == ("valid_time", "latitude", "longitude")]
        if len(var) != 1:
            raise SystemExit(f"{n}: data variables {list(cat.data_vars)}")
        f = a.out / f"era5_{n}_{start:%Y%m%d}_{end:%Y%m%d}.nc"
        cat.to_netcdf(f)
        with xr.open_dataset(f) as back:
            bad = 0
            for part in parts:
                x = np.asarray(back[var[0]].sel(valid_time=part["valid_time"].values).values)
                y = np.asarray(part[var[0]].values)
                bad += int((~((x == y) | (np.isnan(x) & np.isnan(y)))).sum())
        if bad:
            raise SystemExit(f"{n}: {bad} values differ from the yearly files")
        print("ERA5_WINDOW span", f, int(t.size), "records", flush=True)


if __name__ == "__main__":
    main()

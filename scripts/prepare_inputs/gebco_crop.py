#!/usr/bin/env python3
"""Cut the global GEBCO grid to the West Pacific box read by the case configurations (external key gebco_file).

The runs read a netCDF subset of the GEBCO_2026 Grid (GEBCO Compilation Group, 2026;
https://doi.org/10.5285/4f68d5c7-45eb-f999-e063-7086abc036fa) for north 45, south -10, west 95, east 160, made by
the GEBCO download application (https://download.gebco.net): 15 arc-second cells, 15600 x 13200, variable
elevation in metres above mean sea level, latitude increasing.  That subset can be downloaded directly; this
script makes the same box from the global file GEBCO_2026.nc, copying the values unchanged.
usage: gebco_crop.py GEBCO_2026.nc OUT.nc [--lon 95 160] [--lat -10 45]
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--lon", nargs=2, type=float, default=(95.0, 160.0))
    p.add_argument("--lat", nargs=2, type=float, default=(-10.0, 45.0))
    a = p.parse_args()
    import netCDF4
    import numpy as np
    with netCDF4.Dataset(a.src) as s:
        s.set_auto_maskandscale(False)
        lat, lon = np.asarray(s["lat"][:]), np.asarray(s["lon"][:])
        js = np.nonzero((lat > a.lat[0]) & (lat < a.lat[1]))[0]
        is_ = np.nonzero((lon > a.lon[0]) & (lon < a.lon[1]))[0]
        src = s["elevation"]
        with netCDF4.Dataset(a.out, "w", format="NETCDF4") as d:
            d.createDimension("lat", len(js))
            d.createDimension("lon", len(is_))
            for name, vals in (("lat", lat[js]), ("lon", lon[is_])):
                v = d.createVariable(name, "f8", (name,))
                v.setncatts({k: s[name].getncattr(k) for k in s[name].ncattrs()})
                v[:] = vals
            fill = src.getncattr("_FillValue") if "_FillValue" in src.ncattrs() else None
            v = d.createVariable("elevation", src.dtype, ("lat", "lon"), zlib=True, complevel=4, fill_value=fill)
            v.set_auto_maskandscale(False)
            v.setncatts({k: src.getncattr(k) for k in src.ncattrs() if k != "_FillValue"})
            v[:] = src[js[0]:js[-1] + 1, is_[0]:is_[-1] + 1]
            d.source = f"{a.src.name}, cells with centres in lon {a.lon}, lat {a.lat}; values unchanged"
    print("GEBCO_CROP", a.out, len(js), "x", len(is_), "cells")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""HYCOM GOFS 3.1 analysis (GLBy0.08, experiment 93.0) from the HYCOM NCSS service, as daily files.

  fetch     one NCSS request per variable and three-hourly record (water_temp, salinity, water_u,
            water_v, surf_el) in a latitude-longitude box, saved as RAW/YYYYMMDD/<variable>_HH.nc.
            Requests run one after another, as the HYCOM service asks; a file already present is
            skipped, so an interrupted fetch can be restarted.
  assemble  one hycom_uvts_YYYYMMDD.nc per day in the layout the hycom_netcdf source of LOCOMgcm
            reads: water_temp, salinity, water_u, water_v (time, depth, lat, lon) and surf_el
            (time, lat, lon) as the stored int16 values with the source scale_factor, add_offset and
            _FillValue, eight records at 00, 03, ..., 21 UTC, time in hours since 2000-01-01.  The
            fields are cut by coordinate value to --lat and --lon and to the levels not deeper than
            --zmax.  A record that the archive lacks (the service returns another time for it) is
            rebuilt from the nearest records before and after it, by linear interpolation of the
            stored integers rounded half to even, fill where either neighbour is fill; a missing
            first or last record of a day uses the last or first record of the neighbouring day,
            which must then be fetched too.  Such records are named in the attribute filled_records.

water_temp stays in-situ temperature, as the forward comparisons read it; hycom_theta.py converts it to
potential temperature for the twin experiment.  The default box is the one of the twin experiment and
contains the 99-129E, 1.5-30N domain with the one-degree margin the hycom_netcdf source cuts.

usage: hycom_fetch.py fetch RAW --start YYYY-MM-DD --end YYYY-MM-DD [--vars ...] [--box S N W E]
       hycom_fetch.py assemble RAW OUT --start YYYY-MM-DD --end YYYY-MM-DD [--lat 0 32] [--lon 97 131] [--zmax 5000]
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

NCSS = "https://ncss.hycom.org/thredds/ncss/grid/GLBy0.08/expt_93.0"
VARS3 = ("water_temp", "salinity", "water_u", "water_v")
VARS = VARS3 + ("surf_el",)
HOURS = tuple(range(0, 24, 3))
KEEP_ATTRS = ("long_name", "standard_name", "units", "comment", "add_offset", "scale_factor")
EPOCH = dt.datetime(2000, 1, 1)


def days(start: str, end: str) -> list[dt.date]:
    d0, d1 = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    return [d0 + dt.timedelta(n) for n in range((d1 - d0).days + 1)]


def url(var: str, when: dt.datetime, box: tuple[float, float, float, float]) -> str:
    south, north, west, east = box
    stamp = f"{when:%Y-%m-%dT%H:%M:%SZ}"
    q = [("var", var), ("north", north), ("south", south), ("east", east), ("west", west), ("horizStride", 1),
         ("time_start", stamp), ("time_end", stamp), ("timeStride", 1), ("accept", "netcdf4")]
    return NCSS + "?" + urllib.parse.urlencode(q)


def download(link: str, out: Path, timeout: float, retries: int) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(urllib.request.Request(link, headers={"User-Agent": "hycom_fetch"}),
                                        timeout=timeout) as resp, tmp.open("wb") as fh:
                while chunk := resp.read(1 << 20):
                    fh.write(chunk)
            os.replace(tmp, out)
            return
        except Exception as err:  # noqa: BLE001  (network errors of any kind are retried)
            tmp.unlink(missing_ok=True)
            if attempt == retries:
                raise RuntimeError(f"{out.name}: failed after {retries} attempts: {err}") from err
            time.sleep(5 * 2 ** (attempt - 1))


def fetch(a):
    for day in days(a.start, a.end):
        for var in a.vars:
            for h in HOURS:
                out = a.raw / f"{day:%Y%m%d}" / f"{var}_{h:02d}.nc"
                if out.exists():
                    continue
                t0 = time.perf_counter()
                download(url(var, dt.datetime(day.year, day.month, day.day, h), tuple(a.box)), out, a.timeout, a.retries)
                print(f"{day} {var} {h:02d}h {out.stat().st_size / 1e6:.1f} MB {time.perf_counter() - t0:.0f}s", flush=True)


def hours_since_epoch(day: dt.date, h: int) -> float:
    return (dt.datetime(day.year, day.month, day.day, h) - EPOCH).total_seconds() / 3600


def read_record(raw: Path, day: dt.date, var: str, h: int, cut):
    """Stored values of one record cut to the box, or None when the service returned another time."""
    import netCDF4
    import numpy as np
    with netCDF4.Dataset(raw / f"{day:%Y%m%d}" / f"{var}_{h:02d}.nc") as d:
        d.set_auto_maskandscale(False)
        t = d["time"]
        when = netCDF4.num2date(t[0], t.units, getattr(t, "calendar", "standard"))
        if (when.year, when.month, when.day, when.hour) != (day.year, day.month, day.day, h):
            return None, None
        lat, lon = np.asarray(d["lat"][:], dtype=np.float64), np.asarray(d["lon"][:], dtype=np.float64)
        js = np.nonzero((lat >= cut["lat"][0] - 1e-9) & (lat <= cut["lat"][1] + 1e-9))[0]
        is_ = np.nonzero((lon >= cut["lon"][0] - 1e-9) & (lon <= cut["lon"][1] + 1e-9))[0]
        if not (len(js) and len(is_) and np.all(np.diff(js) == 1) and np.all(np.diff(is_) == 1)):
            raise RuntimeError(f"{day} {var} {h:02d}h: the fetched box does not contain the cut box")
        v = d[var]
        meta = dict(lat=lat[js], lon=lon[is_], attrs={k: v.getncattr(k) for k in KEEP_ATTRS if k in v.ncattrs()},
                    fill=v.getncattr("_FillValue"))
        if var == "surf_el":
            return np.asarray(v[0, js[0]:js[-1] + 1, is_[0]:is_[-1] + 1]), meta
        dep = np.asarray(d["depth"][:], dtype=np.float64)
        ks = np.nonzero(dep <= cut["zmax"] + 1e-9)[0]
        meta["depth"] = dep[ks]
        return np.asarray(v[0, :ks[-1] + 1, js[0]:js[-1] + 1, is_[0]:is_[-1] + 1]), meta


def interpolate(before, after, k: int, n: int, fill):
    """Record k of n missing ones between two present records: linear in the stored integers."""
    import numpy as np
    m = np.round((before.astype(np.int64) * (n + 1 - k) + after.astype(np.int64) * k) / (n + 1)).astype(before.dtype)
    return np.where((before == fill) | (after == fill), before.dtype.type(fill), m)


def day_series(raw: Path, day: dt.date, var: str, cut):
    recs, meta = [], None
    for h in HOURS:
        x, m = read_record(raw, day, var, h, cut)
        recs.append(x)
        meta = meta or m
    missing = [k for k, x in enumerate(recs) if x is None]
    if not missing:
        return recs, meta, []
    prev = read_record(raw, day - dt.timedelta(1), var, 21, cut)[0] if missing[0] == 0 else None
    nxt = read_record(raw, day + dt.timedelta(1), var, 0, cut)[0] if missing[-1] == 7 else None
    full = [prev] + recs + [nxt]
    k = 0
    while k < len(full):
        if full[k] is not None or k in (0, len(full) - 1):
            k += 1
            continue
        k1 = k
        while k1 < len(full) and full[k1] is None:
            k1 += 1
        if full[k - 1] is None or k1 == len(full):
            raise RuntimeError(f"{day} {var}: records {missing} missing without neighbours on both sides")
        n = k1 - k
        for j in range(n):
            full[k + j] = interpolate(full[k - 1], full[k1], j + 1, n, meta["fill"])
        k = k1
    return full[1:-1], meta, [HOURS[k] for k in missing]


def assemble_day(raw: Path, out: Path, day: dt.date, cut, vars_):
    import netCDF4
    import numpy as np
    target = out / f"hycom_uvts_{day:%Y%m%d}.nc"
    if target.exists():
        return f"{target.name} present"
    data, meta, filled = {}, {}, {}
    for var in vars_:
        recs, meta[var], gaps = day_series(raw, day, var, cut)
        data[var] = np.stack(recs)
        if gaps:
            filled[var] = gaps
    ref = meta[vars_[0]]
    for var in vars_[1:]:
        if not (np.array_equal(meta[var]["lat"], ref["lat"]) and np.array_equal(meta[var]["lon"], ref["lon"])):
            raise RuntimeError(f"{day}: the grids of {vars_[0]} and {var} differ")
    tmp = target.with_suffix(".nc.partial")
    with netCDF4.Dataset(tmp, "w", format="NETCDF4") as d:
        dep = next((meta[v]["depth"] for v in vars_ if "depth" in meta[v]), None)
        d.createDimension("time", len(HOURS))
        if dep is not None:
            d.createDimension("depth", len(dep))
        d.createDimension("lat", len(ref["lat"]))
        d.createDimension("lon", len(ref["lon"]))
        for var in vars_:
            dims = ("time", "lat", "lon") if var == "surf_el" else ("time", "depth", "lat", "lon")
            shape = (1,) + data[var].shape[1:]
            v = d.createVariable(var, "i2", dims, zlib=True, complevel=5, shuffle=True, chunksizes=shape,
                                 fill_value=meta[var]["fill"])
            v.set_auto_maskandscale(False)
            for k, x in meta[var]["attrs"].items():
                v.setncattr(k, x)
            v[:] = data[var]
        coords = [("time", [hours_since_epoch(day, h) for h in HOURS], "f8",
                   dict(units="hours since 2000-01-01 00:00:00", calendar="gregorian", long_name="Valid Time")),
                  ("lat", ref["lat"], "f8", dict(units="degrees_north", long_name="Latitude")),
                  ("lon", ref["lon"], "f8", dict(units="degrees_east", long_name="Longitude"))]
        if dep is not None:
            coords.insert(1, ("depth", dep.astype(np.float32), "f4", dict(units="m", positive="down", long_name="Depth")))
        for name, vals, dtype, attrs in coords:
            v = d.createVariable(name, dtype, (name,))
            for k, x in attrs.items():
                v.setncattr(k, x)
            v[:] = vals
        d.source = "HYCOM GOFS 3.1 analysis GLBy0.08/expt_93.0 from ncss.hycom.org; stored integers unchanged"
        if filled:
            d.filled_records = "; ".join(f"{var} at {', '.join(f'{h:02d}:00' for h in hs)}" for var, hs in filled.items()) + (
                ": missing in the HYCOM archive; linear interpolation of the stored integers between the nearest "
                "records, rounded half to even")
    os.replace(tmp, target)
    return f"{target.name} {target.stat().st_size} bytes" + (f", filled {filled}" if filled else "")


def assemble(a):
    a.out.mkdir(parents=True, exist_ok=True)
    cut = dict(lat=tuple(a.lat), lon=tuple(a.lon), zmax=a.zmax)
    for day in days(a.start, a.end):
        print(assemble_day(a.raw, a.out, day, cut, a.vars), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download the three-hourly records")
    f.add_argument("raw", type=Path)
    f.add_argument("--box", nargs=4, type=float, default=(0.0, 32.5, 96.5, 131.5), metavar=("S", "N", "W", "E"))
    f.add_argument("--timeout", type=float, default=600.0)
    f.add_argument("--retries", type=int, default=6)
    s = sub.add_parser("assemble", help="write the daily files")
    s.add_argument("raw", type=Path)
    s.add_argument("out", type=Path)
    s.add_argument("--lat", nargs=2, type=float, default=(0.0, 32.0))
    s.add_argument("--lon", nargs=2, type=float, default=(97.0, 131.0))
    s.add_argument("--zmax", type=float, default=5000.0, help="deepest level kept, m (1250 for the 30-level grid)")
    for q in (f, s):
        q.add_argument("--start", required=True)
        q.add_argument("--end", required=True)
        q.add_argument("--vars", nargs="+", default=list(VARS), choices=VARS)
    a = p.parse_args()
    fetch(a) if a.cmd == "fetch" else assemble(a)


if __name__ == "__main__":
    main()

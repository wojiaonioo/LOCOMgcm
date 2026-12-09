#!/usr/bin/env python3
"""HYCOM in-situ water_temp -> potential temperature (reference 0 dbar), one new file per day.

HYCOM water_temp is in-situ temperature (attribute comment = "in-situ temperature"); the model
needs potential temperature.  Each input file is copied unchanged to OUT_DIR, then its water_temp
integers are replaced by those of theta(S, T, p, 0):
  - p from depth and latitude by Saunders (1981): p = ((1-c1) - sqrt((1-c1)^2 - 8.84e-6 z)) / 4.42e-6,
    c1 = 5.92e-3 + 5.25e-3 sin^2(lat), p in dbar, z in m;
  - theta by UNESCO 1983 (Fofonoff and Millard): Bryden (1973) adiabatic lapse rate ATG, integrated
    from p to 0 by the fourth-order Runge-Kutta scheme of Fofonoff (1977);
  - temperature scale: the UNESCO formulas take IPTS-68, HYCOM gives ITS-90, so T68 = 1.00024 T90
    goes in and theta90 = theta68 / 1.00024 comes out.  Salinity (psu) enters as given.
The result is packed with the file's own scale_factor/add_offset (0.001 degC steps), so the new
value differs from the exact theta by at most 0.0005 degC; fill stays fill.  Salinity, velocity,
SSH and every coordinate keep their stored integers.  GLORYS thetao is already potential
temperature and is not touched.
Per depth level the script prints and writes (--json) the mean and maximum of T - theta over all
wet points, records and files.  The twin experiment converted its HYCOM files this way; the forward
comparisons read water_temp unconverted.
usage: hycom_theta.py IN_DIR OUT_DIR [--workers N] [--json PATH]
"""
import argparse
import json
import os
import shutil
import time
from multiprocessing import Pool
from pathlib import Path

import netCDF4
import numpy as np

FILL = -30000
SCALE68 = 1.00024


def atg(s, t, p):
    """Adiabatic lapse rate, degC/dbar (Bryden 1973, UNESCO 1983); t IPTS-68, p dbar."""
    ds = s - 35.0
    return ((((-2.1687e-16 * t + 1.8676e-14) * t - 4.6206e-13) * p
             + ((2.7759e-12 * t - 1.1351e-10) * ds + ((-5.4481e-14 * t + 8.733e-12) * t - 6.7795e-10) * t
                + 1.8741e-8)) * p
            + (-4.2393e-8 * t + 1.8932e-6) * ds
            + ((6.6228e-10 * t - 6.836e-8) * t + 8.5258e-6) * t + 3.5803e-5)


def theta(s, t0, p0, pr=0.0):
    """Potential temperature at reference pressure pr (UNESCO 1983, RK4 of Fofonoff 1977); IPTS-68."""
    h = pr - p0
    xk = h * atg(s, t0, p0)
    t = t0 + 0.5 * xk
    q = xk
    p = p0 + 0.5 * h
    xk = h * atg(s, t, p)
    t = t + 0.29289322 * (xk - q)
    q = 0.58578644 * xk + 0.121320344 * q
    xk = h * atg(s, t, p)
    t = t + 1.707106781 * (xk - q)
    q = 3.414213562 * xk - 4.121320344 * q
    p = p + 0.5 * h
    xk = h * atg(s, t, p)
    return t + (xk - 2.0 * q) / 6.0


def pressure(z, lat):
    """Sea pressure (dbar) at depth z (m, positive down), Saunders (1981)."""
    c1 = 5.92e-3 + 5.25e-3 * np.sin(np.deg2rad(lat)) ** 2
    return ((1.0 - c1) - np.sqrt((1.0 - c1) ** 2 - 8.84e-6 * z)) / 4.42e-6


def self_check():
    """UNESCO 1983 check values; Saunders inverse z = (1-c1) p - 2.21e-6 p^2."""
    a = atg(40.0, 40.0, 10000.0)
    th = theta(40.0, 40.0, 10000.0, 0.0)
    if abs(a - 3.255976e-4) > 1e-10 or abs(th - 36.89073) > 1e-5:
        raise SystemExit(f"UNESCO check failed: ATG {a!r}, THETA {th!r}")
    c1 = 5.92e-3 + 5.25e-3 * np.sin(np.deg2rad(30.0)) ** 2
    z = (1 - c1) * 10000.0 - 2.21e-6 * 1e8
    p = float(pressure(z, 30.0))
    if abs(p - 10000.0) > 1e-6:
        raise SystemExit(f"Saunders inverse check failed: {p!r}")
    return dict(atg_40_40_10000=a, theta_40_40_10000_0=th, saunders_round_trip_dbar=p, saunders_depth_10000dbar_30N=z)


def one_file(args):
    src, dst = (Path(x) for x in args)
    t0 = time.perf_counter()
    tmp = dst.with_suffix(".nc.partial")
    shutil.copyfile(src, tmp)
    d = netCDF4.Dataset(tmp, "r+")
    d.set_auto_maskandscale(False)
    vt, vs = d["water_temp"], d["salinity"]
    for v in (vt, vs):
        if v.dtype != np.int16 or int(v.getncattr("_FillValue")) != FILL:
            raise SystemExit(f"{src.name} {v.name}: expected int16 with _FillValue {FILL}")
    st, ot = float(vt.scale_factor), float(vt.add_offset)
    ss, os_ = float(vs.scale_factor), float(vs.add_offset)
    if "in-situ" not in str(getattr(vt, "comment", "")):
        raise SystemExit(f"{src.name}: water_temp comment is {getattr(vt, 'comment', None)!r}, not in-situ")
    z = np.asarray(d["depth"][:], dtype=np.float64)
    lat = np.asarray(d["lat"][:], dtype=np.float64)
    p = pressure(z[:, None, None], lat[None, :, None])          # (depth, lat, 1)
    nz = len(z)
    sums, counts, maxs = np.zeros(nz), np.zeros(nz, dtype=np.int64), np.full(nz, -np.inf)
    mins = np.full(nz, np.inf)
    for r in range(vt.shape[0]):
        it = np.asarray(vt[r])
        is_ = np.asarray(vs[r])
        wet = (it != FILL) & (is_ != FILL)
        if np.any((it != FILL) != (is_ != FILL)):
            raise SystemExit(f"{src.name} record {r}: water_temp and salinity fill differ")
        t90 = it * st + ot
        s = is_ * ss + os_
        th90 = theta(s, SCALE68 * t90, np.broadcast_to(p, t90.shape), 0.0) / SCALE68
        q = np.round((th90 - ot) / st)
        if np.any(np.abs(q[wet]) > 32767):
            raise SystemExit(f"{src.name} record {r}: theta outside the int16 packing range")
        out = np.where(wet, q, FILL).astype(np.int16)
        vt[r] = out
        diff = np.where(wet, t90 - (out * st + ot), np.nan)
        sums += np.nansum(diff, axis=(1, 2))
        counts += wet.sum(axis=(1, 2))
        maxs = np.fmax(maxs, np.nanmax(np.where(wet, diff, -np.inf), axis=(1, 2)))
        mins = np.fmin(mins, np.nanmin(np.where(wet, diff, np.inf), axis=(1, 2)))
    vt.comment = "potential temperature, reference 0 dbar (converted from in-situ temperature)"
    vt.setncattr("conversion", "hycom_theta.py: UNESCO 1983 theta (Bryden 1973 ATG, RK4), Saunders 1981 pressure, "
                 "T68 = 1.00024 T90")
    d.history = str(getattr(d, "history", "")) + (
        f"\n{time.strftime('%Y-%m-%dT%H:%M:%S%z')} hycom_theta.py: water_temp in-situ -> potential temperature")
    d.close()
    os.replace(tmp, dst)
    return src.name, z.tolist(), sums.tolist(), counts.tolist(), maxs.tolist(), mins.tolist(), time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("in_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    check = self_check()
    print("SELF_CHECK", json.dumps(check), flush=True)
    files = sorted(a.in_dir.glob("hycom_uvts_*.nc"))
    if not files:
        raise SystemExit(f"no hycom_uvts_*.nc in {a.in_dir}")
    if a.out_dir.resolve() == a.in_dir.resolve():
        raise SystemExit("OUT_DIR must differ from IN_DIR")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    rows = []
    with Pool(a.workers) as pool:
        for row in pool.imap_unordered(one_file, [(str(f), str(a.out_dir / f.name)) for f in files]):
            rows.append(row)
            print(row[0], f"{row[-1]:.1f}s", flush=True)
    z = rows[0][1]
    s = np.sum([r[2] for r in rows], axis=0)
    n = np.sum([r[3] for r in rows], axis=0)
    mx = np.max([r[4] for r in rows], axis=0)
    mn = np.min([r[5] for r in rows], axis=0)
    levels = [dict(depth_m=z[k], wet_points=int(n[k]), mean_T_minus_theta=float(s[k] / n[k]) if n[k] else None,
                   max_T_minus_theta=float(mx[k]) if n[k] else None, min_T_minus_theta=float(mn[k]) if n[k] else None)
              for k in range(len(z))]
    print(f"{'depth':>8} {'wet':>10} {'mean T-theta':>13} {'max':>8} {'min':>8}")
    for L in levels:
        if L["wet_points"]:
            print(f"{L['depth_m']:8.1f} {L['wet_points']:10d} {L['mean_T_minus_theta']:13.4f} "
                  f"{L['max_T_minus_theta']:8.4f} {L['min_T_minus_theta']:8.4f}")
    rep = dict(files=[r[0] for r in rows], self_check=check, levels=levels, seconds=time.perf_counter() - t0,
               note="T - theta after packing theta to 0.001 degC; ITS-90 in and out")
    if a.json:
        a.json.write_text(json.dumps(rep, indent=1) + "\n")
    print("HYCOM_THETA_DONE", len(rows), f"{rep['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()

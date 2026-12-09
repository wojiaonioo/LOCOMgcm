#!/usr/bin/env python3
"""Background-error standard deviations D of the twin 4D-Var (Appendix A3): for each field and level, the standard
deviation of the HYCOM analysis minus the GLORYS reanalysis at the 38 sample dates of configs/twin/b_std/
sample_dates.txt (five-day intervals, January to August 2019), both on the 40 x 38 grid of 0.75 degree with 30
levels to 1000 m and without the five-day adjustment, interpolated linearly in depth to the 41 levels of the twin
grid.  These are the steps of the original computation, rewritten as a script; that computation gave the file
experiments/da_twin/b_std.json of the LOCOMgcm repository.  The script has not been run from the source data.

  datum HYCOM_DIR OUT.nc GLORYS_FILE...
        SSH datum of GLORYS: the 2019 mean of the three-hourly HYCOM surf_el (hycom_fetch.py files of 2019, levels
        to 1250 m are enough) with land filled by the nearest wet value and interpolated bilinearly onto the GLORYS
        grid, minus the 2019 mean of the GLORYS daily zos (glorys_fetch.sh month for the twelve months of 2019);
        NaN on GLORYS land
  glorys DATUM.nc OUT_DIR GLORYS_FILE...
        GLORYS daily means as hycom_uvts_YYYYMMDD.nc (stored integers of thetao, so, uo, vo under the HYCOM names;
        surf_el = zos + offset of DATUM.nc), the layout of the hycom_netcdf source
  case TEMPLATE DATE MESH OUT.yaml
        the sample case of one date: TEMPLATE (configs/twin/b_std/win_20190111.yaml) with run.start_date and
        sources.hycom.start_date set to DATE and sources.mesh_closed.path to the closed 40 x 38 mesh; run stages
        1a and 1b of it with experiments.pipeline_v2.run_pipeline (hycom_dir: hycom_fetch.py files with levels to 1250 m, not converted)
  sample CASE PREP_RUN GLORYS_DIR OUT.npz
        one sample date: x_b, the initial state that stages 1a and 1b of CASE (the sample case with the HYCOM
        files) wrote in PREP_RUN, and x_t, the same state pipeline run with GLORYS_DIR as its source and the
        boundary, mesh and forcing of PREP_RUN, written as stage 1a writes a model input
  stats OUT.json SAMPLE.npz... --grid PREP_RUN
        per level the root mean square over samples and wet points of x_b - x_t minus its mean over the samples at
        each point (wet: hFacC for temperature, salinity and SSH, hFacW for u, hFacS for v of PREP_RUN), then
        interpolated linearly in cell-centre depth from the 30 levels (10 x 5, 5 x 10, 5 x 20, 5 x 50, 5 x 110 m)
        to the 41 twin levels, end values held

The sample cases are configs/twin/b_std/win_20190111.yaml with run.start_date and sources.hycom.start_date set to
each sample date; their closed 40 x 38 mesh comes from twin_mesh.py.  datum, glorys and stats need numpy, scipy
and netCDF4; sample needs the LOCOMgcm package (LOCOMGCM_SOURCE on the path).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import tempfile
from pathlib import Path

FIELDS = ("temp", "salt", "u", "v", "eta")
SOURCE_DZ = [5] * 10 + [10] * 5 + [20] * 5 + [50] * 5 + [110] * 5
TWIN_DZ = [10] * 15 + [12, 14.4, 17.3, 20.7, 24.9, 29.9, 35.8, 43, 51.6, 61.9, 74.3, 89.2, 107, 128.4, 154.1, 184.9,
                        221.9, 266.2, 319.5, 383.4, 460.1, 500, 500, 500, 500, 649.5]
NAMES = {"thetao": "water_temp", "so": "salinity", "uo": "water_u", "vo": "water_v"}


def datum(a):
    import netCDF4
    import numpy as np
    from scipy import ndimage
    from scipy.interpolate import RegularGridInterpolator
    total, land, n, lat, lon = None, None, 0, None, None
    for f in sorted(a.hycom_dir.glob("hycom_uvts_*.nc")):
        with netCDF4.Dataset(f) as d:
            d.set_auto_maskandscale(False)
            v = d["surf_el"]
            raw = np.asarray(v[:])
            x = raw.astype(np.float64) * float(getattr(v, "scale_factor", 1.0)) + float(getattr(v, "add_offset", 0.0))
            fill = raw == v.getncattr("_FillValue")
            total = x.sum(0) if total is None else total + x.sum(0)
            land = fill.any(0) if land is None else land | fill.any(0)
            n += raw.shape[0]
            lat, lon = np.asarray(d["lat"][:], dtype=np.float64), np.asarray(d["lon"][:], dtype=np.float64)
    if not n:
        raise SystemExit(f"no hycom_uvts_*.nc in {a.hycom_dir}")
    hm = np.where(land, np.nan, total / n)
    zos, g_lat, g_lon = [], None, None
    for f in a.glorys:
        with netCDF4.Dataset(f) as z:
            zos.append(z["zos"][:])
            g_lat, g_lon = np.asarray(z["latitude"][:], dtype=np.float64), np.asarray(z["longitude"][:], dtype=np.float64)
    zos = np.ma.concatenate(zos)
    g_mean = np.ma.filled(zos.mean(0), np.nan)
    g_land = np.ma.getmaskarray(zos).any(0)
    g_mean[g_land] = np.nan
    idx = ndimage.distance_transform_edt(~np.isfinite(hm), return_distances=False, return_indices=True)
    f = RegularGridInterpolator((lat, lon), hm[tuple(idx)], bounds_error=False, fill_value=None)
    la, lo = np.meshgrid(g_lat, g_lon, indexing="ij")
    h_on_g = f(np.stack([la.ravel(), lo.ravel()], -1)).reshape(la.shape)
    h_on_g[g_land] = np.nan
    with netCDF4.Dataset(a.out, "w") as d:
        d.createDimension("latitude", len(g_lat))
        d.createDimension("longitude", len(g_lon))
        for name, vals in (("latitude", g_lat), ("longitude", g_lon)):
            d.createVariable(name, "f8", (name,))[:] = vals
        for name, vals, text in (("glorys_mean", g_mean, f"GLORYS12V1 zos mean of {zos.shape[0]} daily means"),
                                 ("hycom_mean_on_glorys", h_on_g, f"HYCOM surf_el mean of {n} records, land filled with "
                                  "the nearest wet value, bilinear onto the GLORYS grid"),
                                 ("offset", h_on_g - g_mean, "hycom_mean_on_glorys - glorys_mean; add to GLORYS zos")):
            v = d.createVariable(name, "f8", ("latitude", "longitude"), zlib=True, fill_value=np.nan)
            v.units, v.long_name = "m", text
            v[:] = vals
    print("DATUM", a.out, n, "HYCOM records,", zos.shape[0], "GLORYS days")


def glorys(a):
    import netCDF4
    import numpy as np
    a.out.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(a.datum) as dd:
        offset = np.asarray(dd["offset"][:], dtype=np.float64)
        d_lat, d_lon = np.asarray(dd["latitude"][:]), np.asarray(dd["longitude"][:])
    for mf in a.glorys:
        with netCDF4.Dataset(mf) as src:
            src.set_auto_maskandscale(False)
            lat, lon, dep = (np.asarray(src[n][:], dtype=np.float64) for n in ("latitude", "longitude", "depth"))
            if not (np.array_equal(lat, d_lat) and np.array_equal(lon, d_lon)):
                raise SystemExit(f"{mf}: grid differs from the datum file")
            t = src["time"]
            when0 = netCDF4.num2date(np.asarray(t[:], dtype=np.float64), t.units, getattr(t, "calendar", "standard"))
            zos = src["zos"]
            zfill, zsc, zoff = zos.getncattr("_FillValue"), float(zos.scale_factor), float(zos.add_offset)
            for n, when in enumerate(when0):
                when = dt.datetime(when.year, when.month, when.day, when.hour, when.minute)
                if when.hour or when.minute:
                    raise SystemExit(f"{mf}: record {n} at {when}, not 00:00")
                target = a.out / f"hycom_uvts_{when:%Y%m%d}.nc"
                tmp = target.with_suffix(".nc.partial")
                with netCDF4.Dataset(tmp, "w", format="NETCDF4") as d:
                    d.createDimension("time", 1)
                    d.createDimension("depth", len(dep))
                    d.createDimension("lat", len(lat))
                    d.createDimension("lon", len(lon))
                    for name, vals, unit in (("time", [(when - dt.datetime(2000, 1, 1)).total_seconds() / 3600],
                                              "hours since 2000-01-01 00:00:00"), ("depth", dep, "m"),
                                             ("lat", lat, "degrees_north"), ("lon", lon, "degrees_east")):
                        v = d.createVariable(name, "f8", (name,))
                        v.units = unit
                        v[:] = vals
                    for gname, hname in NAMES.items():
                        s = src[gname]
                        v = d.createVariable(hname, "i2", ("time", "depth", "lat", "lon"), zlib=True, complevel=4,
                                             shuffle=True, chunksizes=(1, len(dep), len(lat), len(lon)),
                                             fill_value=s.getncattr("_FillValue"))
                        v.set_auto_maskandscale(False)
                        v.scale_factor, v.add_offset, v.units = float(s.scale_factor), float(s.add_offset), s.units
                        v[:] = np.asarray(s[n:n + 1])
                    raw = np.asarray(zos[n]).astype(np.float64)
                    v = d.createVariable("surf_el", "f8", ("time", "lat", "lon"), zlib=True, complevel=4, fill_value=np.nan)
                    v.units, v.long_name = "m", "GLORYS zos + offset of the SSH datum file"
                    v[:] = (np.where(raw == zfill, np.nan, raw * zsc + zoff) + offset)[None]
                    d.source = f"GLORYS12V1 daily mean of {when:%Y-%m-%d} from {Path(mf).name}; thetao is potential temperature"
                tmp.replace(target)
        print("converted", mf, flush=True)


def case(a):
    import yaml
    cfg = yaml.safe_load(a.template.read_text())
    day = dt.date.fromisoformat(a.date)
    cfg["run"]["start_date"] = day
    cfg["sources"]["hycom"]["start_date"] = day
    cfg["sources"]["mesh_closed"]["path"] = str(a.mesh.resolve())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print("CASE", a.out)


def sample(a):
    import numpy as np
    import yaml
    import zarr
    sys.path.insert(0, str(Path(os.environ.get("LOCOMGCM_SOURCE", ".")).resolve()))
    from experiments.da_twin import input_tools as it
    from locomgcm.io.runner.model_input import build_model_state, write_model_input
    cfg = yaml.safe_load(a.case.read_text())
    cfg["run"]["device"] = "cpu"
    cfg["sources"]["glorys"] = {"type": "hycom_netcdf", "path": str(a.glorys_dir.resolve())}
    state = next(p for p in cfg["pipelines"]["stage1a_prepare_common"] if p["name"] == "state")
    state["primary_source"] = "glorys"
    with tempfile.TemporaryDirectory() as tmp:
        case = Path(tmp) / "case_glorys.yaml"
        case.write_text(yaml.safe_dump(cfg, sort_keys=False))
        run_cfg, raw = it.load(case)
        bundles = it.prep_bundles(run_cfg, a.prep_run, ("boundary", "mesh", "forcing"))
        bundles["state"] = it.state_bundle(run_cfg)
        mi = build_model_state(run_cfg, raw, stage1a_bundles=bundles)
        write_model_input(mi, Path(tmp) / "xt")

        def read(z):
            g = zarr.open_group(str(z), mode="r")
            return {f: np.asarray(g[f][...], dtype=np.float64) for f in FIELDS}
        xt = read(Path(tmp) / "xt/initial_state.zarr")
    xb = read(a.prep_run / "_pipeline_meta/model_input/initial_state.zarr")
    np.savez(a.out, **{f"xb_{f}": xb[f] for f in FIELDS}, **{f"xt_{f}": xt[f] for f in FIELDS})
    print("SAMPLE", a.out)


def centres(dz):
    import numpy as np
    dz = np.asarray(dz, dtype=np.float64)
    return np.cumsum(dz) - dz / 2


def stats(a):
    import numpy as np
    with np.load(a.grid / "_pipeline_meta/model_input/grid/tensors.npz") as t:
        hf = {"temp": t["hFacC"], "salt": t["hFacC"], "u": t["hFacW"], "v": t["hFacS"], "eta": t["hFacC"][:1]}
    err = {f: [] for f in FIELDS}
    for s in a.samples:
        with np.load(s) as d:
            for f in FIELDS:
                e = d[f"xb_{f}"] - d[f"xt_{f}"]
                err[f].append(e if f != "eta" else e[None])
    level_sd = {}
    for f in FIELDS:
        e = np.stack(err[f])
        wet = hf[f] > 0
        dev = e - e.mean(0)
        level_sd[f] = np.array([np.sqrt((dev[:, k][:, wet[k]] ** 2).mean()) if wet[k].any() else np.nan
                                for k in range(wet.shape[0])])
    zs, zt = centres(SOURCE_DZ), centres(TWIN_DZ)
    out = {f: np.interp(zt, zs, level_sd[f]).tolist() for f in ("temp", "salt", "u", "v")}
    out["eta"] = [float(level_sd["eta"][0])]
    out["units"] = dict(temp="K", salt="psu", u="m/s", v="m/s", eta="m")
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print("B_STD", a.out, len(a.samples), "samples")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("datum")
    q.add_argument("hycom_dir", type=Path)
    q.add_argument("out", type=Path)
    q.add_argument("glorys", type=Path, nargs="+")
    q = sub.add_parser("glorys")
    q.add_argument("datum", type=Path)
    q.add_argument("out", type=Path)
    q.add_argument("glorys", type=Path, nargs="+")
    q = sub.add_parser("case")
    q.add_argument("template", type=Path)
    q.add_argument("date")
    q.add_argument("mesh", type=Path)
    q.add_argument("out", type=Path)
    q = sub.add_parser("sample")
    q.add_argument("case", type=Path)
    q.add_argument("prep_run", type=Path)
    q.add_argument("glorys_dir", type=Path)
    q.add_argument("out", type=Path)
    q = sub.add_parser("stats")
    q.add_argument("out", type=Path)
    q.add_argument("samples", type=Path, nargs="+")
    q.add_argument("--grid", type=Path, required=True, help="a sample's PREP_RUN, for the wet masks")
    a = p.parse_args()
    globals()[a.cmd](a)


if __name__ == "__main__":
    main()

"""Operator ``mask_aware_regrid_chunked``: the mask_aware_regrid operator of LOCOMgcm on consecutive time slices.

The boundary pipeline of the twin case configurations names this operator.  The mask_aware_regrid operator loads
its whole input into memory; a window's open-boundary source (three-hourly HYCOM records over twelve days) does
not fit in 31 GB, so this operator gives the unchanged inner operator ``time_chunk`` records at a time and joins the
results along time, building the Dataset the way the inner operator does.

The inner operator treats each record on its own except for one carry: a level with no wet source point copies
the level filled before it, and for level 0 that is the previous record's deepest level.  At a slice start that
carry would become 0 instead, so a slice whose first record has no wet source point at level 0 is refused rather
than regridded differently from the whole call.

With ``day_cache`` (a directory) the records are taken one calendar day at a time: a day already in the directory
is read from ``YYYYMMDD.npz`` instead of being regridded, a new day is regridded in slices of ``time_chunk`` and
written there.  This relies on every record's result depending only on that record's source values, the operator
settings and the target grid: ``key.json`` holds the settings, the grid, the variables and the source coordinates
of the first use, and any later use with different ones is refused.  The twin configurations do not set it.
"""
from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

import numpy as np
import xarray as xr

from locomgcm.io.runner.layer_a import DataBundle
from locomgcm.io.runner.layer_c import register_operator
from locomgcm.io.runner.layer_c.operators.mask_aware_regrid import MaskAwareRegridOperator


@register_operator("mask_aware_regrid_chunked")
class MaskAwareRegridChunked:
    capabilities = MaskAwareRegridOperator.capabilities

    def __init__(self, *, time_chunk, day_cache=None, **inner):
        self._chunk = int(time_chunk)
        if self._chunk < 1:
            raise ValueError(f"time_chunk must be >= 1, got {time_chunk!r}")
        self._cache = Path(day_cache) if day_cache else None
        self._inner = MaskAwareRegridOperator(**inner)
        self._inner_conf = dict(method=self._inner._method, k_donors=self._inner._k_donors)

    def _regrid(self, ds, meta, idx, names, check_first):
        """Inner operator on records idx (consecutive) in slices of time_chunk -> (data, meta)."""
        parts, out_meta = [], None
        for a in range(idx[0], idx[-1] + 1, self._chunk):
            part = ds.isel(time=slice(a, min(a + self._chunk, idx[-1] + 1))).compute()
            if a != idx[0] or check_first:
                for n in names:
                    da = part[n]
                    if "z" in da.dims and not np.isfinite(da.isel(time=0, z=0).values).any():
                        raise ValueError(f"{n}: record {a} has no wet source point at level 0; the inner "
                                         "operator would carry the previous record's deepest level")
            out = self._inner(DataBundle(data=part, meta=meta))
            parts.append(out.data)
            out_meta = out.meta
            del part, out
        return parts, out_meta

    def _grid_id(self):
        g = self._inner._target
        return g.grid_id if hasattr(g, "center_lat") else g.get("grid_id", "custom")

    def _key(self, ds, names):
        g = self._inner._target
        # grid_id carries the run's experiment name and only enters the meta, which is rebuilt per call
        grid = ({k: getattr(g, k) for k in ("nx", "ny", "center_lat", "center_lon", "resolution_deg")}
                if hasattr(g, "center_lat") else {k: np.asarray(g[k]).tolist() for k in ("latitude", "longitude")})
        return dict(operator=self._inner_conf, grid=grid,
                    variables={n: [list(ds[n].dims), str(ds[n].dtype)] for n in names},
                    source_z=np.asarray(ds["z"].values).tolist(),
                    source_lat=np.asarray(ds["latitude"].values).tolist(),
                    source_lon=np.asarray(ds["longitude"].values).tolist())

    def _check_key(self, ds, names):
        self._cache.mkdir(parents=True, exist_ok=True)
        key = json.loads(json.dumps(self._key(ds, names)))
        f = self._cache / "key.json"
        if not f.exists():
            tmp = f.with_suffix(f".json.{os.getpid()}")
            tmp.write_text(json.dumps(key))
            os.replace(tmp, f)
        if json.loads(f.read_text()) != key:
            raise ValueError(f"{f}: settings, grid, variables or source coordinates differ from this call")

    def __call__(self, bundle: DataBundle) -> DataBundle:
        ds = bundle.data
        nt = ds.sizes.get("time", 0)
        if self._cache is None and nt <= self._chunk:
            return self._inner(bundle)
        names = [v.name for v in bundle.meta.variables if v.name in ds.data_vars]
        if self._cache is None:
            parts, meta = self._regrid(ds, bundle.meta, list(range(nt)), names, check_first=False)
        else:
            self._check_key(ds, names)
            times = ds["time"].values
            days = times.astype("datetime64[D]")
            parts = []
            for day in np.unique(days):
                idx = np.nonzero(days == day)[0]
                f = self._cache / f"{str(day).replace('-', '')}.npz"
                if f.exists():
                    with np.load(f) as z:
                        if not np.array_equal(z["time"], times[idx]):
                            raise ValueError(f"{f}: records {z['time']} differ from this call's {times[idx]}")
                        parts.append(xr.Dataset({str(n): (tuple(str(d) for d in z[f"dims_{n}"]), z[n])
                                                 for n in z["names"]},
                                                coords={"time": z["time"], "latitude": z["latitude"],
                                                        "longitude": z["longitude"], "z": z["z"]}))
                    continue
                p, _ = self._regrid(ds, bundle.meta, list(idx), names, check_first=True)
                arrays = {n: np.concatenate([q[n].values for q in p], axis=0) for n in p[0].data_vars}
                tmp = f.with_suffix(f".{os.getpid()}.npz")
                np.savez(tmp, names=np.array(list(arrays)), time=np.concatenate([q["time"].values for q in p]),
                         latitude=p[0]["latitude"].values, longitude=p[0]["longitude"].values, z=p[0]["z"].values,
                         **arrays, **{f"dims_{n}": np.array(p[0][n].dims) for n in arrays})
                os.replace(tmp, f)
                parts.extend(p)
            # the inner operator's own output meta (mask_aware_regrid.py, end of __call__)
            meta = dataclasses.replace(bundle.meta, target_grid_id=self._grid_id())
        first = parts[0]
        data_vars = {n: (first[n].dims, np.concatenate([p[n].values for p in parts], axis=0))
                     for n in first.data_vars}
        coords = {c: (np.concatenate([p[c].values for p in parts]) if c == "time" else first[c].values)
                  for c in first.coords}
        return DataBundle(data=xr.Dataset(data_vars=data_vars, coords=coords), meta=meta)

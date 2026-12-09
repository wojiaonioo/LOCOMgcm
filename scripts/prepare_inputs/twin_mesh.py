#!/usr/bin/env python3
"""Closed bathymetry of a twin grid: wet columns that reach the main basin only through the open-boundary ring,
or not at all, become land.

  prepare CONFIG OUT_DIR      stages 1a and 1b of the open-mesh case CONFIG (bathymetry from GEBCO), run directory
                              OUT_DIR/mesh-open; configs/twin/mesh/win_20190111.yaml for the 160 x 152 twin grid,
                              configs/twin/b_std/mesh_open_40x38.yaml for the 40 x 38 grid of the error statistics
  close PREP_RUN OUT_ZARR     copy of PREP_RUN/_pipeline_meta/preprocessed_cf/prepared_mesh.zarr with the bathymetry
                              of those columns set to 0, and cells.json beside it; --expect CELLS.json compares the
                              list with the archived one (configs/twin/mesh/closed_cells.json, 236 columns, or
                              configs/twin/b_std/closed_cells_40x38.json, 13 columns)

Rule: surface wet columns (hFacC[0] > 0) are joined across open faces (hFacW[0] > 0 between i-1 and i, hFacS[0] > 0
between j-1 and j).  The open-boundary ring (i = 0, nx-1, j = 0, ny-1) is left out, the largest remaining component
is the main basin, and every other component becomes land.  A ring column becomes land too when none of its open
faces leads into the main basin or along the ring to a ring column that does.  The case configurations read
OUT_ZARR through sources.mesh_closed.path.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def analyse(hc, hw, hs):
    import numpy as np
    nz, ny, nx = hc.shape
    wet = hc[0] > 0
    ring = np.zeros((ny, nx), bool)
    ring[0, :] = ring[-1, :] = ring[:, 0] = ring[:, -1] = True
    parent = np.arange(ny * nx)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    inner = wet & ~ring
    for j in range(ny):
        for i in range(1, nx):
            if hw[0, j, i] > 0 and inner[j, i - 1] and inner[j, i]:
                union(j * nx + i - 1, j * nx + i)
    for j in range(1, ny):
        for i in range(nx):
            if hs[0, j, i] > 0 and inner[j - 1, i] and inner[j, i]:
                union((j - 1) * nx + i, j * nx + i)
    roots = np.array([find(k) for k in range(ny * nx)]).reshape(ny, nx)
    labels = np.where(inner, roots, -1)
    ids, counts = np.unique(labels[inner], return_counts=True)
    basin = labels == ids[np.argmax(counts)]
    good_ring = np.zeros_like(ring)
    changed = True
    while changed:
        changed = False
        for j, i in zip(*np.nonzero(ring & wet & ~good_ring)):
            for dj, di, face in ((0, -1, hw[0, j, i]), (0, 1, hw[0, j, i + 1] if i + 1 < nx else 0),
                                 (-1, 0, hs[0, j, i]), (1, 0, hs[0, j + 1, i] if j + 1 < ny else 0)):
                jj, ii = j + dj, i + di
                if face > 0 and 0 <= jj < ny and 0 <= ii < nx and (basin[jj, ii] or good_ring[jj, ii]):
                    good_ring[j, i] = True
                    changed = True
                    break
    land = (inner & ~basin) | (ring & wet & ~good_ring)
    return dict(nx=nx, ny=ny, wet_columns=int(wet.sum()), main_basin_columns=int(basin.sum()),
                to_land=[[int(a), int(b)] for a, b in zip(*np.nonzero(land))], n_to_land=int(land.sum())), land


def prepare(a):
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "experiments.pipeline_v2.run_pipeline", "--config", str(a.config.resolve()), "--run-id", "mesh-open",
           "--set", "run.experiment_name=mesh-open", "--set", "run.device=cpu", "--set", f"output.root={out}",
           "--set", f"cache.root={out / 'cache'}", "--output", str(out), "--stages", "1a,1b"]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=os.environ.get("LOCOMGCM_SOURCE", "."))


def close(a):
    import numpy as np
    import zarr
    src = (a.prep_run / "_pipeline_meta/preprocessed_cf/prepared_mesh.zarr").resolve()
    with np.load(a.prep_run / "_pipeline_meta/model_input/grid/tensors.npz") as t:
        rep, land = analyse(t["hFacC"], t["hFacW"], t["hFacS"])
    if a.out_zarr.exists():
        shutil.rmtree(a.out_zarr)
    a.out_zarr.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, a.out_zarr)
    g = zarr.open_group(str(a.out_zarr), mode="r+")
    before = np.asarray(g["bathymetry"][...])
    if before.shape != land.shape:
        raise SystemExit(f"mesh bathymetry {before.shape} != grid {land.shape}")
    g["bathymetry"][...] = np.where(land, 0.0, before).astype(before.dtype)
    meta = json.loads(g.attrs["bundle_meta"])
    meta.setdefault("extras", {})["close_cut_off_columns"] = dict(
        rule="surface wet columns not joined to the largest component except through the open-boundary ring, "
             "and ring columns without an open face to that component", cells_j_i=rep["to_land"])
    g.attrs["bundle_meta"] = json.dumps(meta)
    (a.out_zarr.parent / "cells.json").write_text(json.dumps(rep, indent=1) + "\n")
    print("closed", rep["n_to_land"], "columns", flush=True)
    if a.expect:
        want = json.loads(a.expect.read_text())["to_land"]
        if want != rep["to_land"]:
            raise SystemExit(f"closed columns differ from {a.expect}: {len(rep['to_land'])} here, {len(want)} archived")
        print("same columns as", a.expect)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("prepare")
    q.add_argument("config", type=Path)
    q.add_argument("out", type=Path)
    q = sub.add_parser("close")
    q.add_argument("prep_run", type=Path)
    q.add_argument("out_zarr", type=Path)
    q.add_argument("--expect", type=Path)
    a = p.parse_args()
    prepare(a) if a.cmd == "prepare" else close(a)


if __name__ == "__main__":
    main()

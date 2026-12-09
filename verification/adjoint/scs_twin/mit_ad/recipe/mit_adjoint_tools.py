"""Helpers of the MITgcm adjoint runs of the twin comparison (Table 1).  numpy only; run_mit.sh and
runs_4x4.sh call them.

  stage-input NPZ TWIN_INPUT OUT_DIR      input set: twin input (binaries linked, namelists copied),
                                          the five initial-condition files written from the npz
  write-xx GRID_RUN_DIR SEED SIGNED_H OUT xx_theta/xx_salt.0000000000.{data,meta} = SIGNED_H * d(SEED)
  j RUN_DIR STEPS [OK|FAILED]             J of a run from its last-step T snapshot and its fc -> RUN_DIR/j.json
  cmp-runs RUN_A RUN_B STEPS OUT_JSON    last-step fields and J of two runs, hFacC equality
  judge WORK_DIR [OUT_JSON [white|smooth [ADJ_RUN]]]  gradient statistics and the finite-difference ladder of a run set
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np

NZ, NY, NX = 41, 152, 160
BOX = dict(i0=64, i1=101, j0=56, j1=93, k0=0, k1=9)   # 0-based, inclusive
V0 = 6.000823726165796e13
SEEDS = {"d1": 20261024, "d2": 20261025}
# Gaussian-smoothed directions (sigma 5 cells in i, j; 1 level in k)
SMOOTH_SEEDS = {"d3": 20261026, "d4": 20261027}
DIRECTION_SETS = {"white": SEEDS, "smooth": SMOOTH_SEEDS}
SCALE_T, SCALE_S = 1.0, 0.1
LADDER = [3, 6, 9, 12, 15, 18, 21, 24, 27]
IC = {"temp": "hydrogThetaFile", "salt": "hydrogSaltFile", "u": "uVelInitFile", "v": "vVelInitFile",
      "eta": "pSurfInitFile"}


def rd(path, shape):
    a = np.fromfile(path, dtype=">f8")
    if a.size != int(np.prod(shape)):
        raise SystemExit(f"{path}: {a.size} values, expected {shape}")
    return a.reshape(shape).astype(np.float64)


def grid(run_dir):
    d = Path(run_dir)
    return dict(hfc=rd(d / "hFacC.data", (NZ, NY, NX)), rac=rd(d / "RAC.data", (NY, NX)),
                drf=rd(d / "DRF.data", (NZ,)))


def control_mask(hfc):
    m = hfc > 0
    m[:, 0, :] = m[:, -1, :] = False
    m[:, :, 0] = m[:, :, -1] = False
    return m


def gaussian_kernel(sigma, radius):
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def smooth(a):
    for axis, (sigma, radius) in ((2, (5.0, 15)), (1, (5.0, 15)), (0, (1.0, 3))):
        k = gaussian_kernel(sigma, radius)
        a = np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), axis, a)
    return a


def direction(seed, hfc):
    z = np.random.default_rng(seed).standard_normal((2, NZ, NY, NX))
    m = control_mask(hfc)
    if seed in SMOOTH_SEEDS.values():
        out = []
        for slab, scale in ((z[0], SCALE_T), (z[1], SCALE_S)):
            a = np.where(m, smooth(slab), 0.0)
            out.append(a * (scale / np.sqrt((a[m] ** 2).mean())))
        return out[0], out[1]
    return np.where(m, SCALE_T * z[0], 0.0), np.where(m, SCALE_S * z[1], 0.0)


def write_meta(path, shape):
    dims = list(reversed(shape))
    lines = [f" nDims = [ {len(dims):3d} ];", " dimList = ["]
    lines += [f" {n:5d},{1:5d},{n:5d}{',' if i < len(dims) - 1 else ''}" for i, n in enumerate(dims)]
    lines += [" ];", " dataprec = [ 'float64' ];", " nrecords = [     1 ];", ""]
    Path(path).write_text("\n".join(lines))


def box_j(theta, g):
    b = BOX
    sl = (slice(b["k0"], b["k1"] + 1), slice(b["j0"], b["j1"] + 1), slice(b["i0"], b["i1"] + 1))
    w = g["hfc"][sl] * g["rac"][None, sl[1], sl[2]] * g["drf"][sl[0], None, None]
    return float((theta[sl] * w).sum() / V0)


def stage_input(npz, twin_input, out):
    x = np.load(npz)
    src, out = Path(twin_input), Path(out)
    out.mkdir(parents=True, exist_ok=False)
    rec = {"npz": str(npz), "twin_input": str(src), "iteration": int(x["iteration"]), "source": str(x["source"]),
           "files": {}}
    ic_names = {f"{v}.bin" for v in IC.values()}
    for p in sorted(src.iterdir()):
        if p.name in ic_names:
            continue
        if p.suffix in (".bin", ".meta"):
            os.symlink(p.resolve(), out / p.name)
            rec["files"][p.name] = "link " + str(p.resolve())
        else:
            shutil.copy2(p, out / p.name)
            rec["files"][p.name] = "copy " + str(p)
    for key, name in IC.items():
        a = np.ascontiguousarray(x[key], dtype=np.float64)
        want = (NY, NX) if key == "eta" else (NZ, NY, NX)
        if a.shape != want or not np.isfinite(a).all():
            raise SystemExit(f"{key}: shape {a.shape} (want {want}) or not finite")
        if (src / f"{name}.bin").stat().st_size != a.size * 8:
            raise SystemExit(f"{name}.bin: size differs from the twin's")
        a.astype(">f8").tofile(out / f"{name}.bin")
        rec["files"][f"{name}.bin"] = f"npz[{key}] big-endian float64"
    (out / "stage_input.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k != "files"}))


def write_xx(grid_run, seed, signed_h, out):
    """SEED 0 writes exact zeros (the base runs)."""
    g = grid(grid_run)
    if int(seed) == 0:
        dT = dS = np.zeros((NZ, NY, NX))
    else:
        dT, dS = direction(int(seed), g["hfc"])
    h = float(signed_h)
    out = Path(out)
    for name, d in (("xx_theta", dT), ("xx_salt", dS)):
        (h * d).astype(">f8").tofile(out / f"{name}.0000000000.data")
        write_meta(out / f"{name}.0000000000.meta", (NZ, NY, NX))


def read_fc(run_dir):
    p = Path(run_dir) / "costfunction.0000"
    if not p.exists():
        return None
    m = re.search(r"fc\s*=\s*([-+0-9.EeDd]+)", p.read_text())
    return float(m.group(1).replace("D", "E").replace("d", "e")) if m else None


def j_of_run(run_dir, steps, status="OK"):
    d = Path(run_dir)
    g = grid(d)
    rec = {"run": d.name, "steps": int(steps), "ended_normally": status == "OK", "fc": read_fc(d)}
    t = d / f"T.{int(steps):010d}.data"
    if t.exists():
        theta = rd(t, (NZ, NY, NX))
        rec["J"] = box_j(theta, g)
        rec["T_finite"] = bool(np.isfinite(theta).all())
        if rec["fc"] is not None:
            rec["rel_J_fc"] = abs(rec["J"] - rec["fc"]) / abs(rec["J"])
    else:
        rec["J"] = None
    (d / "j.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec))
    return rec


def cmp_runs(run_a, run_b, steps, out_json):
    """Last-step T, S, U, V, Eta of two runs and their J; hFacC of both runs."""
    a, b = Path(run_a), Path(run_b)
    rec = {"a": a.name, "b": b.name, "steps": int(steps),
           "hFacC_equal": bool(np.array_equal(rd(a / "hFacC.data", (NZ, NY, NX)), rd(b / "hFacC.data", (NZ, NY, NX))))}
    for f in ("T", "S", "U", "V", "Eta"):
        shape = (NY, NX) if f == "Eta" else (NZ, NY, NX)
        pa, pb = a / f"{f}.{int(steps):010d}.data", b / f"{f}.{int(steps):010d}.data"
        if pa.exists() and pb.exists():
            x, y = rd(pa, shape), rd(pb, shape)
            d = np.abs(x - y)
            idx = np.unravel_index(int(np.argmax(d)), d.shape)
            rec[f] = {"max_abs_diff": float(d.max()), "argmax": [int(q) for q in idx],
                      "rms_diff": float(np.sqrt((d * d).mean())), "bitwise_equal": bool(np.array_equal(x, y))}
    ja, jb = (json.loads((r / "j.json").read_text()) for r in (a, b))
    rec["J_a"], rec["J_b"] = ja.get("J"), jb.get("J")
    Path(out_json).write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec))


def ulp(x):
    return math.ulp(abs(x))


def grad_stats(gT, gS, g, xc=None, yc=None):
    hfc = g["hfc"]
    wet = hfc > 0
    m = control_mask(hfc)
    depth_c = np.cumsum(g["drf"]) - 0.5 * g["drf"]
    out = {}
    for name, a in (("T", gT), ("S", gS)):
        k, j, i = np.unravel_index(int(np.argmax(np.abs(a))), a.shape)
        e = {"finite": bool(np.isfinite(a).all()), "norm2": float(np.sqrt((a * a).sum())),
             "maxabs": float(np.abs(a).max()), "argmax_kji": [int(k), int(j), int(i)],
             "value_at_max": float(a[k, j, i]), "depth_m_at_max": float(depth_c[k]),
             "sum": float(a.sum()), "nonzero": int((a != 0).sum()),
             "nonzero_off_control": int(((a != 0) & ~m).sum()),
             "nonzero_dry": int(((a != 0) & ~wet).sum())}
        if xc is not None:
            e["lon_lat_at_max"] = [float(xc[j, i]), float(yc[j, i])]
        b = BOX
        cols = np.zeros((NY, NX), bool)
        cols[b["j0"]:b["j1"] + 1, b["i0"]:b["i1"] + 1] = True
        e["share_norm2sq_in_box_columns"] = float((a[:, cols] ** 2).sum() / max((a * a).sum(), 1e-300))
        order = np.argsort(np.abs(a).ravel())[::-1][:10]
        e["top10"] = [[*map(int, np.unravel_index(int(q), a.shape)), float(a.ravel()[q])] for q in order]
        out[name] = e
    return out


def judge(work, out_json=None, dset="white", adj_name="adj_432"):
    seeds = DIRECTION_SETS[dset]
    work = Path(work)
    runs = work / "runs"
    g = grid(runs / "fwd_base")
    xc = rd(runs / "fwd_base" / "XC.data", (NY, NX))
    yc = rd(runs / "fwd_base" / "YC.data", (NY, NX))
    J = {}
    for p in sorted(runs.glob("*/j.json")):
        J[p.parent.name] = json.loads(p.read_text())
    res = {"J_records": J}
    adj = runs / adj_name
    gT = rd(adj / "adxx_theta.0000000000.data", (NZ, NY, NX))
    gS = rd(adj / "adxx_salt.0000000000.data", (NZ, NY, NX))
    res["gradient"] = grad_stats(gT, gS, g, xc, yc)
    a144 = runs / "adj_144"
    if (a144 / "adxx_theta.0000000000.data").exists():
        res["gradient_144"] = grad_stats(rd(a144 / "adxx_theta.0000000000.data", (NZ, NY, NX)),
                                         rd(a144 / "adxx_salt.0000000000.data", (NZ, NY, NX)), g, xc, yc)
    Jc = J["fwd_base"]["J"]
    terms = {"4ulp": 4 * ulp(Jc)}
    if J.get("fwd_repeat", {}).get("J") is not None:
        terms["repeat"] = abs(Jc - J["fwd_repeat"]["J"])
    ja = J.get(adj_name, {})
    if ja.get("J") is not None:
        terms["adj_run"] = abs(Jc - ja["J"])
        terms["adj_run_source"] = "T snapshot"
    elif ja.get("fc") is not None:
        terms["adj_run"] = abs(Jc - ja["fc"])
        terms["adj_run_source"] = "fc (15 digits)"
    eta = max(v for k, v in terms.items() if k != "adj_run_source")
    res["eta"] = {"value": eta, "terms": terms, "J_base": Jc}
    c1_pass = (ja.get("fc") is not None and math.isfinite(ja["fc"]) and res["gradient"]["T"]["finite"]
               and res["gradient"]["S"]["finite"] and ja.get("ended_normally", False))
    res["C1"] = "pass" if c1_pass else "fail"
    lad = {}
    verdicts = {}
    for dn, seed in seeds.items():
        dT, dS = direction(seed, g["hfc"])
        AD_T, AD_S = float((gT * dT).sum()), float((gS * dS).sum())
        AD = AD_T + AD_S
        rows = []
        for k in LADDER:
            h = 2.0 ** -k
            jp, jm = J.get(f"fd_{dn}_k{k:02d}_p", {}).get("J"), J.get(f"fd_{dn}_k{k:02d}_m", {}).get("J")
            if jp is None or jm is None:
                rows.append({"k": k, "h": h, "missing": True})
                continue
            cd = (jp - jm) / (2 * h)
            rows.append({"k": k, "h": h, "J_plus": jp, "J_minus": jm, "CD": cd, "AD": AD,
                         "rel": abs(cd - AD) / abs(AD), "r_plus": jp - Jc - h * AD, "r_minus": jm - Jc + h * AD,
                         "noise_rel": eta / (h * abs(AD))})
        by_k = {r["k"]: r for r in rows if not r.get("missing")}
        small = [by_k.get(24), by_k.get(27)]
        cons = any(r is not None and r["rel"] <= max(1e-3, 3 * r["noise_rel"]) for r in small)
        incons = all(r is not None and r["rel"] > 1e-2 for r in small)
        verdicts[dn] = "consistent" if cons else ("inconsistent" if incons else "undetermined")
        mid = [r for r in rows if not r.get("missing") and r["k"] <= 21]
        lad[dn] = {"seed": seed, "AD": AD, "AD_T": AD_T, "AD_S": AD_S,
                   "d_stats": {"sum_dT": float(dT.sum()), "sumsq_dT": float((dT * dT).sum()),
                               "sum_dS": float(dS.sum()), "dT_first_control": float(dT[0, 1, 1])},
                   "rows": rows, "verdict": verdicts[dn],
                   "max_rel_k3_to_21": max((r["rel"] for r in mid), default=None)}
    res["ladder"] = lad
    v = list(verdicts.values())
    res["C2"] = "pass" if all(x == "consistent" for x in v) else ("fail" if "inconsistent" in v else "undetermined")
    res["verdict"] = ("usable" if res["C1"] == "pass" and res["C2"] == "pass" else
                      "not_usable" if "fail" in (res["C1"], res["C2"]) else "undetermined")
    js = json.dumps(res, indent=1)
    if out_json:
        Path(out_json).write_text(js + "\n")
    print(json.dumps({"C1": res["C1"], "C2": res["C2"], "verdict": res["verdict"], "eta": res["eta"],
                      "ladder": {d: {"AD": l["AD"], "verdict": l["verdict"]} for d, l in lad.items()}}, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "stage-input":
        stage_input(*sys.argv[2:5])
    elif cmd == "write-xx":
        write_xx(*sys.argv[2:6])
    elif cmd == "j":
        j_of_run(*sys.argv[2:5])
    elif cmd == "cmp-runs":
        cmp_runs(*sys.argv[2:6])
    elif cmd == "judge":
        judge(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None, sys.argv[4] if len(sys.argv) > 4 else "white",
              sys.argv[5] if len(sys.argv) > 5 else "adj_432")
    else:
        raise SystemExit(__doc__)

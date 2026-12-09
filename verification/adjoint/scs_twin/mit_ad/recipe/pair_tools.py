#!/usr/bin/env python3
"""Comparison tools for the twin box-mean temperature gradient against the MITgcm Tapenade adjoint
on the 5 x 8 and 4 x 4 process layouts (numpy only).

  jgate NEW_J_JSON REF_J_JSON OUT_JSON
        forward cost check of the 4 x 4 run (NEW) against the 5 x 8 run (REF), relative difference
        at most 1e-12; exit status 1 when it fails
  compare CASE L_T L_S M58_T M58_S M44_T M44_S L_HFAC MIT_HFAC OUT_JSON
        the three pairs (LOCOMgcm vs MITgcm 5 x 8, MITgcm 4 x 4 vs 5 x 8, LOCOMgcm vs MITgcm 4 x 4)
        for temperature and salinity: maximum and L2 differences, per-level and distance-to-boundary
        tables, and summary comparison
  odd PAIR_JSON OUT_JSON
        salinity: at the largest-difference cells of the three pairs, which run lies apart
  cg2d STDOUT_5x8 STDOUT_4x4 OUT_JSON
        per-step cg2d Sum(rhs) and cg2d_iters from the MITgcm standard output of the two layouts

Gradient files are big-endian float64, one global (41, 152, 160) array in [k, j, i] order.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

NZ, NY, NX = 41, 152, 160
J_GATE = 1e-12
BINS = ((0, 0), (1, 3), (4, 10), (11, 10**6))
PAIRS = ("LOCOMgcm_vs_5x8", "4x4_vs_5x8", "LOCOMgcm_vs_4x4")


def load(p):
    a = np.fromfile(p, dtype=">f8")
    if a.size != NZ * NY * NX:
        raise SystemExit(f"{p}: {a.size} values")
    return a.reshape(NZ, NY, NX).astype(np.float64)


def jgate(new, ref, out):
    a, b = json.loads(Path(new).read_text()), json.loads(Path(ref).read_text())
    ok = bool(a.get("ended_normally")) and a.get("J") is not None and b.get("J") is not None
    rel = abs(a["J"] - b["J"]) / abs(b["J"]) if ok else None
    passed = ok and np.isfinite(a["J"]) and rel <= J_GATE
    rec = dict(J_4x4=a.get("J"), J_5x8=b.get("J"), fc_4x4=a.get("fc"), fc_5x8=b.get("fc"), rel=rel,
               threshold=J_GATE, bitwise_equal=(a.get("J") == b.get("J")), status="pass" if passed else "fail",
               new=str(new), ref=str(ref))
    Path(out).write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec))
    return 0 if passed else 1


def pair_stats(a, b, wet, dist):
    """a - b over wet cells, scaled by max|b| (b is the reference of the pair)."""
    diff = np.zeros_like(a)
    diff[wet] = np.abs(a[wet] - b[wet])
    scale = float(np.max(np.abs(b[wet])))
    flat = int(np.argmax(diff))
    k, j, i = (int(x) for x in np.unravel_index(flat, diff.shape))
    av, bv = a[wet], b[wet]
    per_level = []
    for kk in range(NZ):
        m = wet[kk]
        per_level.append(float(diff[kk][m].max() / scale) if m.any() else None)
    bins = {}
    for lo, hi in BINS:
        m = wet & (dist >= lo) & (dist <= hi)
        bins[f"{lo}-{hi if hi < 10**6 else 'inf'}"] = float(diff[m].max() / scale) if m.any() else None
    top = np.argsort(diff, axis=None)[::-1][:10]
    return dict(r_inf=float(diff.max() / scale), max_abs_diff=float(diff.max()), max_abs_ref=scale,
                l2_relative=float(np.sqrt(((av - bv) ** 2).sum()) / np.sqrt((bv ** 2).sum())),
                cosine=float((av * bv).sum() / np.sqrt((av ** 2).sum() * (bv ** 2).sum())),
                argmax_kji=[k, j, i], cells_from_boundary=int(dist[j, i]),
                per_level_over_max_ref=per_level, by_cells_from_boundary=bins,
                top10_kji=[[int(x) for x in np.unravel_index(int(t), diff.shape)] for t in top])


def compare(case, l_t, l_s, m58_t, m58_s, m44_t, m44_s, l_hfac, mit_hfac, out):
    wet = load(l_hfac) > 0
    wet_mit = load(mit_hfac) > 0
    jj, ii = np.indices((NY, NX))
    dist = np.minimum(np.minimum(jj, NY - 1 - jj), np.minimum(ii, NX - 1 - ii))
    res = dict(case=case, wet_cells=int(wet.sum()), wet_mask_equal_to_mit=bool(np.array_equal(wet, wet_mit)),
               files=dict(l_t=l_t, l_s=l_s, m58_t=m58_t, m58_s=m58_s, m44_t=m44_t, m44_s=m44_s), fields={})
    for name, (pl, p58, p44) in (("temp", (l_t, m58_t, m44_t)), ("salt", (l_s, m58_s, m44_s))):
        g_l, g58, g44 = load(pl), load(p58), load(p44)
        f = {PAIRS[0]: pair_stats(g_l, g58, wet, dist), PAIRS[1]: pair_stats(g44, g58, wet, dist),
             PAIRS[2]: pair_stats(g_l, g44, wet, dist),
             "finite": bool(np.isfinite(g_l).all() and np.isfinite(g58).all() and np.isfinite(g44).all()),
             "off_wet_nonzero_4x4": int((g44[~wet] != 0).sum())}
        for key in PAIRS:
            k, j, i = f[key]["argmax_kji"]
            f[key]["values_at_argmax"] = dict(LOCOMgcm=float(g_l[k, j, i]), MITgcm_5x8=float(g58[k, j, i]),
                                              MITgcm_4x4=float(g44[k, j, i]))
        top_l = {tuple(x) for x in f[PAIRS[0]]["top10_kji"]}
        top_m = {tuple(x) for x in f[PAIRS[1]]["top10_kji"]}
        f["top10_overlap"] = len(top_l & top_m)
        f["top10_at_bottom_level"] = {PAIRS[0]: sum(x[0] == NZ - 1 for x in top_l),
                                      PAIRS[1]: sum(x[0] == NZ - 1 for x in top_m)}
        # bottom level, scaled by the bottom level's own largest |g_5x8|
        mb = wet[NZ - 1]
        sb = float(np.abs(g58[NZ - 1][mb]).max())
        f["bottom_level_local"] = {"max_abs_5x8": sb,
                                   PAIRS[0]: float(np.abs(g_l - g58)[NZ - 1][mb].max() / sb),
                                   PAIRS[1]: float(np.abs(g44 - g58)[NZ - 1][mb].max() / sb)}
        res["fields"][name] = f
    s = res["fields"]["salt"]
    d_l, d_m, k_star = s[PAIRS[0]]["r_inf"], s[PAIRS[1]]["r_inf"], s[PAIRS[1]]["argmax_kji"][0]
    if d_m <= 0.1 * d_l:
        v = "B_LOCOMgcm_structural_difference"
    elif d_m >= 0.3 * d_l and k_star >= 38:
        v = "A_within_MITgcm_roundoff_sensitivity"
    else:
        v = "undetermined"
    res["verdict"] = dict(D_LOCOMgcm_vs_5x8=d_l, D_4x4_vs_5x8=d_m, D_LOCOMgcm_vs_4x4=s[PAIRS[2]]["r_inf"],
                          ratio=d_m / d_l, k_star=k_star, verdict=v)
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["verdict"]))
    for name in ("temp", "salt"):
        f = res["fields"][name]
        for key in PAIRS:
            p = f[key]
            print(f"{case} {name} {key}: r_inf {p['r_inf']:.3e} l2 {p['l2_relative']:.3e} at {p['argmax_kji']} "
                  f"k38-40 {[None if x is None else float(f'{x:.2e}') for x in p['per_level_over_max_ref'][38:]]} "
                  f"vals {p['values_at_argmax']}")


def odd(pair_json, out):
    """Salinity, descriptive: at the union of the top-10 cells of the three pairs, which run lies apart from the
    other two (the other two within 1% of the three-way spread), or none."""
    pr = json.loads(Path(pair_json).read_text())
    fl, f = pr["files"], pr["fields"]["salt"]
    g = {"LOCOMgcm": load(fl["l_s"]), "5x8": load(fl["m58_s"]), "4x4": load(fl["m44_s"])}
    scale = float(np.abs(g["5x8"]).max())
    cells = []
    for key in PAIRS:
        cells += [tuple(x) for x in f[key]["top10_kji"] if tuple(x) not in cells]
    counts, rows = {"LOCOMgcm": 0, "5x8": 0, "4x4": 0, "none": 0}, []
    for x in cells:
        v = {n: float(a[x]) for n, a in g.items()}
        spread = max(abs(v["LOCOMgcm"] - v["5x8"]), abs(v["LOCOMgcm"] - v["4x4"]), abs(v["5x8"] - v["4x4"]))
        o = "none"
        for name, (p, q) in (("LOCOMgcm", ("5x8", "4x4")), ("5x8", ("LOCOMgcm", "4x4")),
                             ("4x4", ("LOCOMgcm", "5x8"))):
            if abs(v[p] - v[q]) <= 0.01 * spread:
                o = name
        counts[o] += 1
        rows.append(dict(kji=list(x), values=v, odd_one=o, spread_over_max_5x8=spread / scale))
    rec = dict(case=pr["case"], cells=len(cells), odd_one_counts=counts, rows=rows)
    Path(out).write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({"case": rec["case"], "cells": rec["cells"], "odd_one_counts": counts}))


def cg2d(a, b, out):
    def parse(p):
        txt = Path(p).read_text(errors="replace").splitlines()
        rhs = [tuple(float(x) for x in m.groups()) for m in
               (re.search(r"cg2d: Sum\(rhs\),rhsMax =\s*(\S+)\s+(\S+)", ln) for ln in txt) if m]
        it = [int(m.group(1)) for m in (re.search(r"cg2d_iters\(min,last\) =\s*\S+\s+(\d+)", ln) for ln in txt) if m]
        return rhs, it
    (ra, ia), (rb, ib) = parse(a), parse(b)
    n = min(len(ra), len(rb))
    first = next((s for s in range(n) if ra[s] != rb[s]), None)
    rel_sum = [abs(ra[s][0] - rb[s][0]) / abs(ra[s][0]) for s in range(n)]
    rec = dict(steps_5x8=len(ra), steps_4x4=len(rb), first_step_index_differing=first,
               max_rel_sum_rhs=max(rel_sum) if rel_sum else None,
               rel_sum_rhs_at=[[s, rel_sum[s]] for s in (0, 1, 10, 100, n - 1) if 0 <= s < n],
               rhsMax_equal_all=all(ra[s][1] == rb[s][1] for s in range(n)),
               cg2d_iters_5x8=ia, cg2d_iters_4x4=ib)
    Path(out).write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "jgate" and len(sys.argv) == 5:
        sys.exit(jgate(*sys.argv[2:5]))
    elif cmd == "compare" and len(sys.argv) == 12:
        compare(*sys.argv[2:12])
    elif cmd == "odd" and len(sys.argv) == 4:
        odd(*sys.argv[2:4])
    elif cmd == "cg2d" and len(sys.argv) == 5:
        cg2d(*sys.argv[2:5])
    else:
        raise SystemExit(__doc__)

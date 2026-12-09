#!/usr/bin/env python3
"""Derive the all-on accelerator switch set from the model's own accelerator registry; print sourceable export lines.

The only trustworthy source of the switch list is ``locomgcm.accel.registry.REGISTRY`` itself: a switch
added to the registry is picked up here automatically, whereas a hand-written list goes stale.

Usage:  python3 derive_arm.py [--grid latlon|cube] [--hydro hydrostatic|nonhydrostatic]
                              [--dist single|multi]
Output: one `export K=V` per line, and the reachability ledger as comments.
"""
from __future__ import annotations

import argparse
import sys

from locomgcm.accel.registry import REGISTRY


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="latlon")
    ap.add_argument("--hydro", default="hydrostatic")
    ap.add_argument("--dist", default="multi")
    args = ap.parse_args()

    on, unreachable, default_on = [], [], []
    for key, spec in sorted(REGISTRY.items()):
        fams = list(spec.grid_families or ())
        hyd = spec.hydrostatic
        dis = list(spec.distributed or ())
        env = spec.env_var
        kind = spec.setting_kind
        lib_default = bool(spec.default)

        why = []
        if fams and args.grid not in fams:
            why.append(f"grid family {'/'.join(fams)} only")
        if hyd == "nonhydrostatic_only" and args.hydro == "hydrostatic":
            why.append("nonhydrostatic only")
        if hyd == "hydrostatic_only" and args.hydro != "hydrostatic":
            why.append("hydrostatic only")
        if dis and args.dist not in dis:
            why.append(f"parallel layout {'/'.join(dis)} only")
        if why:
            unreachable.append((key, env, "; ".join(why)))
            continue

        # The "on" value of a backend switch is not "1"; "1" would be rejected.
        value = "cuda" if kind == "backend" else "1"
        if lib_default:
            default_on.append((key, env))
        on.append((key, env, value))

    print(f"# all-on switch set derived from REGISTRY ({len(REGISTRY)} registered switches)")
    print(f"# case: grid={args.grid} hydro={args.hydro} dist={args.dist}")
    print(f"# reachable {len(on)}, of which on by library default {len(default_on)}, "
          f"set explicitly {len(on)-len(default_on)}")
    print(f"# unreachable {len(unreachable)}:")
    for key, env, why in unreachable:
        print(f"#   {key:26s} {env:32s} {why}")
    print()
    for key, env, value in on:
        mark = "  # on by library default, written out to record the source" if any(k == key for k, _ in default_on) else ""
        print(f"export {env}={value}{mark}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

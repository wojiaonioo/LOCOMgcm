#!/usr/bin/env python3
"""Accelerator switches of the three timing configurations of Section 4; prints sourceable export lines.

  forward       forward baseline: every registry switch at its library default, with only the six native
                reverse kernels switched on;
  forward_fast  forward, all on: every reachable switch on (the derivation of derive_arm.py);
  value_grad    gradient: as forward, plus LOCOMGCM_CG2D_CUDA_GRAPH=1.

All three compile model_step (LOCOMGCM_COMPILE_TARGET=model_step, LOCOMGCM_COMPILE_DYNAMIC=0,
LOCOMGCM_COMPILE_FULLGRAPH=0, LOCOMGCM_CHECK_LEVEL=production); none uses eager execution.  The switch list
is computed from locomgcm.accel.registry.REGISTRY, so a switch added to the registry is picked up; --check
compares the output item by item with a recorded verdict.json, to catch drift.

Usage:
  arm_env.py forward|forward_fast|value_grad [--world N] [--grid latlon|cube]
             [--hydro hydrostatic|nonhydrostatic] [--model MODEL_ROOT] [--check verdict.json]
  --model defaults to LOCOMGCM_ROOT, then to the locomgcm the interpreter can import.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

# The six native reverse kernels of the gradient configuration (GRAD_ON of grad_cost.py without the cg2d graph).
NATIVE_REVERSE = ("LOCOMGCM_EOS_CUDA", "LOCOMGCM_KPP_STATEKPP_CUDA", "LOCOMGCM_KPP_BLMIX_CUDA",
                  "LOCOMGCM_IVADV_FUSED_BACKEND", "LOCOMGCM_KPP_BLDEPTH_CUDA", "LOCOMGCM_DST3_CUDA")
COMPILE = {"LOCOMGCM_COMPILE_TARGET": "model_step", "LOCOMGCM_COMPILE_DYNAMIC": "0",
           "LOCOMGCM_COMPILE_FULLGRAPH": "0", "LOCOMGCM_CHECK_LEVEL": "production"}
# Every timing point compiles cold and records recompilations.
RUNTIME = {"TORCHINDUCTOR_FX_GRAPH_CACHE": "0", "TORCHINDUCTOR_AUTOGRAD_CACHE": "0",
           "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "TORCH_LOGS": "recompiles"}


def load_registry(model):
    if model:
        sys.path.insert(0, str(Path(model).resolve()))
    from locomgcm.accel.registry import REGISTRY  # noqa: E402
    import locomgcm
    root = Path(locomgcm.__file__).resolve().parent.parent
    head = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True).stdout.strip() or "unknown"
    return REGISTRY, root, head


def reachable(spec, grid, hydro, dist):
    why = []
    fams = list(spec.grid_families or ())
    if fams and grid not in fams:
        why.append("grid family " + "/".join(fams) + " only")
    if spec.hydrostatic == "nonhydrostatic_only" and hydro == "hydrostatic":
        why.append("nonhydrostatic only")
    if spec.hydrostatic == "hydrostatic_only" and hydro != "hydrostatic":
        why.append("hydrostatic only")
    dis = list(spec.distributed or ())
    if dis and dist not in dis:
        why.append("parallel layout " + "/".join(dis) + " only")
    return why


def spelling(spec, on):
    if spec.setting_kind == "backend":
        return "cuda" if on else ""
    return "1" if on else "0"


def switches(registry, mode, grid, hydro, dist):
    env, skipped = {}, []
    for key, spec in sorted(registry.items()):
        var = spec.env_var
        why = reachable(spec, grid, hydro, dist)
        if why:
            skipped.append((key, var, "; ".join(why)))
            continue
        if var in COMPILE:
            continue
        if mode == "forward_fast":
            on = True
        else:
            on = bool(spec.default) or var in NATIVE_REVERSE
        env[var] = spelling(spec, on)
    if mode == "value_grad":
        env["LOCOMGCM_CG2D_CUDA_GRAPH"] = "1"
    env.update(COMPILE)
    return env, skipped


def topology(world):
    if world <= 1:
        return {}
    return {"LOCOMGCM_NPX": str(world), "LOCOMGCM_NPY": "1"}


def check(registry, env, extra, verdict, mode, grid, hydro, dist):
    import json
    record = json.loads(Path(verdict).read_text())
    arm = next((a for a in record["arms"] if a["name"] == mode), None)
    if arm is None:
        return [f"{verdict} has no configuration named {mode}"]
    recorded = arm["environment"]
    diffs = []
    for key, spec in sorted(registry.items()):
        var = spec.env_var
        if var in COMPILE:
            continue
        library = spelling(spec, bool(spec.default))
        # This script does not write unreachable switches; a record holding the library default is the same.
        ours = env.get(var, library)
        theirs = recorded.get(var, library)
        if theirs != ours:
            diffs.append(f"{var}: this script {ours!r}, record {theirs!r}")
    for var, value in {**COMPILE, **extra}.items():
        theirs = recorded.get(var)
        if theirs is not None and theirs != value:
            diffs.append(f"{var}: this script {value!r}, record {theirs!r}")
    known = {spec.env_var for spec in registry.values()} | set(env) | {"LOCOMGCM_PYTHON"}
    for var in sorted(recorded):
        if var.startswith("LOCOMGCM_") and var not in known:
            diffs.append(f"{var}: record has {recorded[var]!r}, this script has none")
    return diffs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("forward", "forward_fast", "value_grad"))
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--grid", default="latlon")
    ap.add_argument("--hydro", default="hydrostatic")
    ap.add_argument("--model", default=os.environ.get("LOCOMGCM_ROOT"))
    ap.add_argument("--check", metavar="VERDICT_JSON")
    args = ap.parse_args()
    dist = "single" if args.world == 1 else "multi"
    registry, root, head = load_registry(args.model)
    env, skipped = switches(registry, args.mode, args.grid, args.hydro, dist)
    extra = {**topology(args.world), **RUNTIME}
    if args.check:
        diffs = check(registry, env, extra, args.check, args.mode, args.grid, args.hydro, dist)
        for line in diffs:
            print(line)
        print(f"{'DIFF' if diffs else 'SAME'} {args.mode} world={args.world} against {args.check}")
        return 1 if diffs else 0
    print(f"# timing configuration {args.mode}, world={args.world} grid={args.grid} hydro={args.hydro}")
    print(f"# switches from locomgcm.accel.registry of {root} ({head}), {len(registry)} registered switches, "
          f"{len(skipped)} unreachable")
    for key, var, why in skipped:
        print(f"#   {key:26s} {var:32s} {why}")
    for var, value in env.items():
        mark = "  # one of the six native reverse kernels" if var in NATIVE_REVERSE else ""
        if args.mode == "value_grad" and var == "LOCOMGCM_CG2D_CUDA_GRAPH":
            mark = "  # the only switch in which the gradient configuration differs from forward"
        print(f"export {var}={value}{mark}")
    print("# device count and compile cache (every point compiles cold)")
    for var, value in extra.items():
        print(f"export {var}={value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Run the fixed cs32x15 cube case and dump full state at checkpoint steps.

Single entry point for single- and multi-rank runs.

For ``--ranks 1`` no process group is created; this is the reference path.

For ``--ranks R > 1`` (R in {2, 3, 6}), ``mp.spawn`` launches R worker
processes under Gloo CPU.  Each worker:
  1. Builds the full global grid + state (identical on every rank).
  2. Scatters the IC state fields to the local face subset owned by this rank.
  3. Sets ``model.cube_ctx`` to the per-rank ``CubeRankContext`` so step_cube
     routes the in-step exchanges to the distributed path.
  4. Runs the step loop on the local state.
  5. At dump points, gathers the local state + caches back to global face
     order (rank 0 writes npz; format identical to the single-rank output).

Full state per checkpoint (the AB2 history is part of the state):
  eta, u, v, temp, salt                         prognostic
  ab2_u, ab2_v, ab2_temp, ab2_salt              AB2 prev tendencies
  etaH                                          exactConserv eta history
  w_interface                                   diagnosed vertical velocity
  cg2d_iters, cg2d_residual                     last cg2d solve diagnostics

Usage:
  python experiments/cube_harness/run_case.py --steps 50 --device cpu --out DIR
  python experiments/cube_harness/run_case.py --steps 50 --device cpu \\
      --dump-steps 0,1,2,3,5,10,20,50 --out DIR
  python experiments/cube_harness/run_case.py --steps 50 --device cpu \\
      --ranks 2 --out DIR
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.cube_harness.case_cs32x15 import build, config_identity  # noqa: E402
from locomgcm.step.contract import StepDiagnostics

# Checkpoint step grids.
T0_STEPS = [0, 1, 2, 3, 5, 10, 20, 50]
T1_STEPS = sorted(set(T0_STEPS) | {100, 200, 380, 400, 420})
T2_STEPS = sorted(set(T1_STEPS) | {6480, 12960})


def _default_dump_steps(nsteps: int) -> list[int]:
    if nsteps <= 50:
        base = T0_STEPS
    elif nsteps <= 420:
        base = T1_STEPS
    else:
        base = T2_STEPS
    return sorted(s for s in set(base) | {nsteps} if 0 <= s <= nsteps)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--ranks", type=int, default=1)
    p.add_argument("--backend", choices=["gloo", "nccl"], default="gloo")
    p.add_argument("--dump-steps", default=None, help="comma-separated; default = checkpoint step grid")
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args()


def _snapshot(out_dir: Path, step: int, state, stepper, grid, nz: int, diagnostics) -> dict:
    ab = stepper._momentum_ab
    tracer_ab = stepper._tracer_ab
    etaH = stepper._continuity.eta_h
    # Fall back to the legacy grid
    # attribute for backward compat with any run that did not go through step_cube.
    w = stepper.cube_w_interface_readout
    if w is None:
        w = getattr(grid, "_cached_w_interface", None)

    def cached(name: str) -> np.ndarray:
        if ab is not None and getattr(ab, name) is not None:
            return getattr(ab, name).detach().cpu().numpy()
        if (tracer_ab is not None
                and getattr(tracer_ab, name) is not None):
            return getattr(tracer_ab, name).detach().cpu().numpy()
        return np.zeros(0)

    payload = {
        "eta": state.eta.data.detach().cpu().numpy(),
        "u": state.u.data.detach().cpu().numpy(),
        "v": state.v.data.detach().cpu().numpy(),
        "temp": state.temp.data.detach().cpu().numpy(),
        "salt": state.salt.data.detach().cpu().numpy(),
        "ab2_u": cached("u"),
        "ab2_v": cached("v"),
        "ab2_temp": cached("temp"),
        "ab2_salt": cached("salt"),
        "etaH": (etaH.detach().cpu().numpy() if etaH is not None else np.zeros(0)),
        "w_interface": (w[:, :nz].detach().cpu().numpy() if w is not None else np.zeros(0)),
        "cg2d_iters": np.array((-1 if diagnostics.cg2d_iters is None else int(diagnostics.cg2d_iters))),
        "cg2d_residual": np.array((float("nan") if diagnostics.cg2d_residual is None else float(diagnostics.cg2d_residual))),
        "step": np.array(step),
    }
    np.savez(out_dir / f"step_{step:05d}.npz", **payload)
    return payload


def _gather_snapshot(
    out_dir: Path,
    step: int,
    local_state,
    stepper,
    grid,
    nz: int,
    ctx,
    diagnostics,
) -> None:
    """Gather local state + caches to global face order and write npz (rank 0 only).

    For multi-rank runs: gathers the local prognostic fields and local caches
    (etaH, AB2 tendency, w_interface) from all ranks to the global [6,...] layout,
    then rank 0 calls _snapshot with a temporarily assembled global state + global
    caches.

    The original local owner values return after the snapshot.
    """
    from locomgcm.geometry.cube_decomposition import gather_faces
    from locomgcm.fields import Field, FieldLocation
    from locomgcm.state import PrognosticState

    # Gather prognostic fields.
    eta_g = gather_faces(local_state.eta.data, ctx)
    u_g = gather_faces(local_state.u.data, ctx)
    v_g = gather_faces(local_state.v.data, ctx)
    temp_g = gather_faces(local_state.temp.data, ctx)
    salt_g = gather_faces(local_state.salt.data, ctx)

    # Gather caches (only rank 0 needs them for writing; all ranks gather so
    # the all_gather collective completes on every rank).
    ab = stepper._momentum_ab
    etaH_local = stepper._continuity.eta_h
    w_local = stepper.cube_w_interface_readout

    etaH_g = gather_faces(etaH_local, ctx) if etaH_local is not None else None
    w_g = gather_faces(w_local, ctx) if w_local is not None else None
    ab_u_g = gather_faces(ab.u, ctx) if ab is not None else None
    ab_v_g = gather_faces(ab.v, ctx) if ab is not None else None

    if ctx.rank != 0:
        return  # only rank 0 writes

    # Assemble a temporary global state to pass to _snapshot.
    global_state = PrognosticState(
        eta=Field("eta", eta_g, FieldLocation.CENTER, "m"),
        u=Field("u", u_g, FieldLocation.U_FACE, "m s-1"),
        v=Field("v", v_g, FieldLocation.V_FACE, "m s-1"),
        temp=Field("temp", temp_g, FieldLocation.CENTER, "degC"),
        salt=Field("salt", salt_g, FieldLocation.CENTER, "psu"),
    )

    # Temporarily patch the stepper cache with global tensors for the snapshot.
    original_continuity = stepper._continuity
    orig_w = stepper.cube_w_interface_readout
    original_momentum_ab = stepper._momentum_ab

    if etaH_g is not None:
        object.__setattr__(stepper, "_continuity", stepper._continuity.with_eta_h(etaH_g))
    if w_g is not None:
        object.__setattr__(
            stepper, "cube_w_interface_readout", w_g,
        )
    if ab_u_g is not None and ab_v_g is not None:
        object.__setattr__(stepper, "_momentum_ab", stepper._momentum_ab.with_velocities(ab_u_g, ab_v_g))

    try:
        _snapshot(out_dir, step, global_state, stepper, grid, nz, diagnostics)
    finally:
        # Restore original local cache tensors.
        object.__setattr__(stepper, "_continuity", original_continuity)
        if w_g is not None:
            object.__setattr__(stepper, "cube_w_interface_readout", orig_w)
        object.__setattr__(stepper, "_momentum_ab", original_momentum_ab)


def _worker(rank: int, world_size: int, args: argparse.Namespace, port: int) -> None:
    """Multi-rank worker: one process per rank, Gloo CPU backend.

    Flow:
      1. Init dist process group (Gloo).
      2. Build global grid + state (identical on every rank -- no file I/O split).
      3. Build CubeDecomposition + CubeRankContext for this rank.
      4. Scatter IC state fields from [6,...] to local [n_local,...].
      5. Set model.cube_ctx so step_cube routes to distributed exchanges.
      6. Step loop on local state; at dump points gather + rank-0 writes.
      7. Destroy process group.
    """
    from locomgcm.geometry.cube_decomposition import (
        CubeDecomposition,
        CubeRankContext,
        scatter_faces,
    )
    from locomgcm.fields import Field, FieldLocation
    from locomgcm.state import PrognosticState

    # -- 1. Init process group (Gloo CPU or NCCL GPU) ---------------------
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)

    torch.set_default_dtype(torch.float64)
    # NCCL: bind this worker to its own GPU *before* init_process_group so the
    # collective backend uses cuda:<rank> as the current device (NCCL keys off
    # the CUDA current device).  Without this, all ranks default to cuda:0 -> no
    # real multi-GPU + NCCL hang.  We do NOT call torch.set_default_device: the
    # single-rank cuda path does not set it and build() places
    # every tensor explicitly, so leaving it unset keeps multi-rank tensor
    # placement identical to single-rank.
    # The Gloo/CPU path keeps device == cpu, byte-identical to the validated gate.
    if args.device == "cuda":
        torch.cuda.set_device(rank)
        device = torch.device(f"cuda:{rank}")
    else:
        device = torch.device(args.device)

    dist.init_process_group(
        args.backend,
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )

    out_dir = Path(args.out)
    dump_steps_set = set(
        sorted({int(x) for x in args.dump_steps.split(",") if x.strip()})
        if args.dump_steps else _default_dump_steps(args.steps)
    )
    dump_steps = sorted(dump_steps_set)

    # -- 2. Global build (same on every rank) -----------------------------
    cb = build(device=device, dtype=torch.float64)
    grid, stepper, bun = cb.grid, cb.stepper, cb.bundle
    nz, dt = cb.nz, cb.dt
    global_state = cb.state  # PrognosticState with [6,...] tensors

    # -- 3. Decomposition + per-rank context ------------------------------
    decomp = CubeDecomposition.for_ranks(world_size, n=grid.nx)
    cube_ctx = CubeRankContext.build(decomp, rank)

    # -- 4. Scatter IC from global [6,...] to local [n_local,...] ---------
    def _scatter(t: torch.Tensor) -> torch.Tensor:
        return scatter_faces(t, cube_ctx)

    local_state = PrognosticState(
        eta=Field("eta", _scatter(global_state.eta.data), FieldLocation.CENTER, "m"),
        u=Field("u", _scatter(global_state.u.data), FieldLocation.U_FACE, "m s-1"),
        v=Field("v", _scatter(global_state.v.data), FieldLocation.V_FACE, "m s-1"),
        temp=Field("temp", _scatter(global_state.temp.data), FieldLocation.CENTER, "degC"),
        salt=Field("salt", _scatter(global_state.salt.data), FieldLocation.CENTER, "psu"),
    )

    # -- 5. Wire cube_ctx into the model context --------------------------
    from experiments.cube_harness.case_cs32x15 import _Ctx
    model_ctx = _Ctx(grid, cube_ctx=cube_ctx)

    # -- Write manifest once (rank 0) -------------------------------------
    if rank == 0:
        import subprocess
        try:
            commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO).decode().strip()
        except Exception:
            commit = "unknown"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "run_meta.json").write_text(
            '{\n'
            f'  "case": "global_ocean.cs32x15",\n'
            f'  "config": {json.dumps(config_identity(), sort_keys=True)},\n'
            f'  "commit": "{commit}",\n'
            f'  "steps": {args.steps},\n'
            f'  "device": "{device.type}",\n'
            f'  "ranks": {world_size},\n'
            f'  "dump_steps": {dump_steps}\n'
            '}\n'
        )
        print(f"run_case cs32x15 device={device} steps={args.steps} ranks={world_size} "
              f"dump={dump_steps} commit={commit[:8]}", flush=True)
    else:
        commit = "unknown"

    # -- 6. Step loop on local state -------------------------------------
    t0 = time.time()
    blew = False
    state = local_state

    diagnostics = StepDiagnostics.absent()
    if 0 in dump_steps_set:
        _gather_snapshot(out_dir, 0, state, stepper, grid, nz, cube_ctx, diagnostics)

    for k in range(args.steps):
        outcome = stepper.step_outcome(state, model_ctx, bun, time_seconds=k * dt)
        state = outcome.state
        diagnostics = outcome.diagnostics
        step = k + 1
        em = float(state.eta.data.abs().max())
        if not np.isfinite(em):
            if rank == 0:
                print(f"  step {step}: NaN/Inf -> BLOW UP", flush=True)
            blew = True
            break
        if step in dump_steps_set:
            _gather_snapshot(out_dir, step, state, stepper, grid, nz, cube_ctx, diagnostics)
        if rank == 0 and (step <= 3 or step % 50 == 0 or step == args.steps):
            cg_it = (-1 if diagnostics.cg2d_iters is None else int(diagnostics.cg2d_iters))
            print(f"  step {step:5d}: |eta|max={em:.5f} "
                  f"|u|max={float(state.u.data.abs().max()):.5f} "
                  f"cg_it={cg_it}", flush=True)

    if rank == 0:
        (out_dir / "DONE").write_text("BLEW\n" if blew else "BOUNDED\n")
        print(f"FINAL step={step} {'BLEW' if blew else 'BOUNDED'} "
              f"wall={(time.time()-t0):.1f}s -> {out_dir}", flush=True)

    dist.destroy_process_group()


def main() -> int:
    args = _parse_args()

    # --ranks 1: single-rank path; no dist init, no spawn, no ctx.
    if args.ranks == 1:
        torch.set_default_dtype(torch.float64)
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise SystemExit("cuda requested but torch.cuda.is_available() is False")

        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        dump_steps = (
            sorted({int(x) for x in args.dump_steps.split(",") if x.strip()})
            if args.dump_steps else _default_dump_steps(args.steps)
        )

        cb = build(device=device, dtype=torch.float64)
        grid, state, stepper, ctx, bun = cb.grid, cb.state, cb.stepper, cb.ctx, cb.bundle
        nz, dt = cb.nz, cb.dt

        # manifest of the run (config sig + provenance, small file)
        import subprocess
        try:
            commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO).decode().strip()
        except Exception:
            commit = "unknown"
        (out_dir / "run_meta.json").write_text(
            '{\n'
            f'  "case": "global_ocean.cs32x15",\n'
            f'  "config": {json.dumps(config_identity(), sort_keys=True)},\n'
            f'  "commit": "{commit}",\n'
            f'  "steps": {args.steps},\n'
            f'  "device": "{device.type}",\n'
            f'  "ranks": {args.ranks},\n'
            f'  "dump_steps": {dump_steps}\n'
            '}\n'
        )

        print(f"run_case cs32x15 device={device} steps={args.steps} ranks={args.ranks} "
              f"dump={dump_steps} commit={commit[:8]}", flush=True)

        t0 = time.time()
        blew = False
        diagnostics = StepDiagnostics.absent()
        if 0 in dump_steps:
            _snapshot(out_dir, 0, state, stepper, grid, nz, diagnostics)
        for k in range(args.steps):
            outcome = stepper.step_outcome(state, ctx, bun, time_seconds=k * dt)
            state = outcome.state
            diagnostics = outcome.diagnostics
            step = k + 1
            em = float(state.eta.data.abs().max())
            if not np.isfinite(em):
                print(f"  step {step}: NaN/Inf -> BLOW UP", flush=True)
                blew = True
                break
            if step in dump_steps:
                _snapshot(out_dir, step, state, stepper, grid, nz, diagnostics)
            if step <= 3 or step % 50 == 0 or step == args.steps:
                print(f"  step {step:5d}: |eta|max={em:.5f} |u|max={float(state.u.data.abs().max()):.5f} "
                      f"cg_it={(-1 if diagnostics.cg2d_iters is None else int(diagnostics.cg2d_iters))}", flush=True)

        (out_dir / "DONE").write_text("BLEW\n" if blew else "BOUNDED\n")
        print(f"FINAL step={step} {'BLEW' if blew else 'BOUNDED'} wall={(time.time()-t0):.1f}s -> {out_dir}", flush=True)
        return 1 if blew else 0

    # --ranks R > 1: multi-rank spawn path.
    from locomgcm.geometry.cube_decomposition import SUPPORTED_RANKS
    if args.ranks not in SUPPORTED_RANKS:
        raise SystemExit(
            f"--ranks {args.ranks} not in supported {SUPPORTED_RANKS} (face-aligned decompositions only)"
        )
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("cuda requested but torch.cuda.is_available() is False")
    Path(args.out).mkdir(parents=True, exist_ok=True)

    # Pick a free port for the Gloo rendezvous.
    import socket
    with socket.socket() as s:
        s.bind(("", 0))
        port = s.getsockname()[1]

    mp.spawn(_worker, args=(args.ranks, args, port), nprocs=args.ranks, join=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

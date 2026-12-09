"""LOCOMgcm box-mean temperature gradient in MITgcm layout for Tapenade adjoint comparison.

Evaluates the volume-mean potential temperature of the upper 100 m of a central South China Sea
box (0-based cells i 64..101, j 56..93, k 0..9) at the end of a three-day window (432 steps of
600 s) from the window's background state, and computes its gradient with respect to the initial
temperature and salinity at every cell using checkpointed reverse-mode differentiation.

Outputs in --out:
  locomgcm_adxx_theta.data  dJ/dT, big-endian float64, shape (nz, ny, nx)
  locomgcm_adxx_salt.data   dJ/dS, big-endian float64, shape (nz, ny, nx)
  hFacC.data                wet cell fraction, big-endian float64, shape (nz, ny, nx)
  locomgcm_gradient.json    cost values, gradient norms, box volume and model flags
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from .model import Problem
from .run import write_json

BOX_DEFAULT = dict(i0=64, i1=101, j0=56, j1=93, k1=9)


def where_max(array: np.ndarray) -> dict:
    idx = np.unravel_index(int(np.abs(array).argmax()), array.shape)
    return dict(value=float(array[idx]), index=[int(x) for x in idx])


def run_box_gradient(args) -> dict:
    from locomgcm.checkpoint import CheckpointStore
    from locomgcm.checkpoint.window import WindowOwner

    spec = dict(
        case=str(args.case.resolve()),
        run_dir=str(args.run_dir.resolve()),
        grid=str(args.grid.resolve() if args.grid else (args.run_dir / '_pipeline_meta/model_input/grid/tensors.npz').resolve()),
        background=str(args.background.resolve()),
    )
    prob = Problem(
        spec, args.bstd, segment=args.segment,
        device_bytes=int(args.device_gib * 1024**3), compiled=not args.eager,
    )
    try:
        g = prob.model.grid
        hfac = g.hfac_c_for(torch.float64, 'cpu').detach().clone()
        nz, ny, nx = hfac.shape
        area = g.metrics.cell_area_for(torch.float64, 'cpu').detach().clone().reshape(ny, nx)
        drf = g.layer_thickness_for(torch.float64, 'cpu').detach().clone().reshape(nz)
        box = dict(i0=args.i0, i1=args.i1, j0=args.j0, j1=args.j1, k1=args.k1)
        weights = torch.zeros(nz, ny, nx, dtype=torch.float64)
        sl = (slice(0, box['k1'] + 1), slice(box['j0'], box['j1'] + 1), slice(box['i0'], box['i1'] + 1))
        weights[sl] = (hfac * area[None] * drf[:, None, None])[sl]
        v0 = float(weights.sum())
        denom = float(args.box_volume) if args.box_volume is not None else v0
        wdev = (weights / denom).to('cuda')

        args.out.mkdir(parents=True, exist_ok=True)
        hfac.numpy().astype('>f8').tofile(args.out / 'hFacC.data')

        def make_observe(nsteps: int):
            origin, dtc = prob.origin, prob.bundle.dt_clock

            def observe(model, state):
                zero = state.eta.data.sum() * 0.0
                step = round((model.current_time_seconds - origin) / dtc)
                if step != nsteps:
                    return zero
                return zero + (state.temp.data.reshape(nz, ny, nx) * wdev).sum()
            return observe

        st = prob.model.stepper
        record = dict(
            case=str(args.case.resolve()),
            run_dir=str(args.run_dir.resolve()),
            steps=args.steps,
            segment=args.segment,
            box=box,
            box_volume_m3=v0,
            denominator_m3=denom,
            wet_box_cells=int((hfac[sl] > 0).sum()),
            stepper_flags={k: getattr(st, k, None) for k in (
                'momentum_implicit_vertical_advection',
                'temperature_implicit_vertical_advection',
                'salinity_implicit_vertical_advection',
            )},
            vertical_shear=[
                bool(getattr(m, 'enable_vertical_shear'))
                for m in (getattr(prob.model, 'dynamics_modules', None) or ())
                if hasattr(m, 'enable_vertical_shear')
            ],
        )

        # Warm-up pass
        warm = min(36, args.steps)
        prob.forward(prob.xb, warm, make_observe(warm))
        state, leaves = prob.restart(prob.xb, True)
        owner = WindowOwner.capture(
            prob.model, [state], global_step=0, model_time_seconds=prob.origin,
            dt=prob.dt, config_fingerprint=prob.fingerprint,
            store=CheckpointStore(device_bytes=prob.device_bytes),
        )
        loss = owner.run(steps=warm, dt=prob.bundle, observe=make_observe(warm), segment_steps=prob.segment).sum()
        owner.backward(loss)

        # Forward reference value
        t0 = time.perf_counter()
        j_fwd = prob.forward(prob.xb, args.steps, make_observe(args.steps))
        torch.cuda.synchronize()
        record['forward'] = dict(J=float(j_fwd), wall_s=time.perf_counter() - t0)

        # Value and gradient
        t0 = time.perf_counter()
        state, leaves = prob.restart(prob.xb, True)
        owner = WindowOwner.capture(
            prob.model, [state], global_step=0, model_time_seconds=prob.origin,
            dt=prob.dt, config_fingerprint=prob.fingerprint,
            store=CheckpointStore(device_bytes=prob.device_bytes),
        )
        loss = owner.run(steps=args.steps, dt=prob.bundle, observe=make_observe(args.steps), segment_steps=prob.segment).sum()
        owner.backward(loss)
        torch.cuda.synchronize()
        j_vg = float(loss.detach())
        gt = leaves['temp'].grad.detach().cpu().reshape(nz, ny, nx).to(torch.float64).numpy()
        gs = leaves['salt'].grad.detach().cpu().reshape(nz, ny, nx).to(torch.float64).numpy()
        gt.astype('>f8').tofile(args.out / 'locomgcm_adxx_theta.data')
        gs.astype('>f8').tofile(args.out / 'locomgcm_adxx_salt.data')
        record['value_grad'] = dict(
            J=j_vg,
            finite=bool(np.isfinite(gt).all() and np.isfinite(gs).all()),
            gT=dict(l2=float(np.linalg.norm(gt)), sum=float(gt.sum()), max_abs=where_max(gt)),
            gS=dict(l2=float(np.linalg.norm(gs)), sum=float(gs.sum()), max_abs=where_max(gs)),
            wall_s=time.perf_counter() - t0,
        )
        write_json(args.out / 'locomgcm_gradient.json', record)
        return record
    finally:
        prob.close()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', type=Path, required=True, help='Explicit-momentum twin case YAML (e.g., scs_twin_explicit_mom.yaml)')
    p.add_argument('--run-dir', type=Path, required=True, help='Prepared background run directory of the window')
    p.add_argument('--background', type=Path, required=True, help='Adjusted background state npz of the window')
    p.add_argument('--bstd', type=Path, required=True, help='Background error standard deviation JSON')
    p.add_argument('--grid', type=Path, help='Grid tensors.npz (default: <run-dir>/_pipeline_meta/model_input/grid/tensors.npz)')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--steps', type=int, default=432)
    p.add_argument('--segment', type=int, default=12)
    p.add_argument('--device-gib', type=float, default=32)
    p.add_argument('--eager', action='store_true')
    p.add_argument('--i0', type=int, default=BOX_DEFAULT['i0'])
    p.add_argument('--i1', type=int, default=BOX_DEFAULT['i1'])
    p.add_argument('--j0', type=int, default=BOX_DEFAULT['j0'])
    p.add_argument('--j1', type=int, default=BOX_DEFAULT['j1'])
    p.add_argument('--k1', type=int, default=BOX_DEFAULT['k1'])
    p.add_argument('--box-volume', type=float, default=None, help='Override denominator volume V0 in m^3 (default: grid box volume)')
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    run_box_gradient(args)


if __name__ == '__main__':
    main()

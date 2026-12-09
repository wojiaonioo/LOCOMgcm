"""Input ablation of the trained analysis network on selected twin windows.

Evaluates the network across four input variants per window, with zeroing applied before the
network's normalization while keeping observation positions and counts unchanged:
  a  all inputs (full)
  b  both innovations and g0 set to zero
  c  innovations set to zero
  d  g0 set to zero
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import network as n2, scores
from .control import FIELDS
from .features import Normalisation, background_channels, frame_channels
from .run import forecast_scores, open_window, selected, specs, static_grid, write_json

VARIANTS = dict(
    a=(False, False),
    b=(True, True),
    c=(True, False),
    d=(False, True),
)


def ablated_inputs(w, grid, norm, gradient, scale, *, zero_innovation: bool, zero_g0: bool):
    innov = np.zeros_like(w.innovation) if zero_innovation else w.innovation
    g0 = np.zeros_like(gradient) if zero_g0 else gradient
    frames = frame_channels(grid, w.rows, innov, w.steps, w.frame_step)
    frames = torch.cat((frames, n2.frame_extras(frames, w.frame_step, w.dt, w.steps)), 1)
    return n2.Inputs2(
        background_channels(grid, norm, {n: w.prob.xb[n].numpy() for n in FIELDS}),
        n2.field_channels(grid, w.C.unpack(torch.as_tensor(g0)), scale),
        frames,
    )


def run_ablation(args):
    rows = selected(args)
    scale_rows = [r for r in specs(args.scale_windows) if r['split'] == 'train' and r['t0'].startswith('2019')]
    if len(scale_rows) != 40 and not args.smoke:
        raise ValueError(f'Q requires the 40 training windows of 2019; found {len(scale_rows)}')
    weights = scores.Weights(rows[0]['grid'])
    scale = scores.background_scale(weights, [(r['background'], r['truth']) for r in (scale_rows or rows[:1])])

    saved = torch.load(args.checkpoint, map_location='cuda', weights_only=False)
    net = n2.AnalysisNet2().cuda()
    net.load_state_dict(saved['net'])
    net.eval()
    norm = Normalisation.from_json(args.norm)

    variants = list(args.variants)
    per_window = []
    for row in rows:
        w = open_window(row, args)
        try:
            grid, static = static_grid(w)
            _, g0, _ = w.background_and_g0()
            truth = scores.Truth(row['mit_truth'], w.dt)
            evalobs = scores.EvalObs(row['obs'])
            vmap = n2.VMap(w.C, 'cuda', uv=False)
            rec = dict(window=w.name, J0=w.j0, J0_per_obs=w.j0 / w.m, m=w.m, variants={})
            rec['background'] = forecast_scores(w, w.prob.xb, truth, weights, evalobs)
            if args.var_dir is not None:
                with np.load(args.var_dir / w.name / 'analysis_v.npz') as z:
                    f4, _ = w.prob.fields(z['v'])
                rec['fourdvar'] = forecast_scores(w, f4, truth, weights, evalobs)
            for tag in variants:
                zi, zg = VARIANTS[tag]
                inp = ablated_inputs(w, grid, norm, g0, saved['g0_scale'], zero_innovation=zi, zero_g0=zg)
                with torch.no_grad():
                    v, _ = vmap.control(net(inp.to('cuda'), static))
                fields, _ = w.prob.fields(v)
                jval, _ = w.prob.value(v, w.steps)
                fc = forecast_scores(w, fields, truth, weights, evalobs)
                rec['variants'][tag] = dict(
                    zero_innovation=zi, zero_g0=zg, J=float(jval), J_per_obs=float(jval / w.m),
                    v_l2=float(np.linalg.norm(v)), scores=fc,
                )
            write_json(args.out / 'windows' / f'{w.name}.json', rec)
            per_window.append(rec)
        finally:
            w.prob.close()

    step3d = 432 + 3 * 144  # three days after the three-day window
    def pooled_q(entries):
        ms = [e[step3d]['mse'] for e in entries]
        mse = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
        return scores.summary(mse, scale)['Q']

    qb = pooled_q([r['background'] for r in per_window])
    qf = pooled_q([r['fourdvar'] for r in per_window]) if args.var_dir is not None else None
    summary = dict(window_count=len(per_window), scale=scale, Q3_background=qb, Q3_fourdvar=qf, variants={})
    for tag in variants:
        qv = pooled_q([r['variants'][tag]['scores'] for r in per_window])
        summary['variants'][tag] = dict(
            zero_innovation=VARIANTS[tag][0],
            zero_g0=VARIANTS[tag][1],
            J_per_obs_mean=float(np.mean([r['variants'][tag]['J_per_obs'] for r in per_window])),
            Q3=qv,
            gap_closed3=(qb - qv) / (qb - qf) if (qf is not None and qb != qf) else None,
        )
    write_json(args.out / 'summary.json', summary)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--windows', type=Path, required=True)
    p.add_argument('--scale-windows', type=Path, required=True)
    p.add_argument('--bstd', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--norm', type=Path, required=True)
    p.add_argument('--var-dir', type=Path, help='4D-Var output directory for computing gap closed')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--select', nargs='+')
    p.add_argument('--split', nargs='+', choices=['train', 'val', 'report', 'test'])
    p.add_argument('--variants', default='abcd')
    p.add_argument('--segment', type=int, default=1)
    p.add_argument('--device-gib', type=float, default=32)
    p.add_argument('--eager', action='store_true')
    p.add_argument('--smoke', action='store_true')
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.out.mkdir(parents=True, exist_ok=True)
    run_ablation(args)


if __name__ == '__main__':
    main()

"""Scaled-gradient baseline v = -alpha * g0 for the twin experiments.

Subcommands:
  fit   Evaluate J(-alpha * g0) / J(0) on a grid of alpha values over selected training windows
        and fit the optimal scalar alpha by parabolic interpolation in log2(alpha).
  test  Evaluate v = -alpha * g0 on selected test windows: J/m, forecast Q, and share of the
        background-to-4D-Var gap closed three days after the window.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import time

import numpy as np
import torch

from . import scores
from .run import forecast_scores, open_window, selected, specs, write_json


def best_alpha(records: list[dict], alphas: list[float]) -> tuple[float, list[float], bool]:
    def ratio(rec, a):
        entry = rec['runs'].get(repr(a))
        return math.inf if entry is None or entry.get('failed') else entry['ratio']

    means = [float(np.mean([ratio(r, a) for r in records])) for a in alphas]
    idx = int(np.argmin(means))
    if 0 < idx < len(alphas) - 1 and all(math.isfinite(x) for x in means[idx - 1:idx + 2]):
        x = np.log2(alphas[idx - 1:idx + 2])
        c = np.polyfit(x, means[idx - 1:idx + 2], 2)
        a_star = float(2.0 ** (-c[1] / (2.0 * c[0]))) if c[0] > 0 else alphas[idx]
        edge = False
    else:
        a_star, edge = float(alphas[idx]), True
    return a_star, means, edge


def cmd_fit(args):
    alphas = [float(x) for x in args.alphas.split(',')]
    if args.smoke:
        alphas = alphas[:2]
    records = []
    for row in selected(args):
        w = open_window(row, args)
        try:
            j0, g0, _ = w.background_and_g0()
            rec = dict(window=w.name, split=w.split, m=w.m, J0=float(j0), J0_per_obs=float(j0 / w.m),
                       g0_l2=float(np.linalg.norm(g0)), runs={})
            for alpha in alphas:
                t0 = time.perf_counter()
                try:
                    jval, _ = w.prob.value(-alpha * g0, w.steps)
                    rec['runs'][repr(alpha)] = dict(
                        alpha=alpha, J=float(jval), ratio=float(jval / j0),
                        J_per_obs=float(jval / w.m), v_l2=float(alpha * rec['g0_l2']),
                        wall_s=time.perf_counter() - t0,
                    )
                except Exception as exc:
                    rec['runs'][repr(alpha)] = dict(
                        alpha=alpha, failed=True, error=repr(exc)[:600],
                        wall_s=time.perf_counter() - t0,
                    )
            write_json(args.out / 'windows' / f'{w.name}.json', rec)
            records.append(rec)
        finally:
            w.prob.close()

    a_star, means, edge = best_alpha(records, alphas)
    loo = {r['window']: best_alpha([q for q in records if q is not r], alphas)[0] for r in records} if len(records) > 2 else {}
    write_json(args.out / 'alpha.json', dict(
        windows=[r['window'] for r in records],
        alphas=alphas,
        mean_ratio=means,
        alpha_star=a_star,
        at_grid_edge=edge,
        leave_one_out=loo,
    ))


def cmd_test(args):
    rows = selected(args)
    scale_rows = [r for r in specs(args.scale_windows) if r['split'] == 'train' and r['t0'].startswith('2019')]
    if len(scale_rows) != 40 and not args.smoke:
        raise ValueError(f'Q requires the 40 training windows of 2019; found {len(scale_rows)}')
    weights = scores.Weights(rows[0]['grid'])
    scale = scores.background_scale(weights, [(r['background'], r['truth']) for r in (scale_rows or rows[:1])])
    per_window = []
    for row in rows:
        w = open_window(row, args)
        try:
            j0, g0, _ = w.background_and_g0()
            v = -args.alpha * g0
            fields, _ = w.prob.fields(v)
            jval, _ = w.prob.value(v, w.steps)
            truth = scores.Truth(row['mit_truth'], w.dt)
            evalobs = scores.EvalObs(row['obs'])
            rec = dict(
                window=w.name, alpha=args.alpha, m=w.m, J0=float(j0),
                J=float(jval), J_per_obs=float(jval / w.m), v_l2=float(np.linalg.norm(v)),
                background=forecast_scores(w, w.prob.xb, truth, weights, evalobs),
                baseline=forecast_scores(w, fields, truth, weights, evalobs),
            )
            if args.var_dir is not None:
                with np.load(args.var_dir / w.name / 'analysis_v.npz') as z:
                    f4, _ = w.prob.fields(z['v'])
                rec['fourdvar'] = forecast_scores(w, f4, truth, weights, evalobs)
            write_json(args.out / 'windows' / f'{w.name}.json', rec)
            per_window.append(rec)
        finally:
            w.prob.close()

    step3d = 432 + 3 * 144
    def pooled_q(entries):
        ms = [e[step3d]['mse'] for e in entries]
        mse = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
        return scores.summary(mse, scale)['Q']

    qb = pooled_q([r['background'] for r in per_window])
    q_base = pooled_q([r['baseline'] for r in per_window])
    qf = pooled_q([r['fourdvar'] for r in per_window]) if args.var_dir is not None else None
    write_json(args.out / 'summary.json', dict(
        window_count=len(per_window),
        alpha=args.alpha,
        scale=scale,
        J_per_obs_mean=float(np.mean([r['J_per_obs'] for r in per_window])),
        Q3_background=qb,
        Q3_baseline=q_base,
        Q3_fourdvar=qf,
        gap_closed3=(qb - q_base) / (qb - qf) if (qf is not None and qb != qf) else None,
    ))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    for name in ('fit', 'test'):
        q = sub.add_parser(name)
        q.add_argument('--windows', type=Path, required=True)
        q.add_argument('--bstd', type=Path, required=True)
        q.add_argument('--out', type=Path, required=True)
        q.add_argument('--select', nargs='+')
        q.add_argument('--split', nargs='+', choices=['train', 'val', 'report', 'test'])
        q.add_argument('--segment', type=int, default=1)
        q.add_argument('--device-gib', type=float, default=32)
        q.add_argument('--eager', action='store_true')
        q.add_argument('--smoke', action='store_true')
        if name == 'fit':
            q.add_argument('--alphas', default='1e-6,2e-6,5e-6,1e-5,2e-5,5e-5,1e-4,2e-4,5e-4')
        else:
            q.add_argument('--alpha', type=float, required=True)
            q.add_argument('--scale-windows', type=Path, required=True)
            q.add_argument('--var-dir', type=Path, help='4D-Var output directory for computing gap closed')
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == 'fit':
        cmd_fit(args)
    else:
        cmd_test(args)


if __name__ == '__main__':
    main()

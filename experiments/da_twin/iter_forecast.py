"""Score 4D-Var forecasts by accepted iteration and compare with the analysis network.

Reads per-iteration controls ``analysis_v_it<n>.npz`` produced by ``experiments.da_twin.run var
--save-iterates`` (or runs 4D-Var saving every accepted iterate when --var-dir is not supplied),
integrates eight-day forecasts from the requested iterations, and reports the mean Q three days
after the window alongside the cumulative number of gradient evaluations per iteration.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import scores
from .optimizer import TrialFailure, lbfgs_backtracking
from .run import forecast_scores, open_window, selected, specs, write_json


def run_var_with_iterates(w, out: Path, maxiter: int) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    evaluations, accepted, failures = [], [], []
    last = dict(x=np.zeros(w.C.size, dtype=np.float64))

    def fun(x):
        try:
            value, gradient, row = w.prob.value_grad(x, 432)
        except FloatingPointError as exc:
            if not evaluations:
                raise
            raise TrialFailure(dict(error=type(exc).__name__, message=str(exc), evaluation=len(evaluations))) from exc
        evaluations.append(row)
        last['trial_cost'] = value
        if 'cost' not in last:
            last['cost'] = value
        return value, gradient

    def callback(x):
        value = last['trial_cost']
        decrease = (last['cost'] - value) / abs(last['cost'])
        it = len(accepted) + 1
        accepted.append(dict(iteration=it, evaluations=len(evaluations), cost=value, relative_decrease=decrease))
        last.update(x=x.copy(), cost=value)
        np.savez(out / f'analysis_v_it{it}.npz', v=x)
        if len(accepted) >= 2 and all(r['relative_decrease'] < 0.01 for r in accepted[-2:]):
            raise StopIteration

    try:
        res = lbfgs_backtracking(fun, last['x'], maxiter, callback, failures.append)
        v, message = res.x, res.message
    except TrialFailure as exc:
        v, message = last['x'], str(exc)
    np.savez(out / 'analysis_v.npz', v=v)
    result = dict(termination=message, evaluations=evaluations, accepted=accepted, failures=failures)
    write_json(out / 'result.json', result)
    return result


def evaluate_iterates(args):
    rows = selected(args)
    scale_rows = [r for r in specs(args.scale_windows) if r['split'] == 'train' and r['t0'].startswith('2019')]
    if len(scale_rows) != 40 and not args.smoke:
        raise ValueError(f'Q requires the 40 training windows of 2019; found {len(scale_rows)}')
    weights = scores.Weights(rows[0]['grid'])
    scale = scores.background_scale(weights, [(r['background'], r['truth']) for r in (scale_rows or rows[:1])])
    score_iters = [1, 2] if args.smoke else args.iterations

    per_window = []
    for row in rows:
        w = open_window(row, args)
        try:
            vdir = (args.var_dir / w.name) if args.var_dir is not None else (args.out / 'var' / w.name)
            if not (vdir / 'result.json').exists():
                result = run_var_with_iterates(w, vdir, 2 if args.smoke else max(score_iters))
            else:
                result = json.loads((vdir / 'result.json').read_text())
            truth = scores.Truth(row['mit_truth'], w.dt)
            evalobs = scores.EvalObs(row['obs'])
            eval_map = {a['iteration']: a.get('evaluations') for a in result.get('accepted', [])}
            rec = dict(
                window=w.name,
                accepted_iterations=len(result.get('accepted', [])),
                total_evaluations=len(result.get('evaluations', [])),
                background=forecast_scores(w, w.prob.xb, truth, weights, evalobs),
                iterates={},
            )
            for it in score_iters:
                path = vdir / f'analysis_v_it{it}.npz'
                if not path.exists():
                    path = vdir / 'analysis_v.npz'
                with np.load(path) as z:
                    fields, _ = w.prob.fields(z['v'])
                rec['iterates'][str(it)] = dict(
                    evaluations=eval_map.get(it, rec['total_evaluations']),
                    scores=forecast_scores(w, fields, truth, weights, evalobs),
                )
            if args.network_dir is not None:
                with np.load(args.network_dir / w.name / 'analysis_v.npz') as z:
                    fnet, _ = w.prob.fields(z['v'])
                rec['network'] = forecast_scores(w, fnet, truth, weights, evalobs)
            write_json(args.out / 'windows' / f'{w.name}.json', rec)
            per_window.append(rec)
        finally:
            w.prob.close()

    step3d = 432 + 3 * 144
    def pooled_q(entries):
        ms = [e[step3d]['mse'] for e in entries]
        mse = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
        return scores.summary(mse, scale)['Q']

    curve = [dict(iteration=0, mean_evaluations=0.0, Q3=pooled_q([r['background'] for r in per_window]))]
    for it in score_iters:
        k = str(it)
        curve.append(dict(
            iteration=it,
            mean_evaluations=float(np.mean([r['iterates'][k]['evaluations'] for r in per_window])),
            Q3=pooled_q([r['iterates'][k]['scores'] for r in per_window]),
        ))
    q_net = pooled_q([r['network'] for r in per_window]) if args.network_dir is not None else None
    equal_evals = None
    if q_net is not None:
        for a, b in zip(curve, curve[1:]):
            if a['Q3'] >= q_net >= b['Q3'] and a['Q3'] != b['Q3']:
                frac = (a['Q3'] - q_net) / (a['Q3'] - b['Q3'])
                equal_evals = a['mean_evaluations'] + frac * (b['mean_evaluations'] - a['mean_evaluations'])
                break
    write_json(args.out / 'summary.json', dict(
        window_count=len(per_window),
        scale=scale,
        curve=curve,
        network_Q3=q_net,
        fourdvar_evaluations_at_equal_mean_Q=equal_evals,
    ))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--windows', type=Path, required=True)
    p.add_argument('--scale-windows', type=Path, required=True)
    p.add_argument('--bstd', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--var-dir', type=Path, help='Existing 4D-Var directory containing analysis_v_it<n>.npz (otherwise runs 4D-Var)')
    p.add_argument('--network-dir', type=Path, help='Network analysis output directory for equal-Q evaluation count')
    p.add_argument('--iterations', type=int, nargs='+', default=[1, 3, 5, 9, 10])
    p.add_argument('--select', nargs='+')
    p.add_argument('--split', nargs='+', choices=['train', 'val', 'report', 'test'])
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
    evaluate_iterates(args)


if __name__ == '__main__':
    main()

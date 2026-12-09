"""Central-difference directional gradient check of the twin 4D-Var cost function J(v).

Evaluates the reverse-mode directional derivative g(v) . d and central differences
(J(v + h d) - J(v - h d)) / (2 h) over a halving step-size ladder at v = 0 and, when
--analysis-v is supplied, at the 4D-Var analysis v = v_analysis. Also records the rounding
ratio |J_forward(v) - J_value_grad(v)| / (h |g(v) . d|) at each step size.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from .run import open_window, specs, write_json

DEFAULT_SEEDS = (20261023, 20261024)
DEFAULT_EXPONENTS = (3, 6, 9, 12, 15, 18, 21, 24)


def make_direction(size: int, seed: int, norm: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    d = rng.standard_normal(size)
    return d * (norm / float(np.linalg.norm(d)))


def check_base_point(w, name: str, v0: np.ndarray, directions: list[tuple[int, np.ndarray]],
                     exponents: list[int], steps: int) -> dict:
    t0 = time.perf_counter()
    j_vg, g, row_vg = w.prob.value_grad(v0, steps)
    j_fwd, row_fwd = w.prob.value(v0, steps)
    j_rep, _ = w.prob.value(v0, steps)
    eta = abs(j_fwd - j_vg)
    record = dict(
        base=name,
        v_norm=float(np.linalg.norm(v0)),
        J_value_grad=float(j_vg),
        J_forward=float(j_fwd),
        J_repeat=float(j_rep),
        J_forward_minus_vg=float(j_fwd - j_vg),
        grad_l2=float(np.linalg.norm(g)),
        vg_wall_s=row_vg['wall_s'],
        fwd_wall_s=row_fwd['wall_s'],
        directions=[],
    )
    for seed, d in directions:
        ad = float(np.dot(g, d))
        if ad == 0.0 or not np.isfinite(ad):
            raise FloatingPointError(f'{name} seed {seed}: directional derivative is zero or non-finite')
        ladder = []
        for k in exponents:
            h = 2.0 ** (-k)
            jp, _ = w.prob.value(v0 + h * d, steps)
            jm, _ = w.prob.value(v0 - h * d, steps)
            cd = (jp - jm) / (2.0 * h)
            ladder.append(dict(
                k=int(k),
                h=h,
                J_plus=float(jp),
                J_minus=float(jm),
                central=float(cd),
                ad=ad,
                relative_difference=abs(cd - ad) / abs(ad),
                rounding_ratio=eta / (h * abs(ad)),
            ))
        record['directions'].append(dict(seed=int(seed), d_norm=float(np.linalg.norm(d)), ad=ad, ladder=ladder))
    record['wall_s'] = time.perf_counter() - t0
    return record


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--windows', type=Path, required=True)
    p.add_argument('--select', default='2021-12-27')
    p.add_argument('--bstd', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--analysis-v', type=Path, help='Optional analysis_v.npz from 4D-Var to check v = v_analysis as well as v = 0')
    p.add_argument('--direction-norm', type=float, default=None, help='Euclidean norm of random directions (default: ||v_analysis|| if given, else 1.0)')
    p.add_argument('--seeds', type=int, nargs='+', default=list(DEFAULT_SEEDS))
    p.add_argument('--exponents', type=int, nargs='+', default=list(DEFAULT_EXPONENTS))
    p.add_argument('--steps', type=int, default=432)
    p.add_argument('--segment', type=int, default=1)
    p.add_argument('--device-gib', type=float, default=32)
    p.add_argument('--eager', action='store_true')
    p.add_argument('--smoke', action='store_true', help='Check one seed at k=21 only')
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    row, = [r for r in specs(args.windows) if r['name'] == args.select]
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.out.mkdir(parents=True, exist_ok=True)
    w = open_window(row, args)
    try:
        zero = np.zeros(w.C.size, dtype=np.float64)
        bases = [('background', zero)]
        norm = args.direction_norm
        if args.analysis_v is not None:
            with np.load(args.analysis_v) as z:
                va = np.asarray(z['v'], dtype=np.float64)
            bases.append(('analysis', va))
            if norm is None:
                norm = float(np.linalg.norm(va))
        if norm is None:
            norm = 1.0
        seeds = args.seeds[:1] if args.smoke else args.seeds
        exponents = [21] if args.smoke else args.exponents
        directions = [(s, make_direction(w.C.size, s, norm)) for s in seeds]
        # Warm-up
        warm = min(36, args.steps)
        w.prob.value(zero, warm)
        w.prob.value_grad(zero, warm)
        results = {}
        for name, v0 in bases:
            results[name] = check_base_point(w, name, v0, directions, exponents, args.steps)
            write_json(args.out / 'gradcheck.json', dict(window=w.name, steps=args.steps, direction_norm=norm, bases=results))
    finally:
        w.prob.close()


if __name__ == '__main__':
    main()

"""Bitwise comparator for two run_case output dirs -> verdict.json.

Judgement: every checkpoint step x every field must
satisfy ``max|a-b| == 0.0``. ANY nonzero (even 1e-17) is a confirmed bug; the
verdict localises the FIRST divergence to (step, field, face, k, j, i) with
both side values and the reproduction command.

This is the cube n-rank-vs-1-rank / rerun-self-consistency axis ONLY. It is
NOT the vs-MIT axis (which uses FP-floor grading, never this comparator).

Usage:
  python experiments/cube_harness/compare_runs.py DIR_A DIR_B [--out verdict.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

# Fields compared bitwise. Missing required fields are a failed gate: otherwise
# an incomplete checkpoint can silently pass by never being compared.
STATE_FIELDS = (
    "eta", "u", "v", "temp", "salt",
    "ab2_u", "ab2_v", "ab2_temp", "ab2_salt",
    "etaH", "w_interface",
)
DIAGNOSTIC_FIELDS = ("cg2d_iters", "cg2d_residual", "step")
COMPARE_FIELDS = STATE_FIELDS + DIAGNOSTIC_FIELDS
OPTIONAL_EMPTY_COMPAT_FIELDS = {"ab2_temp", "ab2_salt"}


def _first_divergence(a: np.ndarray, b: np.ndarray):
    """Return (flat_index, multi_index, a_val, b_val) of the first nonzero diff."""
    diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
    if diff.size == 0:
        return None
    flat = int(np.argmax(diff > 0)) if np.any(diff > 0) else None
    if flat is None:
        return None
    idx = np.unravel_index(flat, a.shape)
    return idx, float(a[idx]), float(b[idx])


def _step_set(path: Path) -> set[int]:
    return {int(p.stem.split("_")[1]) for p in path.glob("step_*.npz")}


def _value(arr: np.ndarray, idx: tuple[int, ...]):
    value = arr[idx] if idx else arr[()]
    try:
        return float(value)
    except (TypeError, ValueError):
        return repr(value)


def _set_first(first_div, payload: dict):
    return first_div if first_div is not None else payload


def _nonfinite_divergence(a: np.ndarray, b: np.ndarray):
    bad = ~np.isfinite(a) | ~np.isfinite(b)
    if not np.any(bad):
        return None
    flat = int(np.argmax(bad))
    idx = np.unravel_index(flat, a.shape)
    return idx, _value(a, idx), _value(b, idx)


def _max_abs_diff(a: np.ndarray, b: np.ndarray, *, allow_equal_nan: bool = False) -> float:
    aa = a.astype(np.float64)
    bb = b.astype(np.float64)
    if allow_equal_nan:
        both_nan = np.isnan(aa) & np.isnan(bb)
        aa = aa.copy()
        bb = bb.copy()
        aa[both_nan] = 0.0
        bb[both_nan] = 0.0
    diff = np.abs(aa - bb)
    if np.any(np.isnan(diff)):
        return float("inf")
    return float(diff.max()) if diff.size else 0.0


def compare(dir_a: Path, dir_b: Path) -> dict:
    sa = _step_set(dir_a)
    sb = _step_set(dir_b)
    steps = sorted(sa & sb)
    missing_steps_a = sorted(sb - sa)
    missing_steps_b = sorted(sa - sb)
    worst = 0.0
    worst_where = None
    first_div = None
    per_field_worst: dict[str, float] = {}
    missing_fields: list[dict] = []
    compat_empty_fields: list[dict] = []
    if not steps:
        worst = float("inf")
        first_div = {
            "reason": "no_common_steps",
            "steps_a": sorted(sa),
            "steps_b": sorted(sb),
        }
    elif missing_steps_a or missing_steps_b:
        worst = float("inf")
        first_div = {
            "reason": "step_mismatch",
            "missing_steps_a": missing_steps_a,
            "missing_steps_b": missing_steps_b,
        }
    for step in steps:
        with np.load(dir_a / f"step_{step:05d}.npz") as A, np.load(dir_b / f"step_{step:05d}.npz") as B:
            for f in COMPARE_FIELDS:
                missing_a = f not in A.files
                missing_b = f not in B.files
                if missing_a or missing_b:
                    if f in OPTIONAL_EMPTY_COMPAT_FIELDS:
                        a = np.zeros(0) if missing_a else A[f]
                        b = np.zeros(0) if missing_b else B[f]
                        compat_empty_fields.append({
                            "step": step,
                            "field": f,
                            "missing_a": missing_a,
                            "missing_b": missing_b,
                        })
                    else:
                        item = {
                            "step": step,
                            "field": f,
                            "missing_a": missing_a,
                            "missing_b": missing_b,
                        }
                        missing_fields.append(item)
                        worst = float("inf")
                        first_div = _set_first(first_div, {"reason": "missing_field", **item})
                        continue
                else:
                    a, b = A[f], B[f]
                if a.shape != b.shape:
                    first_div = _set_first(first_div, {
                        "step": step, "field": f, "reason": "shape_mismatch",
                        "shape_a": list(a.shape), "shape_b": list(b.shape),
                    })
                    worst = float("inf")
                    continue
                if f in STATE_FIELDS:
                    loc = _nonfinite_divergence(a, b)
                    if loc is not None:
                        idx, av, bv = loc
                        first_div = _set_first(first_div, {
                            "step": step,
                            "field": f,
                            "reason": "non_finite_state",
                            "index": [int(x) for x in idx],
                            "index_labels": _label_index(f, len(idx)),
                            "value_a": av,
                            "value_b": bv,
                        })
                        worst = float("inf")
                        continue
                d = _max_abs_diff(a, b, allow_equal_nan=(f in DIAGNOSTIC_FIELDS))
                per_field_worst[f] = max(per_field_worst.get(f, 0.0), d)
                if d > worst:
                    worst = d
                    worst_where = {"step": step, "field": f, "max_abs_diff": d}
                if d > 0.0 and first_div is None:
                    loc = _first_divergence(a, b)
                    if loc is not None:
                        idx, av, bv = loc
                        # cube field layout is [face(,k),j,i] or [face,j,i]; label generically.
                        first_div = {
                            "step": step, "field": f,
                            "index": [int(x) for x in idx],
                            "index_labels": _label_index(f, len(idx)),
                            "value_a": av, "value_b": bv,
                            "abs_diff": abs(av - bv),
                        }
    verdict = {
        "verdict": "PASS" if worst == 0.0 else "FAIL",
        "axis": "cube_bitwise (max|d|==0)",
        "dir_a": str(dir_a), "dir_b": str(dir_b),
        "steps_compared": steps,
        "missing_steps_a": missing_steps_a,
        "missing_steps_b": missing_steps_b,
        "required_fields": list(COMPARE_FIELDS),
        "missing_fields": missing_fields,
        "compat_empty_fields": compat_empty_fields,
        "worst_max_abs_diff": worst,
        "worst_where": worst_where,
        "per_field_worst": per_field_worst,
        "first_divergence": first_div,
    }
    return verdict


def _label_index(field: str, ndim: int) -> list[str]:
    if field in (
        "u", "v", "temp", "salt",
        "ab2_u", "ab2_v", "ab2_temp", "ab2_salt",
        "w_interface",
    ) and ndim == 4:
        return ["face", "k", "j", "i"]
    if ndim == 3:
        return ["face", "j", "i"]
    return [f"d{i}" for i in range(ndim)]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("dir_a", type=Path)
    p.add_argument("dir_b", type=Path)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    verdict = compare(args.dir_a, args.dir_b)
    text = json.dumps(verdict, indent=2)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)
    return 0 if verdict["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

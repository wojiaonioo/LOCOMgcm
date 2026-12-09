"""Continuous CS32 window: native U-section transport and input derivatives.

Run on a SLURM compute node. Reuses the CS32 builder, full stepper, and shared
section diagnostic. Each finite difference starts with fresh stepper history.
Cube vectors use local face axes; positive transport is along local +i.
"""
from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import math
import os
from pathlib import Path
import time
import traceback

import torch
import torch.nn.functional as F

from experiments.cube_harness.case_cs32x15 import build, build_stepper, config_identity
from locomgcm.diagnostics.section_transport import section_transport_u
from locomgcm.dynamics._cube_momentum import reconcile_cube_vector_redundant_edges
from locomgcm.steppers.implicit_free_surface_cube import (
    _clone_cube_retained_value,
)

CONTROL_SCALES = dict(temp=1.0, salt=0.1, u=0.01, v=0.01,
                      tau_u=0.1, tau_v=0.1, log_bottom_drag=1.0)


def error_pair(value, reference):
    absolute = abs(value - reference)
    return {"absolute": absolute,
            "relative": absolute / abs(reference) if reference != 0 else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--spinup-steps", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--face", type=int, default=0)
    parser.add_argument("--i-face", type=int, default=16)
    parser.add_argument("--j0", type=int, default=0)
    parser.add_argument("--j1", type=int, default=31)
    parser.add_argument("--controls", default=",".join(CONTROL_SCALES))
    parser.add_argument("--scales", default="0.04,0.02,0.01,0.005,0.0025,0.00125")
    parser.add_argument("--directions", type=int, default=2)
    parser.add_argument("--forward-only", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    controls = args.controls.split(",")
    scales = [float(h) for h in args.scales.split(",")]
    if args.steps < 2 or args.directions < 1 or args.spinup_steps < 0:
        parser.error("at least two steps and one direction are required")
    if len(set(controls)) != len(controls) or set(controls) - CONTROL_SCALES.keys():
        parser.error("controls must be unique names from " + ",".join(CONTROL_SCALES))
    if len(scales) < 5 or any(not math.isfinite(h) or h == 0 for h in scales):
        parser.error("provide at least five finite nonzero scales")
    if any(not math.isclose(a / b, 2.0) for a, b in zip(scales, scales[1:])):
        parser.error("scales must successively halve, with a common sign")
    if not 0 <= args.face < 6 or not 0 <= args.i_face < 32:
        parser.error("face must be in [0,5] and native i-face in [0,31]")
    if not 0 <= args.j0 <= args.j1 < 32:
        parser.error("j section must be an inclusive subset of [0,31]")
    args.out.mkdir(parents=True, exist_ok=False)
    result = {"status": "running", "job": os.environ.get("SLURM_JOB_ID"),
              "torch": torch.__version__, "device": args.device,
              "config": config_identity(), "steps": args.steps,
              "source_commit": os.environ.get("LOCOMGCM_SOURCE_COMMIT"),
              "spinup_steps": args.spinup_steps,
              "prewindow_history": "fixed; complete history differentiated within window",
              "section": {"face": args.face, "i_face": args.i_face,
                          "j0": args.j0, "j1": args.j1, "positive": "local +i"},
              "objective": "mean completed-step section transport (Sv)",
              "control_scales": {k: CONTROL_SCALES[k] for k in controls},
              "derivative_absolute_tolerance_Sv": 1e-10,
              "derivative_relative_tolerance": 1e-4, "checks": []}

    def save():
        (args.out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

    def sync():
        if args.device == "cuda":
            torch.cuda.synchronize()

    try:
        case = build(args.device)
        grid = case.grid
        with torch.no_grad():
            for step in range(args.spinup_steps):
                case.state = case.stepper.step(
                    case.state, case.ctx, case.bundle, time_seconds=step * case.dt,
                )
        initial_history = {
            name: _clone_cube_retained_value(getattr(case.stepper, name))
            for name in case.stepper.OWNED_STEP_FIELDS
            if name != "_kpp_static_inputs"
        }
        result["dt_seconds"] = case.dt
        result["window_seconds"] = case.dt * args.steps
        result["start_seconds"] = case.dt * args.spinup_steps
        dtype, device = case.state.u.data.dtype, case.state.u.data.device
        hfw = grid.masks.hFacW.to(device=device, dtype=dtype)
        hfs = grid.masks.hFacS.to(device=device, dtype=dtype)
        hfc = grid.masks.hFacC.to(device=device, dtype=dtype)
        dy = grid.metrics.face_geometry["dyG"].to(device=device, dtype=dtype)
        dr = grid.layer_thickness.to(device=device, dtype=dtype)
        masks = dict(temp=hfc > 0, salt=hfc > 0, u=hfw[..., :32] > 0,
                     v=hfs[..., :32, :] > 0, tau_u=hfw[:, 0, :, :32] > 0,
                     tau_v=hfs[:, 0, :32, :] > 0)
        base = dict(temp=case.state.temp.data, salt=case.state.salt.data,
                    u=case.state.u.data[..., :32], v=case.state.v.data[..., :32, :],
                    tau_u=case.wind_tau_u, tau_v=case.wind_tau_v,
                    log_bottom_drag=torch.zeros((), dtype=dtype, device=device))
        result["control_shapes"] = {k: list(base[k].shape) for k in controls}
        result["control_dimensions"] = {k: base[k].numel() for k in controls}
        result["active_control_dimensions"] = {
            k: int(masks[k].sum()) if k in masks else base[k].numel() for k in controls
        }
        if not bool(hfw[args.face, :, args.j0:args.j1 + 1, args.i_face].any()):
            raise ValueError("section contains no wet U faces")
        torch.save({
            "fields": {name: getattr(case.state, name).data.cpu() for name in ("eta", "u", "v", "temp", "salt")},
            "history": initial_history,
            "tau_u": case.wind_tau_u.cpu(), "tau_v": case.wind_tau_v.cpu(),
            "start_seconds": result["start_seconds"], "dt_seconds": case.dt,
        }, args.out / "initial.pt")

        def evaluate(values, track_gradients):
            gc.collect()
            stepper = build_stepper()
            for name, value in _clone_cube_retained_value(initial_history).items():
                object.__setattr__(stepper, name, value)
            with torch.set_grad_enabled(track_gradients):
                u, v = reconcile_cube_vector_redundant_edges(
                    F.pad(torch.where(masks["u"], values["u"], 0.0), (0, 1)),
                    F.pad(torch.where(masks["v"], values["v"], 0.0), (0, 0, 0, 1)),
                    grid, u_mask=hfw > 0, v_mask=hfs > 0,
                )
                state = case.state.with_tensors(
                    temp=torch.where(masks["temp"], values["temp"], 0.0),
                    salt=torch.where(masks["salt"], values["salt"], 0.0), u=u, v=v,
                )
                stepper.set_cube_wind_stress(
                    torch.where(masks["tau_u"], values["tau_u"], 0.0),
                    torch.where(masks["tau_v"], values["tau_v"], 0.0),
                )
                drag = stepper.cube_static_state.bottom_drag
                # ``replace`` re-runs ``__post_init__`` so ``BottomDrag.active``
                # follows the scaled coefficient; an in-place rewrite would not.
                object.__setattr__(
                    stepper, "cube_static_state",
                    dataclasses.replace(
                        stepper.cube_static_state,
                        bottom_drag=dataclasses.replace(
                            drag, linear=drag.linear.to(device) * values["log_bottom_drag"].exp()),
                    ),
                )
                samples = []
                for step in range(args.steps):
                    state = stepper.step(state, case.ctx, case.bundle,
                                         time_seconds=(args.spinup_steps + step) * case.dt)
                    samples.append(section_transport_u(
                        state.u.data[args.face:args.face + 1], hfw[args.face], dy[args.face], dr,
                        args.i_face, args.j0, args.j1,
                    ).squeeze(0))
                observations = torch.stack(samples)
                history = {
                    "etaH": stepper._continuity.eta_h,
                    "ab_u": stepper._momentum_ab.u,
                    "ab_v": stepper._momentum_ab.v,
                }
                return observations.mean(), observations, state, history

        sync()
        started = time.perf_counter()
        reference, samples, ref_state, ref_history = evaluate(base, False)
        sync()
        result["forward"] = {"value_Sv": reference.item(), "samples_Sv": samples.tolist(),
                             "seconds": time.perf_counter() - started}
        torch.save({"fields": {name: getattr(ref_state, name).data.cpu()
                               for name in ("eta", "u", "v", "temp", "salt")},
                    "history": {name: value.cpu() for name, value in ref_history.items()}},
                   args.out / "final.pt")
        save()
        print("FORWARD", result["forward"], flush=True)
        if args.forward_only:
            result["status"] = "forward_completed"
            save()
            return

        leaves = {k: v.detach().clone().requires_grad_(k in controls) for k, v in base.items()}
        started = time.perf_counter()
        objective, ad_samples, ad_state, ad_history = evaluate(leaves, True)
        sync()
        result["ad_forward_seconds"] = time.perf_counter() - started
        result["forward_errors"] = {}
        for name in ("eta", "u", "v", "temp", "salt"):
            value, ref = getattr(ad_state, name).data, getattr(ref_state, name).data
            absolute = (value.detach() - ref).abs().max().item()
            scale = ref.abs().max().item()
            result["forward_errors"][name] = {"absolute": absolute,
                "relative": absolute / scale if scale else None}
        for name, value in ad_history.items():
            ref = ref_history[name]
            absolute, scale = (value.detach() - ref).abs().max().item(), ref.abs().max().item()
            result["forward_errors"][name] = {"absolute": absolute,
                "relative": absolute / scale if scale else None}
        result["objective_error"] = error_pair(objective.item(), reference.item())
        sample_abs = (ad_samples.detach() - samples).abs().max().item()
        result["sample_error"] = {"absolute": sample_abs,
            "relative": sample_abs / samples.abs().max().item() if bool(samples.abs().max()) else None}
        started = time.perf_counter()
        objective.backward()
        sync()
        result["backward_seconds"] = time.perf_counter() - started
        gradients = {}
        for name in controls:
            gradient = leaves[name].grad
            if gradient is None or not bool(torch.isfinite(gradient).all()):
                raise RuntimeError(f"missing or nonfinite gradient: {name}")
            gradients[name] = gradient.detach().clone()
        torch.save({k: v.cpu() for k, v in gradients.items()}, args.out / "gradients.pt")
        result["gradient_max_abs"] = {k: v.abs().max().item() for k, v in gradients.items()}
        del objective, ad_samples, ad_state, ad_history, leaves
        save()
        print("BACKWARD", result["gradient_max_abs"], flush=True)

        for control in controls:
            for direction_index in range(args.directions):
                seed = 1729 + direction_index
                generator = torch.Generator(device="cpu").manual_seed(seed)
                direction = torch.randn(base[control].shape, generator=generator, dtype=dtype).to(device)
                direction = direction / direction.square().mean().sqrt() * CONTROL_SCALES[control]
                if control in masks:
                    direction = torch.where(masks[control], direction, 0.0)
                directional = (gradients[control] * direction).sum().item()
                check = {"control": control, "seed": seed, "ad": directional, "scales": []}
                result["checks"].append(check)
                for h in scales:
                    plus, _, _, _ = evaluate(dict(base, **{control: base[control] + h * direction}), False)
                    minus, _, _, _ = evaluate(dict(base, **{control: base[control] - h * direction}), False)
                    fd = (plus.item() - minus.item()) / (2 * h)
                    errors = error_pair(directional, fd)
                    check["scales"].append(dict(h=h, fd=fd, **errors,
                        predicted_change_plus_Sv=h * directional,
                        actual_change_plus_Sv=plus.item() - reference.item(),
                        predicted_change_minus_Sv=-h * directional,
                        actual_change_minus_Sv=minus.item() - reference.item(),
                        fd_plus=(plus.item() - reference.item()) / h,
                        fd_minus=(reference.item() - minus.item()) / h,
                        taylor_remainder=abs(plus.item() - reference.item() - h * directional)))
                    save()
                rows = check["scales"]
                orders = [math.log2(a["taylor_remainder"] / b["taylor_remainder"])
                          if a["taylor_remainder"] > 0 and b["taylor_remainder"] > 0 else None
                          for a, b in zip(rows, rows[1:])]
                check["taylor_orders"] = orders
                fd_ok = [r["absolute"] <= 1e-10 if abs(r["fd"]) <= 1e-10
                         else r["relative"] <= 1e-4 for r in rows]
                check["fd_pass"] = any(all(fd_ok[i:i + 3]) for i in range(len(rows) - 2))
                check["taylor_pass"] = any(
                    all(r is not None and 1.8 <= r <= 2.2 for r in orders[i:i + 4])
                    for i in range(len(orders) - 3))
                save()
                print("CHECK", control, seed, check["fd_pass"], check["taylor_pass"], flush=True)
        passed = (all(r["absolute"] == 0 for r in result["forward_errors"].values())
                  and result["objective_error"]["absolute"] == 0
                  and result["sample_error"]["absolute"] == 0
                  and all(r["fd_pass"] and r["taylor_pass"] for r in result["checks"]))
        result["status"] = "passed" if passed else "failed"
        save()
        if not passed:
            raise SystemExit("CS32 derivative gates failed; see summary.json")
    except Exception:
        result["status"] = "error"
        result["error"] = traceback.format_exc()
        # Preserve nonfinite diagnostics as strings only in the failure record.
        result = json.loads(json.dumps(result), parse_constant=str)
        save()
        raise


if __name__ == "__main__":
    torch.set_num_threads(4)
    main()

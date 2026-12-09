#!/usr/bin/env python3
"""Gradient cost of one bench grid (Figure 4): compiled forward windows or value-and-gradient windows.

  grad_cost.py forward_fast|value_grad --case <yaml> --run-dir <bound run> --arm <arm_env.py output>
               --out-dir <dir> [--steps 100] [--segment 1] [--repeats 1] [--device-bytes B --host-bytes B]

The model is built once and its step bound as the compiled ``model_step``; every window restarts from
the step-zero checkpoint, runs ``--steps`` steps and observes the mean u-face section transport (the u face nearest
114.375E over 20.0625-22.5625N; the bench grids have no face exactly there).  value_grad steps the
checkpointed rollout with one checkpoint every ``--segment`` steps (CheckpointStore with the given device
and host budgets), the initial temperature and salinity are the controls, and the reverse pass is the one
AOTAutograd generates.  Window 0 carries the compilation; the reading is the last window.  Under torchrun
(LOCOMGCM_NPX ranks) every rank builds its tile, a value_grad window opens one CommSession, the window
clock starts at a barrier after every rank's restart, the headline times and peaks are maxima over ranks
and the per-rank values stay under ``ranks``.  Rank 0 writes
<out-dir>/<mode>.json after every window.

The accelerator switches must be those of the --arm file (a registry switch it does not name sits at its
library default); in value_grad mode the only switches on beyond their default may be the six native
reverse kernels and the cg2d graph replay.  Their reverse launches are counted at the extension boundary.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import importlib
import json
import logging
import math
import os
from pathlib import Path
import resource
import socket
import sys
import time
from types import MethodType

import torch
import torch._dynamo.utils as dynamo_utils
import torch.distributed as dist
import locomgcm
from locomgcm.accel import REGISTRY, preload_requested_extensions, reset_runtime, resolve_snapshot, summaries
from locomgcm.checkpoint import capture
from locomgcm.checkpoint.capture import restore
from locomgcm.checkpoint.store import CheckpointStore
from locomgcm.checkpoint.window import WindowOwner
from locomgcm.checkpoint.window_schedule import WindowScheduler
from locomgcm.diagnostics.section_transport import section_transport_u
from locomgcm.distributed.bootstrap import init_distributed, shutdown_distributed
from locomgcm.distributed.comm_adjoint import CommSession
from locomgcm.io.runner.config import load_run_config
from locomgcm.runner import RunnerCompileConfig, _configure_step_execution, initialize_fresh_step_state
from locomgcm.step import build_step_plan, finalize_step
from experiments.cases._runtime import (
    _load_canonical_and_build_model, _production_time_step_bundle, _run_cfg_with_device,
)

CONTROLS = ("temp", "salt")
SECTION_LON, SECTION_LAT = 114.375, (20.0625, 22.5625)
# The six native reverse kernels and the cg2d graph replay of the value_grad arm.
GRAD_ON = ("LOCOMGCM_EOS_CUDA", "LOCOMGCM_KPP_STATEKPP_CUDA", "LOCOMGCM_KPP_BLMIX_CUDA", "LOCOMGCM_IVADV_FUSED_BACKEND",
           "LOCOMGCM_KPP_BLDEPTH_CUDA", "LOCOMGCM_DST3_CUDA", "LOCOMGCM_CG2D_CUDA_GRAPH")
# Module whose ``_load_extension`` each backward custom op calls at run time, and the reverse method.
NATIVE_BACKWARD = {
    "eos_cuda": ("locomgcm.dynamics._eos_cuda._fast", "eos_bwd"),
    "kpp_statekpp_cuda": ("locomgcm.dynamics._kpp_statekpp_cuda._fast", "kpp_statekpp_bwd"),
    "kpp_blmix_cuda": ("locomgcm.dynamics._kpp_blmix_cuda._fast", "kpp_blmix_bwd"),
    "ivadv": ("locomgcm.solvers._implicit_vertical_cuda._fast", "tracer_bwd"),
    "kpp_bldepth_cuda": ("locomgcm.dynamics._kpp_bldepth_cuda._fast", "kpp_bldepth_bwd"),
    "dst3_cuda": ("locomgcm.operators.fluxes._dst3_cuda._fast", "dst3_transport_flux_bwd"),
}
LAUNCHES = dict.fromkeys(NATIVE_BACKWARD, 0)
# Every automatic or explicit collection since the list was last cleared: (generation, seconds, collected).
# A window reports the ones that fell inside its timed forward and backward parts.
GC_EVENTS = []
CUDA_ALLOCATOR_KEYS = ("num_alloc_retries", "allocation.all.allocated", "segment.all.allocated",
                       "reserved_bytes.all.current")


def _record_collection(phase, info, _started=[0.0]):
    if phase == "start":
        _started[0] = time.perf_counter()
    else:
        GC_EVENTS.append((info["generation"], time.perf_counter() - _started[0], info["collected"]))


gc.callbacks.append(_record_collection)


def collections_since(first):
    """Per generation: count, total and longest seconds of the collections recorded from index ``first``."""
    out = {}
    for generation, seconds, collected in GC_EVENTS[first:]:
        entry = out.setdefault(str(generation), {"count": 0, "seconds": 0.0, "longest_s": 0.0, "collected": 0})
        entry["count"] += 1
        entry["seconds"] += seconds
        entry["longest_s"] = max(entry["longest_s"], seconds)
        entry["collected"] += collected
    return out


def allocator_delta(before):
    now = torch.cuda.memory_stats()
    return {key: now.get(key, 0) - before.get(key, 0) for key in CUDA_ALLOCATOR_KEYS}


def check_switches(mode, arm_file):
    """Effective registry switches; exit unless they are the arm file's (and, for value_grad, GRAD_ON's)."""
    named = {}
    for line in Path(arm_file).read_text().splitlines():
        if line.startswith("export "):
            name, _, value = line[len("export "):].split("#")[0].strip().partition("=")
            named[name] = value != "0"
    snapshot = resolve_snapshot()
    effective = {spec.env_var: bool(snapshot[key].effective_value) for key, spec in REGISTRY.items()}
    default = {spec.env_var: bool(spec.default) for spec in REGISTRY.values()}
    wrong = sorted(env for env, on in effective.items()
                   if not env.startswith("LOCOMGCM_COMPILE") and on != named.get(env, default[env]))
    if mode == "value_grad":
        wrong += sorted(env for env, on in effective.items()
                        if on and not default[env] and env not in GRAD_ON and not env.startswith("LOCOMGCM_COMPILE"))
    if wrong:
        raise SystemExit(f"accelerator switches differ from the {mode} arm: {wrong}")
    return effective


def count_native_backward():
    """Wrap each native reverse module's ``_load_extension`` so its reverse method counts launches;
    custom ops are opaque to Dynamo and AOTAutograd, so compiled backward graphs reach this too."""
    for key, (module_name, method) in NATIVE_BACKWARD.items():
        module = importlib.import_module(module_name)
        load = module._load_extension

        def counted_load(load=load, key=key, method=method):
            extension = load()

            class Counted:
                def __getattr__(self, name):
                    target = getattr(extension, name)
                    if name != method:
                        return target

                    def call(*args, **kwargs):
                        LAUNCHES[key] += 1
                        return target(*args, **kwargs)
                    return call
            return Counted()
        module._load_extension = counted_load


def section_indices(cfg):
    """(i_face, j0, j1): the u face nearest SECTION_LON and the cells overlapping SECTION_LAT."""
    grid = cfg.grid
    res = float(grid.resolution_deg)
    lon0 = float(grid.center_lon) - int(grid.nx) * res / 2
    lat0 = float(grid.center_lat) - int(grid.ny) * res / 2
    return (round((SECTION_LON - lon0) / res), math.floor((SECTION_LAT[0] - lat0) / res + 1e-9),
            math.ceil((SECTION_LAT[1] - lat0) / res - 1e-9) - 1)


def local_section(i_face, j0, j1, layout):
    """Global section indices as this rank's local ones, or None: the seam face belongs to the east tile."""
    if layout is None:
        return i_face, j0, j1
    if i_face < layout.x_start or i_face > layout.x_stop:
        return None
    if i_face == layout.x_stop and layout.x_stop != layout.global_nx:
        return None
    low, high = max(j0, layout.y_start), min(j1, layout.y_stop - 1)
    if low > high:
        return None
    return i_face - layout.x_start, low - layout.y_start, high - layout.y_start


def all_reduce(value, dctx, op=None):
    """Sum (or ``op``) over ranks of a float; identity on one rank."""
    if dctx is None:
        return value
    total = torch.tensor(float(value), dtype=torch.float64, device=dctx.device)
    dist.all_reduce(total, op=op or dist.ReduceOp.SUM)
    return total.item()


def gather(value, dctx):
    if dctx is None:
        return [value]
    values = [None] * dctx.world_size
    dist.all_gather_object(values, value)
    return values


def status_bytes(key):
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(key + ":"):
            return int(line.split()[1]) * 1024
    return None


def dispatch_counts():
    """Hit counts by switch and variant, every other outcome by switch and outcome[:reason]."""
    hits, other = {}, {}
    for key, entry in summaries().items():
        for count in entry["counts"]:
            if count["outcome"] == "hit":
                slot, label = hits.setdefault(key, {}), str(count.get("variant"))
            else:
                slot = other.setdefault(key, {})
                label = count["outcome"] if count["reason"] is None else f"{count['outcome']}:{count['reason']}"
            slot[label] = slot.get(label, 0) + count["count"]
    return hits, other


class Session:
    """One built model with its compiled step; every window restarts it from the step-zero checkpoint."""

    def __init__(self, args, cfg, dctx):
        self.dctx, self.fingerprint = dctx, f"gradcost-compiled-{args.case.stem}"
        self.device = torch.device("cuda" if dctx is None else str(dctx.device))
        self.dt = float(cfg.time.dt)
        self.model, state, ctx = _load_canonical_and_build_model(
            cfg, output_dir=args.run_dir, mitgcm_run_dir=None, n_steps=args.steps, dt=self.dt,
            device=str(self.device), logger=logging.getLogger("gradcost"), distributed_context=dctx)
        self.layout = ctx.get("layout") if dctx is not None else None
        self.bundle = _production_time_step_bundle(self.model, self.dt)
        self.origin = float(ctx["base_time_seconds"])
        with torch.no_grad():
            self.model.prepare_step_time(self.origin)
            self.seed0 = capture(self.model, initialize_fresh_step_state(self.model, state), global_step=0,
                                 model_time_seconds=self.origin, dt=self.dt,
                                 config_fingerprint=self.fingerprint, detach=True)
        # One host copy of the initial fields; no device copy outlives a window.
        self.initial = {name: getattr(state, name).data.detach().to("cpu", copy=True)
                        for name in ("temp", "salt", "u", "v", "eta")}
        self.state0 = state.with_tensors(**self.initial)
        del state
        self.store = CheckpointStore(device_bytes=args.device_bytes, host_bytes=args.host_bytes)
        self.stack = contextlib.ExitStack()
        # pin_schedule as the production driver sets it: only on more than one rank.
        step_fn, meta = self.stack.enter_context(_configure_step_execution(
            self.model, RunnerCompileConfig(target="model_step", pin_schedule=dctx is not None)))
        if not meta["enabled"]:
            raise RuntimeError(f"compile not enabled: {meta.get('reason')}")
        self.compile_meta = {k: v for k, v in meta.items() if k != "pinned_inductor_passes"}

        def compiled_step(model, st, dt=None, *, time_seconds=None):
            actual = model.current_time_seconds if time_seconds is None else float(time_seconds)
            host = build_step_plan(model, st, dt, time_seconds=actual)
            return finalize_step(model, step_fn(st, host.plan), host)
        self.model.step = MethodType(compiled_step, self.model)

    def restart(self, grad):
        """Model clock and boundary state back to step zero, the window's state from the initial fields."""
        restore(self.model, self.seed0, config_fingerprint=self.fingerprint)
        tensors = {name: t.to(self.device, copy=True) for name, t in self.initial.items()}
        if grad:
            for name in CONTROLS:
                tensors[name].requires_grad_()
        return self.state0.with_tensors(**tensors)


def window(session, args, section, iteration):
    grad = args.mode == "value_grad"
    dctx, model, bundle, origin = session.dctx, session.model, session.bundle, session.origin
    entered = time.perf_counter()
    gc.collect()
    # Diagnostic control (GRAD_COST_NO_AUTO_GC=1): no automatic collection inside the window.
    no_auto_gc = os.environ.get("GRAD_COST_NO_AUTO_GC") == "1"
    if no_auto_gc:
        gc.disable()
    torch.cuda.empty_cache()
    reset_runtime()
    launches_before = dict(LAUNCHES)
    torch.cuda.reset_peak_memory_stats()
    try:  # VmHWM back to the current RSS (proc(5): clear_refs 5)
        Path("/proc/self/clear_refs").write_text("5")
        window_peak = True
    except OSError:
        window_peak = False
    torch.cuda.synchronize()
    local = local_section(*section, session.layout)
    row = {"iteration": iteration, "host_rss_before_window_bytes": status_bytes("VmRSS")}
    dynamo_before = {name: dict(counter) for name, counter in dynamo_utils.counters.items()}
    started = time.perf_counter()
    comm = None
    if grad and dctx is not None:  # one backward per communication session
        comm = CommSession(dist.group.WORLD)
        object.__setattr__(model.grid, "comm_session", comm)
    with contextlib.nullcontext() if grad else torch.no_grad():
        state = [session.restart(grad)]
        leaves = {name: getattr(state[0], name).data for name in CONTROLS} if grad else {}
        torch.cuda.synchronize()
        row["setup_s"] = time.perf_counter() - started

        def observe(m, st):
            u = st.u.data
            zero = u.sum() * 0.0  # every rank returns a live expression, also without section cells
            if local is None:
                return zero
            g = m.grid
            return zero + section_transport_u(
                u, g.hfac_w_for(u.dtype, u.device), g.metrics.dyG_for(u.dtype, u.device),
                g.layer_thickness_for(u.dtype, u.device), *local).sum()

        if dctx is not None:
            # The window clock starts after the last rank's restart: without the barrier a rank that
            # restarted early also timed its wait in the first exchange (four GPUs, N1280: +12%).
            dist.barrier()
            torch.cuda.synchronize()
        gc_mark, allocator_before = len(GC_EVENTS), torch.cuda.memory_stats()
        started = time.perf_counter()
        model.prepare_step_time(origin)
        state[0] = initialize_fresh_step_state(model, state[0])
        if grad:
            owner = WindowOwner.capture(model, state, global_step=0, model_time_seconds=origin,
                                        dt=session.dt, config_fingerprint=session.fingerprint,
                                        need_final=False, store=session.store,
                                        scheduler=WindowScheduler(device_bytes=session.store.device_bytes,
                                                                  prefetch_distance=1))
            samples = owner.run(steps=args.steps, dt=bundle, observe=observe, segment_steps=args.segment)
        else:
            current, terms = state.pop(), []
            clock = getattr(bundle, "dt_clock", bundle)
            for index in range(args.steps):
                current = model.step(current, dt=bundle, time_seconds=origin + index * clock)
                terms.append(observe(model, current))
            samples = torch.stack(terms)
        # The objective stays local: the session's dual rounds carry the cross-rank adjoint.
        loss = samples.mean()
        torch.cuda.synchronize()
        row["forward_s"] = time.perf_counter() - started
        row["gc_forward"] = collections_since(gc_mark)
        row["cuda_allocator_forward"] = allocator_delta(allocator_before)
        if samples.numel() != args.steps:
            raise ValueError(f"expected {args.steps} observations, got {samples.numel()}")
        reported = samples.detach().clone()
        if dctx is not None:
            dist.all_reduce(reported)
        row.update(value=reported.mean().item(), forward_peak_allocated_bytes=torch.cuda.max_memory_allocated())
        gradients = None
        if grad:
            store = session.store
            row.update(checkpoint_bytes_each=max(store.slot_bytes.values(), default=0),
                       checkpoint_segments=len(store.placement),
                       store_placement={tier: sum(1 for v in store.placement.values() if v == tier)
                                        for tier in ("device", "host")},
                       device_checkpoint_bytes=store.device_bytes_used,
                       host_checkpoint_bytes=sum(store._slots[slot].buffer.nbytes
                                                 for slot, tier in store.placement.items() if tier == "host"),
                       store_pinned_bytes=store.pinned_bytes,
                       store_device_budget_bytes=owner.scheduler.device_bytes,
                       store_host_budget_bytes=store.host_bytes)
            gc_mark, allocator_before = len(GC_EVENTS), torch.cuda.memory_stats()
            started = time.perf_counter()
            owner.backward(loss)
            torch.cuda.synchronize()
            row["backward_s"] = time.perf_counter() - started
            row["gc_backward"] = collections_since(gc_mark)
            row["cuda_allocator_backward"] = allocator_delta(allocator_before)
            row["value_and_grad_s"] = row["forward_s"] + row["backward_s"]
            if comm is not None:
                rounds = int(comm.terminal_token().item()), int(comm.reverse_rounds().item())
                if rounds[0] != rounds[1]:
                    raise AssertionError(f"forward and reverse communication rounds differ: {rounds}")
                object.__setattr__(model.grid, "comm_session", None)
            gradients = {name: leaf.grad.detach().cpu() for name, leaf in leaves.items()}
            row["gradient"] = {name: {
                "finite": all_reduce(0.0 if torch.isfinite(g).all() else 1.0, dctx) == 0.0,
                "l2": math.sqrt(all_reduce(float(g.double().norm()) ** 2, dctx)),
                "max_abs": all_reduce(float(g.abs().max()), dctx, dist.ReduceOp.MAX if dctx else None)}
                for name, g in gradients.items()}
    row.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
               peak_reserved_bytes=torch.cuda.max_memory_reserved(),
               host_rss_window_peak_bytes=status_bytes("VmHWM") if window_peak else None,
               host_rss_process_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    if no_auto_gc:
        gc.enable()
    row["auto_gc_in_window"] = not no_auto_gc
    row["window_wall_s"] = time.perf_counter() - entered  # the whole call, untimed parts included
    row["hits"], row["other_outcomes"] = dispatch_counts()
    row["native_backward_launches"] = {k: LAUNCHES[k] - launches_before[k] for k in NATIVE_BACKWARD}
    row["dynamo_delta"] = {name: changed for name, counter in dynamo_utils.counters.items()
                           if (changed := {k: v - dynamo_before.get(name, {}).get(k, 0) for k, v in counter.items()
                                           if v - dynamo_before.get(name, {}).get(k, 0)})}
    if dctx is not None:
        # Headline times and peaks are maxima over ranks; every rank's own values stay under ranks.
        headline = [k for k in row if k.endswith(("_s", "_bytes"))]
        row["ranks"] = gather(dict({k: row[k] for k in headline}, rank=dctx.rank, hits=row["hits"],
                                   native_backward_launches=row["native_backward_launches"],
                                   dynamo_delta=row["dynamo_delta"]), dctx)
        for key in headline:
            if row[key] is not None:
                row[key] = type(row[key])(all_reduce(row[key], dctx, dist.ReduceOp.MAX))
    rank = 0 if dctx is None else dctx.rank
    print("WINDOW", args.mode, {k: v for k, v in row.items() if k not in ("ranks", "hits", "other_outcomes",
                                                                          "dynamo_delta", "gc_forward", "gc_backward",
                                                                          "cuda_allocator_forward",
                                                                          "cuda_allocator_backward")}, f"rank={rank}", flush=True)
    print("GC", args.mode, f"window={iteration}", "forward=" + json.dumps(row["gc_forward"], sort_keys=True),
          "backward=" + json.dumps(row.get("gc_backward", {}), sort_keys=True),
          "alloc_forward=" + json.dumps(row["cuda_allocator_forward"], sort_keys=True), f"rank={rank}", flush=True)
    print("HITS", args.mode, f"window={iteration}", "hit=" + json.dumps(row["hits"], sort_keys=True),
          "native_bwd=" + json.dumps(row["native_backward_launches"], sort_keys=True),
          "other=" + json.dumps(row["other_outcomes"], sort_keys=True), f"rank={rank}", flush=True)
    return row, gradients


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=("forward_fast", "value_grad"))
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--arm", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--segment", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=1, help="windows after the first")
    parser.add_argument("--device-bytes", type=lambda v: int(float(v)))
    parser.add_argument("--host-bytes", type=lambda v: int(float(v)))
    args = parser.parse_args()
    if args.mode == "value_grad" and (args.device_bytes is None or args.host_bytes is None):
        parser.error("value_grad needs --device-bytes and --host-bytes")
    if os.environ.get("LOCOMGCM_COMPILE_TARGET") != "model_step":
        raise SystemExit("LOCOMGCM_COMPILE_TARGET=model_step is required")
    switches = check_switches(args.mode, args.arm)
    count_native_backward()
    dctx = init_distributed()
    try:
        return run(args, dctx, switches)
    finally:
        shutdown_distributed(dctx)


def run(args, dctx, switches):
    grad = args.mode == "value_grad"
    rank = 0 if dctx is None else dctx.rank
    args.case, args.run_dir, args.out_dir = (p.resolve() for p in (args.case, args.run_dir, args.out_dir))
    out = args.out_dir / f"{args.mode}.json"
    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = _run_cfg_with_device(load_run_config(args.case), "cuda" if dctx is None else str(dctx.device))
    section = section_indices(cfg)
    grid = cfg.grid
    result = dict(
        mode=args.mode, case=str(args.case), run_dir=str(args.run_dir), world=1 if dctx is None else dctx.world_size,
        grid=dict(nx=int(grid.nx), ny=int(grid.ny), nz=int(grid.nz), cells=int(grid.nx) * int(grid.ny) * int(grid.nz),
                  resolution_deg=float(grid.resolution_deg)),
        dt=float(cfg.time.dt), steps=args.steps, segment=args.segment if grad else None, repeats=args.repeats,
        section=dict(zip(("i_face", "j0", "j1"), section)), controls=list(CONTROLS) if grad else [],
        hostname=socket.gethostname(), torch=torch.__version__, gpu=torch.cuda.get_device_name(),
        locomgcm=str(Path(locomgcm.__file__).resolve().parent),
        model_commit=os.environ.get("LOCOMGCM_PROVENANCE_COMMIT"),
        environment={k: v for k, v in sorted(os.environ.items())
                     if k.startswith(("LOCOMGCM_", "PYTORCH_CUDA_ALLOC_CONF", "TORCHINDUCTOR", "TORCH_LOGS"))},
        accelerator_switches=switches,
        checkpoint_store=dict(device_bytes=args.device_bytes, host_bytes=args.host_bytes) if grad else None,
        status="running", rows=[])

    def save():
        if rank == 0:
            out.with_name(out.name + ".partial").write_text(json.dumps(result, indent=2) + "\n")
            os.replace(out.with_name(out.name + ".partial"), out)

    save()
    started = time.perf_counter()
    result["preloaded"] = preload_requested_extensions(device=str(torch.device("cuda" if dctx is None else dctx.device)))
    result["extension_preload_s"] = time.perf_counter() - started
    started = time.perf_counter()
    session = Session(args, cfg, dctx)
    result["compile_meta"] = session.compile_meta
    if session.layout is not None:
        result["layout"] = {k: getattr(session.layout, k) for k in
                            ("x_start", "x_stop", "y_start", "y_stop", "global_nx", "global_ny")}
    result["build_s"] = time.perf_counter() - started
    first = None
    try:
        for iteration in range(args.repeats + 1):
            try:
                row, gradients = window(session, args, section, iteration)
            except (torch.cuda.OutOfMemoryError, MemoryError) as error:
                result.update(status="oom", oom=dict(iteration=iteration, message=str(error)[:4000]))
                save()
                print("WINDOW_OOM", args.mode, iteration, str(error)[:300], flush=True)
                return 3
            except Exception as error:
                result.update(status="error", error=repr(error)[:4000])
                save()
                raise
            if gradients is not None:
                if first is None:
                    first = gradients
                else:
                    same = all(torch.equal(gradients[n], first[n]) for n in CONTROLS)
                    row["gradient_equal_first_window"] = all_reduce(0.0 if same else 1.0, dctx) == 0.0
            result["rows"].append(row)
            save()
    finally:
        session.stack.close()
    result["status"] = "completed"
    save()
    return 0


if __name__ == "__main__":
    torch.set_num_threads(4)
    sys.exit(main())

#!/usr/bin/env python3
"""Inputs of one twin window from the raw data: background, truth, observations.

  cases         OUT/adjust.yaml and OUT/t0.yaml: the window's archived case configurations (spin-up from t_s, 10
                days of inputs; window start t0, 8 days) with the closed mesh, the run directories and a stage-1a
                ERA5 directory per case (era5_window.py) filled in
  background    stages 1a and 1b of adjust.yaml (HYCOM state at t_s); MITgcm spin-up of 720 steps of 600 s from
                it (stage 1c, the reference tRef and sRef of configs/twin/mitgcm/input/data, stage 3); stages 1a and
                1b of t0.yaml; the background inputs OUT/background (LOCOMgcm model input with the MITgcm state of
                step 720 as initial state, open-boundary values and grid of t0.yaml) and OUT/background.npz (temp,
                salt, u, v, eta of that state, its MITgcm step iteration and run directory source)
  truth         the GLORYS12V1 state of t_s (--glorys, from glorys_fetch.sh day) on the model grid with the HYCOM
                area-mean SSH, MITgcm spin-up of 720 steps from it, the truth initial state OUT/truth and
                OUT/truth.npz, the 8-day MITgcm truth run (1152 steps) and its six-hourly trajectory OUT/trajectory
  observations  synthetic observations OUT/obs/D0.npz, D1.npz, D2.npz and SUMMARY.json sampled from the trajectory;
                the experiments assimilate D2.  Position seed YYYYMMDD(t0) x 100 + 1, noise seed
                YYYYMMDD(t0) x 100 + 2, as in configs/twin/windows.json; every 6 h, 21 assimilation times over five
                days and 33 evaluation times over eight days; noise SD 0.03 m (SSH), 0.4 K (SST), 0.1 K and 0.02
                (profiles); D2 has 8 SSH tracks per time, SST blocks covering 50% of the wet surface cells of the
                core region and 48 fixed profile stations to 1000 m (experiments/da_twin/generate_obs.py)
  all           the four steps in turn

The steps call experiments/da_twin/prepare.py and experiments.pipeline_v2.run_pipeline of a
LOCOMgcm checkout (LOCOMGCM_SOURCE, default the current directory).  LOCOMGCM_PATHS names the external-paths file:
hycom_dir holds the potential-temperature HYCOM files (hycom_fetch.py, then hycom_theta.py) from t_s - 1 day to
t0 + 9 days, and mitgcm_root, mitgcm_pin and mitgcm_optfile name the MITgcm checkout (commit 27256b2d) and its
build options.  --dry-run prints the commands.
usage: twin_window.py STEP --tag TAG --out OUT --mesh CLOSED_MESH_ZARR --era5 ERA5_DIR [--glorys FILE] [--configs DIR]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPINUP_STEPS, RUN_STEPS = 720, 1152


class Window:
    def __init__(self, a):
        a.configs = a.configs.resolve()  # the steps run with LOCOMGCM_SOURCE as working directory
        self.a = a
        rows ={w["tag"]: w for w in json.loads((a.configs / "twin/windows.json").read_text())["windows"]}
        if a.tag not in rows:
            raise SystemExit(f"{a.tag} is not in {a.configs / 'twin/windows.json'}")
        self.w = rows[a.tag]
        self.out = a.out.resolve()
        self.t0 = self.w["t0"][:10]
        if self.w["seeds"] != {"pos": int(self.t0.replace("-", "")) * 100 + 1, "noise": int(self.t0.replace("-", "")) * 100 + 2}:
            raise SystemExit(f"{a.tag}: seeds {self.w['seeds']} are not the date rule of experiments/da_twin/prepare.py")

    def run(self, cmd):
        print("+", " ".join(shlex.quote(str(c)) for c in cmd), flush=True)
        if not self.a.dry_run:
            subprocess.run([str(c) for c in cmd], check=True, cwd=os.environ.get("LOCOMGCM_SOURCE", "."))

    def pipeline(self, case, run_id, stages, steps=None, force=False):
        cmd = [sys.executable, "-m", "experiments.pipeline_v2.run_pipeline", "--config", self.out / case, "--run-id", run_id,
               "--set", f"run.experiment_name={run_id}", "--output", self.out, "--stages", stages]
        if stages.startswith("1"):
            cmd += ["--set", "run.device=cpu"]
        if steps:
            cmd += ["--set", f"time.steps={steps}"]
        self.run(cmd + (["--force"] if force else []))

    def prepare(self, *args):
        self.run([sys.executable, "-m", "experiments.da_twin.prepare", *args])

    def mitgcm(self, case, run_id, steps):
        """MITgcm inputs for the run length, the common reference profiles, then the MITgcm run."""
        self.pipeline(case, run_id, "1c", steps=steps, force=True)
        self.prepare("reference", "--reference-data", self.a.configs / "twin/mitgcm/input/data",
                     "--data", self.out / run_id / "mitgcm/input/data")
        self.pipeline(case, run_id, "3", steps=steps)

    def cases(self):
        import yaml
        for key, name in (("case_spinup", "adjust.yaml"), ("case_t0", "t0.yaml")):
            src = self.a.configs / "twin" / self.w[key]
            cfg = yaml.safe_load(src.read_text())
            start = dt.date.fromisoformat(str(cfg["run"]["start_date"]))
            end = start + dt.timedelta(days=int(cfg["time"]["days"]))
            era5 = self.out / f"era5_{name[:-5]}"
            if self.a.dry_run:
                print("+ era5_window.py", self.a.era5, era5, start, end)
            elif not era5.exists():
                subprocess.run([sys.executable, HERE / "era5_window.py", self.a.era5, era5, str(start), str(end)], check=True)
            cfg["sources"]["mesh_closed"]["path"] = str(self.a.mesh.resolve())
            cfg["sources"]["era5"]["path"] = str(era5)
            cfg["output"]["root"] = str(self.out)
            cfg["cache"]["root"] = str(self.out / "cache")
            if not self.a.dry_run:
                self.out.mkdir(parents=True, exist_ok=True)
                (self.out / name).write_text(yaml.safe_dump(cfg, sort_keys=False))
            print("case", self.out / name, "from", src.name, f"({start} to {end})")

    def background(self):
        self.pipeline("adjust.yaml", "adjust-background", "1a,1b")
        self.mitgcm("adjust.yaml", "adjust-background", SPINUP_STEPS)
        self.pipeline("t0.yaml", "t0-input", "1a,1b")
        self.initial("background")

    def initial(self, branch):
        mit_run, state = self.out / f"adjust-{branch}/mitgcm/run", self.out / f"{branch}.npz"
        self.prepare("initial", "--case", self.out / "t0.yaml", "--prepared-run", self.out / "t0-input",
                     "--mit-run", mit_run, "--iteration", SPINUP_STEPS, "--state-out", state, "--out", self.out / branch)
        self.record_origin(state, mit_run)

    def record_origin(self, state, mit_run):
        """prepare.py initial saves the five fields only; add the MITgcm step (iteration) and run directory (source)
        of the state, as the background files of the runs held them.  stage-input of the evidence archive's MITgcm
        adjoint (Table 1) reads both."""
        print("+ add iteration and source to", state, flush=True)
        if self.a.dry_run:
            return
        import numpy as np
        with np.load(state) as z:
            arrays = {k: z[k] for k in z.files}
        arrays.update(iteration=SPINUP_STEPS, source=str(mit_run))
        np.savez(state, **arrays)

    def truth(self):
        if self.a.glorys is None:
            raise SystemExit("truth needs --glorys, the GLORYS12V1 file of the spin-up start day")
        self.prepare("convert-glorys", "--input", self.a.glorys.resolve(), "--out", self.out / "glorys-input")
        self.prepare("glorys", "--case", self.out / "adjust.yaml", "--prepared-run", self.out / "adjust-background",
                     "--glorys-dir", self.out / "glorys-input", "--out", self.out / "adjust-truth")
        self.mitgcm("adjust.yaml", "adjust-truth", SPINUP_STEPS)
        self.initial("truth")
        self.mitgcm("t0.yaml", "truth", RUN_STEPS)
        self.prepare("trajectory", "--mit-run", self.out / "truth/mitgcm/run", "--data", self.out / "truth/mitgcm/input/data",
                     "--out", self.out / "trajectory")

    def observations(self):
        self.prepare("observations", "--grid", self.out / "background/_pipeline_meta/model_input/grid/tensors.npz",
                     "--truth", self.out / "trajectory", "--t0", self.t0, "--out", self.out / "obs")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("step", choices=("cases", "background", "truth", "observations", "all"))
    p.add_argument("--tag", required=True, help="window tag of configs/twin/windows.json, e.g. w20220120n0dt600era5ysu5d")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mesh", type=Path, required=True, help="closed mesh of twin_mesh.py close")
    p.add_argument("--era5", type=Path, required=True, help="ERA5_DIR of era5_fetch.py (yearly files)")
    p.add_argument("--glorys", type=Path, help="GLORYS12V1 day file of the spin-up start (truth step)")
    p.add_argument("--configs", type=Path, default=HERE.parent / "configs")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    w = Window(a)
    steps = ("cases", "background", "truth", "observations") if a.step == "all" else (a.step,)
    for s in steps:
        if s != "cases" and not (w.out / "t0.yaml").exists() and "cases" not in steps:
            w.cases()
        getattr(w, s)()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Bind prepared stage-1a/1b inputs to a new run directory for a bench case, without modifying the source run.

    bind.py <prepared run dir> <new run dir> <case yaml>

The prepared run must come from a case with the same grid, sources, pipelines and start date (checked).
The cases name the raw inputs external:KEY; a prepared run may record the same inputs as paths relative
to its working directory, so the comparison maps the three external names to those spellings (RECORDED)
before comparing.  The time steps and output intervals of run_params.yaml are taken from the case.
"""
from pathlib import Path
import shutil
import sys
import yaml

# Spellings recorded by the prepared runs of the article; their GEBCO file is a subset of the GEBCO_2026 Grid.
RECORDED = {"external:hycom_dir": "data/hycom/", "external:era5_dir": "data/era5/",
            "external:gebco_file": "data/gebco_2024_westpac.nc"}


def as_recorded(value):
    if isinstance(value, dict):
        return {k: as_recorded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [as_recorded(v) for v in value]
    return RECORDED.get(value, value) if isinstance(value, str) else value


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    src, dst, cfg_path = map(Path, args)
    cfg = yaml.safe_load(cfg_path.read_text())
    source_cfg = yaml.safe_load((src / "config_snapshot/source_config.yaml").read_text())
    for key in ("grid", "sources", "pipelines"):
        if as_recorded(cfg[key]) != as_recorded(source_cfg[key]):
            raise ValueError(f"prep configuration differs at {key}")
    if cfg["run"]["start_date"] != source_cfg["run"]["start_date"]:
        raise ValueError("prep start date differs")
    meta = dst / "_pipeline_meta"
    meta.mkdir(parents=True, exist_ok=True)
    for name in ("torch_inputs", "preprocessed_cf"):
        (meta / name).symlink_to((src / "_pipeline_meta" / name).resolve())
    model = meta / "model_input"
    model.mkdir()
    for child in (src / "_pipeline_meta/model_input").iterdir():
        if child.name != "run_params.yaml":
            (model / child.name).symlink_to(child.resolve())
    params = yaml.safe_load((src / "_pipeline_meta/model_input/run_params.yaml").read_text())
    for key, source_key in (("fixed_dt", "dt"), ("dt_mom", "dt_mom"),
                            ("dt_tracer", "dt_tracer"), ("dt_freesurf", "dt_freesurf"),
                            ("dt_clock", "dt_clock")):
        params[key] = float(cfg["time"][source_key])
    for key in ("nc_output_interval_hours", "snapshot_interval_hours", "monitor_interval_steps"):
        params[key] = cfg["output"][key]
    (model / "run_params.yaml").write_text(yaml.safe_dump(params, sort_keys=False))
    (dst / "config_snapshot").mkdir()
    shutil.copy2(cfg_path, dst / "config_snapshot/source_config.yaml")
    shutil.copy2(src / "metadata.yaml", dst / "metadata.yaml")
    manifest = yaml.safe_load((src / "manifest.yaml").read_text())
    manifest["run_id"] = dst.name
    manifest["stages"] = {k: v for k, v in manifest["stages"].items()
                          if k in ("stage1a_prepare_common", "stage1b_export_to")}
    (dst / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
    print(f"Reused unchanged stage1a/1b inputs: {src} -> {dst}")
    print(f"Configuration: {cfg_path}; grid={cfg['grid']}; steps overridden to 100 by sweep")


if __name__ == "__main__":
    main()

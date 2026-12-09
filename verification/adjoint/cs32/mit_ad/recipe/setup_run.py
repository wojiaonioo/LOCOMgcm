"""Prepare a self-contained MITgcm cs32 run directory from the input files and the namelist templates."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shutil

import numpy as np


CONTROLS = ("theta", "salt", "uvel", "vvel")
GRID_FILES = tuple(f"grid_cs32.face{i:03d}.bin" for i in range(1, 7))
OCEAN_FILES = (
    "lev_T_cs_15k.bin",
    "lev_S_cs_15k.bin",
    "bathy_Hmin50.bin",
    "trenberth_taux.bin",
    "trenberth_tauy.bin",
)


def _replace_scalar(path: Path, name: str, value: str) -> None:
    text = path.read_text()
    pattern = rf"(?m)^(\s*{re.escape(name)}\s*=\s*)[^,]+(,)"
    updated, count = re.subn(pattern, rf"\g<1>{value}\2", text)
    if count != 1:
        raise ValueError(f"expected one {name} assignment in {path}, found {count}")
    path.write_text(updated)


def _control_meta(tile: int) -> str:
    x_block, y_block = divmod(tile - 1, 2)
    x_lo, x_hi = 32 * x_block + 1, 32 * (x_block + 1)
    y_lo, y_hi = 16 * y_block + 1, 16 * (y_block + 1)
    return (
        " nDims = [   3 ];\n"
        " dimList = [\n"
        f"   192, {x_lo:4d}, {x_hi:4d},\n"
        f"    32, {y_lo:4d}, {y_hi:4d},\n"
        "    15,    1,   15\n"
        " ];\n"
        " dataprec = [ 'float64' ];\n"
        " nrecords = [          1 ];\n"
        " timeStepNumber = [          0 ];\n"
    )


def _link_inputs(out: Path, grid_dir: Path, ocean_dir: Path, mit_ad_root: Path) -> None:
    sources = {}
    for name in GRID_FILES:
        sources[name] = grid_dir / name
    for name in OCEAN_FILES:
        sources[name] = ocean_dir / name
    sources["ones_64b.bin"] = (
        mit_ad_root / "verification/isomip/input_ad/ones_64b.bin"
    )
    for name, source in sources.items():
        out.joinpath(name).symlink_to(source.resolve(strict=True))


def _write_controls(out: Path) -> None:
    zero = np.zeros((15, 16, 32), dtype=">f8")
    for tile in range(1, 13):
        suffix = f"0000000000.{tile:03d}.001"
        meta = _control_meta(tile)
        for control in CONTROLS:
            stem = out / f"xx_{control}.{suffix}"
            Path(str(stem) + ".meta").write_text(meta)
            zero.tofile(Path(str(stem) + ".data"))


def _required(name: str) -> Path | None:
    value = os.environ.get(name)
    return Path(value) if value else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--grid-dir", type=Path, default=_required("LOCOMGCM_CS32_GRID_DIR"),
        help="directory with grid_cs32.face00{1..6}.bin (default: LOCOMGCM_CS32_GRID_DIR)",
    )
    parser.add_argument(
        "--ocean-dir", type=Path, default=_required("LOCOMGCM_CS32_INPUT_DIR"),
        help="directory with the cs32x15 initial state, bathymetry and wind stress (default: LOCOMGCM_CS32_INPUT_DIR)",
    )
    parser.add_argument(
        "--mit-ad-root", type=Path, default=_required("MITGCM_AD_ROOT"),
        help="MITgcm-AD v2 checkout (default: MITGCM_AD_ROOT)",
    )
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--adjoint", action="store_true")
    parser.add_argument(
        "--write-every-step",
        action="store_true",
        help="write every 1200-second state for step-by-step forward comparison",
    )
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.out.exists():
        parser.error("--out must not already exist")
    for name in ("grid_dir", "ocean_dir", "mit_ad_root"):
        if getattr(args, name) is None:
            parser.error(f"--{name.replace('_', '-')} is required")

    here = Path(__file__).resolve().parent
    upstream_input = (
        args.mit_ad_root / "verification/global_ocean.cs32x15/input_ad"
    )
    args.out.mkdir(parents=True)
    for name in ("data", "data.pkg", "data.ctrl", "data.cost", "eedata"):
        shutil.copyfile(here / "templates" / name, args.out / name)
    for name in ("data.autodiff", "data.optim"):
        shutil.copyfile(upstream_input / name, args.out / name)
    _replace_scalar(args.out / "data", "nTimeSteps", str(args.steps))
    if not args.write_every_step:
        _replace_scalar(args.out / "data", "dumpFreq", "0.")

    executable = "mitgcmuv_tap_adj" if args.adjoint else "mitgcmuv"
    args.out.joinpath(executable).symlink_to(
        args.build.joinpath(executable).resolve(strict=True)
    )
    _link_inputs(args.out, args.grid_dir.resolve(), args.ocean_dir.resolve(), args.mit_ad_root.resolve())
    _write_controls(args.out)
    print(f"RUN_READY {args.out}", flush=True)


if __name__ == "__main__":
    main()

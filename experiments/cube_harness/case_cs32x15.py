"""Global_ocean.cs32x15 free-integration fixture.

The geometry comes from the MITgcm tutorial_held_suarez_cs grid files,
not from the generated cubed-sphere mesh. The configuration below uses
linear bottom drag; quadratic and implicit bottom drag remain disabled.
The historical baseline has a 180-day forward comparison against MITgcm.

build(device, dtype) returns the CaseBundle consumed by run_case.
config_identity() returns the explicit configuration values recorded with
the source revision. The current builder uses the active viscosity field
and BottomDrag module; it differs from the historical shadow-cache setup.
"""
from __future__ import annotations

from locomgcm.external_paths import resolve

from dataclasses import dataclass, replace
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]

# 15-layer thicknesses (m).
DELR = [50., 70., 100., 140., 190., 240., 290., 340., 390., 440., 490., 540., 590., 640., 690.]
DTM = 1200.0  # s

# hFac partial-cell knobs.
HFAC_MIN = 0.1
HFAC_MIN_DR = 20.0

# Land fill values for the cold-start IC.
LAND_TEMP = 5.0
LAND_SALT = 35.0

# Stepper construction.
STEPPER_KWARGS = dict(
    ab2_on_tracer_tendency=False,
    # Declare the forcing regime explicitly. True preserves this fixture
    # configuration and matches MIT momForcingOutAB=1.
    mom_forcing_out_ab=True,
    gravity=9.81,
    implicit_surf_press=0.5,
    implicit_div_2d_flow=0.5,
    ab_eps=0.1,
    exact_conserv=True,
    nonlin_free_surf=0,
    select_r_star=0,
    cg_max_iters=200,
    cg_tolerance=1e-13,
    implicit_viscosity=1.0e-3,
    cube_enable_hpg=True,
)

# Physics values recorded with their external configuration names.
CACHE_KNOBS = {
    "_cube_viscAh": 3.0e5,
    "_cube_rho_const": 1035.0,
}
BOTTOM_DRAG_KWARGS = dict(linear=1.0e-3, quadratic=0.0, implicit=False, no_slip_bottom=False)


@dataclass
class CaseBundle:
    grid: object
    state: object
    stepper: object
    wind_tau_u: torch.Tensor
    wind_tau_v: torch.Tensor
    bundle: object
    dt: float
    nz: int
    ny: int
    nx: int
    ctx: object


class _Ctx:
    """Minimal model context the cube step needs.

    ``cube_ctx`` carries the per-rank ``CubeRankContext`` for the
    multi-rank step path.  ``None`` (default) selects the single-rank path.
    """

    def __init__(self, grid: object, cube_ctx=None) -> None:
        self.grid = grid
        self.dynamics_modules = ()
        self.cube_ctx = cube_ctx  # CubeRankContext | None


def build_stepper():
    """Construct a fresh stepper with the baseline's active physics bindings."""
    from locomgcm.dynamics.bottom_drag import BottomDrag
    from locomgcm.steppers.implicit_free_surface import ImplicitFreeSurfaceStepper

    stepper = ImplicitFreeSurfaceStepper(**STEPPER_KWARGS)
    bottom_drag = BottomDrag(
        **BOTTOM_DRAG_KWARGS, vertical_viscosity=stepper.implicit_viscosity,
    )
    object.__setattr__(
        stepper, "cube_static_state",
        replace(
            stepper.cube_static_state,
            visc_ah=CACHE_KNOBS["_cube_viscAh"],
            rho_const=CACHE_KNOBS["_cube_rho_const"],
            bottom_drag=bottom_drag,
        ),
    )
    return stepper


def build(device: torch.device | str = "cpu", dtype: torch.dtype = torch.float64) -> CaseBundle:
    from locomgcm.io.cs32x15_loader import (
        decompose_compact_to_faces,
        load_compact_field,
    )
    from locomgcm.fields import Field, FieldLocation
    from locomgcm.geometry import CubedSphereGrid
    from locomgcm.geometry.vertical_coordinates import ZLevelCoordinate
    from locomgcm.state import PrognosticState
    from locomgcm.steppers.base import TimeStepBundle

    grid_dir = resolve("cs32_grid_dir")
    ocean = resolve("cs32_input_dir")
    bathy = ocean / "bathy_Hmin50.bin"
    device = torch.device(device)
    # Geometry input: float64 regardless of run dtype (from_cs32_grid delegates
    # to from_csN_grid, which refuses a narrowed coordinate).
    vert = ZLevelCoordinate.from_delR(DELR, dtype=torch.float64)
    grid = CubedSphereGrid.from_cs32_grid(
        grid_dir, vert, bathy_path=bathy, dtype=dtype,
        hfac_min=HFAC_MIN, hfac_min_dr=HFAC_MIN_DR,
    )
    nz, ny, nx = grid.nz, grid.ny, grid.nx

    t0 = decompose_compact_to_faces(load_compact_field(ocean / "lev_T_cs_15k.bin", 15)).permute(1, 0, 2, 3).to(dtype)
    s0 = decompose_compact_to_faces(load_compact_field(ocean / "lev_S_cs_15k.bin", 15)).permute(1, 0, 2, 3).to(dtype)
    cm = (grid.masks.hFacC.to(dtype) > 0).to(dtype)
    t0 = torch.where(cm > 0, t0, torch.full_like(t0, LAND_TEMP)) * cm
    s0 = torch.where(cm > 0, s0, torch.full_like(s0, LAND_SALT)) * cm

    def mk(x: torch.Tensor) -> torch.Tensor:
        return x.to(device)

    state = PrognosticState(
        eta=Field("eta", mk(torch.zeros(6, ny, nx, dtype=dtype)), FieldLocation.CENTER, "m"),
        u=Field("u", mk(torch.zeros(6, nz, ny, nx + 1, dtype=dtype)), FieldLocation.U_FACE, "m s-1"),
        v=Field("v", mk(torch.zeros(6, nz, ny + 1, nx, dtype=dtype)), FieldLocation.V_FACE, "m s-1"),
        temp=Field("temp", mk(t0.clone()), FieldLocation.CENTER, "degC"),
        salt=Field("salt", mk(s0.clone()), FieldLocation.CENTER, "psu"),
    )

    stepper = build_stepper()

    tau_u = mk(decompose_compact_to_faces(load_compact_field(ocean / "trenberth_taux.bin", 12))[0].to(dtype))
    tau_v = mk(decompose_compact_to_faces(load_compact_field(ocean / "trenberth_tauy.bin", 12))[0].to(dtype))
    stepper.set_cube_wind_stress(tau_u, tau_v)

    bundle = TimeStepBundle(dt=DTM, dt_mom=DTM, dt_tracer=DTM, dt_freesurf=DTM, dt_clock=DTM)
    return CaseBundle(
        grid=grid, state=state, stepper=stepper,
        wind_tau_u=tau_u, wind_tau_v=tau_v,
        bundle=bundle, dt=DTM, nz=nz, ny=ny, nx=nx, ctx=_Ctx(grid),
    )


def config_identity() -> dict:
    """Raw configuration values, JSON-serializable."""
    return {
        "case": "global_ocean.cs32x15",
        "grid_dir": str(resolve("cs32_grid_dir")),
        "bathy": str(resolve("cs32_input_dir") / "bathy_Hmin50.bin"),
        "delR": list(DELR),
        "dt": DTM,
        "hfac_min": HFAC_MIN,
        "hfac_min_dr": HFAC_MIN_DR,
        "land_temp": LAND_TEMP,
        "land_salt": LAND_SALT,
        "stepper": dict(STEPPER_KWARGS),
        "bottom_drag": dict(BOTTOM_DRAG_KWARGS),
        "cache_knobs": {k: CACHE_KNOBS[k] for k in sorted(CACHE_KNOBS)},
    }

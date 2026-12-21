# LOCOMgcm

LOCOMgcm is a **differentiable ocean general circulation model** developed by
the Laboratory of Ocean Circulation Observing and Modeling (LOCOM). It
implements MITgcm's ocean discretizations in PyTorch for regional and global
grids on CPUs and NVIDIA GPUs. You can differentiate a forecast with respect
to its initial state, surface forcing, or the weights of a neural network
that runs at every time step.

[Quick start](#quick-start) | [v0.1.1 changes](docs/USAGE.md#changes-in-v011) | [Paper and code](#reproduce-the-paper) | [Guide](docs/USAGE.md) | [Cite](CITATION.md)

## One gradient evaluation for a 39% reduction in forecast error

A neural network trained through LOCOMgcm used **one gradient evaluation**
to update the initial ocean state from three days of simulated observations.
Across 13 South China Sea test windows, mean forecast error three days after
each window was **39% lower** than without assimilation. Four-dimensional
variational assimilation (4D-Var) needed **about 11 gradient evaluations**
to reach the same mean error.

<picture>
  <source media="(max-width: 620px)" srcset="docs/assets/fig-assimilation-mobile-en.svg">
  <img src="docs/assets/fig-assimilation-en.svg" width="100%" alt="At day three after the observation window, the network reduced forecast error by 39% with one gradient evaluation. 4D-Var matched it at about 11 evaluations and reached 49% at its final estimate.">
</picture>

<details>
<summary>How we measured forecast error and counted gradient evaluations</summary>

In these twin experiments, MITgcm supplied the simulated observations and
the reference ocean state.
LOCOMgcm produced all three forecasts, starting from the uncorrected state,
the network estimate, or the 4D-Var estimate. The network used the initial
state, the observation residuals, the gradient of the 4D-Var cost function,
and the grid geometry. We trained it by integrating LOCOMgcm from the
predicted state and differentiating the fit to the observations.

The error score averages the normalized mean-square errors of temperature,
salinity, horizontal velocity and sea surface height in the domain interior.
We include the upper 1,000 m and divide each variable's mean-square error
by its initial background mean-square error over the 2019 training windows.

| Starting state | Mean error on day 3 | Reduction |
|---|---:|---:|
| Uncorrected background | 1.019 | — |
| Analysis network | 0.618 | 39% |
| Final 4D-Var analysis | 0.525 | 49% |

We counted gradient evaluations during assimilation with the trained network
and during 4D-Var minimization. We interpolated between the ninth and tenth
accepted 4D-Var iterations to find the number of gradient evaluations at the
network's mean error. The squares mark the background, selected iterations
and the final analysis.

[Run the twin experiments](experiments/da_twin/README.md)

</details>

## Comparison with MITgcm

<img src="docs/assets/flow.webp" width="100%" alt="Simulated surface currents over 29 days, with MITgcm on the left and LOCOMgcm on the right">

*Surface currents in the South China Sea and western Pacific over 29 days at
1/32° resolution. MITgcm is on the left and LOCOMgcm on the right.*

**Forward integration.** On the 960 × 912 × 90 grid, the root-mean-square
temperature difference between LOCOMgcm and MITgcm was **3.6 × 10⁻⁵ K**.
Two MITgcm runs with different process layouts differed by **4.0 × 10⁻⁵ K**.
Changing the layout changes the order of the global sums.

<details>
<summary>Temperature, salinity, velocity and sea surface height on both grids</summary>

![Temperature differences over 29 days on the fine and coarse grids](docs/assets/fig-agree-en.svg)

Blue compares LOCOMgcm with MITgcm. Orange compares the two MITgcm runs.
The reference pair uses 5 × 8 and 10 × 8 process tiles on the fine grid,
and 5 × 8 and 4 × 4 on the coarse grid.

The table pools all ocean points and six-hourly samples. Both models ran
in double precision. The fine-grid differences use single-precision copies
of the output. The plot omits times before day 1 on that grid because the
copies cannot resolve the differences. The coarse-grid comparison uses
double-precision output.

| Field | 960 × 912 × 90: LOCOMgcm − MITgcm | 960 × 912 × 90: reference pair | 160 × 152 × 90: LOCOMgcm − MITgcm | 160 × 152 × 90: reference pair |
|---|---|---|---|---|
| Temperature (K) | 3.6 × 10⁻⁵ | 4.0 × 10⁻⁵ | 7.9 × 10⁻⁶ | 1.4 × 10⁻⁶ |
| Salinity | 9.8 × 10⁻⁶ | 1.0 × 10⁻⁵ | 7.5 × 10⁻⁶ | 3.4 × 10⁻⁶ |
| Zonal velocity (m s⁻¹) | 1.2 × 10⁻⁵ | 1.2 × 10⁻⁵ | 2.3 × 10⁻⁶ | 4.2 × 10⁻⁷ |
| Meridional velocity (m s⁻¹) | 1.1 × 10⁻⁵ | 1.0 × 10⁻⁵ | 1.1 × 10⁻⁶ | 1.7 × 10⁻⁷ |
| Sea surface height (m) | 9.3 × 10⁻⁷ | 9.5 × 10⁻⁷ | 2.4 × 10⁻⁷ | 8.1 × 10⁻⁸ |

</details>

**Gradients.** We compared PyTorch gradients with those from MITgcm's
Tapenade-generated adjoint. In a three-day South China Sea experiment, the
two models' gradients with respect to initial temperature and salinity
differed less than the gradients from two runs of the MITgcm adjoint.

<details>
<summary>Three-day gradient comparison with open boundaries and KPP vertical mixing</summary>

The quantity differentiated is the final volume-mean temperature in a box.
The grid has 160 × 152 × 41 cells, with 372,522 ocean points per control.
Both models use the K-profile parameterization (KPP) for vertical mixing
and explicit vertical advection of momentum in this comparison.

| Control | LOCOMgcm − MITgcm adjoint: largest | LOCOMgcm − MITgcm adjoint: RMS | Reference pair: largest | Reference pair: RMS |
|---|---|---|---|---|
| Temperature | 4.3 × 10⁻⁹ | 9.5 × 10⁻¹⁰ | 1.1 × 10⁻⁸ | 1.2 × 10⁻⁹ |
| Salinity | 8.8 × 10⁻⁴ | 6.6 × 10⁻⁵ | 1.2 × 10⁻³ | 7.9 × 10⁻⁵ |

For each control, the two measures divide the largest absolute difference
and the root-mean-square (RMS) difference by the corresponding magnitude
of the MITgcm adjoint gradient on 5 × 8 tiles. The reference pair uses
4 × 4 and 5 × 8 tiles.

[Configuration](experiments/configs/cases/da_twin/scs_twin_explicit_mom.yaml) | [Gradient driver](experiments/da_twin/box_gradient.py)

</details>

<details>
<summary>Sensitivity maps and gradient checks on regional and global grids</summary>

![Sensitivities from MITgcm's Tapenade adjoint (left) and LOCOMgcm (right) for three configurations](docs/assets/fig-sensitivity-en.png)

- **South China Sea.** Sensitivity of the 12-hour mean section transport
  to initial temperature at 155 m, where the sensitivity is largest.
  The color scale is logarithmic in magnitude above 10⁻⁶ of the maximum.
- **Global latitude–longitude grid.** Sensitivity of the heat content of
  the marked box after 50 days to initial surface temperature.
- **Cubed sphere.** Sensitivity of the 50-day mean section transport to
  initial surface zonal velocity on the face containing the section.

| Configuration | Window | Controls | Cost functions | Gradients |
|---|---|---|---|---|
| South China Sea, 160 × 152 × 90 | 12 hours, 360 steps | Initial temperature and salinity, 731,898 ocean points each | 2.9 × 10⁻¹⁴ | 7.1 × 10⁻¹¹ |
| Global latitude-longitude, 90 × 40 × 15 | 50 days, 3600 steps | Initial temperature and salinity, wind stress and heat flux, 237,600 values | 1.9 × 10⁻¹³ | 5.5 × 10⁻¹¹ |
| Cubed sphere, 32 × 32 columns per face, 15 levels | 50 days, 3600 steps | Initial temperature, salinity and horizontal velocity, 215,520 values | 4.3 × 10⁻¹¹ | 3.4 × 10⁻⁹ |

The cost-function column reports relative differences. For each control,
we divide the largest absolute gradient difference by the largest absolute
adjoint gradient. The last column reports the largest of these ratios.

[12-hour regional configuration](experiments/configs/cases/scs_paper_h160_expl12h.yaml) | [Cubed-sphere comparison](experiments/cube_harness/README.md)

</details>

## GPU performance

On a **960 × 960 × 90** grid, we compared four NVIDIA A800 GPUs with the
fastest tested Intel Xeon Gold 6132 configuration for each calculation.
Both models used double precision.

| Step | LOCOMgcm on 4 GPUs | MITgcm on CPUs | Speedup |
|---|---:|---:|---:|
| Hydrostatic | 77.3 ms | 125.8 ms on 768 cores | **1.6×** |
| Nonhydrostatic | 231.6 ms | 821.8 ms on 640 cores | **3.5×** |

<details>
<summary>Scaling from one to four GPUs, timing protocol and gradient cost</summary>

![Double-precision step times versus grid size and steps per second versus CPU core count](docs/assets/fig-perf-en.svg)

Left, step time on N × N × 90 grids. Gray marks the fastest MITgcm run for
each grid. Right, hydrostatic steps per second at N = 960 across the tested
CPU core counts. Horizontal lines show the GPU results.

Hydrostatic step times in milliseconds follow. The CPU column gives the
fastest tested run and its core count. Empty cells indicate configurations
that were not run or exceeded GPU memory.

| N | 1 GPU | 2 GPUs | 4 GPUs | MITgcm (cores) | MITgcm / 4 GPUs |
|---|---|---|---|---|---|
| 160 | 16.0 | 30.2 | 31.3 | 10.9 (640) | 0.35 |
| 480 | 65.8 | 43.5 | 35.0 | 43.3 (768) | 1.24 |
| 640 | 112.8 | 64.7 | 42.3 | 66.5 (640) | 1.57 |
| 800 | 174.8 | 98.9 | 56.9 | 94.2 (640) | 1.66 |
| 960 | 251.1 | 138.1 | 77.3 | 125.8 (768) | 1.63 |
| 1120 | | 186.9 | 102.7 | 206.6 (896) | 2.01 |
| 1280 | | 242.9 | 129.8 | 213.7 (640) | 1.65 |
| 1320 | | 259.9 | 140.9 | 217.7 (792) | 1.54 |
| 1920 | | | 286.8 | | |
| 2400 | | | 451.7 | | |

The four A800 GPUs had 80 GiB each and were connected by NVLink. LOCOMgcm
times are medians over 80 steps after 20 warm-up steps. MITgcm ran one
process per core on nodes with two 14-core Xeon Gold 6132 processors.
CPU times are means over 100 steps. Both measurements exclude input and
output.

From N = 480 to 1320, four GPUs ran hydrostatic steps 1.2 to 2.0 times as
fast as the fastest CPU run for each grid. From N = 960 onward, doubling
the GPU count reduced step time by a factor of 1.8 to 1.9.

One gradient evaluation cost 2.9 to 5.3 times a forward integration over the
same window for N = 160 to 1320 on one, two and four GPUs. The exception was
N = 800 on one GPU, where the intermediate values of a single step nearly
filled GPU memory and the ratio reached 14.0. We stored one state per step
over 100 steps, or 50 steps on four GPUs from N = 1120 onward.

[Benchmark scripts](experiments/perf/README.md) | [Grid configurations](experiments/configs/cases/bench/)

</details>

## Quick start

Use Python 3.11 or later. The two CPU examples generate their own inputs.
The first runs a 36 × 36 × 10 ocean grid. The second differentiates the
mean surface temperature in an 8 × 8 box with respect to the initial
temperature field and checks the derivative against a central difference.

```sh
git clone https://github.com/wojiaonioo/LOCOMgcm.git
cd LOCOMgcm
python -m pip install -r requirements-runtime.txt
python -m pip install --no-deps -e .
export LOCOMGCM_ACCEL_REPORT=0
python examples/minimal_run.py
python examples/gradient_example.py
```

The gradient example prints the two directional derivatives and their relative
difference. Add `--save outputs/gradient` to save the gradient and metrics.
The environment variable above silences the accelerator report on exit.

For a GPU run, first install a CUDA-compatible build of PyTorch 2.9.0.
The optional CUDA kernels compile on first use and require a compatible
CUDA toolkit and C++ compiler.

<details>
<summary>Run the full 60-step CPU pipeline and write the output to Zarr</summary>

```sh
export LOCOMGCM_SYNTHETIC_PUREOCEAN_DIR="$PWD/data/synthetic_pureocean"
python examples/make_synthetic_inputs.py --out "$LOCOMGCM_SYNTHETIC_PUREOCEAN_DIR"
python -m experiments.pipeline_v2.run_pipeline \
  --config experiments/configs/cases/pureocean.yaml \
  --overlay examples/pureocean_cpu.yaml \
  --run-id pureocean_cpu
```

This prepares the inputs, runs LOCOMgcm and writes
`outputs/data/pureocean_cpu/preprocessed.zarr`. The example uses
`mit_comparison.enabled: false` and runs without a MITgcm installation.

[Output layout](docs/USAGE.md#where-the-output-is) | [Write a case file](docs/USAGE.md#running-your-own-case) | [GPU options](docs/USAGE.md#gpu-and-native-kernels)

</details>

## Reproduce the paper

**LOCOMgcm v0.1.0: a differentiable, GPU-accelerated ocean general circulation model coupled with neural networks for ocean prediction**

Haoyang Tang<sup>1,2</sup>, Hongzhou Xu<sup>1,\*</sup>, Bo Hong<sup>3</sup>, Wei Zhou<sup>4,5</sup>, and Pengfei Lin<sup>6,7</sup>

<details>
<summary>Affiliations</summary>

<sup>1</sup> Institute of Deep-sea Science and Engineering, Chinese Academy of Sciences, Sanya, China<br>
<sup>2</sup> University of Chinese Academy of Sciences, Beijing, China<br>
<sup>3</sup> School of Civil and Transportation Engineering, South China University of Technology, Guangzhou, China<br>
<sup>4</sup> China-Sri Lanka Belt and Road Joint Laboratory on Tropical Oceanography, Guangzhou, China<br>
<sup>5</sup> Public Instrument and Equipment Service Center, South China Sea Institute of Oceanology, Chinese Academy of Sciences, Guangzhou, China<br>
<sup>6</sup> Institute of Atmospheric Physics, Chinese Academy of Sciences, Beijing, 100029, China<br>
<sup>7</sup> College of Earth and Planetary Sciences, University of Chinese Academy of Sciences, Beijing, 100049, China<br>
<sup>\*</sup> Hongzhou Xu is the corresponding author (hzxu@idsse.ac.cn).

</details>

The results above are from the **v0.1.0** experiments. Use
[commit `15322b9`](https://github.com/wojiaonioo/LOCOMgcm/tree/15322b9)
or the [Zenodo v1.3 archive](https://doi.org/10.5281/zenodo.25336180)
for the paper. The archive includes the source code, experiment
configurations, numerical results and plotting inputs.

```sh
git clone https://github.com/wojiaonioo/LOCOMgcm.git LOCOMgcm-paper
cd LOCOMgcm-paper
git switch --detach 15322b9
```

| Experiment | Where to start |
|---|---|
| Regional and global input data | [Data sources](docs/INPUTS.md) and [preparation scripts](scripts/prepare_inputs/README.md) |
| South China Sea forward integrations | [160 × 152](experiments/configs/cases/scs_paper_h160.yaml) and [960 × 912](experiments/configs/cases/scs_paper_h960.yaml) grids |
| South China Sea twin experiments | [4D-Var, network training and evaluation](experiments/da_twin/README.md) |
| Cubed-sphere transport gradients | [Forward and gradient drivers](experiments/cube_harness/README.md) |
| MITgcm adjoint comparisons | [Tapenade builds and namelists](verification/adjoint/) |
| GPU and CPU benchmarks | [Timing scripts](experiments/perf/README.md) |

<details>
<summary>Run a regional case with MITgcm or submit stages to SLURM</summary>

From the repository root, inspect the Python driver options:

```sh
python -m experiments.pipeline_v2.run_pipeline --help
```

The published regional cases need the real inputs described in
`docs/INPUTS.md`. For example, within a suitable compute allocation:

```sh
python -m experiments.pipeline_v2.run_pipeline \
  --config experiments/configs/cases/scs_paper_h160.yaml \
  --run-id regional_h160
```

With `mit_comparison.enabled: true`, this command prepares the inputs,
runs both models, postprocesses the output and compares the results.
Use `--stages` to select individual stages. The option `--stages all`
requires MITgcm comparison to be enabled.

On SLURM clusters, `experiments/pipeline_v2/run_case.sh` submits the stages.
Set `LOCOMGCM_PYTHON`, `LOCOMGCM_ENV_SETUP`, `CPU_PARTITION`, `CPU_NODELIST`,
`LOCOMGCM_PARTITION` and `LOCOMGCM_NODELIST` for the destination cluster. Empty
placement settings use the SLURM defaults. `STAGES`,
`STEPS`, `LOCOMGCM_NPROC`, `MITGCM_ROOT`, `MITGCM_OPTFILE` and
`MITGCM_MPI_LAUNCHER` select stages, run length, device count and native build
settings. The shell driver's header documents these options.

</details>

## Documentation and citation

- [User guide](docs/USAGE.md) and [input data](docs/INPUTS.md)
- [Supported MITgcm options](docs/SUPPORT.md) and [numerical conventions](docs/NUMERICS.md)
- [Validation](docs/VALIDATION.md) and [PyTorch compilation](docs/COMPILE_COMPAT.md)
- [Citing LOCOMgcm](CITATION.md) and [software metadata](CITATION.cff)

Copyright (C) 2026 Laboratory of Ocean Circulation Observing and Modeling
(LOCOM). LOCOMgcm is free software distributed
under the [GNU General Public License, version 3](LICENSE) (GPL-3.0-only).
MITgcm-derived files retain the notices in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

# stag4dns

*Staggered-grid, 4th-order DNS.*

Direct numerical simulation of incompressible wall-bounded turbulence (plane channel and Couette flow), optionally with a passive scalar, in a rectangular box on a Cartesian grid. It uses a **4th-order, kinetic-energy-preserving staggered finite-difference** method with an exact FFT-based projection. It is written in Fortran 2008 + MPI, and offloads to GPUs through OpenACC and cuFFT, targeting the NVIDIA GH200 nodes of Arrhenius.

## Numerical method

| Component | Choice |
|---|---|
| Grid | Staggered (MAC). x, z uniform and periodic; y stretched (tanh), no-slip walls (moving walls allowed) |
| Convection | Morinishi et al. (JCP 1998) 4th-order divergence form (9/8 δ₁ − 1/8 δ₃ split, 4th-order fluxing velocities) |
| Stretched y | Mapped (Jacobian) form in uniform index space: x/z fluxes of the v-equation carry *h u*, *h w*, and each equation is divided by its local metric *h*. Conservation properties are retained. |
| Viscous terms | 4th-order D₄G₄ Laplacian: 7-point in x and z; banded tables in y with one-sided (Fornberg) wall closures |
| Wall closures | 4-point one-sided stencils, with wall Dirichlet data where known. Composite y-operators are formed by exact multiplication of the elementary tables. |
| Pressure | Fractional-step projection. Poisson operator = Div·Grad exactly: half-complex FFTs in x and z (modified wavenumbers), then for every (k_x, k_z) a real banded system in y (half-bandwidth ≤ 4) solved directly |
| Time | Low-storage 3-stage RK3 (Wray), adaptive Δt. Convection and x/z diffusion explicit. Wall-normal diffusion implicit (Crank–Nicolson per substage, `implicit_y = .true.`, default) or explicit (`.false.`). |
| Implicit y-diffusion | (I − α_kΔtν/2 L_y) u* = RHS per substage: one banded solve per (x,z) column (half-bandwidth ≤ 4, same 4th-order L_y as the explicit operator). Combined with an incremental pressure-correction projection (old ∇p in the predictor, p ← p + φ), which keeps the splitting error 2nd order in time. With a non-incremental projection it is 1st order, which visibly corrupts the TS-wave growth rate. |
| Forcing | Constant flow rate (`cfr`), constant pressure gradient (`cpg`) or none |
| Passive scalar | θ at cell centres: ∂θ/∂t + ∇·(uθ) = κ∇²θ + Q. Same 4th-order divergence form (the staggered face velocities are the fluxing velocities at ±½, ±3/2), which conserves the scalar variance discretely in the interior. Same 4th-order diffusion operators, Dirichlet wall values, optional uniform source Q. Wall-normal diffusion implicit or explicit (as for the velocity). |
| Parallelism | 2D pencil decomposition. Physical space in y-pencils, so wall closures and the y-solve are local. GPU-aware MPI on device buffers. With `p1 = 1` the x-transposes are local copies. |
| Precision | real64 throughout |

Stability comes from discrete kinetic-energy conservation. In the interior (periodic directions and stretched y) the convective operator does no work to round-off, so no upwinding, filtering or artificial dissipation is needed. A small residual remains from the near-wall ghost closures: it is about 1e-7 relative for smooth fields and falls at 2nd order with resolution.

## Files

```
src/mod_types.f90    kinds, stencil coefficients
src/mod_timer.f90    named wall-clock timers (tic/toc, report)
src/mod_param.f90    namelist &dns (input.nml)
src/mod_decomp.F90   pencil decomposition, halo exchange, transposes, GPU selection
src/mod_grid.f90     stretching, metrics, Fornberg weights, y-operator tables
src/mod_fft.F90      half-complex FFTs: FFTW (CPU) / cuFFT (-D_GPU)
src/mod_poisson.f90  direct Poisson solver
src/mod_rhs.f90      convection, diffusion, divergence, projection kernels
src/mod_implicit.f90 Crank-Nicolson wall-normal diffusion (banded column solves)
src/mod_scalar.f90   passive scalar: convection-diffusion, boundary conditions, statistics
src/mod_diag.f90     time step, bulk velocity, energies, plane statistics
src/mod_io.f90       MPI-IO restart files
src/stag4dns.f90     main program (RK3 loop, forcing, output)
tests/               verification programs + run_tests.sh
tools/os_tswave.py   Orr-Sommerfeld solver -> TS-wave initial condition
tools/check_tswave.py growth rate / phase speed of a TS run
tools/os_scalar.py   least-damped scalar eigenmode in Poiseuille flow -> scmode.dat
tools/check_scmode.py decay rate / phase speed of a scalar-mode run
configs/             arrhenius.mk, generic_gpu.mk (make CONFIG=...)
examples/            channel180, channel180_scalar, tswave, scalar_mode, startup, laminar; arrhenius_job.sh
```

## Build

```bash
make                         # GNU + MPI + FFTW, CPU
```
```bash
make ACC=1                   # GNU with OpenACC directives (host fallback; checks directives)
```
```bash
make GPU=1                   # NVIDIA HPC SDK: OpenACC on the GPU + cuFFT (GPU_CC=cc90 default)
```
```bash
make tests                   # verification programs; bash tests/run_tests.sh runs them all
```

Requirements: MPI with Fortran `use mpi`. On CPU: FFTW3 (`fftw3.f03`). On GPU: NVIDIA HPC SDK and CUDA-aware MPI. Machine settings go in a file passed with `make CONFIG=...` (`configs/`).

### NSC Arrhenius (GH200)

The build environment is the one used for HiCHAN (github.com/GeertBrethouwer/hichan, `configs/arrhenius.mk`): the NVIDIA HPC SDK module and its `mpifort` (Open MPI/HPC-X around nvfortran). That is not the Cray `ftn` wrapper.

```bash
module load GPU/buildenv-nvhpc/25.9-cu13.0
```
```bash
make CONFIG=configs/arrhenius.mk
```

This compiles with `mpifort -O3 -fast -tp=neoverse-v2 -cpp -acc -cuda -gpu=cc90 -D_GPU -module build` and links `-cudalib=cufft`. `-tp=neoverse-v2` targets the Grace CPU for host code. Check the module name with `module avail buildenv`. Unlike HiCHAN no cuDecomp is needed: stag4dns does its own transposes with CUDA-aware MPI on device buffers.

Run with `examples/arrhenius_job.sh`: one rank per GPU, `srun --mpi=pmix`, `UCX_MEMTYPE_CACHE=n`, and Open MPI's OFI components disabled for single-node jobs, following HiCHAN's Arrhenius experience. At start-up stag4dns prints the GPU of every rank and warns if two ranks share one. Without `--mpi=pmix` the ranks start as singletons that all use GPU 0.

## Run

Put `input.nml` in the run directory, then:

```bash
mpirun -np 4 ./stag4dns
```

Main parameters (`&dns`):

- grid: `nx, ny, nz`; box: `lx, ly, lz`, where `ly` is the wall-to-wall distance; `gamma_y` (tanh clustering)
- `visc`; `forcing` = `'cfr'|'cpg'|'none'`; `ubulk`; `bforce` (= −dP/dx); `uwall_bot`, `uwall_top`
- `cfl` (based on Σ|u_i|/Δ_i; RK3 + 4th-order limit ≈ 1.48); `dt_fixed`; `nsteps`; `tend`
- `implicit_y` (default `.true.`). It removes the wall-normal viscous limit Δt ∝ Δy_min²/ν, which dominates for fine near-wall grids (Δy⁺_min ≲ 1) at high Re. It costs one banded solve per velocity component and substage (about 30 % of a step on CPU). When Δt is anyway limited by the convective CFL, `.false.` is cheaper.
- `init_type` = `'poiseuille'|'couette'|'zero'|'tswave'`; `noise`; `ts_amp` (`'tswave'` with `ts_amp = 0`: laminar Poiseuille base flow, no file needed); `restart`
- scalar: `scalar` (default `.false.`), `kappa` (= ν/Pr), `sc_bot`, `sc_top` (Dirichlet wall values), `sc_source` (uniform source Q), `sc_init` = `'linear'|'zero'|'mode'`, `sc_noise`, `sc_amp`. A restart without `restart_s.bin` starts the scalar from `sc_init` on the existing velocity field.
- `nlog`, `nstat`, `tstat_start`, `nrestart`; `timers`; `p1`, `p2` (process grid; 0 = automatic)

Constraints: `nx` and `nz` even; `nx % p1 = ny % p1 = 0`; `nz % p2 = ny % p2 = 0`; `nx/p1 ≥ 3` and `nz/p2 ≥ 3`.

Outputs:

- `log.out`: step, t, Δt, U_b, −dP/dx, Re_τ, max|div|, E, E′ (E′ = perturbation energy relative to the plane average)
- `stats.out`: time- and plane-averaged profiles
- scalar: `log_scalar.out` (step, t, volume-averaged θ, dθ/dy at both walls, ½⟨θ′²⟩) and `stats_scalar.out` (⟨θ⟩, θ_rms, ⟨v′θ′⟩, ⟨u′θ′⟩, ⟨w′θ′⟩, wall gradients)
- `restart_{u,v,w,p}.bin` (+ `restart_s.bin`) + `restart.hdr`: global real64 arrays (nx, ny, nz) in Fortran order
- `timers.out`

## Timers

Each section is timed with `MPI_Wtime`, preceded by `!$acc wait` so GPU timings are valid. At the end the program prints the min/avg/max over ranks, the time per step, and the percentage of the full time step. Sections:

- `step`, `dt`, `rhs`, `scalar`, `rk_update`, `implicit_y`, `projection`
- inside projection: `proj:divergence`, `poisson:transpose`, `poisson:fft`, `poisson:band_solve`, `proj:correct`
- boundary conditions: `bc:halo_xz`, `bc:ghost_y`
- `cfr_forcing`, `diagnostics`, `statistics`, `io`

Disable with `timers=.false.`.

## Verification (CPU build, `bash tests/run_tests.sh`)

| Test | Result |
|---|---|
| y-operators, 1D BVP solution (u-viscous, Dirichlet) | 4th-order convergence (4.00–4.01) |
| y-operators, pressure BVP (Neumann) | 4th-order convergence (3.96–4.00) |
| Viscous y-operators, spectrum | Real, negative eigenvalues (smallest = −(π/L_y)², correct) |
| Poisson operator, spectrum | Single null mode (the constant) |
| Convective + viscous terms vs analytic 3D fields (incl. wall rows) | 4th order (3.88–3.98) |
| Poisson solver vs D·G for random p, 7 decompositions (1×1 … 2×4) | error 1e-14, PASS |
| Energy conservation, solenoidal field away from walls | relative 1e-18 (round-off) |
| Energy conservation, random / smooth fields with walls | 1.5e-6 / 1e-7 (near-wall closure, 2nd-order decay) |
| Scalar convection / diffusion vs analytic 3D fields | 4th order (3.83 / 3.98 interior) |
| Scalar-variance conservation, solenoidal field away from walls / random field with walls | 1.9e-18 (round-off) / 8.6e-7 |
| Laminar Poiseuille from rest, ny = 16/32/64 | max error 1.9e-4 / 1.1e-5 / 6.4e-7 (4th order) |
| *Explicit:* TS wave Re = 7500, α = 1, energy growth rate (Orszag: 2αc_i = 0.00446994) | 32×48: +0.33 %, 48×64: −0.09 %, 64×96: −0.03 % |
| *Explicit:* TS wave phase speed (Orszag: c_r = 0.24989154) | 32×48: +0.012 %, 48×64: +0.006 %, 64×96: +0.001 % |
| TS wave with the OpenACC build, 2×2 ranks | identical to the serial run |
| *Implicit y-diffusion (default):* start-up channel flow, t = 1, Δt = 0.1 … 0.006 (explicit limit ≈ 2e-4, explicit runs diverge) | stable; temporal error 2nd order (2.00–2.08); error vs exact series 9e-6 at Δt = 0.1 |
| *Implicit:* TS wave growth rate, 32×48 / 48×64 / 64×96 | +0.38 % / −0.07 % / −0.02 %; independent of Δt (CFL 0.2–0.8) |
| *Implicit:* TS wave phase speed | +0.013 % / +0.006 % / +0.001 % |
| *Implicit:* turbulent channel restart, t = 200–215 | stable, Re_τ ≈ 197–199, max|div| ~ 4e-15 |
| *Scalar:* least-damped eigenmode in Poiseuille flow, Pe = 500, α = 1 (c = 0.96837728 − 0.03362275 i), implicit, 32×48 / 48×64 / 64×96 | decay rate +0.49 % / +0.15 % / +0.06 %; phase speed −0.011 % / −0.002 % / −0.0007 % |
| *Scalar:* same, 48×64, Δt halved three times (CFL 0.8 → 0.1) | decay-rate error +0.149 → +0.023 → +0.006 → +0.004 % (temporal error ≥ 2nd order; explicit run: +0.004 %) |
| *Scalar:* OpenACC build, 2×2 ranks | identical to the serial run |
| *Scalar:* turbulent channel, Pr = 0.71, θ = 0/1 at the walls, started at t = 215 on the turbulent field | stable; wall gradient grows from 0.5 (conduction) to ≈ 2.1–2.6; scalar costs ≈ 17 % of a step |
| Turbulent channel Re_b = 5600, 64³ (deliberately coarse, Δx⁺ ≈ 39), 4 ranks, t = 0–200 | transition from noise at t ≈ 50, then sustained turbulence. Re_τ = 197 ± 3 (reference 180; too high because the grid is under-resolved), u_rms⁺ peak 2.5 at y⁺ ≈ 11, max|div| ≤ 1.3e-14, no instability |

The Orr–Sommerfeld solver reproduces Orszag (1971) to 8 digits: Re = 7500 gives 0.24989154 + 0.00223498 i; Re = 10000 gives 0.23752649 + 0.00373967 i.

**Not yet tested:** the GPU build itself. The NVIDIA compiler and a GPU were not available during development. The OpenACC directives compile and run correctly with `gfortran -fopenacc` (host fallback), but the cuFFT path (`-D_GPU`) has not been compiled. The Arrhenius build commands were checked only with a dry run (`make -n`). Do the first GPU runs with the checks of `tests/run_tests.sh` before production: `test_poisson`, the TS wave (`examples/tswave`) and the scalar mode (`examples/scalar_mode`). They take seconds to minutes.

## Performance notes for Arrhenius (GH200)

- One MPI rank per GPU. Ranks pick their GPU round-robin by node-local rank.
- Prefer `p1 = 1` or small `p1`. With `p1 = 1` the x↔y transposes are local copies, and only the z-direction needs all-to-alls. Keep `p1` within a node (4 GPUs, NVLink) if needed.
- Memory: about 20 full 3D real64 arrays. That is 10 velocity/pressure/RHS fields with halos, plus Poisson and transpose buffers, the band-solve workspace and the cuFFT complex buffers. This is roughly 160 bytes per grid point, or about 5e8 points per 96 GB GPU (about 2e9 per node).
- Expected cost split (from the CPU timers): the RHS kernel is about 35 % of a step, the projection about 50 %. On GPU, the band solve (one thread per (k_x, k_z), sequential in y) and the transposes will dominate at scale. Measure with `timers.out`.
- Possible optimisations:
  - asynchronous halo exchange overlapped with interior RHS work
  - cuDecomp/NCCL transposes

## Limitations and possible extensions

- x and z periodic. Inflow/outflow boundaries would need cosine transforms or a fringe region.
- Walls only at y = 0 and y = L_y, with an analytic tanh grid.
- x/z diffusion stays explicit; its limit ∝ Δx²/ν is rarely active in DNS. The implicit y-diffusion is 2nd order in time; convection is 3rd order.
- Kinetic energy is conserved exactly in the interior; the near-wall closure gives a small, convergent residual.

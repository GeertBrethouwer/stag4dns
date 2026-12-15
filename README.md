# stag4dns

*Staggered-grid, 4th-order DNS.*

Direct numerical simulation of incompressible wall-bounded turbulence (plane channel and Couette flow) with scalars (passive, or active through Boussinesq buoyancy) in a rectangular box on a Cartesian grid. It uses a **4th-order, kinetic-energy-preserving staggered finite-difference** method with an exact FFT-based projection. It is written in Fortran 2008 + MPI, and offloads to GPUs through OpenACC and cuFFT, targeting the NVIDIA GH200 nodes of Arrhenius.

The input file (`input.nml`) and the main output (`data/log.dat`, `data/stats.dat`) have the format of [HiCHAN](https://github.com/GeertBrethouwer/hichan), with the same parameters (Re, Pr per scalar, …), units and defaults, so the same input runs with both codes. Restart files of HiCHAN can be converted to stag4dns with `rsconv h2s` of [converter_and_spectra](https://github.com/GeertBrethouwer/converter_and_spectra), and its `rsspec` computes spectra from stag4dns restart files.

## Numerical method

| Component | Choice |
|---|---|
| Grid | Staggered (MAC). x, z uniform and periodic; y from −1 to 1 stretched (HiCHAN's `tanh` grid, `uniform`, or from a file), no-slip walls (moving walls allowed). The `ny` grid points of HiCHAN are the cell faces (`ny − 1` cells). |
| Convection | Morinishi et al. (JCP 1998) 4th-order divergence form (9/8 δ₁ − 1/8 δ₃ split, 4th-order fluxing velocities) |
| Stretched y | Mapped (Jacobian) form in uniform index space: x/z fluxes of the v-equation carry *h u*, *h w*, and each equation is divided by its local metric *h*. Conservation properties are retained. |
| Viscous terms | 4th-order D₄G₄ Laplacian: 7-point in x and z; banded tables in y with one-sided (Fornberg) wall closures |
| Wall closures | 4-point one-sided stencils, with wall Dirichlet data where known. Composite y-operators are formed by exact multiplication of the elementary tables. |
| Pressure | Fractional-step projection. Poisson operator = Div·Grad exactly: FFTs in x and z (modified wavenumbers), then for every (k_x, k_z) a real banded system in y (half-bandwidth ≤ 4) solved directly |
| Time | Low-storage RK3 with 3 (Wray) or 4 stages (`rk_stages`), adaptive Δt. Convection and x/z diffusion explicit. Wall-normal diffusion explicit (`visc_theta = 0`) or θ-method per substage (`visc_theta = 0.5`: Crank–Nicolson; 1: backward Euler) with an incremental pressure correction. The implicit y-matrix is the same for every (x, z) column: it is factorised once per substage into a small table. |
| Implicit y-diffusion | (I − α_kΔtν/2 L_y) u* = RHS per substage: one banded solve per (x,z) column (half-bandwidth ≤ 4, same 4th-order L_y as the explicit operator). Combined with an incremental pressure-correction projection (old ∇p in the predictor, p ← p + φ), which keeps the splitting error 2nd order in time. With a non-incremental projection it is 1st order, which visibly corrupts the TS-wave growth rate. |
| Forcing | Constant flow rate (`cfr`), constant pressure gradient (`cpg`) or none |
| Scalars | Up to 16, at the cell centres: ∂s/∂t + ∇·(us) = ∇²s/(Re Pr) + Q_c + Q_u u/U_b. Same 4th-order divergence form (the staggered face velocities are the fluxing velocities at ±½, ±3/2), which conserves the scalar variance discretely in the interior. Dirichlet or Neumann walls (`sbc_bot`, `sbc_top`), wall-normal diffusion explicit or θ-method per scalar (`scal_theta`). |
| Buoyancy | Boussinesq: momentum source −Σ Ri_n s_n e_g, any direction of gravity (`&buoyancy`), scalar interpolated to the velocity points with 4th order. |
| Parallelism | 2D pencil decomposition. Physical space in y-pencils, so wall closures and the y-solve are local. GPU-aware MPI on device buffers. With `p1 = 1` the Poisson solver uses a slab path: complex x-FFT directly in the y-pencil and one all-to-all each way of the complex x-modes to a (z, x-modes/p2, y) pencil, where the complex z-FFTs and the y-solve run. |
| Precision | real64 throughout |

Stability comes from discrete kinetic-energy conservation. In the interior (periodic directions and stretched y) the convective operator does no work to round-off, so no upwinding, filtering or artificial dissipation is needed. A small residual remains from the near-wall ghost closures: it is about 1e-7 relative for smooth fields and falls at 2nd order with resolution.

## Files

```
src/mod_types.f90    kinds, stencil coefficients
src/mod_timer.f90    named wall-clock timers (tic/toc, report)
src/mod_param.f90    input.nml in HiCHAN's format (&grid &physics &time &init &output &scalars &buoyancy &parallel)
src/mod_decomp.F90   pencil decomposition, halo exchange, transposes, GPU selection
src/mod_grid.f90     y-grid, metrics, Fornberg weights, y-operator tables (velocity, scalars D/N)
src/mod_fft.F90      half-complex and complex FFTs: FFTW (CPU) / cuFFT (-D_GPU)
src/mod_poisson.f90  direct Poisson solver; spectral filter for initial disturbances
src/mod_rhs.f90      convection, diffusion, buoyancy, divergence, projection kernels
src/mod_cuf.F90      CUDA Fortran kernels (momentum and scalar right-hand sides, projection; CUF=1)
src/proj_kernels.inc projection kernels of mod_cuf.F90
src/s4_nccl.c        NCCL calls (transposes, halo exchanges) of the GPU build
src/mod_implicit.f90 theta-method wall-normal diffusion (banded column solves)
src/mod_scalar.f90   scalars: convection-diffusion, sources, boundary conditions
src/mod_diag.f90     time-step limits, bulk velocity, energies, Fourier-mode energy
src/mod_stats.f90    time-averaged profiles: data/stats.dat (HiCHAN columns)
src/mod_io.f90       restart files <name>.bin + <name>.hdr (MPI-IO)
src/stag4dns.f90     main program (RK loop, forcing, initial conditions, log.dat, samples)
tests/               verification programs + run_tests.sh
tools/os_mode.py     Orr-Sommerfeld mode -> mode.in (HiCHAN format, same options as HiCHAN's)
tools/os_smode.py    scalar eigenmode in Poiseuille flow -> smode.in
tools/check_mode.py  growth rate of E_mode (log.dat) vs Orr-Sommerfeld
tools/check_smode.py decay rate / phase speed of a scalar mode from the time samples
tools/nml_set.py     copy of input.nml with items overridden (used by examples/arrhenius_profile.sh)
tools/ncu_summary.py compact table of an Nsight Compute metrics export
tools/nsys_gaps.py   idle time, stream overlap and NCCL kernels on the GPU timeline of an Nsight Systems report
tools/nsys_idle.py   host activity (CUDA API calls, OpenACC constructs) during the GPU idle gaps (nsys SQLite export)
tools/ncu_stalls.py  warp stall reasons, instructions and loads per point from an Nsight Compute export
tools/wall_grad.py   wall gradients of the scalars (and their mean) from stats.dat, one-sided differences of order 4
configs/             arrhenius.mk, generic_gpu.mk (make CONFIG=...)
examples/            ts_wave, ts_wave_7500, scalar_check, vertical_channel, rayleigh_benard, scalar_mode,
                     startup, retau180 (input.nml, check scripts); arrhenius_job.sh, arrhenius_profile.sh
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

The build environment is the one used for HiCHAN (github.com/GeertBrethouwer/hichan, `configs/arrhenius.mk`): the NVIDIA HPC SDK module and its `mpifort` (Open MPI/HPC-X around nvfortran). That is not the Cray `ftn` wrapper. The repository is public:

```bash
git clone https://github.com/GeertBrethouwer/stag4dns.git $HOME/stag4dns
```

**Build on a GPU node.** The login nodes are x86_64 and the GH200 nodes aarch64; the executable (and `-tp=neoverse-v2`) is for the Grace CPU. `examples/arrhenius_job.sh` builds the code itself on the node before running (`make` does nothing if it is up to date, compiles only what changed after a `git pull`, and everything if the previous build was for another processor type, recorded in `build/.arch`). By hand, in an interactive allocation:

```bash
salloc -A <project> -p gpu -N 1 --gpus-per-node=1 -t 00:30:00
```
```bash
srun --pty bash
```
```bash
source $HOME/stag4dns/examples/arrhenius_env.sh && make -C $HOME/stag4dns CONFIG=configs/arrhenius.mk
```

This compiles with `mpifort -O3 -fast -tp=neoverse-v2 -cpp -acc -cuda -gpu=cc90 -D_GPU -D_CUF -D_NCCL -module build` (plus `src/s4_nccl.c` with `mpicc`) and links `-cudalib=cufft,nccl`. No cuDecomp is needed: stag4dns does its own transposes.

**Transposes and halo exchanges** go through NCCL in the GPU build (`transpose_lib = 'auto'` or `'nccl'` in `&parallel`): NVLink between the GPUs of a node and the site's NCCL plugin over Slingshot between nodes, as hichan's cuDecomp/NCCL. `transpose_lib = 'mpi'` uses GPU-aware MPI instead; with Open MPI's OFI components switched off on one node this ran at only about 1.3 GB/s per GPU (95 % of a step at 2048 × 321 × 1536 on 4 GPUs). At start-up stag4dns prints which one it uses. The NCCL path was tested on the CPU with an MPI mock of NCCL (`make ACC=1 NCCL_MOCK=1`: identical results to the MPI path).

**Batch jobs:** copy nothing, just submit from the run directory (with `input.nml`): `sbatch -A <project> $HOME/stag4dns/examples/arrhenius_job.sh` (set `-N` and the time in the script). It follows the HiCHAN job script that runs on Arrhenius: the module, `UCX_MEMTYPE_CACHE=n`, the NCCL settings per number of nodes passed on the `srun` line (Open MPI may use NCCL for collectives on GPU buffers), and `srun --mpi=pmix`. For single-node jobs it also sets `OMPI_MCA_btl=^ofi` and `OMPI_MCA_mtl=^ofi`: on one node Open MPI's libfabric components crash in `MPI_Init` (segmentation fault in `fi_fabric`), in batch jobs as well as interactively; between nodes the site's settings are kept. Without `--mpi=pmix` the ranks start as singletons that all use GPU 0; stag4dns prints the GPU of every rank and warns if two ranks share one.

**Interactive runs:** `source examples/arrhenius_env.sh` first (the same settings, including `OMPI_MCA_btl=^ofi` and `OMPI_MCA_mtl=^ofi` for one node).

## Run

Put `input.nml` in the run directory, then:

```bash
mpirun -np 4 ./stag4dns
```

The input is HiCHAN's (see HiCHAN's `examples/input_reference.nml` for every item): lengths in half-heights h (walls at y = ±1), velocities in U_ref (the bulk velocity for `forcing = 'cfr'`), `re` = U_ref h/ν, `pr(n)` = ν/κ_n (Prandtl or Schmidt number), `ri(n)` Richardson numbers. Differences:

- **`nx`, `nz` are grid points** (finite differences), not Fourier modes. For the same accuracy a 4th-order grid needs more points than HiCHAN has modes: roughly 1.5–2× in x and z for turbulence; a linear mode needs about 48 points per wavelength (see the TS comparison). `ny` is, as in HiCHAN, the number of points including the walls; stag4dns has `ny − 1` cells between them, and v lives on these points.
- Items for HiCHAN's spectral/compact method are read and ignored (a note is printed): `fd_order`, `dealias`, `fft_2d`, `ns_method`, `vv_neumann`, `nl_form`, `impl_maxit`, `impl_tol`, `pres_lu_stored`, `scal_form` (stag4dns always uses the conservative form), `transpose_lib`, `transpose_prec`, `cudecomp_*`. `iout_field` (3D field output) is not implemented.
- `cfl` is |λΔt| of the convection operator on the imaginary axis, as in HiCHAN (RK3: √3, 4 stages: √8), with λ from the largest modified wavenumber 7/(6Δ) of the 4th-order scheme; `cfl_visc` likewise on the real axis (2.51 / 2.79). With `visc_theta` or `scal_theta` ≥ ½ the wall-normal diffusion does not limit Δt.
- Extensions: `uwall_bot`, `uwall_top` in `&physics` (Couette flow); `sinit(n) = 'mode'` with `smode_file` in `&scalars` (a scalar eigenmode, `tools/os_smode.py`). In `&parallel`: `kchunk` (default 16): each GPU thread of the OpenACC right-hand-side kernels steps through this many consecutive z points; `tr_chunks` (default 4): the slab transposes of the Poisson solver (NCCL) are done in this many pieces (ranges of y), so that the packing of one piece overlaps the communication of the previous one (1 = in one piece); `mom_cuf`, `scal_cuf`, `proj_cuf` (default `.true.` in a `CUF=1` build, such as `configs/arrhenius.mk`; ignored otherwise): the momentum right-hand sides (`mom_cuf_eqs`, default `'uvw'`, chooses the equations), the scalar right-hand side and the divergence and velocity correction of the projection by the CUDA Fortran kernels of `src/mod_cuf.F90` instead of the OpenACC kernels. These kernels use shared-memory tiles of 32×16 (projection 32×8) points in x, y that step through `kchunk` z planes, load each field once per block and issue the loads of the next plane before the computation of the current one. At its first call (per mode) each is compared with the OpenACC code over all ranks (`mom_cuf check`, `scal_cuf check`, `proj_cuf check` lines in the output; 0 means bit-identical); if a kernel differs, the OpenACC result is kept, a WARNING is printed and the OpenACC kernel is used from then on. All settings give the same results.
- Initial conditions `laminar`, `noise`, `zero`, `zero_noise`, `largescale`, `mode` (HiCHAN's `mode.in`: u, v, w at the grid points; field 2·`init_amp`·Re[û e^{i(kx x+kz z)}] as in HiCHAN) and `restart`. A restart field that is not discretely divergence-free with stag4dns's operators (e.g. from `rsconv h2s`) is projected once.

Output (in `data_dir`, default `data/`), as HiCHAN:

- `log.dat`: step, t, Δt, U_b, −dP/dx applied, τ_w, Re_τ, max|div|, E_kin (fluctuations), E_mode (`mode_log_kx`, `mode_log_kz`), then dS_n/dy at the bottom and top wall per scalar
- `stats.dat`: time-averaged profiles y, U, V, W, uu, vv, ww, uv, uw, vw, P, pp, then S, ss, us, vs, ws per scalar, at the `ny` grid points
- `restart.bin` + `restart.hdr` every `iout_restart` steps and at the end (with `restart.stats`, the state of the averages for `stats_restart`); time samples `samples/restart_t<time>` with `iout_samples`/`tout_samples`. stag4dns restart files hold the physical fields u, v, w, p, s_n on the staggered grid (real64, Fortran order (nx, ny−1, nz)); the header line starts with `# stag4dns restart`
- `timing_report.txt` and `timing_steps.dat` with `timing = .true.`

The run stops after `nstep` steps, at `tmax`, or before `wall_time_max` (writing a restart file).

## Converting HiCHAN restart files; spectra

With [converter_and_spectra](https://github.com/GeertBrethouwer/converter_and_spectra):

```bash
./rsconv h2s /scratch/run/data/restart restart_s4 --nx 384 --nz 288
```

evaluates HiCHAN's Fourier series at the staggered points of stag4dns (exactly in x and z, on the given grid) and interpolates u, w and the scalars to the cell centres (6th order); it prints the `&grid`/`&init` lines for the stag4dns input (`init_type = 'restart'`, `restart_file = 'restart_s4'`; same `ny` and y-grid). Spectra of stag4dns restart files (at the cell centres):

```bash
./rsspec --yplus 5,15,30,100 --retau 180 --sym data/samples/restart_t*
```

## Timers

Each section is timed with `MPI_Wtime`, preceded by `!$acc wait` so GPU timings are valid. At the end the program prints the min/avg/max over ranks, the time per step, and the percentage of the full time step. Sections:

- `step`, `dt`, `rhs`, `scalar`, `rk_update`, `implicit_y`, `projection` (with `visc_theta > 0` the RK update is done in the `rhs` kernels and `rk_update` does not appear)
- inside projection: `proj:divergence`, `poisson:transpose`, `poisson:fft_x`, `poisson:fft_z`, `poisson:band_solve`, `proj:correct`
- boundary conditions: `bc:halo_xz`, `bc:ghost_y`
- `cfr_forcing`, `diagnostics`, `statistics`, `io`

Switched on with `timing = .true.` in `&output` (as in HiCHAN; `timing_sync` waits for the GPU).

## Verification (CPU build, `bash tests/run_tests.sh [--long]`)

| Test | Result |
|---|---|
| y-operators, 1D BVP solution (u-viscous, Dirichlet) / pressure BVP (Neumann) | 4th-order convergence (4.00–4.01 / 3.96–4.00) |
| Viscous y-operators, spectrum; Poisson operator | real negative eigenvalues; a single null mode (the constant) |
| Convective + viscous terms vs analytic 3D fields (incl. wall rows) | 4th order (3.88–3.98) |
| Scalar convection / diffusion vs analytic fields | 4th order (3.83 / 3.98 interior) |
| Poisson solver vs D·G for random p, decompositions 1×1 … 1×4 | error 1e-14, PASS |
| Energy and scalar-variance conservation, solenoidal field away from walls | 2.5e-18 / 2.7e-18 (round-off) |
| Same with walls (random / smooth fields) | 1.5e-6 / 1.0e-7 (near-wall closures; 2nd-order decay with resolution) |
| TS wave Re = 5000, α = 1.12, HiCHAN's input (`examples/ts_wave`), 48 × 65 | ω_i error 0.92 % (y-resolution; see the comparison below) |
| Growing TS wave Re = 7500, α = 1, implicit viscous terms (θ = ½), 2×2 ranks | ω_i error 0.15 % |
| Five laminar scalars, HiCHAN's input (`examples/scalar_check`): Dirichlet/Neumann walls, source, θ = 0, ½, 1 | profiles 4e-7 to 2e-5 (of 2.5); wall gradients 4e-6 |
| Natural convection in a vertical channel, active scalar, HiCHAN's input and `check.py` | max error 6.6e-5 (of 3.2) |
| Onset of Rayleigh–Bénard convection, HiCHAN's input and `check.py` (`--long`) | Ra_c = 1707.82 (theory 1707.76; HiCHAN 1707.78) |
| Scalar eigenmode in Poiseuille flow, Pe = 500 (`examples/scalar_mode`) | decay rate 0.18 %, phase speed 3e-5 |
| Same with the OpenACC build (`make ACC=1`), 2×2 ranks | identical to the serial run |
| Laminar start-up flow (`examples/startup`), θ = ½ at Δt = 0.1, about 500 × the explicit limit | stable; error vs the exact series 8.9e-6 (2.5e-6 at Δt = 0.05); 2nd order in time (2.00–2.08) |
| HiCHAN restart (TS wave, t = 50) → `rsconv h2s` → stag4dns restart | first `log.dat` line = HiCHAN's last (τ_w, Re_τ, E_kin, E_mode to 1e-5); growth continues at the Orr–Sommerfeld rate (0.4 %) |
| Turbulent channel Re = 2800 (Re_τ ≈ 180; `examples/retau180`, 64³, deliberately coarse), passive scalar Pr = 0.71, 4 ranks, `noise` start to t = 100 | transition by t ≈ 40, then stable turbulence; Re_τ 195–200 (too high on this coarse grid), dS/dy ≈ −8.2 at both walls (symmetric), max|div| ~ 4e-15; projection 51 %, momentum RHS 20 %, scalar 10 % of a step (CPU) |

The Orr–Sommerfeld tool reproduces Orszag (1971) and HiCHAN's reference values (Re = 7500: c = 0.24989154 + 0.00223498 i; Re = 5000, α = 1.12: ω_i = −2.7829007e-3). In HiCHAN's `examples/scalar_check` comment the wall gradients of S1, S2 are listed as −5, 5; dS/dy of 2.5(1 − y²) is +5 at y = −1 and −5 at y = +1, which both codes give.

The GPU build (OpenACC, cuFFT, NCCL, CUDA Fortran) runs on Arrhenius; the CUDA Fortran kernels check themselves against the OpenACC kernels at their first call (see above), and the OpenACC directives are also checked on the CPU with `gfortran -fopenacc` (host fallback; `make ACC=1 NCCL_MOCK=1` also runs the NCCL code path with an MPI mock of NCCL).

## Comparison with HiCHAN: TS wave

HiCHAN's TS test (`examples/ts_wave`: Re = 5000, α = 1.12, a decaying TS wave, tanh grid with α_s = 4, Δt = 0.002,
t = 0–30, explicit viscous terms), the same input for both codes (HiCHAN at commit 186cddf, CPU build; the same
`mode.in` from `tools/os_mode.py`). Relative error of the growth rate ω_i (Orr–Sommerfeld: −2.7829007e-3), fitted as
in HiCHAN's `check.py`:

| ny | HiCHAN 4th order | HiCHAN 6th (default) | HiCHAN 8th | stag4dns nx = 48 | nx = 96 | nx = 192 |
|---|---|---|---|---|---|---|
| 33 | +5.4e-2 | +4.4e-1 | +8.2e-1 | +1.4e-1 | +1.4e-1 | +1.4e-1 |
| 65 | −8.3e-3 | −3.9e-5 | +2.2e-5 | +9.2e-3 | +7.9e-3 | +7.8e-3 |
| 129 | −5.1e-4 | −8.0e-6 | −3.7e-7 | +1.4e-3 | +1.5e-4 | +6.6e-5 |

HiCHAN uses nx = 4 Fourier modes (exact in x for this single mode; nx = 48 modes gives the same numbers). Findings:

- The error is set by the wall-normal resolution. At the same ny, stag4dns (4th-order explicit staggered) is
  comparable to HiCHAN's 4th-order compact scheme (better at ny = 129: 6.6e-5 vs 5.1e-4, worse at ny = 33), and
  much less accurate than HiCHAN's default 6th- and 8th-order compact schemes on resolved grids (ny ≥ 65). On the
  under-resolved grid (ny = 33 with strong clustering) the higher-order compact schemes of HiCHAN are the least
  accurate.
- In x, stag4dns needs about 48–96 points per wavelength for this test (x-error 1.4e-3 at 48, 8e-5 at 96 points,
  4th order); HiCHAN needs one Fourier mode.
- For a stag4dns run to match HiCHAN 6th order on 65 points, ny ≈ 129–193 is needed here.

Cost per step (CPU, 4 runs at a time on 4 cores, so only indicative): HiCHAN 1.3 ms (nx = 4) / 20 ms (nx = 48 modes,
72 × 3 dealiased points) at ny = 65; stag4dns 7.7 ms at 48 × 65 × 4 points. A single-mode linear test favours the
spectral method; for turbulence the relevant comparison is cost at equal accuracy on the GPU, which has to be
measured on Arrhenius.

## Performance on Arrhenius (GH200)

Production case: 2048 × 321 × 1536 points (Re = 18500, Re_τ ≈ 930), θ = ½ (implicit wall-normal viscous terms), RK3, one node (4 GH200, one rank per GPU, slab decomposition `pdims = 1,4`), `configs/arrhenius.mk` with the default settings.

| | no scalars | two scalars |
|---|---|---|
| CUDA Fortran kernels (default, `CUF=1`) | 0.33 s/step | 0.42 s/step |
| OpenACC kernels only (`mom_cuf = scal_cuf = proj_cuf = .false.`) | 0.39 s/step | 0.48 s/step |
| first GPU version (two scalars: first measured, 10 Dec 2026) | 0.61 s/step | 0.54 s/step |

Where a step goes (two scalars, CUDA Fortran kernels, ms per step of 0.42 s): momentum right-hand sides 123, scalars 84 (right-hand side and y-solves), implicit y-solves of u, v, w 38, projection 155 (transposes 57, band solve 20, FFTs 23, divergence 19, correction 35), halo exchanges 13, time-step limit 2.4.

- **Memory:** about 23 full 3D real64 arrays plus cuFFT work space, about 185–200 B per grid point (47 GB per GPU for this case on 4 GPUs); with scalars about 4 arrays more per scalar.
- **Decomposition:** one MPI rank per GPU, `p1 = 1` (slab Poisson solver: 2 all-to-alls per solve). `nz/p2` (≥ 3) and `(ny−1)/p2` must be integers.
- **`rk_stages = 4`** with `cfl = 2.2` (the same fraction of its stability limit √8 as `cfl = 1.35` of √3): 4/3 of the work per step, about 1.7 × larger Δt.
- **Kernels:** all main kernels move close to their minimum DRAM traffic (the momentum and scalar right-hand sides about 8 words of 8 bytes per grid point, the y-solves 4–8, the projection correction 9.3). The CUDA Fortran right-hand-side kernels run at 1.6–2.0 TB/s and are limited by their instruction rate (arithmetic and shared memory) at 25 % occupancy; the OpenACC versions at 1.0–1.6 TB/s by the latency of their global loads.
- **Communication:** the slab transposes (NCCL send/receive over NVLink, about 275 GB/s per GPU, pipelined with the packing in `tr_chunks = 4` pieces) are at the NCCL limit: direct copies between the GPUs (CUDA IPC) were slower (126–187 GB/s). The z halo exchanges (with `p1 = 1` the x halos are local) go in one NCCL group per exchange: u, v, w and the scalars together after the y-solves, φ in the projection, u, v, w after it (three per RK stage).
- **Tried and not kept:** single-precision transposes (excluded for accuracy); a register limit for the OpenACC momentum kernels or the y-solves (spills, slower); one thread per grid point or per z column instead of `kchunk` runs; the momentum kernels split into convective and viscous parts (more occupancy, more traffic: slower); two y-rows per thread in the CUDA u kernel (spills at 128 registers; at 255 registers 2 % faster, not worth it); the projection correction marched in y per column (too few loads in flight); NCCL chunk size and channel settings (no effect).
- **Possible next step:** overlapping the halo exchanges with interior work (interior and edge launches of the consuming kernels, NCCL on a second stream) could save at most 6–9 ms per step (under 2 %).
- **Profiling:** `examples/arrhenius_profile.sh`, submitted from a run directory, runs the case for a few steps under Nsight Systems (kernel times, GPU idle gaps and what the host does in them: `tools/nsys_gaps.py`, `tools/nsys_idle.py`) and Nsight Compute (DRAM traffic, bandwidth, registers, occupancy, warp stall reasons of the main kernels: `tools/ncu_summary.py`, `tools/ncu_stalls.py`), times short runs with and without the CUDA Fortran kernels, and writes `profile_<jobid>/profile_summary.txt`. The run directory is not changed (`tools/nml_set.py` makes the modified input files). Host-side tracing overhead of Nsight Systems shows up as GPU idle time inside OpenACC constructs; the timers of the runs without profiler are the reference.

## Limitations and possible extensions

- x and z periodic. Inflow/outflow boundaries would need cosine transforms or a fringe region.
- Walls only at y = ±1.
- x/z diffusion stays explicit; its limit ∝ Δx²/ν is rarely active in DNS. The implicit y-diffusion is 2nd order in time; convection is 3rd order.
- Kinetic energy is conserved exactly in the interior; the near-wall closure gives a small, convergent residual.

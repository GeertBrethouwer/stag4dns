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
configs/             arrhenius.mk, generic_gpu.mk (make CONFIG=...)
examples/            ts_wave, ts_wave_7500, scalar_check, vertical_channel, rayleigh_benard, scalar_mode,
                     startup, retau180 (input.nml, check scripts); arrhenius_job.sh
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

This compiles with `mpifort -O3 -fast -tp=neoverse-v2 -cpp -acc -cuda -gpu=cc90 -D_GPU -D_NCCL -module build` (plus `src/s4_nccl.c` with `mpicc`) and links `-cudalib=cufft,nccl`. No cuDecomp is needed: stag4dns does its own transposes.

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
- Extensions: `uwall_bot`, `uwall_top` in `&physics` (Couette flow); `sinit(n) = 'mode'` with `smode_file` in `&scalars` (a scalar eigenmode, `tools/os_smode.py`); `zmarch`, `kchunk` in `&parallel`: loop order of the momentum and scalar RHS kernels on the GPU (`kchunk = n > 1`, default 16: each thread steps through n consecutive z points; with `kchunk = 0`: `zmarch = .false.` one thread per grid point, `.true.` each thread steps through all of z). All give the same results. `tr_chunks` in `&parallel` (default 4): the slab transposes of the Poisson solver (NCCL) are done in this many pieces (ranges of y), so that the packing of one piece overlaps the communication of the previous one and the unpacking of the one before; 1 = in one piece. Same results for all values. `mom_split` in `&parallel` (default `.false.`): the momentum kernels run as two kernels per component, the convective part (written into the right-hand-side array) and the rest (viscous terms, pressure gradient, update; reads it back), each with about half the registers, at 2 more words of memory traffic per point; same results. `mom_cuf` in `&parallel` (default `.false.`, test): the whole right-hand sides of the momentum equations (convective and viscous terms, pressure gradient and update; equations chosen with `mom_cuf_eqs`, default `'uvw'`) by CUDA Fortran kernels with shared-memory tiling (`src/mod_cuf.F90`: blocks of 32×16 points in x, y stepping through `kchunk` z planes; u, v, w, p of each plane loaded once per block into shared memory, v interpolated in x once per y-face, the loads of the next plane issued before the computation of the current one, the z stencil in registers); only in a GPU build with `make CONFIG=... CUF=1` (otherwise ignored with a note). In the v kernel u and w are interpolated in y (times the metric) once per face, in the w kernel u and v are interpolated in z once per face from the planes k-1..k+2 kept in registers. At the first call of each mode (explicit, implicit) the results are compared with those of the OpenACC code over all ranks (`mom_cuf check` lines in the output, one per array; 0 means bit-identical); if an equation differs, the OpenACC result is kept, a WARNING is printed and that equation is done by the OpenACC kernel from then on (likewise `scal_cuf`). `scal_cuf` in `&parallel` (default `.false.`, test; `CUF=1` only): the scalar right-hand side (`scalar_rhs`, both modes, including the fused theta step) by a CUDA Fortran kernel of the same structure (s of each plane in shared memory with the x, y and wall-normal band stencils, u and v of the plane in shared memory, the z stencil of s and w in registers); checked against the OpenACC result at the first call (`scal_cuf check` lines). `proj_cuf` in `&parallel` (default `.false.`; `CUF=1` only): the divergence and the velocity correction of the incremental projection by CUDA Fortran kernels of the same tiling (`div_kernel`: u of a row and v of the y-stencil in shared memory, w(k-2..k+1) in registers; `corr_kernel`: φ of the plane in shared memory, φ(k-1..k+2) in registers, u, v, w and p corrected and updated in one pass). φ is read from the Poisson solution `py` in the interior and from `ru` in the halos, so only the boundary layers that the halo exchange sends are copied into `ru` (not the whole field). Checked against the OpenACC code at the first call (`proj_cuf check` lines, all ranks: divergence, sum of u·hc for `cfr`, corrected u, v, w, p); a kernel that differs falls back to OpenACC with a WARNING. `proj_cuf_ty` (default 8): tile height of these two kernels, 16 (blocks of 32×16, one per SM) or 8 (32×8, two blocks per SM with the same register budget, so that the barriers of one block overlap the work of the other); both are compiled from `src/proj_kernels.inc`. `proj_cuf_div = .false.` leaves the divergence to OpenACC (only the correction by CUDA). `mom_cuf_u2` in `&parallel` (default `.false.`, test; `CUF=1` only): the u-equation of `mom_cuf` by `mom_u2_kernel`, the same tile, shared memory and arithmetic as `mom_u_kernel` but with 32×8 threads that compute two adjacent y-rows each (the y-stencils of the two points overlap in shared memory; barriers, loop and index arithmetic per point halved); checked by the `mom_cuf check` lines. Its launch bound (256 threads, 2 blocks per SM) caps the registers at 128 as for `mom_u_kernel`; `make ... CUF=1 U2MINB=1` allows 255 (one block per SM; profile: `U2MINB=1` in the environment of `arrhenius_profile.sh` builds it for the `mom_cuf_u2` runs).
- Build option `make ... RHS_MAXREG=n`: register limit of the momentum RHS kernels (`mod_rhs.f90`) only (0: no limit, also in `configs/arrhenius.mk`).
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

**Not yet tested:** the GPU build itself (no NVIDIA compiler or GPU here). The OpenACC directives compile and run correctly with `gfortran -fopenacc` (host fallback); the cuFFT path (`-D_GPU`) has not been compiled; the Arrhenius build commands were checked with `make -n`. Run `tests/run_tests.sh` checks (`ts_wave`, `scalar_check`, `scalar_mode`) on the GPU first.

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

## Performance notes for Arrhenius (GH200)

Measured on one node (4 GH200), 2048 × 321 × 1536 points (Re = 18500, Re_τ ≈ 930), no scalars:

| | explicit, RK3 | θ = ½, RK3 | θ = ½, RK3 with 4 stages, cfl = 2.15 |
|---|---|---|---|
| time per step | 0.47 s | 0.61 s | 0.74 s |
| average Δt | 1.46e-3 (viscous limit) | 2.45e-3 (advective limit) | 4.17e-3 |
| wall time per time unit h/U_b | 321 s | 249 s | 177 s |

The last column is with contiguous z-FFTs, one shared factorisation for u and w in the implicit y-solves and the old pressure gradient applied in the right-hand-side kernel. Per RK stage: transposes 54 ms, RHS 36 ms, implicit y-solves 24 ms, RK update 23 ms, FFTs 15 ms, correction 11 ms, band solve 7 ms. The NCCL all-to-alls run at about 125 GB/s per GPU over NVLink; with GPU-aware MPI on one node (OFI off) they ran at about 1.3 GB/s.

- Since that measurement: slab Poisson solver for `p1 = 1` (2 all-to-alls per solve instead of 4 all-to-alls and 4 local copies; printed at start-up as `Poisson solver: slab`). Expected about 0.12 s less per step.
- One MPI rank per GPU. Use `p1 = 1` (slab Poisson solver). The number of GPUs must be such that `nz/p2` (≥ 3) and `(ny-1)/p2` are integers (powers of two for the usual grids).
- Memory: about 23 full 3D real64 arrays plus cuFFT work space, about 185–200 B per grid point (2048 × 321 × 1536: about 47 GB per GPU on 4 GPUs).
- `rk_stages = 4` with `cfl = 2.2` (the same fraction of its stability limit √8 as `cfl = 1.35` of √3): 4/3 of the work per step, about 1.7 × larger Δt; same accuracy on the TS wave.
- Measured with the slab Poisson solver: 0.63 s per step, 150 s per time unit (all-to-alls 16 % of a step, own GPU kernels about two thirds).
- Profile of that version (Nsight Compute, words = 8-byte DRAM accesses per grid point and stage): momentum RHS 42, RK update (`cn_rhs`) 31, implicit y-solves 27.5 words, i.e. 2.5–4 × the minimum. Since then:
  - the implicit y-solves factorise the matrix once per substage (it does not depend on x and z) instead of once per column, and keep the last four values in registers: about 12 instead of 27.5 words;
  - the momentum RHS computes N and directly writes the right-hand side of the y-solves (RK update, explicit part of the θ-method, old pressure gradient), so N and the separate update kernels no longer go through memory; each thread steps through z, so that the stencil planes k−3..k+3 stay in the caches (also in the scalar RHS). Expected: about 20 instead of 73 words.
  Measured (profile of 4 Dec 2026): y-solves 7.0 + 4.0 ms per stage (were 13.8 + 9.9), as expected; the fused momentum kernels 50 ms per stage (were 59) instead of the expected ~20: they move only 8–9 words per point, but use 204–238 registers per thread (12.5 % occupancy) and reach only 0.85–1.1 TB/s. 0.563 s per step under Nsight Systems (was 0.673). Loop order (Nsight Compute, base clocks, u/v/w): `zmarch = .true.` 16.0/22.2/15.5 ms, 8–9 words per point, 204–238 registers; `.false.` 16.7/18.1/19.2 ms, 16–22 words, 116–138 registers: no gain overall. With a register limit (profile of 5 Dec 2026): `zmarch = .true.` spills heavily already at 128 registers (19–53 GB local-memory traffic, slower); `.false.` with 128 registers 13.9/18.1/16.3 ms (48.2 against 54.3 ms) without spills, now the default. Runs of `kchunk` z points per thread (profile of 5 Dec 2026, no register limit): 4: 49.0, 8: 46.0, 16: 44.6 ms (8 words per point, 154–240 registers); with 128 registers the w kernel spills. Now the default: `kchunk = 16`, no limit.
  - Halo exchange: `bc:halo_xz` took 53 ms per step (about 1.1 ms per NCCL send/receive of 16 MB, two per field, each followed by a synchronisation). Now u, v, w are exchanged in both z directions with one NCCL group (`halo_xz3`, `halo_xz2`); timer `halo:z_comm` for the communication alone. Measured: `bc:halo_xz` 47 instead of 53 ms per step; one exchange of 96 MB (u, v, w) takes 3.9 ms, of which the NCCL kernel only about 0.6 ms (the transposes likewise: NCCL kernels 1.0 s of about 2.7 s communication in 20 steps). The profile now logs the NCCL transports (P2P over NVLink or SHM through host memory).
  - Start-up (profile of 6 Dec 2026): NCCL sets up the connection to a peer at the first message (P2P/CUMEM over NVLink, ~0.7 s); this fell into the two halo exchanges at start-up, which the timers included (hence the 3.9 ms above: a steady halo exchange takes about 1 ms), and into the first transposes. `decomp_init` now does one exchange of each kind, and the timers are reset before the time loop. GPU idle time of rank 0 fell from 9.8 % to 1.3 % of the 20 profiled steps, 0.480 s per step (was 0.524).
  - Transposes: the packing kernels with strided reads (y→s packing 4.2 ms, s→y unpacking 2.9 ms against 2.2 ms for the others) work in tiles of 8 × 32 points; the slab transposes are pipelined in `tr_chunks` pieces (NCCL on OpenACC queue 2, unpacking on queue 3, packing on the synchronous queue). Before: transposes 92 ms per step, of which packing 45 and NCCL 47 ms. Measured (profile of 7 Dec 2026, 10 steps each): `tr_chunks` = 1 (tiles only) 80.5 ms per step, 2: 63.8, 4: 58.2, 8: 58.6 ms; same solution for all. 0.451 s per step (was 0.480). A register limit of 168 for the momentum kernels makes the w kernel spill (21.3 instead of 16.0 ms): no limit stays.
  - Slab Poisson solver: the band solve works on the complex output of the z-transforms (cuFFT D2Z/Z2D) directly, one thread per complex z-mode solving the cosine and sine parts with the same matrix; the two conversion kernels between the complex and the half-complex layout (2.1 + 1.2 ms per solve) are gone. Same results (the CPU build converts after FFTW, so that it runs the same band solve).
  - Constant flow rate: the shift of u is added in the velocity correction instead of a separate pass over u (`shift_u`, 1.8 ms per stage); the bulk velocity is taken from u* before the correction, which does not change it (the x-gradient of the periodic φ has zero mean). Results agree up to round-off (the logged quantities to all printed digits; `div` at the 1e-15 level).
  Measured (profile of 7 Dec 2026): 0.421 s per step (was 0.451); band solve 5.0 ms per stage at 3.1 TB/s.
  - Slab Poisson solver in complex form throughout: D2Z in x directly into the transpose buffer, all-to-all of the complex x-modes (nx/2+1, padded to a multiple of p2; the padding modes are set to zero in the band solve), complex Z2Z in z, band solve on the complex (k_x, k_z) modes, and back. This removes the half-complex conversion kernels of the x-FFT (2.1 + 1.2 ms per stage) and cuFFT's pre- and post-processing kernels of the real z-transforms (2 × 1.1 ms per stage); expected about 20 ms less per step. The slab path no longer needs `nx` divisible by `p2`. Same solution up to round-off (different FFT algorithms).
  - Constant flow rate: the sum of u·h for the bulk velocity is computed in the divergence kernel (which reads u* anyway) instead of a separate reduction over u (1.4 ms per stage). The reductions (`conv_rate`, `bulk_velocity`, `max_divergence`) run as gangs over (k, j) and vectors over i: over `collapse(3)` they were capped at 65535 gangs and bound by index arithmetic.
  Measured (profile of 8 Dec 2026): 0.392 s per step (was 0.419); fft_z 9.9 ms per step (was 21.9), cfr_forcing 0.75 ms (was 6.5), the reductions at 3.1 TB/s. But cuFFT chose slower x-transform kernels for the padded rows of 1028 complex values (1.9 instead of 1.2 ms per transform): fft_x 15.7 ms per step instead of the expected ~10.
  - The complex x-transforms keep rows of nx/2+1 values (cuFFT's faster kernels); the padding modes exist only in the s-pencil (zero on packing, dropped on unpacking). Same results bit for bit. One Poisson solve of zeros in `poisson_init` (slab path): CUDA loads the kernels at their first launch (~40 ms), which fell into the first time step and the transpose timer.
  - Momentum kernels (42 ms per stage, 43 % of a step): 8 words of DRAM traffic per point, near the minimum, but only 1.0–1.3 TB/s at 12–19 % occupancy (154–240 registers). Switch `mom_split` (above) to test whether twice the occupancy outweighs the extra traffic; the profile compares both (section 5: Nsight Compute per kernel, `LOOPS`; section 7: time per step, `MOM_SPLIT`) and lists the warp stall reasons of the momentum kernels (`tools/ncu_stalls.py`). Measured (8 Dec 2026): `mom_split` is slower (0.412 vs 0.384 s/step); the convective kernels are limited by the latency of their many global loads (long-scoreboard stalls), hence the shared-memory test `mom_cuf` (u only; profile section 5 `LOOPS`, section 7). First version (32×8 tile, no overlap of loads and computation; 8 Dec 2026): bit-identical, but 8.6 ms against 7.5 ms of the OpenACC convective kernel; second version (32×16, pipelined loads; 10 Dec 2026): 5.96 ms, bit-identical, stalls now on shared-memory instructions (`mio_throttle`) instead of global loads. Hence the whole u-equation in one CUDA kernel (current `mom_cuf`), to compare with the 12.1 ms of the OpenACC u kernel; v and w would follow if it pays. Section 9 of the profile times runs with scalars (`NSCAL`, default 2) and measures the scalar kernels. Fused u kernel (10 Dec 2026): bit-identical, 9.99 ms against 12.15 ms (OpenACC), 0.379 against 0.385 s/step. Two scalars (theta method) cost 0.537 against 0.385 s/step, about 17 ms per scalar and stage, of which 6.7 ms in the two kernels of the explicit theta part (`theta_rhs_s`). That part is now computed in the scalar right-hand-side kernel (`scalar_rhs` mode 1: the new value before the implicit solve into `rs`, N into `rso`), followed by the out-of-place y-solve `helmholtz_oop(rs -> s)`, as for the velocity: about 7 instead of 15 words of memory traffic per point; results bit-identical. Measured (profile of commit 148b460): 0.496 s/step with two scalars (was 0.537); the fused `scalar_rhs` kernel takes 9.45 ms at 1.62 TB/s, 158 registers, 18 % occupancy, 65 % long-scoreboard stalls, hence the CUDA Fortran test `scal_cuf` (profile section 9: runs with and without it, Nsight Compute of `scal_kernel`). Measured (profile of commit 3cf7b4e): bit-identical, `scal_kernel` 7.89 ms against 9.43 ms (OpenACC) at 1.99 TB/s, 124 registers, 25 % occupancy; 0.492 against 0.502 s/step with two scalars (scalars timer 105 against 115 ms). Hence also the v- and w-equations as CUDA kernels (`mom_cuf` now covers u, v, w; the OpenACC v and w kernels take 15–16 ms per stage at about 1 TB/s); profile section 9 also times all CUDA kernels together (`2,all`). Measured (profile of commit 390ecb5): all bit-identical; v 10.5 against 16.3 ms, w 9.2 against 16.0 ms (with register spills), u 9.9 against 12.0 ms; 0.347 against 0.384 s/step without scalars (rhs 126 against 170 ms), 0.444 against 0.495 s/step with two scalars and all CUDA kernels. Production on Arrhenius: `configs/arrhenius.mk` now builds with `CUF=1`, and `mom_cuf = .true., scal_cuf = .true.` in `&parallel` switches the CUDA kernels on (the defaults stay `.false.`; the profile script builds its baseline with `CUF=0` and sets both `.false.` unless a variant asks for them). The w kernel spilled registers (14 GB of local-memory traffic per launch); its halo faces of the interpolated u and v now share one register set (at most one halo face per thread) and p(k-1..k+2) is kept in a shared-memory ring instead of registers. That version (eb0a77a) was wrong: a new local variable `hy` is the same Fortran name as the tile constant `HY`, so the w tile used wrong bounds (`mom_cuf check` rw 5e6, NaN); fixed by renaming. Without spills the w kernel takes 8.4 ms (u 9.8, v 10.6). Measured (profile of commit 36881a5): all checks 0, same last log line as OpenACC; the fixed w kernel takes 8.8 ms (128 registers, 0.7 GB spills per launch); 0.347 against 0.387 s/step without scalars, 0.446 against 0.499 s/step with two scalars. Next: the y-solves `helmholtz_oop`/`helmholtz_oop2` (implicit viscous terms of u, v, w and the scalars) reached only 1.9 and 2.2 TB/s at 25 % occupancy: one thread per (x,z) column with one load in flight. They now load the next four rows before the current four are computed (four to eight loads in flight per thread; same arithmetic, bit-identical). The incremental projection copies φ into `ru` and updates p in one kernel and then corrects u, v, w (`correct_vel`); the halos of p are no longer exchanged but updated from those of φ (`add_halo_xz`: bit for bit the result of the exchange), so the projection exchanges one field instead of two. After a restart the halos of p are now exchanged before the first step (they were zero in the first stage: the file holds the interior only). Measured (profile of commit a2eae05): `helmholtz_oop2` 6.1 against 7.0 ms, `helmholtz_oop` 3.2 against 4.0 ms (2.3–2.5 TB/s, 105–118 registers, 25 % occupancy), `implicit_y` 37 against 45 ms per step, scalars 94 against 105 ms; 0.441 against 0.446 s/step with two scalars and all CUDA kernels. That commit also merged the correction and the update of p into one kernel that marched each (x,z) column in y with φ(j-4..j+4) in registers: slower (10.6 ms at 1.7 TB/s against 3.5 + 7.0 ms of the two kernels; one column per thread has too few loads in flight), hence back to the two kernels. `make IMPL_MAXREG=n` limits the registers of the y-solves only (more occupancy, like `band_solve_s`: 3.1 TB/s with 72 registers at 44 %); profile section 10 compares limits (`IMPL_MAXREGS`, default "64 80") with all CUDA kernels and `NSCAL` scalars; Measured (profile of commit 2229af0): `proj:correct` 44 ms per step again (52 with the merged kernel); 0.433 s/step with two scalars and all CUDA kernels (was 0.446 before the y-solve change), 0.340 without scalars. Register limits of the y-solves do not pay: 80 registers spill (oop2 7.0 against 6.2 ms), 64 spill more (9.3 ms); 0.437 and 0.449 against 0.432 s/step. No limit in production; section 10 runs only when `IMPL_MAXREGS` is given. Next: the projection (`proj:correct` 44 ms, `proj:divergence` 13 ms per step) as CUDA kernels (`proj_cuf`): about 9 instead of 12 words of memory traffic per point in the correction and one pass instead of copy + update + correction; profile section 9 times it (`2,prj`: all CUDA kernels and `proj_cuf`), section 11 measures the projection kernels with Nsight Compute. CPU check (CUDA kernels emulated in Fortran): bit-identical results over 150 steps for slab and pencil decompositions, `cfr` and `cpg`, with z chunks crossing rank boundaries (gfortran with `-ffp-contract=off`; with FMA contraction the divergence differs at round-off and falls back as intended). Measured (profile of commit 95ad59e): all `proj_cuf` checks 0, same last log line; `corr_kernel` 7.8 ms against 3.5 + 7.2 ms (9.3 words per point, the minimum is 9, but 2.4 TB/s), `div_kernel` 4.1 ms + 0.3 ms for the sum of u·hc against 4.3 ms (2.1 TB/s): `proj:correct` 35 against 44 ms, `proj:divergence` 19 against 18 ms per step; 0.423 against 0.437 s/step with two scalars and all CUDA kernels. Both kernels run one block of 512 threads per SM (25 % occupancy) with a barrier per z plane, hence the test with tiles of 32×8 and two blocks per SM (`proj_cuf_ty = 8`). Measured (profile of commit 90f347c): all checks 0; divergence 3.83 against 4.06 ms, correction 7.72 against 7.80 ms, 0.421 against 0.424 s/step: the barriers were not the limit (both tiles at 25 % occupancy, 2.2–2.4 TB/s). Tiles of 32×8 are now the default; the CUDA divergence (3.83 + 0.32 ms for the sum of u·hc) only breaks even with the OpenACC kernel (4.29 ms), the correction saves about 3 ms per stage. Production settings on Arrhenius: `mom_cuf = .true., scal_cuf = .true., proj_cuf = .true.`. The projection kernels are left here (near their minimum traffic; at 3 TB/s they would save about 3 % of a step). Next: the slab transposes (55 ms per step, NCCL send/receive at about 220 GB/s per GPU). Section 12 of the profile measures the exchange between the four GPUs (`tools/p2p_bench.c`, sizes `P2P_MB`): NCCL send/receive as in the transposes against direct copies into the other GPUs' buffers (CUDA IPC handles, copy engines; one stream, or one stream per peer) and a copy within one GPU, with a check of the data; it decides whether transposes by direct copies are worth writing. Section 8 of the profile times NCCL settings (`NCCL_TUNE`, off by default): P2P chunk size 0.5/1/2 MB and 8 or 16 P2P channels made no difference (0.387 s/step, transposes 55 ms, 8 Dec 2026). Measured (profile of commit 56b6198; GB/s per GPU, all-to-all of 4 ranks, 2016/504/126 MB per rank): NCCL 275/272/245, direct copies 126/126/122 on one stream and 187/184/179 with one stream per peer, a copy within one GPU 1818. Direct copies are slower than NCCL, and one transpose of the solver (6.85 ms for 2016 MB per rank) is about 85 % pure exchange (5.8 ms at the NCCL rate): the transposes are at the NCCL limit, at most about 8 ms per step could be gained by overlapping the rest; not pursued. Production (2 scalars, all CUDA kernels): 0.419 s/step against 0.491 with the OpenACC kernels. The CUDA momentum kernels (u 9.96, v 10.5, w 8.9 ms) issue in 53–63 % of the cycles at 25 % occupancy with 16–18 warp instructions per point; hence the test of two points per thread in the u kernel (`mom_cuf_u2`; profile section 5 Nsight Compute of `mom_u2_kernel`, section 9 `2,pu2`). CPU check (both kernels emulated with one OpenMP thread per CUDA thread, barriers for `syncthreads`): bit-identical results of `mom_u_kernel` and `mom_u2_kernel` in both modes, partial tiles in x and y. Measured (profile of commit 0d4c12d): all checks 0, same last log line; with 128 registers `mom_u2_kernel` spills heavily (44 GB of local-memory traffic per launch, 10.9 instead of 7.8 words per point, 52 % long-scoreboard stalls): 16.3 against 9.75 ms, 0.448 against 0.422 s/step (`2,pu2` against `2,prj`), although the warp instructions per point dropped from 15.7 to 14.5. Next and last test of this idea: the launch bound with one block per SM (`U2MINB=1`, up to 255 registers, 8 warps per SM); if it is not clearly faster than 9.75 ms, the momentum kernels stay as they are. Measured (profile of commit 663c37f, `U2MINB=1`): all checks 0, same last log line; 239 registers, no spills, 12.5 % occupancy; 12.7 instead of 15.7 warp instructions per point, but 9.58 against 9.76 ms (2 %) and 0.4224 against 0.4236 s/step (within the run-to-run spread): with 8 warps per SM the kernel waits on its own dependencies (`wait`, `short_scoreboard`) and issues in only 44 % of the cycles. Not worth the same change in v and w; `mom_cuf_u2` stays off (the kernel is kept as a test). The momentum kernels are left here: 8 words per point at 1.6–1.9 TB/s, issue-bound in their arithmetic and shared-memory instructions. The time-step limit (`conv_rate`, once per step) left the GPU idle for about 2 ms after its reduction (2.1 ms kernel, 2.1 ms gap; the host inside the OpenACC reduction, in no CUDA call): its gang reduction ran over the ny×nzl = 123264 rows, more than 65535 gangs. Now each gang writes the maximum of its row into a device array, which a second small kernel reduces (same result). Measured (profile of commit 5f51604): the gap after `conv_rate` is gone under Nsight Systems (`dt` timer 2.35 against 3.76 ms per step in section 1), but a gap of the same total size (0.57 ms per stage) appeared after `correct_vel`, and the runs without profiler (section 9) had `dt` = 2.35 ms per step before and after the change: the gap was an artefact of the Nsight Systems tracing (host overhead in an OpenACC construct, where it falls depends on the code), not a cost of production runs. The change is kept (harmless, same results); GPU idle time in production runs is not measured by section 2. Halo exchanges (estimate from the code and profile 6609304): with p1 = 1 only the z halos go through NCCL, five exchanges per stage with two scalars (u, v, w after the y-solves; φ in the projection; u, v, w after the projection; each scalar after its update), 20 per step, `halo:z_comm` 13.7 ms per step; each exchange costs about 0.4 ms besides its data (one field, 32 MB: 0.58 ms). The scalars' halos are not needed before the next stage, so they are now exchanged together with u, v, w after the y-solves (`halo_xzn`, one NCCL group; their y ghost rows after it): three exchanges per stage instead of five, expected 2–3 ms per step (same results: identical logs and outputs with two scalars and buoyancy on 1×4 and 2×2, CPU and OpenACC builds). Overlapping the exchanges with interior work (interior and edge launches of the consuming kernels, NCCL on a second stream) could save 6–9 ms per step at most; not done (a large change to the kernels for under 2 %). Measured (profile of commit 2e5e497): `halo:z_comm` 120 calls in 10 steps (was 200), 8.9–10.9 ms per step in the section 9 runs (was 13.7); 0.4215 against 0.4224–0.4240 s/step (`2,prj`), about 2 ms per step as estimated; all checks 0, same last log line. Optimisation of the 2048 × 321 × 1536 production case on 4 GH200 stops here: 0.42 s/step with two scalars (0.49 with the OpenACC kernels, 0.54 at the start), of which transposes 55 ms (at the NCCL limit), momentum 125 ms, scalars 84 ms, y-solves 38 ms, projection kernels 53 ms, Poisson FFTs and band solve 41 ms.
- Next candidates: single-precision all-to-alls for the pressure increment, constant-flow-rate correction folded into the projection kernels, stored Poisson factors.
- Profiling: `examples/arrhenius_profile.sh`, submitted from a run directory, runs the case for a few steps under Nsight Systems (kernel times of rank 0) and Nsight Compute (DRAM traffic, bandwidth, registers, occupancy, cache hit rates and coalescing of the main kernels) and writes `profile_<jobid>/profile_summary.txt`. It also measures the momentum kernels for each combination of register limit (`MAXREGS`, default `"0"`) and loop order (`LOOPS`, default `"kchunk=16 kchunk=32 kchunk=0"`), lists the GPUs of the ranks and the NCCL transports, shows what rank 0 does on the host during the GPU idle gaps (`tools/nsys_gaps.py`, `tools/nsys_idle.py`), the warp stall reasons and instruction and load counts per grid point of the momentum kernels (`tools/ncu_stalls.py`), and times short runs for each value of `tr_chunks` (`TR_CHUNKS`, default `"1 2 4 8"`). The run directory is not changed (no restart or statistics output; `tools/nml_set.py` makes the modified input file).

## Limitations and possible extensions

- x and z periodic. Inflow/outflow boundaries would need cosine transforms or a fringe region.
- Walls only at y = ±1.
- x/z diffusion stays explicit; its limit ∝ Δx²/ν is rarely active in DNS. The implicit y-diffusion is 2nd order in time; convection is 3rd order.
- Kinetic energy is conserved exactly in the interior; the near-wall closure gives a small, convergent residual.
